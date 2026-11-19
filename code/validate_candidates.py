"""Choose a captioner on 1,500 validation images and confirm once on 1,000."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from score_validation import encode, paired_summary, read_descriptions


def partition(ids):
    return sorted(ids, key=lambda key: hashlib.sha256(("aiaa-v5-20261116/" + key).encode()).digest())


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("select", "confirm"))
    p.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    p.add_argument("--baseline", type=Path, default=Path("results/v4/validation_predictions.csv"))
    p.add_argument("--candidate", type=Path, nargs="+")
    p.add_argument("--comparison", type=Path, help="Additional fixed reference system for confirmation")
    p.add_argument("--out", type=Path, default=Path("runs/v5-eval"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    lock = args.out / "selection.json"
    refs = read_descriptions(args.data / "Validation_Labels.csv", labels=True)
    ids = partition(refs)
    if len(ids) != 2500:
        raise ValueError("Expected 2,500 validation references")
    torch.set_num_threads(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    directory = args.data / "Text_Embedding_Model"
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True).eval().to(dev)
    def score_files(keys, paths):
        reference = encode([refs[k] for k in keys], tokenizer, model, dev, 64)
        for path in paths:
            texts = read_descriptions(path)
            if texts.keys() != refs.keys():
                raise ValueError(f"Validation ID mismatch in {path}")
            embedding = encode([texts[k] for k in keys], tokenizer, model, dev, 64)
            scores = (reference * embedding).sum(1)
            if not np.isfinite(scores).all():
                raise ValueError(f"Invalid cosine score for {path}")
            yield scores

    if args.phase == "select":
        if not args.candidate or lock.exists():
            p.error("Supply all candidates and a fresh output directory")
        paths = [args.baseline, *args.candidate]
        scores = [float(x.mean()) for x in score_files(ids[:1500], paths)]
        selected = paths[int(np.argmax(scores))]
        result = dict(select_images=1500, scores=dict(zip((path.as_posix() for path in paths), scores)),
                      selected=selected.as_posix(), selected_sha256=file_hash(selected),
                      baseline_sha256=file_hash(args.baseline))
        lock.write_text(json.dumps(result, indent=2), encoding="utf-8")
    else:
        selection = json.loads(lock.read_text(encoding="utf-8"))
        selected = Path(selection["selected"].replace("\\", "/"))
        if file_hash(selected) != selection["selected_sha256"] or file_hash(args.baseline) != selection["baseline_sha256"]:
            raise ValueError("Predictions changed after selection")
        keys = ids[1500:]
        paths = [args.baseline, selected] + ([args.comparison] if args.comparison else [])
        old, new, *extra = score_files(keys, paths)
        result = dict(confirmation_images=len(keys), baseline_mean=float(old.mean()), candidate_mean=float(new.mean()),
                      **paired_summary(new, old))
        result["promote"] = result["paired_bootstrap_ci95"][0] > 0
        if extra:
            result["comparison"] = dict(path=str(args.comparison), mean=float(extra[0].mean()),
                                        **paired_summary(new, extra[0]))
        (args.out / "confirmation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        with (args.out / "confirmation_pairs.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("image_id", "baseline_cosine", "candidate_cosine"))
            writer.writerows(zip(keys, old, new))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
