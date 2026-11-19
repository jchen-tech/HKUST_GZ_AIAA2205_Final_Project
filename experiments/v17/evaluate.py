"""Evaluate fixed V17 candidates and lock the selection before scoring confirmation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from score_validation import encode, keyword_summary, paired_summary, read_descriptions


SYSTEMS = ("v16", "wide", "keywords", "cached")
SELECTABLE = ("v16", "wide", "keywords")  # Earlier entry wins an exact tie.
SALT = "aiaa-v5-20261116/"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_partition(records, labels, keys, tokenizer, model, device, batch_size):
    """Evaluate only these IDs and reuse repeated texts across candidates."""
    texts = {name: [rows[key] for key in keys] for name, rows in records.items()}
    refs = [labels[key] for key in keys]
    unique = list(dict.fromkeys(refs + [caption for group in texts.values() for caption in group]))
    index = {caption: i for i, caption in enumerate(unique)}
    vecs = encode(unique, tokenizer, model, device, batch_size)
    reference = vecs[[index[caption] for caption in refs]]
    scores = {}
    for name, captions in texts.items():
        vectors = vecs[[index[caption] for caption in captions]]
        scores[name] = (reference * vectors).sum(axis=1)
        if not np.isfinite(scores[name]).all():
            raise ValueError(f"Nonfinite similarity in {name}")
    return scores


def describe(scores, records, labels, keys):
    refs = [labels[key] for key in keys]
    systems = {}
    for name, values in scores.items():
        stats = dict(mean_cosine=float(values.mean(dtype=np.float64)),
                     keyword_overlap=keyword_summary([records[name][key] for key in keys], refs))
        if name != "v16":
            comparison = paired_summary(values, scores["v16"])
            lo, hi = comparison["paired_bootstrap_ci95"]
            comparison["interval_includes_zero"] = lo <= 0 <= hi
            stats["vs_v16"] = comparison
        systems[name] = stats
    return dict(images=len(keys), systems=systems)


def lock_selection(path, proposed):
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != proposed:
            raise ValueError(f"Selection differs from the saved lock in {path}. Use a fresh output directory.")
        return previous
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(proposed, stream, indent=2)
        stream.write("\n")
    return proposed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pred-dir", type=Path, default=Path("runs/v17"))
    p.add_argument("--out", type=Path, default=Path("results/v17"))
    p.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("Provide a positive batch size")
    from transformers import AutoModel, AutoTokenizer
    import torch

    label_path = args.data / "Validation_Labels.csv"
    labels = read_descriptions(label_path, labels=True)
    if len(labels) != 2500:
        raise ValueError("Expected exactly 2,500 unique validation IDs")
    paths = {name: args.pred_dir / f"validation_{name}.csv" for name in SYSTEMS}
    hashes = {name: sha256(path) for name, path in paths.items()}
    records = {name: read_descriptions(path) for name, path in paths.items()}
    if any(rows.keys() != labels.keys() for rows in records.values()):
        raise ValueError("Each prediction file must cover all 2,500 official validation IDs exactly once")
    ordered = sorted(labels, key=lambda key: hashlib.sha256((SALT + key).encode()).digest())
    selection_ids, confirmation_ids = ordered[:1500], ordered[1500:]
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    directory = args.data / "Text_Embedding_Model"
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True).eval().to(device)
    selection = score_partition(records, labels, selection_ids, tokenizer, model, device, args.batch_size)
    means = {name: float(selection[name].mean(dtype=np.float64)) for name in SELECTABLE}
    chosen = max(SELECTABLE, key=means.get)
    lock = lock_selection(args.out / "selection.json", dict(
        selected=chosen, baseline="v16", images=len(selection_ids),
        selected_sha256=hashes[chosen], baseline_sha256=hashes["v16"],
        selection_means=means, prediction_sha256=hashes, labels_sha256=sha256(label_path),
        selection_ids_sha256=hashlib.sha256("\n".join(selection_ids).encode()).hexdigest()))
    print(f"Locked {lock['selected']} using 1,500 images", flush=True)

    confirm = score_partition(records, labels, confirmation_ids, tokenizer, model, device, args.batch_size)
    chosen_delta = (confirm[chosen].astype(np.float64) - confirm["v16"]).mean()
    deployed = chosen if chosen_delta > 0 else "v16"
    all_scores = {name: np.concatenate((selection[name], confirm[name])) for name in SYSTEMS}
    different = [key for key in ordered if records["cached"][key] != records["v16"][key]]
    report = dict(selected=chosen, deployed=deployed, deployed_csv_sha256=hashes[deployed],
                  selection=describe(selection, records, labels, selection_ids),
                  confirmation=describe(confirm, records, labels, confirmation_ids),
                  full=describe(all_scores, records, labels, ordered),
                  cached_text_comparison=dict(identical=len(ordered)-len(different), different=len(different),
                      identical_fraction=1-len(different)/len(ordered),
                      examples=[dict(image_id=k, v16=records["v16"][k], cached=records["cached"][k])
                                for k in different[:5]]))
    if hashes != {name: sha256(path) for name, path in paths.items()}:
        raise ValueError("A prediction file was changed while evaluating")
    with (args.out / "validation_pairs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "partition", *SYSTEMS])
        for idx, key in enumerate(ordered):
            writer.writerow([key, "selection" if idx < len(selection_ids) else "confirmation",
                             *(float(all_scores[name][idx]) for name in SYSTEMS)])
    tmp = args.out / "scores.json.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out / "scores.json")
    print(json.dumps(dict(selected=chosen, deployed=deployed, full={
        name: stats["mean_cosine"] for name, stats in report["full"]["systems"].items()},
        confirmation_vs_v16=report["confirmation"]["systems"][chosen].get("vs_v16"),
        cached_differences=len(different)), indent=2))


if __name__ == "__main__":
    main()
