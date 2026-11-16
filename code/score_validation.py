"""Score validation captions with the frozen course MiniLM and its notebook metric."""

import argparse
import csv
import json
import shutil
import zipfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def validation_data(source):
    if source.is_dir():
        root = source if (source / "Validation_Labels.csv").exists() else source / "AIAA2205Project"
        yield root
        return
    # Copy only the course evaluator and validation references. Images stay in the ZIP.
    model_files = ("config.json", "model.safetensors", "special_tokens_map.json",
                   "tokenizer.json", "tokenizer_config.json", "vocab.txt")
    with zipfile.ZipFile(source) as archive, TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "Text_Embedding_Model").mkdir()
        labels = [name for name in archive.namelist() if Path(name).name == "Validation_Labels.csv"]
        if len(labels) != 1:
            raise ValueError("Expected exactly one Validation_Labels.csv in the course ZIP.")
        prefix = labels[0][:-len("Validation_Labels.csv")]
        for name in ["Validation_Labels.csv", *("Text_Embedding_Model/" + f for f in model_files)]:
            with archive.open(prefix + name) as src, (root / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)
        yield root


def read_descriptions(path, *, labels=False):
    id_column = "image_filename" if labels else "image_id"
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != [id_column, "description"]:
            raise ValueError(f"{path}: expected {id_column},description")
        for row in rows:
            if None in row or not row[id_column] or not (row["description"] or "").strip():
                raise ValueError(f"{path}:{rows.line_num}: malformed or empty field")
            key = Path(row[id_column]).stem if labels else row[id_column]
            if key in data:
                raise ValueError(f"{path}:{rows.line_num}: duplicate ID {key}")
            data[key] = row["description"]
    if not data:
        raise ValueError(f"{path}: no descriptions found")
    return data


def aligned_predictions(path, labels):
    values = read_descriptions(path)
    if values.keys() != labels.keys():
        raise ValueError(f"{path}: validation IDs do not match references "
                         f"({len(labels.keys() - values.keys())} missing, "
                         f"{len(values.keys() - labels.keys())} unexpected)")
    return [values[key] for key in labels]


def encode(texts, tokenizer, model, device, batch_size):
    import torch
    import torch.nn.functional as F

    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                               max_length=64, return_tensors="pt").to(device)
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            batches.append(F.normalize(pooled.float(), p=2, dim=1).cpu())
    vectors = torch.cat(batches).numpy()
    if vectors.shape != (len(texts), 384):
        raise ValueError(f"Unexpected embedding dimensions {vectors.shape}")
    return vectors


def paired_summary(candidate, baseline):
    import numpy as np

    # Sample the same image indices for both systems. This interval conditions
    # on the two trained models and does not estimate variability across seeds.
    delta = candidate.astype(np.float64) - baseline
    rng = np.random.default_rng(2026)
    means = np.empty(5000)
    for start in range(0, len(means), 100):
        indices = rng.integers(0, len(delta), size=(100, len(delta)))
        means[start:start + 100] = delta[indices].mean(axis=1)
    return dict(mean_delta=float(delta.mean()),
                paired_bootstrap_ci95=np.quantile(means, [0.025, 0.975]).tolist(),
                bootstrap_resamples=len(means), bootstrap_seed=2026)


def keyword_summary(predictions, references):
    """Measure micro-averaged exact overlap of content word sets per image."""
    from keyword_captioning import content_words

    matched = predicted = expected = 0
    for prediction, reference in zip(predictions, references, strict=True):
        predicted_words = content_words(prediction)
        reference_words = content_words(reference)
        matched += len(predicted_words & reference_words)
        predicted += len(predicted_words)
        expected += len(reference_words)
    return dict(
        aggregation="micro",
        precision=matched / predicted if predicted else 0.0,
        recall=matched / expected if expected else 0.0,
        f1=2 * matched / (predicted + expected) if predicted + expected else 0.0,
        matched=matched,
        predicted=predicted,
        reference=expected,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Course dataset directory or ZIP.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Compare predictions against this validation CSV.")
    parser.add_argument("--keywords", action="store_true", help="Also report exact content word precision, recall, and F1.")
    parser.add_argument("--json", type=Path, help="Write summary JSON.")
    parser.add_argument("--per-image", type=Path, help="Write aligned per-image cosine scores to CSV.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    with validation_data(args.data) as data:
        labels_path = data / "Validation_Labels.csv"
        sources = [p.resolve() for p in (args.predictions, args.baseline, args.data, labels_path) if p]
        outputs = [p.resolve() for p in (args.json, args.per_image) if p]
        if len(set(outputs)) != len(outputs) or set(outputs).intersection(sources):
            parser.error("Use distinct output paths separate from the input files.")
        labels = read_descriptions(labels_path, labels=True)
        candidate_text = aligned_predictions(args.predictions, labels)
        baseline_text = aligned_predictions(args.baseline, labels) if args.baseline else None
        model_dir = data / "Text_Embedding_Model"
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
        reference = encode(list(labels.values()), tokenizer, model, device, args.batch_size)

        def cosines(texts):
            pred = encode(texts, tokenizer, model, device, args.batch_size)
            scores = np.sum(reference * pred, axis=1)
            if not np.isfinite(scores).all():
                raise ValueError("The evaluator produced non-finite cosine values.")
            return scores

        scores = cosines(candidate_text)
        summary = dict(images=len(labels), predictions=args.predictions.name, mean_cosine=float(scores.mean()))
        per_image = {"image_id": labels.keys(), "candidate_cosine": scores}
        if baseline_text is not None:
            baseline = cosines(baseline_text)
            summary.update(baseline=args.baseline.name, baseline_mean_cosine=float(baseline.mean()),
                           **paired_summary(scores, baseline))
            per_image.update(baseline_cosine=baseline, candidate_minus_baseline=scores - baseline)
        if args.keywords:
            summary["keyword_overlap"] = keyword_summary(candidate_text, labels.values())
            if baseline_text is not None:
                summary["baseline_keyword_overlap"] = keyword_summary(baseline_text, labels.values())
        # Release CPU tensors that may still map the temporary weights file on Windows.
        del model, tokenizer

    if args.per_image:
        args.per_image.parent.mkdir(exist_ok=True, parents=True)
        with args.per_image.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(per_image.keys())
            writer.writerows(zip(*per_image.values()))
    result = json.dumps(summary, indent=2)
    if args.json:
        args.json.parent.mkdir(exist_ok=True, parents=True)
        args.json.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
