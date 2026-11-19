"""Evaluate aligned captions against the course validation references."""

import csv
import json
from pathlib import Path
import re

import numpy as np

from diagnose_candidates import score_candidates
from score_validation import keyword_summary, paired_summary, read_descriptions, validation_data
from train_and_predict import atomic_write


def _write_csv(path, header, rows):
    def write(destination):
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    atomic_write(path, write)


def evaluate_fewshot(data, rows, systems, run, *, candidate="fewshot"):
    """Write paired validation scores and predictions in the caller's image order.

    rows are (image Path, optional reference) pairs. References always come
    from the course validation labels and are used for evaluation only.
    systems maps base, fewshot and optional control names to caption lists.
    """
    ids = [Path(image).stem for image, _ in rows]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Supply two or more distinct validation image IDs")
    if candidate == "base" or not {"base", candidate}.issubset(systems):
        raise ValueError("Supply baseline and candidate captions on the same validation rows")
    for name, descriptions in systems.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError(f"Invalid validation system name: {name!r}")
        if len(descriptions) != len(ids) or any(not isinstance(s, str) or not s.strip() for s in descriptions):
            raise ValueError(f"Expected one nonempty {name} caption per validation image")

    with validation_data(Path(data)) as course:
        labels = read_descriptions(course / "Validation_Labels.csv", labels=True)
        if not set(ids).issubset(labels):
            raise ValueError("Evaluation rows must be in the course validation split")
        references = [labels[image_id] for image_id in ids]
        per_image = np.stack(score_candidates(course, references, list(zip(*systems.values(), strict=True))))
    if not np.isfinite(per_image).all():
        raise ValueError("MiniLM produced a nonfinite validation score")

    scores = dict(zip(systems, per_image.T, strict=True))
    metrics = {
        name: dict(minilm=float(scores[name].mean()), keyword_overlap=keyword_summary(texts, references),
                   distinct_captions=len(set(texts)))
        for name, texts in systems.items()
    }
    contrasts = [(name, "base") for name in systems if name != "base"]
    if "shuffled" in systems:
        contrasts.append((candidate, "shuffled"))
    comparisons = {}
    for candidate, baseline in contrasts:
        comparisons[f"{candidate}_vs_{baseline}"] = dict(
            changed=sum(a != b for a, b in zip(systems[candidate], systems[baseline], strict=True)),
            keyword_f1_delta=metrics[candidate]["keyword_overlap"]["f1"] - metrics[baseline]["keyword_overlap"]["f1"],
            **paired_summary(scores[candidate], scores[baseline]),
        )
    summary = dict(images=len(ids), systems=metrics, comparisons=comparisons)

    run = Path(run)
    for name, texts in systems.items():
        _write_csv(run / f"validation_{name}.csv", ("image_id", "description"), zip(ids, texts, strict=True))
    _write_csv(run / "validation_per_image.csv", ("image_id", *(f"{name}_cosine" for name in systems)),
               zip(ids, *scores.values(), strict=True))
    atomic_write(run / "scores.json", lambda path: path.write_text(json.dumps(summary, indent=2) + "\n",
                                                                   encoding="utf-8"))
    return summary
