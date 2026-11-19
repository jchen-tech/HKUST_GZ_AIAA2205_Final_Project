"""Estimate how much MiniLM score candidate selection could recover on validation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from caption_models import EOS
from dino_captioner import build_decoder, cached_features, encoder_digest, load_checkpoint_encoder, samples
from score_validation import aligned_predictions, encode, keyword_summary, paired_summary, read_descriptions
from train_and_predict import atomic_write, device_for


def collect_candidates(model, vocab, visual, device, width, batch_size):
    narrow_groups, wide_groups = [], []
    for start in range(0, len(visual), batch_size):
        batch = visual[start:start + batch_size].to(device).float()
        for size, groups in ((3, narrow_groups), (width, wide_groups)):
            sequences, _ = model.generate_candidates(batch, width=size)
            for beams in sequences:
                captions = []
                for sequence in beams:
                    end = sequence.index(EOS) if EOS in sequence else len(sequence)
                    captions.append(" ".join(vocab[token] for token in sequence[:end]))
                groups.append(captions)
        if start % (batch_size * 20) == 0:
            print(f"Decoded {start + len(batch)}/{len(visual)} images", flush=True)
    return narrow_groups, wide_groups


def score_candidates(data, references, groups):
    model_dir = data / "Text_Embedding_Model"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    evaluator = AutoModel.from_pretrained(model_dir, local_files_only=True).eval()
    captions = list(dict.fromkeys(caption for group in groups for caption in group))
    print(f"Scoring {len(captions)} unique candidates", flush=True)
    vectors = dict(zip(captions, encode(captions, tokenizer, evaluator, "cpu", 64), strict=True))
    reference_vectors = encode(references, tokenizer, evaluator, "cpu", 64)
    return [np.stack([vectors[caption] for caption in group]) @ ref
            for ref, group in zip(reference_vectors, groups, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--saved-predictions", type=Path, help="Include the original top-1 CSV as the baseline")
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--run", type=Path, default=Path("runs/v5-candidate-diagnostic"))
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.width < 4 or args.batch_size < 1:
        parser.error("Use a beam width of at least 4 and a positive batch size")

    torch.set_num_threads(4)
    device = device_for(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    vocab = state["vocab"]
    model = build_decoder(state).to(device)

    rows = samples(args.data, "Validation")
    labels = read_descriptions(args.data / "Validation_Labels.csv", labels=True)
    ids = [image.stem for image, _ in rows]
    references = [labels[image_id] for image_id in ids]
    encoder = load_checkpoint_encoder(state).to(device)
    visual = cached_features(encoder, rows, device, args.batch_size, args.feature_cache,
                             digest=encoder_digest(state["encoder"]) if args.feature_cache else None)
    del encoder
    narrow, wide = collect_candidates(model, vocab, visual, device, args.width, args.batch_size)
    replay = [group[0] for group in narrow]
    baseline = aligned_predictions(args.saved_predictions, labels) if args.saved_predictions else replay
    groups = [list(dict.fromkeys([caption, *original, *expanded]))
              for caption, original, expanded in zip(baseline, narrow, wide, strict=True)]
    scores = score_candidates(args.data, references, groups)
    top1 = np.array([row[0] for row in scores])
    wide_top1 = np.array([row[group.index(expanded[0])]
                          for row, group, expanded in zip(scores, groups, wide, strict=True)])
    wide_oracle = np.array([max(row[group.index(caption)] for caption in expanded)
                            for row, group, expanded in zip(scores, groups, wide, strict=True)])
    best = np.array([row.argmax() for row in scores])
    oracle = np.array([row[index] for row, index in zip(scores, best, strict=True)])
    best_captions = [group[index] for group, index in zip(groups, best, strict=True)]
    gain = oracle - top1
    summary = {
        "images": len(ids),
        "checkpoint": args.checkpoint.name,
        "beam_widths": [3, min(args.width, len(vocab) - 4)],
        "baseline_predictions": args.saved_predictions.name if args.saved_predictions else None,
        "baseline_replay_agreement": sum(a == b for a, b in zip(baseline, replay, strict=True)),
        "mean_distinct_candidates": float(np.mean([len(group) for group in groups])),
        "baseline_minilm": float(top1.mean()),
        "wide_beam_top1_minilm": float(wide_top1.mean()),
        "wide_beam_oracle_minilm": float(wide_oracle.mean()),
        "wide_beam_oracle_minus_top1": paired_summary(wide_oracle, wide_top1),
        "oracle_minilm": float(oracle.mean()),
        "oracle_minus_baseline": paired_summary(oracle, top1),
        "images_oracle_gain_above_0_05": int((gain > 0.05).sum()),
        "images_oracle_gain_above_0_10": int((gain > 0.10).sum()),
        "baseline_keywords": keyword_summary(baseline, references),
        "oracle_keywords": keyword_summary(best_captions, references),
        "note": "The oracle uses the validation reference and is only a diagnostic for this candidate set.",
    }

    def write_candidates(path):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", "candidate_index", "description", "minilm",
                             "is_original_top1", "beam_3_rank", "wide_beam_rank", "is_oracle"])
            for image_id, group, values, original, expanded, index in zip(
                    ids, groups, scores, narrow, wide, best, strict=True):
                narrow_rank = {caption: rank for rank, caption in enumerate(original, 1)}
                wide_rank = {caption: rank for rank, caption in enumerate(expanded, 1)}
                for candidate, (caption, score) in enumerate(zip(group, values, strict=True)):
                    writer.writerow([image_id, candidate, caption, float(score), int(candidate == 0),
                                     narrow_rank.get(caption), wide_rank.get(caption),
                                     int(candidate == index)])

    atomic_write(args.run / "candidates.csv", write_candidates)
    result = json.dumps(summary, indent=2)
    atomic_write(args.run / "summary.json", lambda path: path.write_text(result + "\n", encoding="utf-8"))
    print(result)


if __name__ == "__main__":
    main()
