"""Train a small decoder adapter on retrieved course-training examples."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from adaptive_decoder import load_adaptive_models
from adaptive_visual import COARSE_SIZE, extract_features
from caption_models import EOS, PAD
from caption_reranker import write_predictions
from dino_captioner import (build_decoder, cached_features, encoder_digest, load_checkpoint_encoder,
                            samples, write_checkpoint)
from fewshot_decoder import FewShotDecoder
from fewshot_support import FewShotSupport
from train_and_predict import atomic_write, device_for, encode_caption


def models(state, source):
    if state.get("image_size", 224) == COARSE_SIZE:
        return load_adaptive_models(state, source)
    if "encoder" not in state or state["config"]["hidden_size"] != 384:
        raise ValueError("Use a complete Small checkpoint or a shared V6 Base checkpoint")
    return load_checkpoint_encoder(state), build_decoder(state).requires_grad_(False), state


def image_features(args, state, encoder, rows, split, device):
    if state.get("image_size", 224) == 224:
        cache = args.feature_dir / f"{split}.pt" if args.feature_dir else None
        return cached_features(encoder.to(device), rows, device, args.image_batch, cache,
                               digest=encoder_digest(state["encoder"]) if cache else None)
    cache = args.feature_dir / f"base-{split}.pt" if args.feature_dir else None
    ids = [path.stem for path, _ in rows]
    digest = encoder_digest(state["encoder"]) if cache else None
    if cache and cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if (saved["ids"] != ids or saved["encoder_sha256"] != digest
                or tuple(saved["features"].shape) != (len(rows), 65, 768)):
            raise ValueError(f"Incompatible Base cache: {cache}")
        print(f"Reused {len(rows)} Base features from {cache}", flush=True)
        return saved["features"]
    patches = []
    encoder.to(device)
    for start in range(0, len(rows), 256):
        patches.append(extract_features(encoder, rows[start:start + 256], device, args.image_batch, COARSE_SIZE))
        print(f"{split}: encoded {min(start + 256, len(rows))}/{len(rows)}", flush=True)
    visual = torch.cat(patches)
    if cache:
        atomic_write(cache, lambda path: torch.save(dict(features=visual, ids=ids, encoder_sha256=digest), path))
    return visual


def as_text(sequences, vocab):
    return [" ".join(vocab[word] for word in sequence[:sequence.index(EOS) if EOS in sequence else len(sequence)])
            for sequence in sequences]


def subset(rows, limit, seed):
    if limit is None or limit == len(rows):
        return list(range(len(rows)))
    return torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))[:limit].tolist()


def fit(args, state, model, encoder, device):
    rows = samples(args.data, "Training")
    order = subset(rows, args.train_limit, 2026)
    visual = image_features(args, state, encoder, rows, "Training", device)[order]
    encoder.cpu()
    vocab = {word: i for i, word in enumerate(state["vocab"])}
    targets = torch.tensor([encode_caption(rows[i][1], vocab) for i in order])
    index = FewShotSupport(visual, targets)
    neighbors, similarities = [], []
    for start in range(0, len(order), args.batch):
        end = min(start + args.batch, len(order))
        words, scores = index.retrieve(visual[start:end], shots=args.shots,
                                       exclude_indices=torch.arange(start, end))
        neighbors.append(words.cpu())
        similarities.append(scores.cpu())
        if start % (args.batch * 32) == 0 or end == len(order):
            print(f"Retrieved support examples for {end}/{len(order)} training images", flush=True)
    neighbors, similarities = torch.cat(neighbors), torch.cat(similarities)
    optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=0.0007, weight_decay=0.02)
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.base.eval()
        losses = torch.zeros((), device=device)
        count = 0
        for indices in torch.randperm(len(visual)).split(args.batch):
            image = visual[indices].to(device=device, dtype=torch.float32)
            target = targets[indices].to(device)
            memory = neighbors[indices].to(device)
            scores = similarities[indices].to(device)
            if len(indices) > 1:
                # Same strength of evidence but a different training query.
                # Penalize deviations from the image-only model in this case.
                mismatch = torch.rand(len(indices), device=device) < 0.125
                memory = torch.where(mismatch[:, None, None], memory.roll(1, 0), memory)
            else:
                mismatch = torch.zeros(len(indices), device=device, dtype=torch.bool)
            labels = target[:, 1:]
            valid = labels.ne(PAD)
            present = valid.sum().clamp_min(1)
            logits = model(image, target[:, :-1], memory, scores)
            with torch.no_grad():
                baseline = model.base(image, target[:, :-1])
            logp = logits.log_softmax(-1)
            teacher = baseline.log_softmax(-1)
            divergence = (teacher.exp() * (teacher - logp)).sum(-1)
            loss = F.nll_loss(logp.flatten(0, 1), labels.flatten(), ignore_index=PAD)
            loss += (divergence * valid * (0.12 + 0.65 * mismatch[:, None])).sum() / present
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), 1.0)
            optimizer.step()
            losses += loss.detach()
            count += 1
        print(f"Epoch {epoch}/{args.epochs} · loss {losses.item() / count:.4f}", flush=True)
        learned = {name: value.detach().cpu() for name, value in model.adapter.state_dict().items()}
        details = dict(adapter=learned, support=index.state_dict(), shots=args.shots, epoch=epoch,
                       training_images=len(order))
        write_checkpoint(dict(state, fewshot=details), args.run / "latest.pt")


def predict(args, state, model, encoder, device):
    config = state["fewshot"]
    model.adapter.load_state_dict(config["adapter"])
    strength = config.get("strength", 1.0)
    model.eval()
    index = FewShotSupport.from_state_dict(config["support"])
    split = args.mode.title()
    rows = samples(args.data, split)
    visual = image_features(args, state, encoder, rows, split, device)
    encoder.cpu()
    order = subset(rows, args.validation_limit, 2027)
    rows = [rows[i] for i in order]
    visual = visual[order]
    vocab = state["vocab"]
    predictions = {"base": [], "fewshot": [], "shuffled": []} if split == "Validation" else {"fewshot": []}
    alternatives = {"support_25": 0.25, "support_50": 0.50, "support_75": 0.75} if args.calibrate_strength else {}
    predictions.update({name: [] for name in alternatives})
    # Use another query's examples in the control while retaining the original
    # similarity scores, so only the content of support changes.
    with torch.inference_mode():
        indexed = [index.retrieve(visual[start:start + 32], shots=config["shots"])
                   for start in range(0, len(rows), 32)]
        words = torch.cat([pair[0].cpu() for pair in indexed])
        scores = torch.cat([pair[1].cpu() for pair in indexed])
        wrong = words.roll(max(1, len(rows) // 2), 0) if split == "Validation" else None
        for start in range(0, len(rows), 32):
            end = min(start + 32, len(rows))
            image = visual[start:end].to(device=device, dtype=torch.float32)
            memory, similarity = words[start:end].to(device), scores[start:end].to(device)
            model.adapter.strength = strength
            predictions["fewshot"].extend(as_text(model.generate(image, memory, similarity), vocab))
            if wrong is not None:
                predictions["base"].extend(as_text(model.base.generate(image), vocab))
                predictions["shuffled"].extend(
                    as_text(model.generate(image, wrong[start:end].to(device), similarity), vocab))
            for name, weight in alternatives.items():
                model.adapter.strength = weight
                predictions[name].extend(as_text(model.generate(image, memory, similarity), vocab))
            if start % 640 == 0 or end == len(rows):
                print(f"{split}: decoded {end}/{len(rows)}", flush=True)
    if split == "Validation":
        from fewshot_evaluation import evaluate_fewshot
        evaluate_fewshot(args.data, rows, predictions, args.run)
        if alternatives:
            calibrate_strength(args, state, {"base": 0.0, **alternatives, "fewshot": strength})
    else:
        write_predictions(args.run / "test_predictions.csv",
                          [(path.stem, caption) for (path, _), caption in zip(rows, predictions["fewshot"], strict=True)])


def calibrate_strength(args, state, choices):
    import numpy as np
    from score_validation import paired_summary

    with (args.run / "validation_per_image.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda row: hashlib.sha256(("aiaa-v5-20261116/" + row["image_id"]).encode()).digest())
    values = {name: np.array([float(row[f"{name}_cosine"]) for row in rows]) for name in choices}
    selection = {name: float(sims[:1500].mean()) for name, sims in values.items()}
    winner = max(choices, key=lambda name: (selection[name], -choices[name]))
    base, selected = values["base"], values[winner]
    report = dict(selected=winner, strength=choices[winner], selection_images=1500, confirmation_images=1000,
                  selection_minilm=selection, confirmation_base=float(base[1500:].mean()),
                  confirmation_selected=float(selected[1500:].mean()),
                  confirmation_comparison=paired_summary(selected[1500:], base[1500:]))
    atomic_write(args.run / "calibration.json", lambda path: path.write_text(json.dumps(report, indent=2) + "\n"))
    # Retain an unmodified base path when zero wins.
    write_checkpoint(dict(state, fewshot=dict(state["fewshot"], strength=choices[winner])),
                     args.run / "selected.pt")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "validation", "test"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--encoder", help="Local official DINOv2-Base snapshot (optional)")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--image-batch", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--shots", type=int, default=6, help="Neighboring training examples per image")
    parser.add_argument("--train-limit", type=int, help="Use fewer query/support pairs for a trial")
    parser.add_argument("--validation-limit", type=int, help="Score a reproducible sample of validation images")
    parser.add_argument("--calibrate-strength", action="store_true",
                        help="Select a support strength on 1500 validation images; confirm on the other 1000")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.image_batch) < 1:
        parser.error("Epoch and batch counts must be positive")
    if args.train_limit is not None and not 16 <= args.train_limit <= 12000:
        parser.error("--train-limit must be between 16 and 12000")
    if not 1 <= args.shots <= 12:
        parser.error("--shots must be between 1 and 12")
    if args.validation_limit is not None and not 2 <= args.validation_limit <= 2500:
        parser.error("--validation-limit must be between 2 and 2500")
    if args.mode == "test" and (args.validation_limit is not None or args.feature_dir is not None):
        parser.error("Final test inference uses all images and does not cache features")
    if args.calibrate_strength and (args.mode != "validation" or args.validation_limit is not None):
        parser.error("Support strength calibration requires the full validation set")
    if args.calibrate_strength and (args.run / "selected.pt").resolve() == args.checkpoint.resolve():
        parser.error("Choose a different calibration output directory")
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    device = device_for(args.device)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if ("fewshot" in state) == (args.mode == "train"):
        parser.error("Train from a base captioner; validate or test from a trained V8 checkpoint")
    if args.mode == "train" and (args.run / "latest.pt").exists():
        parser.error("Choose an unused --run so the existing training checkpoint is preserved")
    encoder, base, state = models(state, args.encoder)
    adapter = FewShotDecoder(base).to(device)
    if args.mode == "train":
        fit(args, state, adapter, encoder, device)
    else:
        predict(args, state, adapter, encoder, device)


if __name__ == "__main__":
    main()
