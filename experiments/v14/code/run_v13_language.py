"""Fine-tune the V12 decoder on course-caption preferences with a matched CE control."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_visual import COARSE_SIZE, extract_features
from caption_models import MAX_WORDS, PAD, UNK
from caption_reranker import write_predictions
from dino_captioner import load_checkpoint_encoder, samples, write_checkpoint
from fewshot_captioner import subset
from fewshot_evaluation import evaluate_fewshot
from grounded_transformer import GroundedTransformer
from run_v11_feedback import fine_features, load_adapter, predict
from score_validation import paired_summary
from train_and_predict import atomic_write, device_for, encode_caption, tokens
from visual_feedback import COARSE_TOKENS, FINE_GRID


# Use alternatives with the same grammatical form. Synthetic negatives describe
# possible misreadings of the reference and are not independently image-annotated.
EDITS = {
    "count": ("two", "three", "four", "five", "six"),
    "color": ("black", "blue", "brown", "green", "orange", "pink", "red", "white", "yellow"),
    "action": ("standing", "sitting", "walking", "running"),
    "vertical_relation": ("above", "under"),
    "inside_relation": ("inside", "outside"),
}


def make_pairs(rows, vocab):
    lookup = {word: i for i, word in enumerate(vocab)}
    positives, negatives, families = [], [], []
    for _, caption in rows:
        words = tokens(caption)[:MAX_WORDS]
        target = encode_caption(caption, lookup)
        choices = []
        for pos, word in enumerate(words[:-1]):
            for family, variants in EDITS.items():
                if word not in variants or target[pos + 1] == UNK:
                    continue
                following = words[pos + 1]
                if family in {"vertical_relation", "inside_relation"} and following not in {"the", "a", "an"}:
                    continue
                if family in {"count", "color"} and not following.isalpha():
                    continue
                choices.extend((pos + 1, lookup[other], family)
                               for other in variants if other != word and other in lookup and other not in words)
        negative = target.copy()
        family = ""
        if choices:
            pos, replacement, family = choices[len(positives) % len(choices)]
            negative[pos] = replacement
        positives.append(target)
        negatives.append(negative)
        families.append(family)
    return torch.tensor(positives), torch.tensor(negatives), families


def sequence_score(logits, caption):
    labels = caption[:, 1:]
    valid = labels.ne(PAD)
    logp = logits.float().log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return (logp * valid).sum(1) / valid.sum(1).clamp_min(1)


def decoder_from(state, device):
    decoder = GroundedTransformer(len(state["vocab"]), 768, COARSE_TOKENS)
    decoder.load_state_dict(state["decoder"])
    return decoder.to(device).eval()


@torch.no_grad()
def adapted_features(args, encoder, adapter, rows, split, device, dtype):
    features = torch.empty((len(rows), COARSE_TOKENS, 768), dtype=dtype)
    encoder.to(device)
    for start in range(0, len(rows), 1024):
        block = extract_features(encoder, rows[start:start + 1024], device, args.image_batch,
                                 COARSE_SIZE, detail_grid=FINE_GRID)
        for offset in range(0, len(block), args.decode_batch):
            visual = block[offset:offset + args.decode_batch].to(device=device, dtype=torch.float32)
            adapted, _ = adapter(visual)
            end = start + offset + len(visual)
            features[start + offset:end] = adapted.to(device="cpu", dtype=dtype)
        print(f"{split}: prepared V12 features for {min(start + len(block), len(rows))}/{len(rows)}", flush=True)
    return features


def fit(args, state, visual, pairs, device, *, preference):
    torch.manual_seed(2026)
    model = decoder_from(state, device).train()
    chosen, rejected, families = pairs
    observed = torch.tensor([bool(family) for family in families])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00008, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00002)
    generator = torch.Generator().manual_seed(2026)
    arm = "preference" if preference else "sft"
    history = []
    for epoch in range(1, args.epochs + 1):
        totals = torch.zeros(2, device=device)
        for indices in torch.randperm(len(visual), generator=generator).split(args.batch):
            images = visual[indices].to(device=device, dtype=torch.float32)
            positive = chosen[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images, positive[:, :-1])
            ce_loss = F.cross_entropy(logits.transpose(1, 2), positive[:, 1:], ignore_index=PAD,
                                      label_smoothing=0.04)
            pref_loss = ce_loss.new_zeros(())
            pair_ids = observed[indices]
            if preference and pair_ids.any():
                # Score both alternatives with dropout disabled to prevent a
                # random mask difference from appearing as visual preference.
                mask = pair_ids.to(device)
                pair_images = images[mask]
                positive_pair = positive[mask]
                negative_pair = rejected[indices[pair_ids]].to(device)
                model.eval()
                alternatives = torch.cat((positive_pair, negative_pair))
                pref_logits = model(torch.cat((pair_images, pair_images)), alternatives[:, :-1])
                positive_score, negative_score = sequence_score(pref_logits, alternatives).chunk(2)
                model.train()
                pref_loss = F.softplus(0.25 - 4.0 * (positive_score - negative_score)).mean()
            loss = ce_loss + 0.25 * pref_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            totals += len(indices) * torch.stack((ce_loss, pref_loss)).detach()
        schedule.step()
        losses = (totals / len(visual)).tolist()
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite decoder loss")
        history.append(losses)
        print(f"{arm} epoch {epoch}/{args.epochs}: CE={losses[0]:.5f}, preference={losses[1]:.5f}", flush=True)
    metadata = dict(arm=arm, epochs=args.epochs, training_images=len(visual), history=history)
    trained = {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
    write_checkpoint(dict(state, decoder=trained, v13=metadata), args.run / f"{arm}.pt")
    return model.eval(), metadata


@torch.inference_mode()
def pair_accuracy(model, visual, pairs, device, batch):
    chosen, rejected, families = pairs
    ids = torch.tensor([i for i, family in enumerate(families) if family], dtype=torch.long)
    if not len(ids):
        return {"pairs": 0}
    rng = torch.Generator().manual_seed(2027)
    order = torch.randperm(len(visual), generator=rng)
    shuffled = torch.empty_like(order)
    shuffled[order] = order.roll(1)
    aligned, unmatched = [], []
    for idx in ids.split(batch):
        positive, negative = chosen[idx].to(device), rejected[idx].to(device)
        captions = torch.cat((positive, negative))
        for scores, feature_idx in ((aligned, idx), (unmatched, shuffled[idx])):
            images = visual[feature_idx].to(device=device, dtype=torch.float32)
            logits = model(torch.cat((images, images)), captions[:, :-1])
            first, second = sequence_score(logits, captions).chunk(2)
            scores.extend(((first > second).float() + 0.5 * (first == second)).cpu().tolist())
    group = np.array([families[i] for i in ids])
    return {"pairs": len(ids), "aligned_accuracy": float(np.mean(aligned)),
            "shuffled_image_accuracy": float(np.mean(unmatched)),
            "families": {name: {"pairs": int((group == name).sum()),
                                "aligned_accuracy": float(np.array(aligned)[group == name].mean()),
                                "shuffled_image_accuracy": float(np.array(unmatched)[group == name].mean())}
                         for name in sorted(set(group))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "test"))
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--image-batch", type=int, default=12)
    parser.add_argument("--decode-batch", type=int, default=16)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.image_batch, args.decode_batch) < 1:
        parser.error("Epoch and batch counts must be positive")
    if args.train_limit is not None and not 2 <= args.train_limit <= 12000:
        parser.error("--train-limit must be between 2 and 12000")
    if args.validation_limit is not None and not 2 <= args.validation_limit <= 2500:
        parser.error("--validation-limit must be between 2 and 2500")
    if args.mode == "test" and (args.train_limit is not None or args.validation_limit is not None):
        parser.error("Test requires the full official split")
    torch.set_num_threads(4)
    device = device_for(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("v11", {}).get("detail_grid") != FINE_GRID or (args.mode == "test") != ("v13" in state):
        parser.error("Use the original V12 fine checkpoint for compare, or a V13 checkpoint for test")
    encoder = load_checkpoint_encoder(state)
    adapter = load_adapter(state["v11"], device)
    base = decoder_from(state, device)
    if args.mode == "test":
        rows = samples(args.data, "Test")
        features = fine_features(args, encoder, rows, "Test", device)
        encoder.cpu()
        outputs = predict(features, base, state["vocab"], device, args.decode_batch, adapter)
        if any(not text.strip() for text in outputs):
            raise ValueError("A test image produced an empty description")
        write_predictions(args.run / "test_predictions.csv",
                          [(path.stem, text) for (path, _), text in zip(rows, outputs, strict=True)])
        return
    train, valid = samples(args.data, "Training"), samples(args.data, "Validation")
    if args.train_limit is not None:
        train = [train[i] for i in subset(train, args.train_limit, 2026)]
    if args.validation_limit is not None:
        valid = [valid[i] for i in subset(valid, args.validation_limit, 2027)]
    training_pairs = make_pairs(train, state["vocab"])
    validation_pairs = make_pairs(valid, state["vocab"])
    training = adapted_features(args, encoder, adapter, train, "Training", device, torch.float16)
    # Keep the validation/inference input precision identical to V12 and V13 test mode.
    validation_adapted = adapted_features(args, encoder, adapter, valid, "Validation", device, torch.float32)
    encoder.cpu()
    systems = {"base": predict(validation_adapted, base, state["vocab"], device, args.decode_batch)}
    diagnostics = {"base": pair_accuracy(base, validation_adapted, validation_pairs, device, args.batch)}
    histories = {}
    for preference in (False, True):
        model, meta = fit(args, state, training, training_pairs, device, preference=preference)
        arm = meta["arm"]
        systems[arm] = predict(validation_adapted, model, state["vocab"], device, args.decode_batch)
        diagnostics[arm] = pair_accuracy(model, validation_adapted, validation_pairs, device, args.batch)
        histories[arm] = meta["history"]
    report = evaluate_fewshot(args.data, valid, systems, args.run, candidate="preference")
    with (args.run / "validation_per_image.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    values = {arm: np.array([float(row[f"{arm}_cosine"]) for row in rows]) for arm in systems}
    report["comparisons"]["preference_vs_sft"] = paired_summary(values["preference"], values["sft"])
    report.update(training_images=len(train), epochs=args.epochs, pair_diagnostic=diagnostics,
                  training_pairs=dict(Counter(family for family in training_pairs[2] if family)),
                  training_loss_columns=["cross_entropy", "preference"], training_loss=histories)
    atomic_write(args.run / "scores.json", lambda path: path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
