"""Train and evaluate a course-only visual adapter with masked-feature feedback."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adaptive_visual import COARSE_SIZE, extract_features
from caption_models import PAD
from caption_reranker import write_predictions
from dino_captioner import load_checkpoint_encoder, samples, write_checkpoint
from fewshot_captioner import image_features, subset
from fewshot_evaluation import evaluate_fewshot
from grounded_transformer import GroundedTransformer
from grounding_probe import caption_facts, evaluate_grounding_probe
from keyword_captioning import asymmetric_keyword_loss
from run_v9_grounding import captions_for
from score_validation import paired_summary
from train_and_predict import atomic_write, device_for, encode_caption
from visual_feedback import COARSE_TOKENS, FINE_GRID, FineVisualFeedback, VisualFeedback


def fact_targets(rows):
    facts = [caption_facts(caption) for _, caption in rows]
    counts = Counter(fact for group in facts for fact in group)
    labels = sorted(fact for fact, count in counts.items() if count >= 8)
    if not labels:
        raise ValueError("No caption facts have at least eight training examples")
    lookup = {fact: i for i, fact in enumerate(labels)}
    targets = torch.zeros((len(rows), len(labels)), dtype=torch.bool)
    for i, group in enumerate(facts):
        targets[i, [lookup[fact] for fact in group if fact in lookup]] = True
    return labels, targets, [counts[label] for label in labels]


def fit(args, state, decoder, visual, rows, device, *, feedback, fine=False):
    labels, facts, counts = fact_targets(rows)
    lookup = {word: i for i, word in enumerate(state["vocab"])}
    captions = torch.tensor([encode_caption(caption, lookup) for _, caption in rows])
    torch.manual_seed(2026)
    adapter_type = FineVisualFeedback if fine else VisualFeedback
    adapter = adapter_type(visual.shape[-1], COARSE_TOKENS - 1, len(labels)).to(device)
    parameters = list(adapter.parameters())
    if feedback:
        reconstruction = nn.Sequential(nn.LayerNorm(2 * adapter.width),
                                       nn.Linear(2 * adapter.width, visual.shape[-1])).to(device)
        parameters.extend(reconstruction.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=0.0004, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00008)
    order_rng = torch.Generator().manual_seed(2026)
    mask_rng = torch.Generator().manual_seed(2028)
    history = []
    name = "fine" if fine else ("feedback" if feedback else "supervised")
    for epoch in range(1, args.epochs + 1):
        totals = torch.zeros(3, device=device)
        for indices in torch.randperm(len(visual), generator=order_rng).split(args.batch):
            inputs = visual[indices].to(device=device, dtype=torch.float32)
            target = captions[indices].to(device)
            observed = facts[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            adapted, logits = adapter(inputs)
            caption_loss = F.cross_entropy(decoder(adapted, target[:, :-1]).transpose(1, 2),
                                           target[:, 1:], ignore_index=PAD, label_smoothing=0.03)
            # Captions name only some visible facts. Unmentioned facts receive
            # the lower asymmetric negative penalty.
            known = observed.any(1)
            fact_loss = asymmetric_keyword_loss(logits[known], observed[known])
            loss = caption_loss + 0.20 * fact_loss
            feedback_loss = torch.zeros((), device=device)
            if feedback:
                coarse = inputs[:, :COARSE_TOKENS]
                region_count = coarse.shape[1] - 1
                hidden = torch.rand((len(inputs), region_count), generator=mask_rng)
                positions = hidden.topk(region_count // 4, dim=1).indices.to(device)
                mask = torch.zeros((len(inputs), region_count), device=device, dtype=torch.bool)
                mask.scatter_(1, positions, True)
                query, regions = adapter.observe(coarse, mask)
                contexts = query.unsqueeze(1).expand_as(regions)[mask]
                predicted = reconstruction(torch.cat((contexts, regions[mask]), dim=-1))
                feedback_loss = 1 - F.cosine_similarity(predicted, coarse[:, 1:][mask]).mean()
                loss = loss + 0.15 * feedback_loss
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            totals += len(indices) * torch.stack((caption_loss, fact_loss, feedback_loss)).detach()
        schedule.step()
        values = (totals / len(visual)).tolist()
        if not all(np.isfinite(values)):
            raise ValueError("Nonfinite training loss")
        history.append(values)
        print(f"{name} epoch {epoch}/{args.epochs}: caption={values[0]:.5f}, "
              f"facts={values[1]:.5f}, masked={values[2]:.5f}", flush=True)
    checkpoint = dict(labels=labels, adapter=adapter.cpu().state_dict(), history=history,
                      training_images=len(rows), feedback=feedback)
    if fine:
        checkpoint["detail_grid"] = FINE_GRID
    write_checkpoint(dict(state, v11=checkpoint), args.run / f"{name}.pt")
    schema = dict(labels=labels, training_counts=counts, positive_weight=[1.0] * len(labels))
    return adapter.to(device).eval(), checkpoint, schema


class FactReadout(nn.Module):
    """Expose the adapter's unweighted fact scores to the V9 probe evaluator."""

    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter

    def forward(self, visual):
        return self.adapter(visual)[1]


def fine_features(args, encoder, rows, split, device):
    visual = torch.empty((len(rows), COARSE_TOKENS + FINE_GRID**2, 768), dtype=torch.float16)
    encoder.to(device)
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        visual[start:start + len(batch)] = extract_features(
            encoder, batch, device, args.image_batch, COARSE_SIZE, detail_grid=FINE_GRID)
        print(f"{split}: extracted both grids for {start + len(batch)}/{len(rows)}", flush=True)
    return visual


def load_adapter(config, device):
    grid = config.get("detail_grid")
    if grid not in (None, FINE_GRID):
        raise ValueError(f"Unsupported fine feature grid: {grid}")
    adapter_type = FineVisualFeedback if grid else VisualFeedback
    adapter = adapter_type(768, COARSE_TOKENS - 1, len(config["labels"]))
    adapter.load_state_dict(config["adapter"])
    return adapter.to(device).eval()


@torch.inference_mode()
def predict(visual, decoder, vocab, device, batch, adapter=None):
    result = []
    for values in visual.split(batch):
        if adapter is not None:
            values, _ = adapter(values.to(device=device, dtype=torch.float32))
        result.extend(captions_for(decoder, values, vocab, device, batch))
    return result


def compare_scores(rows, names, candidate, control):
    values = {name: np.array([float(row[name + "_cosine"]) for row in rows]) for name in names}
    return dict(images=len(rows), means={name: float(scores.mean()) for name, scores in values.items()},
                **{f"{candidate}_vs_{name}": paired_summary(values[candidate], values[name])
                   for name in ("base", control)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "test"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--image-batch", type=int, default=12)
    parser.add_argument("--decode-batch", type=int, default=16)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--coarse-control", type=Path,
                        help="Train the finer reader and compare against the saved V11 feedback checkpoint")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.image_batch, args.decode_batch) < 1:
        parser.error("Batch sizes and epochs must be positive")
    if args.train_limit is not None and not 128 <= args.train_limit <= 12000:
        parser.error("--train-limit must be between 128 and 12000")
    if args.validation_limit is not None and not 2 <= args.validation_limit <= 2500:
        parser.error("--validation-limit must be between 2 and 2500")
    if args.mode == "test" and any((args.feature_dir, args.train_limit, args.validation_limit)):
        parser.error("Test requires all test images and no feature cache")
    if args.coarse_control and (args.mode != "compare" or args.feature_dir):
        parser.error("--coarse-control is for paired comparisons using freshly extracted features")
    torch.set_num_threads(4)
    device = device_for(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (state.get("v9", {}).get("kind") != "transformer" or state["v9"]["visual_tokens"] != 65
            or state.get("image_size") != 336 or state.get("config", {}).get("hidden_size") != 768):
        parser.error("Use the full V9 DINOv2-Base Transformer checkpoint")
    if (args.mode == "test") != ("v11" in state):
        parser.error("Use a trained V11 checkpoint for test and the original V9 checkpoint for compare")

    encoder = load_checkpoint_encoder(state)
    decoder = GroundedTransformer(len(state["vocab"]), 768, 65)
    decoder.load_state_dict(state["decoder"])
    decoder.to(device).eval().requires_grad_(False)
    if args.mode == "test":
        rows = samples(args.data, "Test")
        config = state["v11"]
        adapter = load_adapter(config, device)
        if config.get("detail_grid"):
            visual = fine_features(args, encoder, rows, "Test", device)
        else:
            visual = image_features(args, state, encoder, rows, "Test", device)
        encoder.cpu()
        outputs = predict(visual, decoder, state["vocab"], device, args.decode_batch, adapter)
        if any(not caption.strip() for caption in outputs):
            raise ValueError("A test image produced an empty description")
        write_predictions(args.run / "test_predictions.csv",
                          [(path.stem, caption) for (path, _), caption in zip(rows, outputs, strict=True)])
        return

    train = samples(args.data, "Training")
    valid = samples(args.data, "Validation")
    if args.train_limit is not None or args.validation_limit is not None:
        if args.feature_dir is not None:
            parser.error("Use no feature cache for a reduced smoke run")
        train = [train[i] for i in subset(train, args.train_limit, 2026)]
        valid = [valid[i] for i in subset(valid, args.validation_limit, 2027)]
    if args.coarse_control:
        coarse_state = torch.load(args.coarse_control, map_location="cpu", weights_only=True)
        coarse_config = coarse_state.get("v11", {})
        if (not coarse_config.get("feedback") or coarse_config.get("detail_grid")
                or coarse_config.get("training_images") != len(train)
                or len(coarse_config["history"]) != args.epochs or coarse_state["vocab"] != state["vocab"]
                or coarse_state["config"] != state["config"]):
            parser.error("Coarse control must be V11 feedback trained with the same vocabulary, images and epochs")
        training_visual = fine_features(args, encoder, train, "Training", device)
        validation_visual = fine_features(args, encoder, valid, "Validation", device)
    else:
        training_visual = image_features(args, state, encoder, train, "Training", device)
        validation_visual = image_features(args, state, encoder, valid, "Validation", device)
    encoder.cpu()
    coarse_validation = validation_visual[:, :COARSE_TOKENS]
    systems = {"base": predict(coarse_validation, decoder, state["vocab"], device, args.decode_batch)}
    histories, recognition = {}, {}
    validation_captions = [caption for _, caption in valid]
    if args.coarse_control:
        adapter, checkpoint, schema = fit(args, state, decoder, training_visual, train, device,
                                          feedback=True, fine=True)
        if coarse_config["labels"] != checkpoint["labels"]:
            raise ValueError("Coarse control uses a different fact vocabulary")
        systems["fine"] = predict(validation_visual, decoder, state["vocab"], device, args.decode_batch, adapter)
        recognition["fine"] = evaluate_grounding_probe(FactReadout(adapter), schema, validation_visual,
                                                        validation_captions, device=device)
        adapter = load_adapter(coarse_config, device)
        systems["feedback"] = predict(coarse_validation, decoder, state["vocab"], device, args.decode_batch, adapter)
        recognition["feedback"] = evaluate_grounding_probe(FactReadout(adapter), schema, coarse_validation,
                                                            validation_captions, device=device)
        histories.update(fine=checkpoint["history"], feedback=coarse_config["history"])
        candidate, control = "fine", "feedback"
    else:
        for feedback in (False, True):
            name = "feedback" if feedback else "supervised"
            adapter, checkpoint, schema = fit(args, state, decoder, training_visual, train, device,
                                              feedback=feedback)
            systems[name] = predict(validation_visual, decoder, state["vocab"], device, args.decode_batch, adapter)
            histories[name] = checkpoint["history"]
            recognition[name] = evaluate_grounding_probe(FactReadout(adapter), schema, validation_visual,
                                                         validation_captions, device=device)
        candidate, control = "feedback", "supervised"
    report = evaluate_fewshot(args.data, valid, systems, args.run, candidate=candidate)
    with (args.run / "validation_per_image.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    contrast = f"{candidate}_vs_{control}"
    report["comparisons"][contrast] = compare_scores(rows, systems, candidate, control)[contrast]
    report["comparisons"][contrast]["keyword_f1_delta"] = (
        report["systems"][candidate]["keyword_overlap"]["f1"] - report["systems"][control]["keyword_overlap"]["f1"])
    if len(valid) == 2500:
        confirmation = sorted(rows, key=lambda row: hashlib.sha256(
            ("aiaa-v5-20261116/" + row["image_id"]).encode()).digest())[1500:]
        report["confirmation_subset"] = compare_scores(confirmation, systems, candidate, control)
    report.update(training_images=len(train), epochs=args.epochs,
                  training_loss_columns=["caption", "facts", "masked"], training_loss=histories,
                  recognition=recognition)
    atomic_write(args.run / "scores.json", lambda path: path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
