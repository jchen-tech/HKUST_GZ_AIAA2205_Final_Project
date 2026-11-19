"""Compare visual grounding and decoder architectures on fixed course features."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from adaptive_decoder import AdaptiveDecoder
from caption_models import PAD
from caption_reranker import write_predictions
from dino_captioner import samples, write_checkpoint
from fewshot_captioner import as_text, image_features, models, subset
from train_and_predict import atomic_write, device_for, encode_caption


def fit_decoder(name, model, visual, targets, device, args):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00022)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(visual), generator=torch.Generator().manual_seed(2026 + epoch))
        total_loss = torch.zeros((), device=device)
        total_tokens = torch.zeros((), device=device)
        for batch in order.split(args.batch):
            features = visual[batch].to(device=device, dtype=torch.float32)
            captions = targets[batch].to(device)
            labels = captions[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, captions[:, :-1])
            token_count = labels.ne(PAD).sum()
            summed = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=PAD,
                                     label_smoothing=0.04, reduction="sum")
            (summed / token_count.clamp_min(1)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += summed.detach()
            total_tokens += token_count
        schedule.step()
        print(f"{name} {epoch}/{args.epochs} loss={(total_loss / total_tokens).item():.4f}", flush=True)
    return model.eval()


@torch.inference_mode()
def captions_for(model, visual, vocab, device, batch_size):
    texts = []
    for features in visual.split(batch_size):
        texts.extend(as_text(model.generate(features.to(device=device, dtype=torch.float32)), vocab))
    return texts


def export(state, model, kind, visual_tokens, destination, args, images):
    metadata = dict(kind=kind, visual_tokens=visual_tokens, epochs=args.epochs, examples=images)
    payload = {key: state[key] for key in ("encoder", "config", "vocab", "image_size", "grid_size") if key in state}
    weights = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    write_checkpoint(dict(payload, v9=metadata, decoder=weights), destination)


def compare(args, state, base, visual, valid, train_visual, train, device):
    from fewshot_evaluation import evaluate_fewshot
    from grounded_transformer import GroundedTransformer
    from score_validation import paired_summary
    import csv
    import hashlib
    import numpy as np

    # Keep 1,500 development and 1,000 confirmation IDs consistent with shared V6.
    vocab = state["vocab"]
    lookup = {word: i for i, word in enumerate(vocab)}
    targets = torch.tensor([encode_caption(caption, lookup) for _, caption in train])
    models = (
        ("gru_control", lambda: AdaptiveDecoder(len(vocab), train_visual.shape[-1])),
        ("transformer", lambda: GroundedTransformer(len(vocab), train_visual.shape[-1], train_visual.shape[1])),
    )
    captions = {"base": captions_for(base.to(device).eval(), visual, vocab, device, args.decode_batch)}
    base.cpu()
    for kind, constructor in models:
        torch.manual_seed(2026)
        checkpoint = args.run / f"{kind}.pt"
        model = constructor()
        if args.resume_decoders and checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            expected = dict(kind=kind, visual_tokens=train_visual.shape[1], epochs=args.epochs, examples=len(train))
            if saved.get("v9") != expected or saved["vocab"] != vocab or saved["config"] != state["config"]:
                raise ValueError(f"{checkpoint} differs from this experiment configuration")
            model.load_state_dict(saved["decoder"])
            del saved
            model.to(device).eval()
            print(f"Reused trained {kind} from {checkpoint}", flush=True)
        else:
            model = fit_decoder(kind, model, train_visual, targets, device, args)
            export(state, model, kind, train_visual.shape[1], checkpoint, args, len(train))
        captions[kind] = captions_for(model, visual, vocab, device, args.decode_batch)
        model.cpu()
    summary = evaluate_fewshot(args.data, valid, captions, args.run, candidate="transformer")
    with (args.run / "validation_per_image.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    keys = ("base", "gru_control", "transformer")
    values = {key: np.array([float(row[key + "_cosine"]) for row in rows]) for key in keys}
    summary["comparisons"]["transformer_vs_gru_control"] = paired_summary(values["transformer"],
                                                                            values["gru_control"])
    if len(rows) == 2500:
        order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(
            ("aiaa-v5-20261116/" + rows[i]["image_id"]).encode()).digest())
        holdout = order[1500:]
        summary["confirmation"] = dict(images=len(holdout), means={
            key: float(values[key][holdout].mean()) for key in keys},
            transformer_vs_gru_control=paired_summary(values["transformer"][holdout],
                                                       values["gru_control"][holdout]),
            transformer_vs_base=paired_summary(values["transformer"][holdout], values["base"][holdout]))
    summary.update(training_images=len(train), decoder_epochs=args.epochs,
                   encoder_hidden_size=state["config"]["hidden_size"], visual_tokens=train_visual.shape[1])
    atomic_write(args.run / "scores.json", lambda p: p.write_text(json.dumps(summary, indent=2) + "\n"))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "compare", "both", "test"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--encoder", help="Local DINOv2-Base snapshot for shared decoder export")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--image-batch", type=int, default=12)
    parser.add_argument("--decode-batch", type=int, default=16)
    parser.add_argument("--probe-epochs", type=int, default=8)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--resume-decoders", action="store_true", help="Reuse completed decoders in the run directory")
    args = parser.parse_args()
    if min(args.epochs, args.probe_epochs, args.batch, args.image_batch, args.decode_batch) < 1:
        parser.error("Epoch and batch counts must be positive")
    if args.train_limit is not None and not 16 <= args.train_limit <= 12000:
        parser.error("--train-limit must be between 16 and 12000")
    if args.validation_limit is not None and not 2 <= args.validation_limit <= 2500:
        parser.error("--validation-limit must be between 2 and 2500")
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    device = device_for(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.mode == "test":
        from dino_captioner import load_checkpoint_encoder
        from grounded_transformer import GroundedTransformer
        if ("v9" not in state or args.feature_dir or args.train_limit is not None
                or args.validation_limit is not None):
            parser.error("Test requires a full V9 checkpoint and all test images without feature caching")
        encoder = load_checkpoint_encoder(state)
        width = state["config"]["hidden_size"]
        if state["v9"]["kind"] == "transformer":
            model = GroundedTransformer(len(state["vocab"]), width, state["v9"]["visual_tokens"])
        else:
            model = AdaptiveDecoder(len(state["vocab"]), width)
        model.load_state_dict(state["decoder"])
        rows = samples(args.data, "Test")
        features = image_features(args, state, encoder, rows, "Test", device)
        encoder.cpu()
        captions = captions_for(model.to(device).eval(), features, state["vocab"], device, args.decode_batch)
        write_predictions(args.run / "test_predictions.csv",
                          [(image.stem, text) for (image, _), text in zip(rows, captions, strict=True)])
        return
    if "v9" in state:
        parser.error("Pass the original baseline checkpoint for probing or matched comparison")
    encoder, base, state = models(state, args.encoder)
    train_rows, valid_rows = samples(args.data, "Training"), samples(args.data, "Validation")
    train_visual = image_features(args, state, encoder, train_rows, "Training", device)
    valid_visual = image_features(args, state, encoder, valid_rows, "Validation", device)
    encoder.cpu()
    torder = subset(train_rows, args.train_limit, 2026)
    vorder = subset(valid_rows, args.validation_limit, 2027)
    train, valid = [train_rows[i] for i in torder], [valid_rows[i] for i in vorder]
    if args.train_limit is not None:
        train_visual = train_visual[torder]
    if args.validation_limit is not None:
        valid_visual = valid_visual[vorder]
    if args.mode in ("probe", "both"):
        from grounding_probe import run_probe
        run_probe(train_visual, [text for _, text in train],
                  valid_visual, [text for _, text in valid], device, args.run, epochs=args.probe_epochs)
    if args.mode in ("compare", "both"):
        compare(args, state, base, valid_visual, valid, train_visual, train, device)


if __name__ == "__main__":
    main()
