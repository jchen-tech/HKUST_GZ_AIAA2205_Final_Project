"""Train a course-only Transformer and share V6's encoder for equal-probability decoding."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

# The archived V14 modules provide the portable V6 reader and Transformer.
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "v14" / "code"))
import torch
from torch.nn import functional as F
from adaptive_decoder import load_adaptive_models
from caption_models import PAD
from caption_reranker import write_predictions
from dino_captioner import encoder_digest, samples, write_checkpoint
from fewshot_captioner import as_text, image_features
from grounded_transformer import GroundedTransformer
from train_and_predict import atomic_write, device_for, encode_caption


def rows_for(data, split):
    if split == "Training":
        return samples(data, split)
    rows = [(path, "") for path in sorted((data / split).glob("*.jpg"))]
    expected = {"Validation": 2500, "Test": 2625}[split]
    if len(rows) != expected or len({path.stem for path, _ in rows}) != expected:
        raise ValueError(f"Incomplete {split} image IDs")
    return rows


def train_transformer(args, state, visual, rows, device):
    torch.manual_seed(2026)
    model = GroundedTransformer(len(state["vocab"]), 768, 65).to(device)
    lookup = {word: i for i, word in enumerate(state["vocab"])}
    targets = torch.tensor([encode_caption(caption, lookup) for _, caption in rows])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00022)
    history = []
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0., 0
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(2026 + epoch))
        for idx in order.split(args.batch):
            image = visual[idx].to(device=device, dtype=torch.float32)
            words = targets[idx].to(device)
            labels = words[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            logits = model(image, words[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=PAD,
                                   label_smoothing=.04, reduction="sum")
            tokens = labels.ne(PAD).sum()
            (loss / tokens).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += float(loss.detach())
            count += int(tokens)
        schedule.step()
        history.append(total / count)
        print(f"Transformer {epoch}/{args.epochs}: loss={history[-1]:.5f}, elapsed={time.monotonic()-started:.1f}s", flush=True)
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    metadata = dict(transformer=weights, epochs=args.epochs, training_images=len(rows), seed=2026,
                    gru_weight=.5, history=history, training_seconds=time.monotonic()-started)
    destination = args.run / "model" / "final_model.pt"
    write_checkpoint(dict(state, v15=metadata), destination)
    print(f"Saved {destination} ({destination.stat().st_size} bytes)", flush=True)


@torch.inference_mode()
def predict(args, state, gru, visual, rows, device):
    from ensemble_decoder import EnsembleDecoder
    transformer = GroundedTransformer(len(state["vocab"]), 768, 65)
    transformer.load_state_dict(state["v15"]["transformer"])
    gru.to(device).eval()
    transformer.to(device).eval()
    ensemble = EnsembleDecoder(gru, transformer, gru_weight=state["v15"]["gru_weight"]).eval()
    # Check recurrent beam reordering and endpoint equivalence before scoring.
    check = visual[:4].to(device=device, dtype=torch.float32)
    for weight, single in ((1., gru), (0., transformer)):
        endpoint = EnsembleDecoder(gru, transformer, gru_weight=weight).eval()
        if as_text(endpoint.generate(check), state["vocab"]) != as_text(single.generate(check), state["vocab"]):
            raise ValueError(f"Ensemble endpoint {weight} differs from the individual decoder")
    names = {"ensemble": ensemble} if args.mode == "test" else {
        "base": gru, "transformer": transformer, "ensemble": ensemble}
    timings = {}
    for name, model in names.items():
        started = time.monotonic()
        outputs = []
        for start in range(0, len(rows), args.decode_batch):
            features = visual[start:start + args.decode_batch].to(device=device, dtype=torch.float32)
            outputs.extend(as_text(model.generate(features), state["vocab"]))
        if len(outputs) != len(rows) or any(not caption.strip() for caption in outputs):
            raise ValueError("Invalid prediction coverage")
        filename = "test_predictions.csv" if args.mode == "test" else f"validation_{name}.csv"
        write_predictions(args.run / filename, [(path.stem, caption) for (path, _), caption in zip(rows, outputs, strict=True)])
        timings[name] = time.monotonic() - started
        print(f"{name}: generated {len(outputs)} captions in {timings[name]:.1f}s", flush=True)
    atomic_write(args.run / f"{args.mode}_timings.json", lambda path: path.write_text(
        json.dumps(timings, indent=2) + "\n", encoding="utf-8"))
    manifest = dict(checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    images=len(rows), gru_weight=state["v15"]["gru_weight"],
                    prediction_sha256={})
    for name in names:
        filename = "test_predictions.csv" if args.mode == "test" else f"validation_{name}.csv"
        manifest["prediction_sha256"][name] = hashlib.sha256((args.run / filename).read_bytes()).hexdigest()
    atomic_write(args.run / f"{args.mode}_manifest.json", lambda path: path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "validation", "test", "finalize", "export", "assemble"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--run", type=Path, default=Path("runs/v15"))
    parser.add_argument("--feature-dir", type=Path, default=Path("runs/v15-features"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu", "mps", "auto"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--image-batch", type=int, default=12)
    parser.add_argument("--decode-batch", type=int, default=32)
    parser.add_argument("--selection", type=Path, help="Locked validation selection.json for finalize")
    parser.add_argument("--output", type=Path, help="Destination for finalize/export/assemble")
    parser.add_argument("--encoder", type=Path, help="Pinned local DINOv2-Base snapshot for an export")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.image_batch, args.decode_batch) < 1:
        parser.error("Epochs and batch sizes must be positive")
    if args.mode == "train" and (args.run / "model" / "final_model.pt").exists():
        parser.error("Use a new run directory to avoid replacing a trained model")
    torch.set_num_threads(3)
    device = device_for(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (args.mode != "train") != ("v15" in state):
        parser.error("Train from V6; inference requires a V15 checkpoint")
    if state.get("config", {}).get("hidden_size") != 768 or "keyword_ids" in state:
        parser.error("This experiment requires the Base 768-dimensional GRU without keyword rewards")
    if args.mode in {"finalize", "export", "assemble"} and args.output is None:
        parser.error("Supply --output")
    if args.output and args.output.resolve() == args.checkpoint.resolve():
        parser.error("Output must not replace the input checkpoint")
    if args.mode == "finalize":
        if args.selection is None:
            parser.error("Finalize requires --selection")
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        chosen = Path(selection["selected"].replace("\\", "/"))
        baseline = args.run / "validation_base.csv"
        for path, expected in ((chosen, selection["selected_sha256"]),
                               (baseline, selection["baseline_sha256"])):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Predictions changed after selection")
        names = {str((args.run / f"validation_{name}.csv").resolve()): (name, weight)
                 for name, weight in (("base", 1.), ("transformer", 0.), ("ensemble", .5))}
        if str(chosen.resolve()) not in names:
            raise ValueError("Selected CSV is not a candidate from this run")
        name, weight = names[str(chosen.resolve())]
        manifest = json.loads((args.run / "validation_manifest.json").read_text(encoding="utf-8"))
        if manifest["gru_weight"] != .5:
            raise ValueError("This fixed protocol requires an equal-weight candidate ensemble")
        if (manifest["checkpoint_sha256"] != hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
                or manifest["prediction_sha256"][name] != selection["selected_sha256"]):
            raise ValueError("Selection does not belong to this checkpoint's verified predictions")
        state["v15"] = dict(state["v15"], gru_weight=weight, selected_system=name,
                            selection_sha256=hashlib.sha256(args.selection.read_bytes()).hexdigest(),
                            selected_predictions_sha256=selection["selected_sha256"])
        write_checkpoint(state, args.output)
        print(f"Locked {name} at GRU weight {weight}: {args.output}", flush=True)
        return
    if args.mode == "export":
        if "encoder" not in state:
            parser.error("Export requires a complete checkpoint")
        exported = {key: value for key, value in state.items() if key != "encoder"}
        exported["encoder_sha256"] = encoder_digest(state["encoder"])
        write_checkpoint(exported, args.output)
        print(f"Exported decoders: {args.output} ({args.output.stat().st_size} bytes)", flush=True)
        return
    if args.mode == "test" and "selected_system" not in state["v15"]:
        parser.error("Test requires a finalized selection checkpoint")
    encoder, gru, state = load_adaptive_models(state, args.encoder)
    if args.mode == "assemble":
        write_checkpoint(state, args.output)
        print(f"Assembled {args.output} ({args.output.stat().st_size} bytes)", flush=True)
        return
    split = "Training" if args.mode == "train" else args.mode.title()
    rows = rows_for(args.data, split)
    visual = image_features(args, state, encoder, rows, split, device)
    encoder.cpu()
    del encoder
    if args.mode == "train":
        train_transformer(args, state, visual, rows, device)
    else:
        predict(args, state, gru, visual, rows, device)


if __name__ == "__main__":
    main()
