"""Train a new spatial visual-language architecture on frozen dense DINOv3 patches."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from caption_models import PAD
from caption_reranker import CaptionRanker, write_predictions
from diagnose_candidates import score_candidates
from dino_captioner import encoder_digest, samples, write_checkpoint
from fewshot_captioner import subset
from relational_captioner import RelationalCaptioner
from run_v14_selection import collect, choices, compare, fit as fit_ranker
from run_v15_dinov3 import extract, new_encoder
from score_validation import paired_summary, read_descriptions
from train_and_predict import atomic_write, device_for, encode_caption


def initialized_model(vocab_size, grid):
    # Every ablation starts from identical non-position parameters.
    model = RelationalCaptioner(vocab_size)
    if grid != 12:
        for name in ("row_position", "col_position"):
            parameter = getattr(model, name)
            resized = F.interpolate(parameter.detach().T.unsqueeze(0), size=grid,
                                    mode="linear", align_corners=False).squeeze(0).T
            setattr(model, name, torch.nn.Parameter(resized.contiguous()))
        model.grid = grid
    return model


def initialized_ranker(vocab_size, grid, seed):
    torch.manual_seed(seed)
    ranker = CaptionRanker(vocab_size, feature_dim=768, visual_tokens=145)
    if grid != 12:
        position = ranker.image_positions.detach()
        regions = position[1:].T.reshape(1, 128, 12, 12)
        resized = F.interpolate(regions, size=(grid, grid), mode="bilinear", align_corners=False)
        ranker.image_positions = torch.nn.Parameter(torch.cat(
            (position[:1], resized.flatten(2).squeeze(0).T), dim=0))
    return ranker


def decoder_from(state, device):
    config = state["v16"]
    model = RelationalCaptioner(len(state["vocab"]), grid=config["grid"],
                                width=config["width"], layers=config["layers"])
    model.load_state_dict(state["decoder"])
    return model.to(device).eval()


def dense_features(args, encoder, rows, split, device, digest):
    grid = args.grid
    path = args.feature_dir / f"{split}-grid{grid}.pt" if args.feature_dir else None
    ids = [image.stem for image, _ in rows]
    if path and path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload["ids"] != ids or payload["digest"] != digest
                or payload["features"].shape != (len(rows), 1 + grid**2, 768)):
            raise ValueError(f"Cache configuration changed: {path}")
        return payload["features"]
    visual = extract(encoder, rows, args, device, split, grid_size=grid)
    if path:
        atomic_write(path, lambda out: torch.save(dict(ids=ids, digest=digest, features=visual), out))
    return visual


def snapshot(source, model, epoch, history, *, seed):
    return dict(vocab=source["vocab"], encoder_v15=source["encoder_v15"],
                decoder={name: value.detach().cpu().half() for name, value in model.state_dict().items()},
                v16=dict(grid=model.grid, width=384, layers=3, epoch=epoch, seed=seed,
                         training_loss=history, encoder=source["v15"]))


@torch.inference_mode()
def captions(model, visual, vocab, args, device):
    result = []
    for start in range(0, len(visual), args.decode_batch):
        sequences = model.generate(visual[start:start + args.decode_batch].to(device=device, dtype=torch.float32))
        for sequence in sequences:
            text = []
            for word in sequence:
                if word == 2:
                    break
                text.append(vocab[word])
            result.append(" ".join(text))
    if any(not text.strip() for text in result):
        raise ValueError("Decoder produced an empty caption")
    return result


def train(args, source, features, train_rows, validation, valid_rows, device):
    torch.manual_seed(args.seed)
    model = initialized_model(len(source["vocab"]), args.grid).to(device)
    lookup = {word: i for i, word in enumerate(source["vocab"])}
    targets = torch.tensor([encode_caption(text, lookup) for _, text in train_rows])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.03)
    total_steps = args.epochs * ((len(train_rows) + args.batch - 1) // args.batch)
    warmup = max(1, total_steps // 15)
    def multiplier(step):
        import math
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return .08 + .92 * .5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    generator = torch.Generator().manual_seed(args.seed)
    history = []
    best = -np.inf
    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start_time = time.perf_counter()
        model.train()
        total, count = 0., 0
        for idx in torch.randperm(len(features), generator=generator).split(args.batch):
            images = features[idx].to(device=device, dtype=torch.float32)
            target = targets[idx].to(device)
            logits = model(images, target[:, :-1])
            labels = target[:, 1:]
            present = labels.ne(PAD).sum()
            summed = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=PAD,
                                     label_smoothing=.04, reduction="sum")
            optimizer.zero_grad(set_to_none=True)
            (summed / present.clamp_min(1)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            total += float(summed.detach())
            count += int(present)
        loss = total / count
        if not np.isfinite(loss):
            raise ValueError("Nonfinite caption training loss")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        history.append(dict(epoch=epoch, loss=loss, training_seconds=time.perf_counter() - start_time))
        if device.type == "cuda":
            history[-1]["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024**2
        print(f"Spatial decoder {epoch}/{args.epochs}: {loss:.5f}", flush=True)
        if epoch % args.evaluate_every == 0 or epoch == args.epochs:
            state = snapshot(source, model, epoch, history.copy(), seed=args.seed)
            evaluator = decoder_from(state, device)
            texts = captions(evaluator, validation, source["vocab"], args, device)
            references = [caption for _, caption in valid_rows]
            score = float(np.mean([values[0] for values in score_candidates(
                args.data, references, [[text] for text in texts])]))
            history[-1]["minilm"] = score
            print(f"Validation epoch {epoch}: MiniLM={score:.7f}", flush=True)
            if score > best:
                best = score
                state["v16"]["training_loss"] = history.copy()
                write_checkpoint(state, args.run / "best-decoder.pt")
                write_predictions(args.run / "validation_best_decoder.csv",
                                  [(image.stem, text) for (image, _), text in zip(valid_rows, texts, strict=True)])
            atomic_write(args.run / "training.json", lambda path: path.write_text(
                json.dumps(dict(best_minilm=best, history=history), indent=2) + "\n", encoding="utf-8"))
            del evaluator
    return torch.load(args.run / "best-decoder.pt", map_location="cpu", weights_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "test"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--ranker-epochs", type=int, default=6)
    parser.add_argument("--evaluate-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--image-batch", type=int, default=12)
    parser.add_argument("--decode-batch", type=int, default=8)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--resume-decoder", action="store_true")
    parser.add_argument("--grid", type=int, choices=(12, 16, 18, 24), default=12)
    parser.add_argument("--shared-ranker-init", action="store_true",
                        help="Use matched ranker initialization for token-count ablation")
    args = parser.parse_args()
    if min(args.epochs, args.ranker_epochs, args.evaluate_every, args.image_batch, args.decode_batch) < 1 or args.batch < 2 or args.width < 4:
        parser.error("Use positive epochs and inference batches, training batch >=2 and beam width >=4")
    for value, upper in ((args.train_limit, 12000), (args.validation_limit, 2500)):
        if value is not None and not 4 <= value <= upper:
            parser.error(f"Limit must be between 4 and {upper}")
    if args.mode == "test" and any((args.feature_dir, args.train_limit, args.validation_limit, args.resume_decoder)):
        parser.error("Test requires all official test images and no training-only options")
    torch.set_num_threads(4)
    device = device_for(args.device)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "encoder_v15" not in source or (args.mode == "test") != ("v16" in source and "v14" in source):
        parser.error("Compare requires a full V15 checkpoint; test requires a full V16 with ranker")
    encoder = new_encoder()
    encoder.load_state_dict(source["encoder_v15"])
    digest = encoder_digest(source["encoder_v15"])
    if args.mode == "test":
        args.grid = source["v16"]["grid"]
        rows = samples(args.data, "Test")
        features = dense_features(args, encoder, rows, "Test", device, digest)
        encoder.cpu()
        model = decoder_from(source, device)
        ranker = CaptionRanker(len(source["vocab"]), feature_dim=768,
                              visual_tokens=1 + args.grid**2).to(device).eval()
        ranker.load_state_dict(source["v14"]["ranker"])
        config = source["v14"]
        pool = collect(args, model, ranker, features, source["vocab"], device, width=config["width"])
        selected = choices(pool, config["weights"])
        write_predictions(args.run / "test_predictions.csv",
                          [(path.stem, group[0][idx]) for (path, _), group, idx in zip(rows, pool, selected, strict=True)])
        return
    training, valid = samples(args.data, "Training"), samples(args.data, "Validation")
    if args.train_limit:
        training = [training[i] for i in subset(training, args.train_limit, args.seed)]
    if args.validation_limit:
        valid = [valid[i] for i in subset(valid, args.validation_limit, 2027)]
    features = dense_features(args, encoder, training, "Training", device, digest)
    validation = dense_features(args, encoder, valid, "Validation", device, digest)
    encoder.cpu()
    if args.resume_decoder:
        best = torch.load(args.run / "best-decoder.pt", map_location="cpu", weights_only=True)
        if (best["vocab"] != source["vocab"] or best["v16"]["seed"] != args.seed
                or best["v16"]["grid"] != args.grid):
            raise ValueError("Decoder checkpoint differs from this experiment")
    else:
        best = train(args, source, features, training, validation, valid, device)
    model = decoder_from(best, device)
    if args.shared_ranker_init:
        ranker = initialized_ranker(len(source["vocab"]), args.grid, args.seed)
    else:
        ranker = CaptionRanker(len(source["vocab"]), feature_dim=768, visual_tokens=1 + args.grid**2)
    ranker_args = argparse.Namespace(**vars(args))
    ranker_args.epochs = args.ranker_epochs
    ranker, history = fit_ranker(ranker_args, best, training, features, device, ranker=ranker)
    compare(ranker_args, best, model, ranker, validation, valid, device, history, len(training))
    # Keep V16's complete export distinct from earlier version naming.
    (args.run / "v14.pt").replace(args.run / "v16.pt")
    with (args.run / "scores.json").open(encoding="utf-8") as stream:
        report = json.load(stream)
    old = args.checkpoint.parent / "validation_dinov3.csv"
    if old.exists() and len(valid) == 2500:
        previous = read_descriptions(old)
        if set(previous) != {path.stem for path, _ in valid}:
            raise ValueError("Previous model predictions do not match the full validation split")
        reranked = read_descriptions(args.run / "validation_reranked.csv")
        reference = [text for _, text in valid]
        scores = np.array(score_candidates(args.data, reference,
                          [[previous[image.stem], reranked[image.stem]] for image, _ in valid]))
        report["vs_v15"] = paired_summary(scores[:, 1], scores[:, 0])
    report["checkpoint_bytes"] = (args.run / "v16.pt").stat().st_size
    report["visual_tokens"] = 1 + args.grid**2
    report["shared_ranker_initialization"] = args.shared_ranker_init
    atomic_write(args.run / "scores.json", lambda path: path.write_text(json.dumps(report, indent=2) + "\n",
                                                                       encoding="utf-8"))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
