"""Fit a caption decoder on frozen DINOv2 image features and course captions."""
import argparse
import csv
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Config, Dinov2Model

from caption_models import EOS, PAD, SpatialCaptioner
from train_and_predict import atomic_write, encode_caption, tokens


ENCODER_ID = "facebook/dinov2-small"
ENCODER_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def load_encoder(source):
    revision = ENCODER_REVISION if source == ENCODER_ID else None
    return Dinov2Model.from_pretrained(source, revision=revision)


def checkpoint_weights(encoder, half_precision):
    # Preserve integer buffers. Validation and deployed inference both compute
    # in the default model dtype after loading these same rounded weights.
    return {name: value.half() if half_precision and value.is_floating_point() else value
            for name, value in encoder.state_dict().items()}


def encoder_digest(weights):
    digest = hashlib.sha256()
    for name in sorted(weights):
        digest.update(name.encode("utf-8"))
        digest.update(weights[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_checkpoint(state, destination):
    def save(path):
        torch.save(state, path)
        if path.stat().st_size >= 200_000_000:
            raise ValueError("Checkpoint exceeds the course limit")
    atomic_write(destination, save)


def samples(root, split):
    if split in {"Test", "Validation"}:
        rows = [(p, "") for p in sorted((root / split).glob("*.jpg"))]
    else:
        with (root / f"{split}_Labels.csv").open(encoding="utf-8-sig", newline="") as file:
            rows = [(root / split / r["image_filename"], r["description"]) for r in csv.DictReader(file)]
    expected = {"Training": 12000, "Validation": 2500, "Test": 2625}[split]
    if len(rows) != expected or len({p.stem for p, _ in rows}) != expected:
        raise ValueError(f"Incomplete or duplicate {split} IDs")
    return rows


def pixels(path, size):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC))


@torch.inference_mode()
def features(encoder, rows, device, batch_size, image_size=224, grid_size=4):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    patch_side = image_size // encoder.config.patch_size
    if image_size % encoder.config.patch_size or grid_size < 1 or patch_side % grid_size:
        raise ValueError("Use an image side divisible by the patch size and a grid dividing the patch count.")
    result = torch.empty((len(rows), 1 + grid_size**2, encoder.config.hidden_size), dtype=torch.float16)
    encoder.eval()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(rows), batch_size):
            paths = [p for p, _ in rows[start:start + batch_size]]
            rgb = torch.from_numpy(np.stack(list(pool.map(partial(pixels, size=image_size), paths)))).to(device)
            values = (rgb.permute(0, 3, 1, 2).float().div_(255) - mean) / std
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                states = encoder(values).last_hidden_state
            grid = states[:, 1:].transpose(1, 2).reshape(len(paths), -1, patch_side, patch_side)
            regions = F.avg_pool2d(grid.float(), patch_side // grid_size).flatten(2).transpose(1, 2)
            result[start:start + len(paths)] = torch.cat((states[:, :1], regions), dim=1).half().cpu()
            if start % (batch_size * 30) == 0:
                print(f"Encoded {start + len(paths)}/{len(rows)}", flush=True)
    return result


class Decoder(SpatialCaptioner):
    """Reuse the project's beam search and attend to global and local image tokens."""
    def __init__(self, vocab_size, feature_dim=384):
        nn.Module.__init__(self)
        self.regions = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 256))
        self.initial = nn.Linear(256, 256)
        self.embedding = nn.Embedding(vocab_size, 256, padding_idx=PAD)
        self.dropout = nn.Dropout(0.22)
        self.decoder = nn.GRU(512, 256, batch_first=True)
        self.query = nn.Linear(256, 256, bias=False)
        self.output = nn.Linear(512, vocab_size)

    def decode(self, words, hidden, regions, keys, bias=None):
        inputs = torch.cat((self.dropout(self.embedding(words)),
                            regions[:, :1].expand(-1, words.shape[1], -1)), dim=-1)
        states, hidden = self.decoder(inputs, hidden)
        weights = (torch.bmm(self.query(states), keys) / 16).softmax(-1)
        context = torch.bmm(weights, regions)
        return self.output(self.dropout(torch.cat((states, context), -1))), hidden


@torch.inference_mode()
def predictions(model, visual, rows, vocab, output, device):
    model.eval()
    def write(path):
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["image_id", "description"])
            for start in range(0, len(rows), 64):
                seqs = model.generate(visual[start:start + 64].to(device).float())
                for (image, _), seq in zip(rows[start:], seqs):
                    end = seq.index(EOS) if EOS in seq else len(seq)
                    writer.writerow([image.stem, " ".join(vocab[i] for i in seq[:end])])
    atomic_write(output, write)


def train(args, device):
    torch.manual_seed(2026)
    run = args.run
    run.mkdir(exist_ok=True, parents=True)
    if any(run.glob("epoch-*.pt")):
        raise ValueError("Use a new run directory for independent training.")
    encoder = load_encoder(args.encoder)
    if args.half_encoder_checkpoint:
        encoder.load_state_dict(checkpoint_weights(encoder, True))
    encoder.to(device).eval()
    train_rows = samples(args.data, "Training")
    valid_rows = samples(args.data, "Validation")
    visual = features(encoder, train_rows, device, args.image_batch, args.image_size, args.grid_size)
    valid = features(encoder, valid_rows, device, args.image_batch, args.image_size, args.grid_size)
    if args.feature_dir:
        for split, values, rows in (("Training", visual, train_rows), ("Validation", valid, valid_rows)):
            cache = {"features": values, "ids": [p.stem for p, _ in rows]}
            atomic_write(args.feature_dir / f"{split}.pt", lambda path: torch.save(cache, path))
    encoder.cpu()
    counts = Counter(w for _, s in train_rows for w in tokens(s))
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(w for w, n in counts.items() if n >= 2)
    lookup = {w: i for i, w in enumerate(vocab)}
    targets = torch.tensor([encode_caption(s, lookup) for _, s in train_rows])
    model = Decoder(len(vocab), encoder.config.hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00022)
    milestones = {min(4, args.epochs), min(8, args.epochs), args.epochs}
    for epoch in range(1, args.epochs + 1):
        model.train()
        for idx in torch.randperm(len(visual)).split(64):
            y = targets[idx].to(device)
            logits = model(visual[idx].to(device).float(), y[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), y[:, 1:].flatten(), ignore_index=PAD,
                                   label_smoothing=0.04)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        scheduler.step()
        print(f"Finished epoch {epoch}/{args.epochs}", flush=True)
        if epoch in milestones:
            state = dict(encoder=checkpoint_weights(encoder, args.half_encoder_checkpoint),
                         config=encoder.config.to_dict(), half_encoder_checkpoint=args.half_encoder_checkpoint,
                         decoder=model.state_dict(), vocab=vocab, epoch=epoch,
                         image_size=args.image_size, grid_size=args.grid_size)
            write_checkpoint(state, run / f"epoch-{epoch}.pt")
            predictions(model, valid, valid_rows, vocab, run / f"validation-{epoch}.csv", device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "validation", "test", "export-decoder", "assemble"])
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--encoder", default=ENCODER_ID)
    parser.add_argument("--half-encoder-checkpoint", action="store_true",
                        help="Round frozen encoder weights to FP16 before extraction and store them in FP16.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--image-batch", type=int, default=24)
    parser.add_argument("--image-size", type=int, default=224, help="Training image side in pixels")
    parser.add_argument("--grid-size", type=int, default=4, help="Training attention grid side")
    parser.add_argument("--feature-dir", type=Path, help="Export training and validation features for comparisons")
    parser.add_argument("--run", type=Path, default=Path("runs/dino"))
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.image_batch, args.image_size, args.grid_size) < 1:
        parser.error("Use positive epochs and image batch size")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(3)
    if args.mode == "train":
        return train(args, device)
    if not args.checkpoint:
        parser.error("Supply --checkpoint")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.mode == "export-decoder":
        state["encoder_sha256"] = encoder_digest(state.pop("encoder"))
        return write_checkpoint(state, args.run / "decoder.pt")
    if args.mode == "assemble":
        weights = checkpoint_weights(load_encoder(args.encoder), state.get("half_encoder_checkpoint", False))
        if encoder_digest(weights) != state.pop("encoder_sha256"):
            raise ValueError("Encoder weights do not match the trained decoder")
        state["encoder"] = weights
        return write_checkpoint(state, args.run / "model" / "final_model.pt")
    encoder = Dinov2Model(Dinov2Config.from_dict(state["config"]))
    encoder.load_state_dict(state["encoder"])
    model = Decoder(len(state["vocab"]), encoder.config.hidden_size)
    model.load_state_dict(state["decoder"])
    rows = samples(args.data, args.mode.title())
    visual = features(encoder.to(device), rows, device, args.image_batch,
                      state.get("image_size", 224), state.get("grid_size", 4))
    predictions(model.to(device), visual, rows, state["vocab"],
                args.run / f"{args.mode}_predictions.csv", device)


if __name__ == "__main__":
    main()
