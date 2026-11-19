"""Fit a caption decoder on frozen DINOv2-Small image features and course captions."""
import argparse
import csv
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Config, Dinov2Model

from caption_models import EOS, PAD, SpatialCaptioner
from dino_transformer import TransformerCaptionDecoder
from keyword_captioning import asymmetric_keyword_loss, keyword_targets, training_keywords
from train_and_predict import atomic_write, device_for, encode_caption, tokens


ENCODER_ID = "facebook/dinov2-small"
ENCODER_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DEFAULT_KEYWORD_BONUS = 0.35


def load_encoder(source):
    revision = ENCODER_REVISION if source == ENCODER_ID else None
    return Dinov2Model.from_pretrained(source, revision=revision)


def encoder_digest(weights):
    digest = hashlib.sha256()
    for name in sorted(weights):
        digest.update(name.encode("utf-8"))
        digest.update(weights[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_checkpoint_encoder(state):
    encoder = Dinov2Model(Dinov2Config.from_dict(state["config"]))
    encoder.load_state_dict(compatible_encoder_weights(state["encoder"], encoder.state_dict()))
    return encoder.eval().requires_grad_(False)


def compatible_encoder_weights(weights, expected):
    """Translate DINO attention names between Transformers 4.x and 5.x."""
    pairs = ((".attention.q_proj.", ".attention.attention.query."),
             (".attention.k_proj.", ".attention.attention.key."),
             (".attention.v_proj.", ".attention.attention.value."),
             (".attention.o_proj.", ".attention.output.dense."))
    converted = {}
    for name, value in weights.items():
        target = name
        if target not in expected:
            for new, old in pairs:
                candidate = name.replace(new, old) if new in name else name.replace(old, new)
                if candidate in expected:
                    target = candidate
                    break
        if target in converted:
            raise ValueError(f"Duplicate encoder weight after conversion: {target}")
        converted[target] = value
    return converted


def write_checkpoint(state, destination):
    def save(path):
        torch.save(state, path)
        if path.stat().st_size >= 200_000_000:
            raise ValueError("Checkpoint exceeds the course limit")
    atomic_write(destination, save)


def samples(root, split):
    if split == "Test":
        rows = [(p, "") for p in sorted((root / split).glob("*.jpg"))]
    else:
        with (root / f"{split}_Labels.csv").open(encoding="utf-8-sig", newline="") as file:
            rows = [(root / split / r["image_filename"], r["description"]) for r in csv.DictReader(file)]
    expected = {"Training": 12000, "Validation": 2500, "Test": 2625}[split]
    if len(rows) != expected or len({p.stem for p, _ in rows}) != expected:
        raise ValueError(f"Incomplete or duplicate {split} IDs")
    return rows


def pixels(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))


@torch.inference_mode()
def features(encoder, rows, device, batch_size):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    blocks = []
    encoder.eval()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(rows), batch_size):
            paths = [p for p, _ in rows[start:start + batch_size]]
            rgb = torch.from_numpy(np.stack(list(pool.map(pixels, paths)))).to(device)
            values = (rgb.permute(0, 3, 1, 2).float().div_(255) - mean) / std
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                states = encoder(values).last_hidden_state
            grid = states[:, 1:].transpose(1, 2).reshape(len(paths), 384, 16, 16)
            regions = F.avg_pool2d(grid.float(), 4).flatten(2).transpose(1, 2)
            blocks.append(torch.cat((states[:, :1], regions), dim=1).half().cpu())
            if start % (batch_size * 30) == 0:
                print(f"Encoded {start + len(paths)}/{len(rows)}", flush=True)
    return torch.cat(blocks)


def cached_features(encoder, rows, device, batch_size, cache_path=None, *, digest=None):
    if cache_path is None:
        return features(encoder, rows, device, batch_size)
    if digest is None:
        digest = encoder_digest(encoder.state_dict())
    ids = [image.stem for image, _ in rows]
    if cache_path.is_file():
        cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        values = cache.get("features") if isinstance(cache, dict) else None
        if (isinstance(values, torch.Tensor) and values.shape == (len(rows), 17, 384)
                and values.dtype == torch.float16 and cache.get("ids") == ids
                and cache.get("encoder_sha256") == digest):
            print(f"Reused {len(rows)} image features from {cache_path}", flush=True)
            return values
    values = features(encoder, rows, device, batch_size)
    cache = {"features": values, "ids": ids, "encoder_sha256": digest}
    atomic_write(cache_path, lambda path: torch.save(cache, path))
    return values


class Decoder(SpatialCaptioner):
    """Reuse the project's beam search and attend to global and local image tokens."""
    def __init__(self, vocab_size):
        nn.Module.__init__(self)
        self.regions = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 256))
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


class KeywordDecoder(Decoder):
    """Predict which content words are supported by the image features."""

    def __init__(self, vocab_size, keyword_ids, reward_weight):
        super().__init__(vocab_size)
        self.register_buffer("keyword_ids", torch.tensor(keyword_ids, dtype=torch.long), persistent=False)
        self.reward_weight = reward_weight
        self.keyword_head = nn.Linear(512, len(keyword_ids))
        nn.init.constant_(self.keyword_head.bias, -2.0)

    def keyword_logits(self, visual):
        regions = self.regions(visual).relu()
        summary = torch.cat((regions[:, 0], regions[:, 1:].mean(dim=1)), dim=1)
        return self.keyword_head(summary)

    def generation_rewards(self, visual):
        if not self.reward_weight:
            return None
        scores = self.keyword_logits(visual).sigmoid()
        scores, indices = scores.topk(min(6, len(self.keyword_ids)), dim=1)
        rewards = self.reward_weight * (scores - 0.35).clamp_min(0) / 0.65
        return visual.new_zeros((len(visual), self.output.out_features)).scatter_(
            1, self.keyword_ids[indices], rewards
        )


def build_decoder(state, keyword_bonus=None):
    vocab_size = len(state["vocab"])
    architecture = state.get("decoder_type", "gru")
    if keyword_bonus is not None and "keyword_ids" not in state:
        raise ValueError("This checkpoint does not include a keyword predictor")
    if architecture == "transformer":
        model = TransformerCaptionDecoder(vocab_size)
    elif architecture == "gru" and "keyword_ids" in state:
        weight = state["keyword_bonus"] if keyword_bonus is None else keyword_bonus
        model = KeywordDecoder(vocab_size, state["keyword_ids"], weight)
    elif architecture == "gru":
        model = Decoder(vocab_size)
    else:
        raise ValueError(f"Unsupported decoder architecture: {architecture}")
    model.load_state_dict(state["decoder"])
    return model.eval()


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
    if args.init_encoder_from:
        initial = torch.load(args.init_encoder_from, map_location="cpu", weights_only=True)
        encoder = load_checkpoint_encoder(initial)
        del initial
    else:
        encoder = load_encoder(args.encoder).eval().requires_grad_(False)
    digest = encoder_digest(encoder.state_dict()) if args.feature_dir else None
    encoder.to(device)
    train_rows = samples(args.data, "Training")
    valid_rows = samples(args.data, "Validation")
    train_cache = args.feature_dir / "Training.pt" if args.feature_dir else None
    valid_cache = args.feature_dir / "Validation.pt" if args.feature_dir else None
    visual = cached_features(encoder, train_rows, device, args.image_batch, train_cache, digest=digest)
    valid = cached_features(encoder, valid_rows, device, args.image_batch, valid_cache, digest=digest)
    encoder.cpu()
    counts = Counter(w for _, s in train_rows for w in tokens(s))
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(w for w, n in counts.items() if n >= 2)
    lookup = {w: i for i, w in enumerate(vocab)}
    targets = torch.tensor([encode_caption(s, lookup) for _, s in train_rows])
    decoder_config = {}
    labels = None
    if args.decoder == "transformer":
        model = TransformerCaptionDecoder(len(vocab)).to(device)
        decoder_config["decoder_type"] = "transformer"
    elif args.keywords:
        # Extract keywords from the same truncated caption sequences seen by the GRU.
        captions = [" ".join(vocab[index] for index in row if index >= 4) for row in targets.tolist()]
        ids = training_keywords(vocab, captions)
        if not ids:
            raise ValueError("No content words reach the minimum training frequency")
        weight = args.keyword_bonus if args.keyword_bonus is not None else DEFAULT_KEYWORD_BONUS
        decoder_config = dict(keyword_ids=ids, keyword_bonus=weight)
        labels = keyword_targets(targets, ids, len(vocab))
        model = KeywordDecoder(len(vocab), ids, weight).to(device)
        print(f"Keyword supervision: {len(ids)} terms; decoding bonus {weight:g}", flush=True)
    else:
        model = Decoder(len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00022)
    milestones = {min(4, args.epochs), min(8, args.epochs), args.epochs}
    for epoch in range(1, args.epochs + 1):
        model.train()
        # Keep batch order fixed across the decoder variants for a matched comparison.
        order = torch.Generator().manual_seed(2026 + epoch)
        caption_total = torch.zeros((), device=device)
        keyword_total = torch.zeros((), device=device)
        batches = 0
        for idx in torch.randperm(len(visual), generator=order).split(64):
            y = targets[idx].to(device)
            batch = visual[idx].to(device).float()
            logits = model(batch, y[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), y[:, 1:].flatten(), ignore_index=PAD,
                                   label_smoothing=0.04)
            caption_total += loss.detach()
            if labels is not None:
                auxiliary = asymmetric_keyword_loss(model.keyword_logits(batch), labels[idx].to(device))
                keyword_total += auxiliary.detach()
                loss = loss + 0.1 * auxiliary
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            batches += 1
        scheduler.step()
        print(f"Epoch {epoch}/{args.epochs} · caption loss {caption_total.item() / batches:.4f}"
              + (f" · keyword loss {keyword_total.item() / batches:.4f}" if labels is not None else ""), flush=True)
        if epoch in milestones:
            state = dict(encoder=encoder.state_dict(), config=encoder.config.to_dict(),
                         decoder=model.state_dict(), vocab=vocab, epoch=epoch, **decoder_config)
            write_checkpoint(state, run / f"epoch-{epoch}.pt")
            predictions(model, valid, valid_rows, vocab, run / f"validation-{epoch}.csv", device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "validation", "test", "export-decoder", "assemble"])
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--encoder", default=ENCODER_ID)
    parser.add_argument("--init-encoder-from", type=Path,
                        help="During training, reuse the frozen encoder weights from a full DINO checkpoint")
    parser.add_argument("--decoder", choices=("gru", "transformer"),
                        help="Training decoder architecture (default: gru)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--keywords", action="store_true", help="Train the V5 auxiliary keyword predictor")
    parser.add_argument("--keyword-bonus", type=float,
                        help="Override the training setting or validation-only beam bonus (0–1)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--image-batch", type=int, default=24)
    parser.add_argument("--feature-dir", type=Path, help="Reuse or save frozen image features for each split")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.image_batch < 1:
        parser.error("Use positive epochs and image batch size")
    if args.keywords and args.mode != "train":
        parser.error("--keywords is only needed during training")
    if args.mode != "train" and (args.decoder or args.init_encoder_from):
        parser.error("--decoder and --init-encoder-from are only needed during training")
    if args.init_encoder_from and args.encoder != ENCODER_ID:
        parser.error("Choose either --encoder or --init-encoder-from")
    if args.decoder == "transformer" and args.keywords:
        parser.error("--keywords applies to the GRU decoder")
    if args.keyword_bonus is not None:
        if not 0 <= args.keyword_bonus <= 1:
            parser.error("--keyword-bonus must be between 0 and 1")
        if args.mode != "validation" and not (args.mode == "train" and args.keywords):
            parser.error("--keyword-bonus applies only to keyword training and validation")
    device = device_for(args.device)
    torch.set_num_threads(3)
    if args.mode == "train":
        if args.run is None:
            name = "dino-transformer" if args.decoder == "transformer" else "dino"
            args.run = Path("runs") / ("dino-keywords" if args.keywords else name)
        return train(args, device)
    if not args.checkpoint:
        parser.error("Supply --checkpoint")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.run is None:
        args.run = Path("runs/dino-transformer" if state.get("decoder_type") == "transformer" else "runs/dino")
    if args.mode == "export-decoder":
        state["encoder_sha256"] = encoder_digest(state.pop("encoder"))
        return write_checkpoint(state, args.run / "decoder.pt")
    if args.mode == "assemble":
        weights = load_encoder(args.encoder).state_dict()
        if encoder_digest(weights) != state.pop("encoder_sha256"):
            raise ValueError("Encoder weights do not match the trained decoder")
        state["encoder"] = weights
        return write_checkpoint(state, args.run / "model" / "final_model.pt")
    if args.keyword_bonus is not None and "keyword_ids" not in state:
        parser.error("This checkpoint does not include a keyword predictor")
    model = build_decoder(state, args.keyword_bonus)
    encoder = load_checkpoint_encoder(state)
    split = args.mode.title()
    rows = samples(args.data, split)
    cache_path = args.feature_dir / f"{split}.pt" if args.feature_dir else None
    visual = cached_features(encoder.to(device), rows, device, args.image_batch, cache_path)
    predictions(model.to(device), visual, rows, state["vocab"],
                args.run / f"{args.mode}_predictions.csv", device)


if __name__ == "__main__":
    main()
