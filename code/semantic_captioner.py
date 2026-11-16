"""Rerank generated and retrieved captions with a train-only image/text matcher."""
import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Config, Dinov2Model

from caption_models import BOS, EOS, MAX_WORDS, PAD, UNK
from dino_captioner import Decoder, features, samples, write_checkpoint
from train_and_predict import atomic_write, encode_caption, tokens


def visual_summary(grid):
    values = grid.float()
    local = values[:, 1:]
    return torch.cat([F.normalize(column) for column in
                      (values[:, 0], local.mean(1), local.std(1, unbiased=False))], 1)


class Matcher(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(1152, 384), nn.LayerNorm(384), nn.GELU(),
                                    nn.Dropout(.20), nn.Linear(384, 192))
        self.terms = nn.Embedding(size, 192, padding_idx=PAD)
        self.register_buffer("idf", torch.ones(size))

    def sentences(self, words):
        weights = self.idf[words]
        if self.training:
            weights = F.dropout(weights, .12)
        return F.normalize((self.terms(words) * weights.unsqueeze(-1)).sum(1))

    def images(self, grid):
        return F.normalize(self.visual(grid))


def fit_matcher(x, captions, vocab):
    lookup = {word: i for i, word in enumerate(vocab)}
    y = torch.tensor([encode_caption(s, lookup) for s in captions])
    documents = torch.zeros(len(captions), len(vocab), dtype=torch.bool)
    documents.scatter_(1, y, True)
    matcher = Matcher(len(vocab))
    matcher.idf.copy_(((len(y) + 1) / (documents.sum(0) + 1)).log().clamp(.1, 6).sqrt())
    matcher.idf[:4] = 0
    del documents
    optimizer = torch.optim.AdamW(matcher.parameters(), lr=.002, weight_decay=.02)
    epochs = 22
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    # Identical caption strings within the batch are equally valid positives.
    _, group = torch.unique(y, dim=0, return_inverse=True)
    for epoch in range(epochs):
        matcher.train()
        for i in torch.randperm(len(y)).split(192):
            a, b = matcher.images(x[i]), matcher.sentences(y[i])
            scores = (a @ b.T) / .07
            positives = group[i, None] == group[i][None, :]
            labels = positives.float() / positives.sum(1, keepdim=True)
            loss = (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        if (epoch + 1) % 5 == 0:
            print(f"Matcher epoch {epoch + 1}/{epochs}", flush=True)
    return matcher.eval()


def beam(model, grid, width=8):
    batch = len(grid)
    regions = model.regions(grid).relu()
    hidden = model.initial(regions.mean(1)).tanh().unsqueeze(0).repeat_interleave(width, dim=1)
    regions = regions.repeat_interleave(width, 0)
    scores = grid.new_full((batch, width), -float("inf"))
    scores[:, 0] = 0
    history = torch.empty((batch, width, 0), device=grid.device, dtype=torch.long)
    words = torch.full((batch * width, 1), BOS, device=grid.device)
    ended = torch.zeros_like(scores, dtype=torch.bool)
    length = torch.zeros_like(scores)
    offset = torch.arange(batch, device=grid.device)[:, None] * width
    for step in range(MAX_WORDS):
        logits, hidden = model.decode(words, hidden, regions, regions.transpose(1, 2))
        logp = logits[:, 0].log_softmax(-1).reshape(batch, width, -1)
        logp[:, :, [PAD, BOS, UNK]] = -float("inf")
        if step == 0:
            logp[:, :, EOS] = -float("inf")
        logp.masked_fill_(ended[:, :, None], -float("inf"))
        logp[:, :, EOS].masked_fill_(ended, 0)
        length_next = length + (~ended)
        raw = scores[:, :, None] + logp
        ranked = raw / ((5 + length_next[:, :, None]) / 6).pow(.7)
        best = ranked.flatten(1).topk(width, dim=1).indices
        parents = best // logp.size(-1)
        next_word = best % logp.size(-1)
        history = torch.cat((history.gather(1, parents[:, :, None].expand(-1, -1, step)),
                             next_word[:, :, None]), 2)
        ended = ended.gather(1, parents) | (next_word == EOS)
        length = length_next.gather(1, parents)
        scores = raw.flatten(1).gather(1, best)
        hidden = hidden.index_select(1, (offset + parents).flatten())
        words = next_word.reshape(-1, 1)
        if ended.all():
            break
    return history


def text_from_ids(ids, vocab):
    end = ids.index(EOS) if EOS in ids else len(ids)
    return " ".join(vocab[i] for i in ids[:end])


@torch.inference_mode()
def predict(state, grid, ids, output):
    vocab = state["vocab"]
    decoder = Decoder(len(vocab)).eval()
    decoder.load_state_dict(state["decoder"])
    matcher = Matcher(len(vocab)).eval()
    matcher.load_state_dict(state["matcher"])
    lookup = {w: i for i, w in enumerate(vocab)}
    gallery = state["gallery"]
    gallery_words = torch.tensor([encode_caption(s, lookup) for s in gallery])
    gallery_vectors = torch.cat([matcher.sentences(y) for y in gallery_words.split(128)])

    def write(path):
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["image_id", "description"])
            for start in range(0, len(ids), 16):
                features_batch = grid[start:start+16].float()
                x = matcher.images(visual_summary(features_batch))
                retrieved = (x @ gallery_vectors.T).topk(8, dim=1).indices.tolist()
                beams = beam(decoder, features_batch).tolist()
                pools = [[text_from_ids(seq, vocab) for seq in beam_row] +
                         [gallery[i] for i in nearest] for beam_row, nearest in zip(beams, retrieved)]
                words = torch.tensor([encode_caption(s, lookup) for pool in pools for s in pool])
                text = matcher.sentences(words).view(len(pools), -1, x.shape[-1])
                content = (x[:, None] * text).sum(-1)
                repeated = features_batch.repeat_interleave(len(pools[0]), 0)
                logits = decoder(repeated, words[:, :-1])
                targets = words[:, 1:]
                logp = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                logp = logp.masked_fill(targets == PAD, 0).sum(1) / (targets != PAD).sum(1)
                choice = (content * 7 + logp.reshape_as(content) * 2).argmax(1).tolist()
                writer.writerows((ids[start+i], pool[j]) for i, (pool, j) in enumerate(zip(pools, choice)))
    atomic_write(output, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "validation", "test"])
    parser.add_argument("--data", default=Path("AIAA2205Project"), type=Path)
    parser.add_argument("--base", type=Path, help="Full V4 checkpoint when fitting the matcher")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, help="Optional V4 feature cache in CSV image order")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    training = args.mode == "train"
    if (training and not args.base) or (not training and not args.output):
        parser.error("Supply --base for training or --output for inference.")
    split = {"train": "Training", "validation": "Validation", "test": "Test"}[args.mode]
    state = torch.load(args.base if training else args.checkpoint, map_location="cpu", weights_only=True)
    if training:
        rows = samples(args.data, "Training")
    else:
        rows = [(p, "") for p in sorted((args.data / split).glob("*.jpg"))]
    ids = [p.stem for p, _ in rows]
    expected = {"Training": 12000, "Validation": 2500, "Test": 2625}[split]
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(f"Invalid {split} image IDs")
    if args.feature_dir:
        cache = torch.load(args.feature_dir / (split + ".pt"), weights_only=True)
        if ids != cache["ids"]:
            raise ValueError("Image IDs do not match V4 feature cache.")
        grid = cache["features"]
    else:
        encoder = Dinov2Model(Dinov2Config.from_dict(state["config"]))
        encoder.load_state_dict(state["encoder"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        grid = features(encoder.to(device), rows, device, 24)
        del encoder
    if training:
        captions = [s for _, s in rows]
        matcher = fit_matcher(visual_summary(grid), captions, state["vocab"])
        state["matcher"] = matcher.state_dict()
        state["gallery"] = sorted(set(" ".join(tokens(s)) for s in captions))
        write_checkpoint(state, args.checkpoint)
    else:
        predict(state, grid, ids, args.output)


if __name__ == "__main__":
    main()
