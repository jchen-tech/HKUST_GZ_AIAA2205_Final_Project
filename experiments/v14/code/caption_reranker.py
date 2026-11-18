"""Train a course-only image/text ranker and apply it to DINO caption candidates."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from caption_models import BOS, EOS, MAX_WORDS, PAD, UNK
from dino_captioner import build_decoder, cached_features, load_checkpoint_encoder, samples, write_checkpoint
from keyword_captioning import STOPWORDS
from train_and_predict import atomic_write, device_for, encode_caption


class CaptionRanker(nn.Module):
    """Score a complete word sequence against the unchanged DINO tokens."""

    def __init__(self, vocab_size, *, feature_dim=384, visual_tokens=17):
        super().__init__()
        size = 128
        self.words = nn.Embedding(vocab_size, size, padding_idx=PAD)
        self.word_positions = nn.Parameter(torch.empty(MAX_WORDS + 1, size))
        self.image_positions = nn.Parameter(torch.empty(visual_tokens, size))
        nn.init.normal_(self.word_positions, std=0.02)
        nn.init.normal_(self.image_positions, std=0.02)
        layer = nn.TransformerEncoderLayer(size, 4, dim_feedforward=256, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.text = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.visual = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, size))
        self.cross = nn.MultiheadAttention(size, 4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(size)
        self.score = nn.Sequential(nn.Linear(3 * size, size), nn.GELU(),
                                   nn.Dropout(0.1), nn.Linear(size, 1))

    def forward(self, visual, words):
        mask = words.ne(PAD)
        tokens = self.words(words) + self.word_positions[:words.shape[1]]
        tokens = self.norm(self.text(tokens, src_key_padding_mask=~mask))
        regions = self.visual(visual) + self.image_positions
        attended, _ = self.cross(tokens, regions, regions, need_weights=False)
        pair = torch.cat((tokens, attended, tokens * attended), dim=-1)
        scores = self.score(pair).squeeze(-1)
        return (scores * mask).sum(1) / mask.sum(1).clamp_min(1)


def substitution_pool(targets, vocab):
    """Collect words that appear in the same local context in the training captions."""
    # Keep prepositions, colors, counts and content words. Exclude determiners and
    # other frequent function words whose swaps seldom change a visual fact.
    relations = {"in", "on", "at", "by", "with", "from", "to", "before", "after"}
    eligible = {i for i, word in enumerate(vocab)
                if i > UNK and (word not in STOPWORDS or word in relations)}
    contexts = defaultdict(set)
    rows = targets.tolist()
    for row in rows:
        for left, word, right in zip(row, row[1:], row[2:]):
            if word in eligible and UNK not in (left, right):
                contexts[left, right].add(word)
    choices = []
    for row in rows:
        present = set(row)
        edits = []
        for position, (left, word, right) in enumerate(zip(row, row[1:], row[2:]), 1):
            if word in eligible:
                replacements = sorted(contexts.get((left, right), set()) - present)
                if replacements:
                    edits.append((position, replacements))
        choices.append(edits)
    return choices


def reversal_pool(targets, vocab):
    """Find simple asymmetric clauses where swapping roles preserves the words."""
    determiners = {"a", "an", "the"}
    predicates = tuple(tuple(form.split()) for form in (
        "is on", "is under", "is above", "is behind", "is in front of",
        "is sitting on", "is standing on", "is standing behind", "is standing in front of",
        "holds", "carries", "rides", "wears", "pulls", "pushes", "feeds", "chases",
        "is holding", "is carrying", "is riding", "is wearing", "is pulling",
        "is pushing", "is feeding", "is chasing",
    ))

    def role_word(token):
        return token > UNK and vocab[token] not in STOPWORDS

    choices = []
    for row in targets.tolist():
        words = [vocab[token] for token in row]
        reversal = None
        if words[0] in determiners:
            for subject_end in range(2, 5):
                if not role_word(row[subject_end - 1]):
                    break
                for predicate in predicates:
                    object_start = subject_end + len(predicate)
                    if tuple(words[subject_end:object_start]) != predicate or words[object_start] not in determiners:
                        continue
                    object_end = object_start + 1
                    while object_end <= object_start + 3 and role_word(row[object_end]):
                        object_end += 1
                    if (object_end > object_start + 1
                            and (row[object_end] == EOS or words[object_end] in STOPWORDS)
                            and row[object_end - 1] != row[subject_end - 1]):
                        reversal = (subject_end, object_start, object_end)
                        break
                if reversal is not None:
                    break
        choices.append(reversal)
    return choices


def split_features(args, encoder, device, rows, split):
    cache = args.feature_dir / f"{split}.pt" if args.feature_dir is not None else None
    visual = cached_features(encoder.to(device), rows, device, args.image_batch, cache)
    encoder.cpu()
    return visual


def train_ranker(args, state, encoder, device):
    rows = samples(args.data, "Training")
    visual = split_features(args, encoder, device, rows, "Training")
    lookup = {word: index for index, word in enumerate(state["vocab"])}
    # Remove BOS so the ranker sees the same tokens in training and generation.
    targets = torch.tensor([encode_caption(text, lookup)[1:] for _, text in rows])
    edits = substitution_pool(targets, state["vocab"])
    reversals = reversal_pool(targets, state["vocab"])
    ranker = CaptionRanker(len(lookup)).to(device)
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=0.0004, weight_decay=0.01)
    print(f"Training captions: {len(rows)}; captions with local substitutions: "
          f"{sum(bool(options) for options in edits)}; captions with role reversals: "
          f"{sum(position is not None for position in reversals)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        ranker.train()
        generator = torch.Generator().manual_seed(2026 + epoch)
        order = torch.randperm(len(rows), generator=generator)
        total = torch.zeros((), device=device)
        steps = 0
        for idx in order.split(args.batch_size):
            if len(idx) < 2:
                continue
            words = targets[idx]
            image = visual[idx].to(device).float()
            words_device = words.to(device)
            positive = ranker(image, words_device)
            # Match a real caption to a different image, so grammar alone cannot
            # solve the ranking task. Mask repeated descriptions as false negatives.
            other = words.roll(1, 0)
            mismatch = (words != other).any(1).to(device)
            negative = ranker(image, other.to(device))
            loss = (F.softplus(negative - positive) * mismatch).sum() / mismatch.sum().clamp_min(1)

            corrupt = words.clone()
            changed = []
            for i, source in enumerate(idx.tolist()):
                options = edits[source]
                reversal = reversals[source]
                if reversal is not None and (not options or torch.rand((), generator=generator) < 0.5):
                    subject_end, object_start, object_end = reversal
                    corrupt[i, :object_end] = torch.cat((words[i, object_start:object_end],
                                                        words[i, subject_end:object_start],
                                                        words[i, :subject_end]))
                    changed.append(i)
                elif options:
                    position, replacement = options[torch.randint(len(options), (), generator=generator).item()]
                    corrupt[i, position] = replacement[
                        torch.randint(len(replacement), (), generator=generator).item()]
                    changed.append(i)
            if changed:
                corrupted_scores = ranker(image[changed], corrupt[changed].to(device))
                loss = loss + F.softplus(corrupted_scores - positive[changed]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(ranker.parameters(), 1.0)
            optimizer.step()
            total += loss.detach()
            steps += 1
        print(f"Ranker epoch {epoch}/{args.epochs} · pair loss {total.item() / steps:.4f}", flush=True)
        combined = dict(state, reranker=ranker.state_dict(),
                        rerank_config={"width": args.width, "weight": args.weight, "epoch": epoch})
        write_checkpoint(combined, args.run / "latest.pt")


def caption_tokens(sequence):
    """Keep the first EOS and discard beam padding after it."""
    return sequence[:sequence.index(EOS) + 1] if EOS in sequence else sequence


def write_predictions(path, rows):
    def write(destination):
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", "description"])
            writer.writerows(rows)
    atomic_write(path, write)


@torch.inference_mode()
def rank_batch(generator, ranker, visual, width, weight):
    sequences, base_scores = generator.generate_candidates(visual, width=width)
    owners, candidates, scores = [], [], []
    groups = []
    for owner, (options, values) in enumerate(zip(sequences, base_scores, strict=True)):
        start = len(candidates)
        seen = set()
        for sequence, score in zip(options, values, strict=True):
            tokens = tuple(caption_tokens(sequence))
            if not tokens or tokens == (EOS,) or not math.isfinite(score) or tokens in seen:
                continue
            seen.add(tokens)
            candidates.append(tokens)
            owners.append(owner)
            scores.append(score)
        if start == len(candidates):
            raise ValueError("Decoder produced no valid caption candidates")
        groups.append(range(start, len(candidates)))

    words = pad_sequence([torch.tensor(seq) for seq in candidates], batch_first=True,
                         padding_value=PAD).to(visual.device)
    compatibility = ranker(visual[owners], words).tolist()
    if not all(math.isfinite(score) for score in compatibility):
        raise ValueError("Ranker produced a non-finite score")
    before = [candidates[max(group, key=scores.__getitem__)] for group in groups]
    after = [candidates[max(group, key=lambda i: scores[i] + weight * compatibility[i])]
             for group in groups]
    return before, after


def infer(args, state, encoder, device):
    split = args.mode.title()
    rows = samples(args.data, split)
    visual = split_features(args, encoder, device, rows, split)
    generator = build_decoder(state).to(device).eval()
    vocab = state["vocab"]
    ranker = CaptionRanker(len(vocab)).to(device).eval()
    ranker.load_state_dict(state["reranker"])
    config = state["rerank_config"]
    weight = config["weight"] if args.weight is None else args.weight
    baseline, ranked = [], []

    def description(seq):
        return " ".join(vocab[index] for index in seq if index not in (EOS, PAD, BOS, UNK))

    for start in range(0, len(rows), 16):
        batch = visual[start:start + 16].to(device).float()
        before, after = rank_batch(generator, ranker, batch, config["width"], weight)
        for (path, _), plain, preferred in zip(rows[start:start + 16], before, after, strict=True):
            baseline.append((path.stem, description(plain)))
            ranked.append((path.stem, description(preferred)))
    if args.mode == "validation":
        write_predictions(args.run / "validation_base_candidates.csv", baseline)
        print(f"Reranking changed {sum(a != b for a, b in zip(baseline, ranked, strict=True))}"
              f"/{len(rows)} validation captions", flush=True)
        if args.weight is not None and weight != config["weight"]:
            selected = dict(state, rerank_config=dict(config, weight=weight))
            write_checkpoint(selected, args.run / "selected.pt")
    write_predictions(args.run / f"{args.mode}_predictions.csv", ranked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "validation", "test"))
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--image-batch", type=int, default=24)
    parser.add_argument("--feature-dir", type=Path, help="Reuse or write frozen DINO features")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--width", type=int, default=8, help="Candidate count saved during training")
    parser.add_argument("--weight", type=float, help="Ranker weight (training default 0.25); validation saves overrides")
    args = parser.parse_args()
    if args.image_batch < 1 or args.batch_size < 2 or args.epochs < 1:
        parser.error("Use positive epochs and image batch size, and a training batch size of at least 2")
    if args.width < 2 or (args.weight is not None and not 0 <= args.weight <= 2):
        parser.error("Use a candidate width of at least 2 and a weight between 0 and 2")
    if args.mode == "test" and args.weight is not None:
        parser.error("Test inference uses the weight saved in the selected checkpoint")
    device = device_for(args.device)
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "encoder" not in state:
        parser.error("Supply a full generator checkpoint with the frozen DINO encoder")
    if args.mode == "train":
        if args.weight is None:
            args.weight = 0.25
        if "reranker" in state or (args.run / "latest.pt").exists():
            parser.error("Train with a generator-only checkpoint and a fresh run directory")
        if args.width > len(state["vocab"]) - 4:
            parser.error("Candidate width exceeds the usable vocabulary")
    elif "reranker" not in state:
        parser.error("Supply the combined checkpoint produced by ranker training")
    encoder = load_checkpoint_encoder(state)
    if args.mode == "train":
        train_ranker(args, state, encoder, device)
    else:
        infer(args, state, encoder, device)


if __name__ == "__main__":
    main()
