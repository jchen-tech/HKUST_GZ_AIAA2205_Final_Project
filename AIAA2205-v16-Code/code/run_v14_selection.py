"""Train a visual candidate selector on course data and evaluate ranking room."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from caption_models import EOS, PAD
from caption_reranker import CaptionRanker, caption_tokens, substitution_pool, write_predictions
from diagnose_candidates import score_candidates
from dino_captioner import load_checkpoint_encoder, samples, write_checkpoint
from fewshot_captioner import subset
from keyword_captioning import content_words
from run_v11_feedback import load_adapter
from run_v13_language import adapted_features, decoder_from
from score_validation import keyword_summary, paired_summary
from train_and_predict import atomic_write, device_for, encode_caption
from visual_feedback import COARSE_TOKENS


RECIPE = [(weight, agreement) for weight in (0, .15, .3, .6, 1.2, 2.4)
          for agreement in (0, .3, .6)]


def ranker_from(state, device):
    ranker = CaptionRanker(len(state["vocab"]), feature_dim=768, visual_tokens=COARSE_TOKENS)
    if "v14" in state:
        ranker.load_state_dict(state["v14"]["ranker"])
    return ranker.to(device)


def fit(args, state, rows, features, device, *, ranker=None):
    torch.manual_seed(2026)
    rng = torch.Generator().manual_seed(2026)
    ranker = (ranker_from(state, device) if ranker is None else ranker.to(device)).train()
    lookup = {word: i for i, word in enumerate(state["vocab"])}
    targets = torch.tensor([encode_caption(caption, lookup)[1:] for _, caption in rows])
    edits = substitution_pool(targets, state["vocab"])
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=0.00045, weight_decay=0.01)
    history = []
    for epoch in range(1, args.epochs + 1):
        total, steps = 0.0, 0
        for idx in torch.randperm(len(rows), generator=rng).split(args.batch):
            if len(idx) < 2:
                continue
            words = targets[idx]
            phrases = words.to(device)
            image = features[idx].to(device=device, dtype=torch.float32)
            global_features = F.normalize(image[:, 0], dim=1)
            similarity = global_features @ global_features.T
            different = (phrases[:, None] != phrases[None, :]).any(-1)
            hard = similarity.masked_fill(~different, -torch.inf).argmax(1)
            random = torch.arange(len(idx), device=device).roll(1)
            scored = ranker(image.repeat(3, 1, 1), torch.cat((phrases, phrases[hard], phrases[random])))
            good, near_score, rand_score = scored.chunk(3)
            near_valid = different.any(1)
            rand_valid = different.gather(1, random[:, None]).squeeze(1)
            loss = (F.softplus(near_score - good) * near_valid).sum() / near_valid.sum().clamp_min(1)
            loss += 0.5 * (F.softplus(rand_score - good) * rand_valid).sum() / rand_valid.sum().clamp_min(1)
            changed = []
            corrupt = words.clone()
            for i, source in enumerate(idx.tolist()):
                options = edits[source]
                if options:
                    pos, alternatives = options[torch.randint(len(options), (), generator=rng).item()]
                    corrupt[i, pos] = alternatives[torch.randint(len(alternatives), (), generator=rng).item()]
                    changed.append(i)
            if changed:
                edited = ranker(image[changed], corrupt[changed].to(device))
                loss += 0.5 * F.softplus(edited - good[changed]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ranker.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        if not steps or not math.isfinite(total):
            raise ValueError("Ranker training did not produce a finite loss")
        history.append(total / steps)
        print(f"Grounded ranker {epoch}/{args.epochs}: loss {history[-1]:.5f}", flush=True)
    return ranker.eval(), history


def agreement_scores(texts, scores):
    words = [content_words(text) for text in texts]
    weights = np.exp(scores - scores.max())
    overlap = np.zeros((len(texts), len(texts)))
    for i, first in enumerate(words):
        for j in range(i):
            second = words[j]
            overlap[i, j] = overlap[j, i] = 2 * len(first & second) / max(1, len(first) + len(second))
    return (overlap @ weights) / np.maximum(weights.sum() - weights, 1e-12)


@torch.inference_mode()
def collect(args, decoder, ranker, visual, vocab, device, *, width):
    if width <= 3:
        raise ValueError("Expanded beam width must exceed 3")
    rows = []
    for start in range(0, len(visual), args.decode_batch):
        image = visual[start:start + args.decode_batch].to(device=device, dtype=torch.float32)
        narrow = decoder.generate_candidates(image, width=3)
        wide = decoder.generate_candidates(image, width=width)
        pending = []
        owners, tokens = [], []
        for i in range(len(image)):
            candidates = {}
            for seq, score in zip(narrow[0][i] + wide[0][i], narrow[1][i] + wide[1][i], strict=True):
                seq = tuple(caption_tokens(seq))
                if not seq or seq == (EOS,) or not math.isfinite(score):
                    continue
                candidates[seq] = max(score, candidates.get(seq, -math.inf))
            if not candidates:
                raise ValueError("An image had no valid caption candidates")
            sentences = [" ".join(vocab[t] for t in seq if t != EOS) for seq in candidates]
            value = np.asarray(list(candidates.values()))
            pending.append((sentences, value))
            owners.extend([i] * len(candidates))
            tokens.extend(torch.tensor(seq) for seq in candidates)
        if ranker is None:
            scores = np.zeros(len(tokens))
        else:
            inputs = pad_sequence(tokens, batch_first=True, padding_value=PAD).to(device)
            scores = ranker(image[owners], inputs).cpu().numpy()
        offset = 0
        for sentences, value in pending:
            evidence = scores[offset:offset + len(value)]
            if not np.isfinite(evidence).all():
                raise ValueError("Ranker produced a nonfinite candidate score")
            evidence = (evidence - evidence.mean()) / max(float(evidence.std()), 0.1)
            agreement = agreement_scores(sentences, value)
            rows.append((sentences, value, evidence, agreement))
            offset += len(value)
        if start == 0 or start // args.decode_batch % 32 == 0 or len(rows) == len(visual):
            print(f"Candidate pool: {len(rows)}/{len(visual)}", flush=True)
    return rows


def choices(rows, weights):
    weight, agreement = weights
    return [int(np.argmax(beam + weight * image + agreement * consensus))
            for _, beam, image, consensus in rows]


def report_part(indices, labels, names, groups, scores, selections):
    references = [labels[i] for i in indices]
    report, values = {}, {}
    for name in names:
        result = selections[name]
        values[name] = np.array([scores[i][result[i]] for i in indices])
        captions = [groups[i][0][result[i]] for i in indices]
        report[name] = dict(minilm=float(values[name].mean()), keyword_overlap=keyword_summary(captions, references))
    paired = {f"{name}_vs_base": paired_summary(values[name], values["base"])
              for name in names if name != "base"}
    return dict(images=len(indices), systems=report, comparisons=paired)


def compare(args, state, decoder, ranker, visual, valid, device, history, training_images):
    groups = collect(args, decoder, ranker, visual, state["vocab"], device, width=args.width)
    texts = [row[0] for row in groups]
    labels = [caption for _, caption in valid]
    scores = score_candidates(args.data, labels, texts)
    base = [0] * len(valid)     # The narrow beam winner is inserted first.
    oracle = [int(np.argmax(row)) for row in scores]
    pool_top = choices(groups, (0, 0))
    full_idx = list(range(len(valid)))
    order = sorted(full_idx, key=lambda i: hashlib.sha256(
        ("aiaa-v5-20261116/" + valid[i][0].stem).encode()).digest())
    split = 1500 if len(valid) == 2500 else max(1, len(valid) * 3 // 5)
    development, confirmation = order[:split], order[split:]
    trials = []
    for weight in RECIPE:
        predictions = choices(groups, weight)
        mean_score = float(np.mean([scores[i][predictions[i]] for i in development]))
        trials.append((mean_score, weight, predictions))
    _, selected, reranked = max(trials, key=lambda trial: trial[0])
    selections = dict(base=base, pool_top=pool_top, reranked=reranked, oracle=oracle)
    report = dict(training_images=training_images, epochs=args.epochs, beam_width=args.width,
                  mean_distinct_candidates=float(np.mean([len(x) for x in texts])),
                  ranker_weight=selected[0], consensus_weight=selected[1], training_loss=history,
                  development_trials=[dict(minilm=s, ranker_weight=w[0], consensus_weight=w[1])
                                      for s, w, _ in trials],
                  full=report_part(full_idx, labels, selections, groups, scores, selections),
                  development=report_part(development, labels, selections, groups, scores, selections),
                  confirmation_subset=report_part(confirmation, labels, selections, groups, scores, selections))
    for name, indices in selections.items():
        if name != "oracle":
            write_predictions(args.run / f"validation_{name}.csv",
                              [(image.stem, groups[i][0][indices[i]]) for i, (image, _) in enumerate(valid)])
    def write_table(path):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", *selections])
            for i, (image, _) in enumerate(valid):
                writer.writerow([image.stem, *(scores[i][selected_ids[i]] for selected_ids in selections.values())])
    atomic_write(args.run / "validation_per_image.csv", write_table)
    weights = {name: tensor.detach().cpu() for name, tensor in ranker.state_dict().items()}
    write_checkpoint(dict(state, v14=dict(ranker=weights, width=args.width, weights=selected)),
                     args.run / "v14.pt")
    atomic_write(args.run / "scores.json", lambda path: path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"))
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "test"))
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--image-batch", type=int, default=12)
    parser.add_argument("--decode-batch", type=int, default=8)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    args = parser.parse_args()
    if args.width < 4 or args.batch < 2 or min(args.epochs, args.image_batch, args.decode_batch) < 1:
        parser.error("Use beam width >=4, training batch >=2, and positive epochs and inference batches")
    if args.train_limit is not None and not 2 <= args.train_limit <= 12000:
        parser.error("--train-limit must be between 2 and 12000")
    if args.validation_limit is not None and not 4 <= args.validation_limit <= 2500:
        parser.error("--validation-limit must be between 4 and 2500")
    if args.mode == "test" and (args.train_limit is not None or args.validation_limit is not None):
        parser.error("Test requires all official test images")
    torch.set_num_threads(4)
    device = device_for(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("v13", {}).get("arm") != "sft" or (args.mode == "test") != ("v14" in state):
        parser.error("Supply the V13 SFT checkpoint for comparison or a V14 checkpoint for test")
    encoder = load_checkpoint_encoder(state)
    adapter = load_adapter(state["v11"], device)
    decoder = decoder_from(state, device)
    if args.mode == "test":
        rows = samples(args.data, "Test")
        visual = adapted_features(args, encoder, adapter, rows, "Test", device, torch.float32)
        encoder.cpu()
        config = state["v14"]
        groups = collect(args, decoder, ranker_from(state, device).eval(), visual, state["vocab"],
                         device, width=config["width"])
        predictions = choices(groups, config["weights"])
        write_predictions(args.run / "test_predictions.csv",
                          [(image.stem, group[0][i]) for (image, _), group, i in zip(rows, groups, predictions, strict=True)])
        return

    train, valid = samples(args.data, "Training"), samples(args.data, "Validation")
    if args.train_limit is not None:
        train = [train[i] for i in subset(train, args.train_limit, 2026)]
    if args.validation_limit is not None:
        valid = [valid[i] for i in subset(valid, args.validation_limit, 2027)]
    visual = adapted_features(args, encoder, adapter, valid, "Validation", device, torch.float32)
    training = adapted_features(args, encoder, adapter, train, "Training", device, torch.float16)
    encoder.cpu()
    ranker, history = fit(args, state, train, training, device)
    del training
    compare(args, state, decoder, ranker, visual, valid, device, history, len(train))


if __name__ == "__main__":
    main()
