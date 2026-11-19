"""Compare fixed V18 inference recipes and run the selected checkpoint."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'experiments' / 'v17'), str(ROOT)]
from prepare_features import prepare, sha
from caption_reranker import CaptionRanker, write_predictions
from fast_decoder import CachedBeamDecoder
from keyword_prior import RANK_WEIGHT, evidence, summarize
from experiments.v17.run import BeamPool, keyword_choices
from run_v14_selection import collect
from run_v16_relational import decoder_from
from train_and_predict import atomic_write
from multiview import flipped_features
from view_score import view_deltas


BASE = '2ba9c1ec3c2d77e7512e06edf66a2c965d187e78177223aae48d090095723e58'
RECIPES = ('v17', 'lean', 'view', 'grounded', 'fused')


class SingleWidth:
    """Give the V16 collector one width-24 pool through its two callbacks."""
    def __init__(self, model):
        self.decoder = CachedBeamDecoder(model)

    def generate_candidates(self, image, width):
        if width == 3:
            return self.decoder.decode_many(image, (24,))[24]
        if width != 12:
            raise ValueError('Expected the second collector callback')
        return ([[] for _ in image], [[] for _ in image])


def aligned_mean(original, flipped):
    if original.shape != flipped.shape or original.shape[1:] != (257, 768):
        raise ValueError('Expected paired CLS and 16x16 patch features')
    regions = flipped[:, 1:].reshape(-1, 16, 16, 768).flip(2).flatten(1, 2)
    aligned = torch.cat((flipped[:, :1], regions), dim=1)
    return ((original.float() + aligned.float()) * .5).to(original.dtype)


def caption_rows(groups, indices):
    return [group[0][i] for group, i in zip(groups, indices, strict=True)]


def word_evidence(head, visual, groups):
    return evidence(head, summarize(visual).half().float(), [group[0] for group in groups])


@torch.inference_mode()
def predict(args, state, visual, flip, systems):
    device = torch.device(args.device)
    model = decoder_from(state, device)
    ranker = CaptionRanker(len(state['vocab']), feature_dim=768, visual_tokens=257).to(device).eval()
    ranker.load_state_dict(state['v14']['ranker'])
    head, weights = state['v17']['keyword_head'], state['v14']['weights']
    captions, times = {}, {}

    def pools(features, lean=False):
        decoder = SingleWidth(model) if lean else BeamPool(model, wide=True)
        return collect(args, decoder, ranker, features, state['vocab'], device, width=12)

    if 'lean' in systems:
        start = time.perf_counter()
        groups = pools(visual, lean=True)
        captions['lean'] = caption_rows(groups, keyword_choices(head, visual, groups, weights))
        times['lean'] = time.perf_counter() - start

    original_systems = set(systems) & {'v17', 'view', 'grounded'}
    if original_systems:
        start = time.perf_counter()
        groups = pools(visual)
        words = word_evidence(head, visual, groups)
        base = [beam + weights[0] * rank + weights[1] * consensus + RANK_WEIGHT * kw
                for (_, beam, rank, consensus), kw in zip(groups, words, strict=True)]
        if 'v17' in original_systems:
            captions['v17'] = caption_rows(groups, [int(np.argmax(row)) for row in base])
            times['v17'] = time.perf_counter() - start
        if original_systems & {'view', 'grounded'}:
            deltas = view_deltas(model, visual, flip, groups, state['vocab'], device)
            scores = [s + .5 * delta for s, delta in zip(base, deltas, strict=True)]
            if 'view' in original_systems:
                captions['view'] = caption_rows(groups, [int(np.argmax(row)) for row in scores])
                times['view'] = time.perf_counter() - start
            if 'grounded' in original_systems:
                other = word_evidence(head, flip, groups)
                best = []
                for group, scores_i, original_kw, flipped_kw in zip(groups, scores, words, other, strict=True):
                    unchanged_direction = np.array([not {'left', 'right'}.intersection(text.split())
                                                    for text in group[0]])
                    extra = .5 * RANK_WEIGHT * (flipped_kw - original_kw) * unchanged_direction
                    best.append(int(np.argmax(scores_i + extra)))
                captions['grounded'] = caption_rows(groups, best)
                times['grounded'] = time.perf_counter() - start

    if 'fused' in systems:
        start = time.perf_counter()
        captions['fused'] = []
        # Use complete decode batches so splitting the mmap into windows does not
        # change the backend's batch shape between comparison and deployment.
        chunk = args.decode_batch * 8
        for offset in range(0, len(visual), chunk):
            fused = aligned_mean(visual[offset:offset + chunk], flip[offset:offset + chunk])
            with contextlib.redirect_stdout(io.StringIO()):
                groups = pools(fused)
            captions['fused'].extend(caption_rows(groups, keyword_choices(head, fused, groups, weights)))
        times['fused'] = time.perf_counter() - start
    return captions, times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('validation', 'test', 'verify'))
    p.add_argument('--checkpoint', type=Path, default=Path('model/final_model.pt'))
    p.add_argument('--data', type=Path, default=Path('AIAA2205Project'))
    p.add_argument('--feature-dir', type=Path, default=Path('runs/v17-features'))
    p.add_argument('--flip-dir', type=Path, default=Path('runs/v18-features'))
    p.add_argument('--run', type=Path, default=Path('runs/v18'))
    p.add_argument('--device', choices=('cpu','cuda','mps'), default='cuda')
    p.add_argument('--image-batch', type=int, default=12)
    p.add_argument('--decode-batch', type=int, default=8)
    args = p.parse_args()
    args.readonly_cache = True
    if min(args.decode_batch, args.image_batch) < 1:
        p.error('Batch sizes must be positive')
    torch.set_num_threads(3)
    digest = sha(args.checkpoint)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if state['v17']['system'] != 'keywords' or state['v16']['grid'] != 16:
        p.error('Expected the released V17 architecture')
    if args.mode == 'validation':
        if digest != BASE:
            p.error('Validate using the released V17 checkpoint')
        systems = RECIPES
    else:
        cfg = state.get('v18', {})
        if cfg.get('system') not in RECIPES or cfg.get('base_sha256') != BASE:
            p.error('Verify and test require a finalized V18 checkpoint')
        systems = (cfg['system'],)
    split = 'Test' if args.mode == 'test' else 'Validation'
    start = time.perf_counter()
    visual, rows = prepare(args, state, split)
    original_feature_time = time.perf_counter() - start
    flip = (flipped_features(args, state, rows, split)
            if set(systems) & {'view','grounded','fused'} else None)
    feature_time = time.perf_counter() - start
    captions, times = predict(args, state, visual, flip, systems)
    hashes = {}
    for name, texts in captions.items():
        if len(texts) != len(rows) or any(not t.strip() for t in texts):
            raise ValueError('Incomplete prediction coverage')
        out = args.run / (f'validation_{name}.csv' if split == 'Validation' else 'test_predictions.csv')
        write_predictions(out, [(path.stem, text) for (path,_), text in zip(rows, texts, strict=True)])
        hashes[name] = sha(out)
    if args.mode == 'verify' and hashes[systems[0]] != state['v18']['validation_sha256']:
        raise ValueError('Reconstruction changed validation predictions')
    if args.mode == 'validation' and hashes['v17'] != state['v17']['validation_sha256']:
        raise ValueError('V17 predictions differ from the released baseline')
    manifest = dict(sha256=hashes, seconds=times, feature_preparation_seconds=feature_time,
                    original_features_seconds=original_feature_time,
                    second_view_features_seconds=feature_time - original_feature_time,
                    checkpoint_sha256=digest, rows=len(rows), device=args.device,
                    image_batch=args.image_batch, decode_batch=args.decode_batch)
    atomic_write(args.run / f'{args.mode}_manifest.json', lambda path: path.write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8'))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
