"""Extract the official V16-257 representation in bounded-memory blocks."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'vendor'), str(HERE.parents[1] / 'AIAA2205-v16-Code' / 'code')]
import numpy as np
import torch
from dino_captioner import encoder_digest, samples
from run_v15_dinov3 import extract, new_encoder


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def row_list(root, split):
    if split == 'Training':
        return samples(root, split)
    rows = [(path, '') for path in sorted((root / split).glob('*.jpg'))]
    expected = {'Test': 2625, 'Validation': 2500}[split]
    if len(rows) != expected or len({path.stem for path, _ in rows}) != expected:
        raise ValueError('Incomplete split')
    return rows


def prepare(args, state, split):
    rows = row_list(args.data, split)
    folder = args.feature_dir
    folder.mkdir(parents=True, exist_ok=True)
    path, meta = folder / f'{split}.npy', folder / f'{split}.json'
    summaries_only = split == 'Training'
    shape = (len(rows), 1536) if summaries_only else (len(rows), 257, 768)
    ident = dict(ids=[p.stem for p, _ in rows], encoder=encoder_digest(state['encoder_v15']), grid=16,
                 format='cls+mean' if summaries_only else 'all', size=384, image_batch=args.image_batch)
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == ident:
        values = np.load(path, mmap_mode='r' if getattr(args, 'readonly_cache', False) else 'c')
        if values.shape == shape and values.dtype == np.float16:
            return torch.from_numpy(values), rows
    model = new_encoder()
    model.load_state_dict(state['encoder_v15'])
    tmp = path.with_suffix('.partial.npy')
    values = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=shape)
    for start in range(0, len(rows), 96):
        with contextlib.redirect_stdout(io.StringIO()):
            block = extract(model, rows[start:start + 96], args, torch.device(args.device), split, grid_size=16)
        if summaries_only:
            block = torch.cat([block[:, 0].float(), block[:, 1:].float().mean(1)], 1).half()
        end = start + len(block)
        values[start:end] = block.numpy()
        if start % 960 == 0 or end == len(rows):
            print(f'{split} {end}/{len(rows)}', flush=True)
    values.flush()
    del values
    meta.unlink(missing_ok=True)
    tmp.replace(path)
    meta.write_text(json.dumps(ident))
    mode = 'r' if getattr(args, 'readonly_cache', False) else 'c'
    return torch.from_numpy(np.load(path, mmap_mode=mode)), rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--data', default=Path('AIAA2205Project'), type=Path)
    p.add_argument('--feature-dir', default=Path('runs/v17-features'), type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--image-batch', default=12, type=int)
    args = p.parse_args()
    torch.set_num_threads(3)
    state = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    if state['v16']['grid'] != 16:
        raise ValueError('Expected V16-257 checkpoint')
    for split in ('Validation', 'Training'):
        prepare(args, state, split)
