"""Read a second view of each image with the frozen V16-257 encoder."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v17"))
from prepare_features import encoder_digest, extract, new_encoder


class FlippedEncoder(torch.nn.Module):
    """Mirror the resized input pixels before DINOv3 computes any token."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.num_prefix_tokens = encoder.num_prefix_tokens

    def forward_features(self, pixels):
        # Per-channel normalization commutes with horizontal pixel reversal.
        return self.encoder.forward_features(pixels.flip(-1))


def _read_cache(path, count):
    # Consumers only read the backing array. On Windows copy-on-write mapping
    # reserves page-file space for the entire split even for read-only access.
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.dtype != np.float16 or values.shape != (count, 257, 768):
        raise ValueError(f"Unexpected flipped feature shape or dtype in {path}")
    return torch.from_numpy(values)


@torch.inference_mode()
def flipped_features(args, state, rows, split):
    """Return [images, 257, 768] FP16 CPU features in exactly the given row order."""
    if state["v16"]["grid"] != 16 or args.image_batch < 1 or not rows:
        raise ValueError("Expected V16-257, positive image batch size and at least one image")
    folder = Path(args.flip_dir)
    folder.mkdir(parents=True, exist_ok=True)
    # Image IDs and file sizes identify the ordered course images. Include the
    # device and image batch because backend kernels may differ numerically.
    identity = dict(format="horizontal-pixels-v1", encoder=encoder_digest(state["encoder_v15"]),
                    grid=16, size=384, dtype="float16", split=split, device=str(args.device),
                    image_batch=args.image_batch, torch_version=str(torch.__version__),
                    images=[(p.stem, p.stat().st_size, p.stat().st_mtime_ns) for p, _ in rows])
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = folder / f"flip-{digest}.npy"
    if path.exists():
        return _read_cache(path, len(rows))

    encoder = new_encoder()
    encoder.load_state_dict(state["encoder_v15"])
    flipped = FlippedEncoder(encoder).eval()
    device = torch.device(args.device)
    with NamedTemporaryFile(dir=folder, prefix="building-flip-", suffix=".npy", delete=False) as temp:
        partial = Path(temp.name)
    try:
        with partial.open("wb") as stream:
            # Stream a standard .npy file without reserving a writable mapping
            # for every image. Keep the upstream encoder's batch boundaries.
            header = dict(descr=np.dtype(np.float16).str, fortran_order=False, shape=(len(rows), 257, 768))
            np.lib.format.write_array_header_1_0(stream, header)
            for block in range(0, len(rows), 96):
                end = min(block + 96, len(rows))
                for start in range(block, end, args.image_batch):
                    inputs = rows[start:min(start + args.image_batch, end)]
                    with contextlib.redirect_stdout(io.StringIO()):
                        batch = extract(flipped, inputs, args, device, split, grid_size=16)
                    stream.write(memoryview(batch.numpy()).cast("B"))
                if block % 960 == 0 or end == len(rows):
                    print(f"{split} flipped view {end}/{len(rows)}", flush=True)
        # Publish only a completed, closed file. Concurrent writers of the
        # identical cache can safely keep whichever one finishes first.
        try:
            os.link(partial, path)
        except FileExistsError:
            pass
    finally:
        partial.unlink(missing_ok=True)
    return _read_cache(path, len(rows))
