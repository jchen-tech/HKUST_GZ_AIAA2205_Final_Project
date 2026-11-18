"""Extract frozen DINO features at either resolution used by adaptive captioning."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


COARSE_SIZE = 336
DETAIL_SIZE = 546
POOL_SIDE = 3


def _read_rgb(path, image_size):
    with Image.open(path) as image:
        return np.asarray(
            image.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
        )


@torch.inference_mode()
def extract_features(encoder, rows, device, batch_size, image_size, *, output_grid=None, detail_grid=None):
    """Return global/pooled tokens, with optional finer regions from the same pass."""
    patch_size = encoder.config.patch_size
    pool_span = patch_size * POOL_SIDE if output_grid is None else patch_size
    if image_size < pool_span or image_size % pool_span:
        raise ValueError(f"Image size must be a positive multiple of {pool_span}")
    if batch_size < 1:
        raise ValueError("Image batch size must be positive")

    device = torch.device(device)
    patch_side = image_size // patch_size
    region_side = patch_side // POOL_SIDE if output_grid is None else output_grid
    if not 1 <= region_side <= patch_side:
        raise ValueError("Output grid must fit in the encoder patch grid")
    if detail_grid is not None and (not region_side < detail_grid <= patch_side or patch_side % detail_grid):
        raise ValueError("Detail grid must be denser and divide the encoder patch grid")
    width = encoder.config.hidden_size
    output = torch.empty((len(rows), 1 + region_side**2 + (detail_grid or 0)**2, width), dtype=torch.float16)
    if not rows:
        return output

    encoder.eval()
    overlap = None
    if patch_side % region_side:
        # Pool each equal-area region using its actual overlap with each patch.
        # Integer boundary coordinates avoid roundoff at exact patch edges.
        regions = torch.arange(region_side, device=device)[:, None] * patch_side
        patches = torch.arange(patch_side, device=device)[None, :] * region_side
        overlap = ((regions + patch_side).minimum(patches + region_side)
                   - regions.maximum(patches)).clamp_min(0).float() / patch_side
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    read = partial(_read_rgb, image_size=image_size)
    with ThreadPoolExecutor(max_workers=min(batch_size, 4)) as pool:
        for start in range(0, len(rows), batch_size):
            paths = [path for path, _ in rows[start:start + batch_size]]
            rgb = torch.from_numpy(np.stack(list(pool.map(read, paths)))).to(device)
            pixels = (rgb.permute(0, 3, 1, 2).float().div_(255) - mean) / std
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                tokens = encoder(pixels).last_hidden_state
            grid = tokens[:, 1:].transpose(1, 2).reshape(len(paths), width, patch_side, patch_side)
            grid = grid.float()
            if overlap is None:
                pooled = F.avg_pool2d(grid, patch_side // region_side)
            else:
                pooled = overlap @ grid @ overlap.T
            regions = pooled.flatten(2).transpose(1, 2)
            parts = [tokens[:, :1], regions]
            if detail_grid is not None:
                detail = F.avg_pool2d(grid, patch_side // detail_grid)
                parts.append(detail.flatten(2).transpose(1, 2))
            output[start:start + len(paths)] = torch.cat(parts, dim=1).half().cpu()
    return output
