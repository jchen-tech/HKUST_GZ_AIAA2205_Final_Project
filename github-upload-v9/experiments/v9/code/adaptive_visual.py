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
def extract_features(encoder, rows, device, batch_size, image_size):
    """Return one global token and each pooled region in row order, as CPU FP16."""
    patch_size = encoder.config.patch_size
    pool_span = patch_size * POOL_SIDE
    if image_size < pool_span or image_size % pool_span:
        raise ValueError(f"Image size must be a positive multiple of {pool_span}")
    if batch_size < 1:
        raise ValueError("Image batch size must be positive")

    device = torch.device(device)
    patch_side = image_size // patch_size
    region_side = patch_side // POOL_SIDE
    width = encoder.config.hidden_size
    output = torch.empty((len(rows), 1 + region_side**2, width), dtype=torch.float16)
    if not rows:
        return output

    encoder.eval()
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
            regions = F.avg_pool2d(grid.float(), POOL_SIDE).flatten(2).transpose(1, 2)
            output[start:start + len(paths)] = torch.cat((tokens[:, :1], regions), dim=1).half().cpu()
    return output
