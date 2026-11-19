"""Rescore V17's existing captions by their likelihood on a second image view."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from caption_models import BOS, EOS, MAX_WORDS, PAD
from fast_decoder import CachedBeamDecoder


def _targets(text, lookup):
    words = text.split()
    if not 1 <= len(words) <= MAX_WORDS:
        raise ValueError(f'Invalid beam caption length: {len(words)}')
    if 'left' in words or 'right' in words:
        return []  # A reflection changes the meaning of these candidate descriptions.
    ids = [lookup[word] for word in words]
    # The beam generates at most MAX_WORDS tokens including EOS. A caption
    # with exactly that many content tokens exhausted the budget before EOS.
    return ids + ([EOS] if len(ids) < MAX_WORDS else [])


def _log_scores(model, visual_kv, targets):
    images, candidates, length = targets.shape
    # First all original images, then all flipped images. Both get the same
    # candidates and causal text positions, with padding only at the right.
    labels = targets.repeat(2, 1, 1).reshape(-1, length)
    prefix = torch.cat((torch.full_like(labels[:, :1], BOS), labels[:, :-1]), dim=1)
    pos = torch.arange(length, device=prefix.device)
    hidden = model.embedding(prefix) * math.sqrt(model.width) + model.position(pos)
    views = images * 2
    for layer, (key, value) in zip(model.layers, visual_kv, strict=True):
        text = layer.norm1(hidden)
        attended, _ = layer.self_attn(text, text, text, need_weights=False,
                                      attn_mask=model.causal_mask[:length, :length], is_causal=True)
        hidden = hidden + attended
        cross = layer.multihead_attn
        bias = cross.in_proj_bias[:model.width] if cross.in_proj_bias is not None else None
        query = F.linear(layer.norm2(hidden), cross.in_proj_weight[:model.width], bias)
        # Each independent (candidate, position) query for the same image
        # attends to one shared image K/V. They never attend to one another.
        query = query.reshape(views, candidates * length, cross.num_heads, cross.head_dim)
        output = F.scaled_dot_product_attention(query.transpose(1, 2).contiguous(), key, value)
        output = output.transpose(1, 2).reshape_as(hidden)
        hidden = hidden + cross.out_proj(output)
        hidden = hidden + layer.linear2(layer.activation(layer.linear1(layer.norm3(hidden))))
    logits = F.linear(model.norm(hidden), model.embedding.weight, model.output_bias)
    token_scores = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    present = labels.ne(PAD)
    lengths = present.sum(1)
    score = token_scores.masked_fill(~present, 0).sum(1) / ((5 + lengths) / 6).pow(.7)
    return score.reshape(2, images, candidates)


@torch.inference_mode()
def view_deltas(model, original, flipped, groups, vocab, device):
    """Return flipped minus original teacher-forced log scores in beam order.

    Use ``beam_score + .5 * delta`` to average the log evidence of the two
    views while preserving the exact V17 beam scores at zero delta. Both
    feature arrays must follow the candidate groups' image order.
    """
    if model.training or any(not layer.norm_first for layer in model.layers):
        raise ValueError('Expected evaluation-mode pre-norm V17 decoder')
    if len(groups) != len(original) or original.shape != flipped.shape:
        raise ValueError('Both image views and candidate groups must align')
    lookup = {word: i for i, word in enumerate(vocab)}
    result = [np.zeros(len(group[0]), dtype=np.float32) for group in groups]
    dtype = model.embedding.weight.dtype
    for start in range(0, len(groups), 8):
        stop = min(start + 8, len(groups))
        targets = [[_targets(text, lookup) for text in group[0]] for group in groups[start:stop]]
        if any(not row for row in targets):
            raise ValueError('An image has no candidate captions')
        visual = torch.cat([torch.as_tensor(view[start:stop]).to(device=device, dtype=dtype)
                            for view in (original, flipped)])
        memory = model.memory(visual)
        projected = [CachedBeamDecoder._visual_kv(layer, memory) for layer in model.layers]
        for offset in range(0, max(map(len, targets)), 12):
            rows = [row[offset:offset + 12] for row in targets]
            length = max((len(seq) for row in rows for seq in row), default=0)
            if not length:
                continue
            # Dummy candidates and direction-dependent captions consist of PAD.
            batch = np.full((len(rows), max(map(len, rows)), length), PAD, dtype=np.int64)
            for owner, row in enumerate(rows):
                for j, seq in enumerate(row):
                    batch[owner, j, :len(seq)] = seq
            scores = _log_scores(model, projected, torch.from_numpy(batch).to(device))
            delta = (scores[1] - scores[0]).float().cpu().numpy()
            if not np.isfinite(delta).all():
                raise ValueError('Non-finite view likelihood difference')
            for owner, row in enumerate(rows):
                result[start + owner][offset:offset + len(row)] = delta[owner, :len(row)]
    return result
