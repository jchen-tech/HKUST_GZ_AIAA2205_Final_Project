"""Image-specific support for candidate content words, learned from Training captions.

The ridge regressor uses an unpenalized intercept and standardized features.
At inference the intercept cancels against the training word frequency, leaving
image-specific support. A candidate averages support for distinct content words.
Evidence is standardized within an image with an SD floor of 0.15 and clipped
to [-2, 2]. Use a fixed coefficient of 0.15 in V16's existing ranking score.
"""
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from keyword_captioning import content_words


RANK_WEIGHT = 0.15
MIN_DOCUMENTS = 12
RIDGE = 0.10


@torch.inference_mode()
def summarize(features):
    """Return CPU float32 CLS and mean-region vectors without copying a whole grid cache."""
    if features.ndim == 2 and features.shape[1] == 1536:
        return torch.as_tensor(features).detach().to(device="cpu", dtype=torch.float32)
    if features.ndim != 3 or features.shape[1] < 2 or features.shape[2] != 768:
        raise ValueError("Expected visual features [images, 1+regions, 768] or summaries [images, 1536]")
    result = torch.empty((len(features), 1536), dtype=torch.float32, device="cpu")
    for start in range(0, len(features), 32):
        block = torch.as_tensor(features[start:start + 32]).detach()
        end = start + len(block)
        result[start:end, :768].copy_(block[:, 0])
        result[start:end, 768:].copy_(block[:, 1:].mean(dim=1, dtype=torch.float32))
    return result


def unit_features(summaries):
    # Give CLS and the pooled regions equal weight before learning feature scales.
    return F.normalize(summaries.reshape(-1, 2, 768), dim=-1).reshape(-1, 1536)


@torch.inference_mode()
def fit(features, rows, vocab):
    """Fit on aligned Training (image, caption) rows. Returns a weights_only-compatible state."""
    if not len(rows) or len(features) != len(rows):
        raise ValueError("Training feature and caption counts must match and be nonzero")
    terms = [content_words(caption) for _, caption in rows]
    counts = Counter(word for words in terms for word in words)
    words = [word for word in vocab[4:] if counts[word] >= MIN_DOCUMENTS and counts[word] < len(rows)]
    if not words:
        raise ValueError("No supported training content words in the decoder vocabulary")
    lookup = {word: i for i, word in enumerate(words)}
    target = torch.zeros((len(rows), len(words)), dtype=torch.float32)
    for i, tokens in enumerate(terms):
        target[i, [lookup[token] for token in tokens if token in lookup]] = 1
    prior = target.mean(0)
    target.sub_(prior)
    x = unit_features(summarize(features))
    center = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min_(1e-4)
    x.sub_(center).div_(scale)
    gram = x.T @ x
    gram.diagonal().add_(len(rows) * RIDGE)
    weights = torch.cholesky_solve(x.T @ target, torch.linalg.cholesky(gram)).to(torch.float16)
    if not torch.isfinite(weights).all():
        raise ValueError("Nonfinite keyword weights")
    return dict(words=words, center=center, scale=scale, weight=weights,
                prior=prior, training_images=len(rows))


@torch.inference_mode()
def evidence(state, summaries, candidate_text_lists):
    """One bounded float32 evidence array per image, preserving candidate order."""
    if len(summaries) != len(candidate_text_lists):
        raise ValueError("Candidate groups must be aligned with image summaries")
    x = unit_features(summarize(summaries))
    x.sub_(state["center"]).div_(state["scale"])
    uplift = x @ state["weight"].float()
    prior = state["prior"]
    # Standardize frequency differences with a floor for poorly supported words.
    support = (uplift / (prior * (1 - prior)).sqrt().clamp_min(.1)).clamp(-2, 3).numpy()
    lookup = {word: i for i, word in enumerate(state["words"])}
    result = []
    for image, candidates in zip(support, candidate_text_lists, strict=True):
        if not candidates:
            raise ValueError("An image requires at least one caption candidate")
        scores = []
        for caption in candidates:
            words = sorted(content_words(caption))
            known = [lookup[word] for word in words if word in lookup]
            # Unseen / rare words contribute zero; repeating a word adds no extra support.
            scores.append(float(image[known].sum()) / max(1, len(words)))
        scores = np.asarray(scores, dtype=np.float32)
        result.append(np.clip((scores - scores.mean()) / max(float(scores.std()), .15), -2, 2))
    return result
