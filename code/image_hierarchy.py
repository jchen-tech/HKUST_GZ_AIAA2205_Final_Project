"""Two-level cosine clustering and routing for spatial CNN features."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CHANNELS = 512
# S1 should form broad visual families; S2 remains selective inside each family.
# The previous 0.85/0.85 setting routed only 22.68% of validation images to S1
# and produced almost one S2 child per S1 parent.
DEFAULT_THRESHOLDS = (0.75, 0.85)
MIN_S1_IMAGES = 8
MIN_S2_IMAGES = 4


def descriptors(features):
    """Pool over image regions while preserving the CNN channel order."""
    features = features.float()
    mean = features.mean(dim=1)
    deviation = (features - mean.unsqueeze(1)).square().mean(dim=1).sqrt()
    coarse = F.normalize(mean, dim=1)
    detail = F.normalize(deviation, dim=1)
    fine = F.normalize(torch.cat((coarse, detail), dim=1), dim=1)
    return coarse, fine


def assign_to_prototypes(vectors, centers, threshold, stopped):
    assignments = np.zeros(len(vectors), dtype=np.int64)
    if len(centers) == 0:
        return assignments
    for start in range(0, len(vectors), 256):
        if stopped():
            return None
        scores = vectors[start:start + 256] @ centers.T
        indices = scores.argmax(axis=1)
        best = scores[np.arange(len(scores)), indices]
        assignments[start:start + len(scores)] = np.where(best >= threshold, indices + 1, 0)
    return assignments


def cluster(vectors, threshold, min_images, stopped, progress):
    """Create a prototype when the closest one falls below the threshold."""
    centers = np.empty_like(vectors)
    sums = np.zeros_like(vectors)
    counts = np.zeros(len(vectors), dtype=np.int64)
    num_centers = 0
    order = np.random.default_rng(2026).permutation(len(vectors))
    for processed, index in enumerate(order, 1):
        if stopped():
            return None
        row = vectors[index]
        group = num_centers
        if num_centers:
            scores = centers[:num_centers] @ row
            best = int(scores.argmax())
            if scores[best] >= threshold:
                group = best
        if group == num_centers:
            num_centers += 1
        counts[group] += 1
        sums[group] += row
        norm = np.linalg.norm(sums[group])
        centers[group] = sums[group] / max(norm, 1e-12)
        if processed % 128 == 0 or processed == len(vectors):
            progress(processed)

    retained = centers[:num_centers][counts[:num_centers] >= min_images]
    assignments = assign_to_prototypes(vectors, retained, threshold, stopped)
    if assignments is None:
        return None
    support = np.bincount(assignments, minlength=len(retained) + 1)[1:]
    keep = support >= min_images
    if not keep.all():
        retained = retained[keep]
        assignments = assign_to_prototypes(vectors, retained, threshold, stopped)
        if assignments is None:
            return None
    return retained, assignments


class ImageHierarchy(nn.Module):
    def __init__(self, s1_count=0, s2_count=0, thresholds=DEFAULT_THRESHOLDS):
        super().__init__()
        # Index 0 is the fallback and contributes a zero vocabulary hint.
        self.register_buffer("s1", torch.zeros(s1_count + 1, CHANNELS))
        self.register_buffer("s2", torch.zeros(s2_count + 1, 2 * CHANNELS))
        self.register_buffer("s2_parents", torch.zeros(s2_count, dtype=torch.long))
        self.register_buffer("thresholds", torch.tensor(thresholds, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, features, stopped, progress):
        """Fit both levels from frozen training image features."""
        first, second = [], []
        for batch in features.split(256):
            if stopped():
                return False
            coarse, fine = descriptors(batch)
            first.append(coarse)
            second.append(fine)
        first = torch.cat(first).cpu().numpy()
        second = torch.cat(second).cpu().numpy()
        theta1, theta2 = self.thresholds.cpu().tolist()
        total = 2 * len(first)
        coarse = cluster(first, theta1, MIN_S1_IMAGES, stopped, lambda done: progress(done, total))
        if coarse is None:
            return False
        s1, assignments = coarse

        fine_centers = [np.zeros((1, 2 * CHANNELS), dtype=np.float32)]
        parents = []
        completed = len(first) + int(np.count_nonzero(assignments == 0))
        for parent in range(1, len(s1) + 1):
            if stopped():
                return False
            group = second[assignments == parent]
            fine = cluster(group, theta2, MIN_S2_IMAGES, stopped,
                           lambda done: progress(completed + done, total))
            if fine is None:
                return False
            centers, _ = fine
            fine_centers.append(centers)
            parents.extend([parent] * len(centers))
            completed += len(group)

        if stopped():
            return False
        device = self.thresholds.device
        self.s1 = F.pad(torch.from_numpy(s1), (0, 0, 1, 0)).to(device)
        self.s2 = torch.from_numpy(np.concatenate(fine_centers)).to(device)
        self.s2_parents = torch.tensor(parents, dtype=torch.long, device=device)
        self.fitted.fill_(True)
        progress(total, total)
        return True

    @torch.no_grad()
    def route_with_scores(self, features):
        """Return fixed S1/S2 IDs and their best cosine scores."""
        fallback = torch.zeros(len(features), device=features.device, dtype=torch.long)
        no_score = torch.zeros(len(features), device=features.device, dtype=self.thresholds.dtype)
        if len(self.s1) == 1:
            return fallback, fallback, no_score, no_score

        coarse, fine = descriptors(features)
        s1_scores, ids = (coarse @ self.s1[1:].T).max(dim=1)
        parent = torch.where(s1_scores >= self.thresholds[0], ids + 1, 0)
        if len(self.s2) == 1:
            return parent, fallback, s1_scores, no_score

        scores = fine @ self.s2[1:].T
        scores = scores.masked_fill(parent.unsqueeze(1) != self.s2_parents, float("-inf"))
        s2_scores, ids = scores.max(dim=1)
        child = torch.where(s2_scores >= self.thresholds[1], ids + 1, 0)
        s2_scores = torch.where(torch.isfinite(s2_scores), s2_scores, no_score)
        return parent, child, s1_scores, s2_scores

    @torch.no_grad()
    def route(self, features):
        """Return fixed S1/S2 IDs without adapting the prototypes."""
        parent, child, _, _ = self.route_with_scores(features)
        return parent, child
