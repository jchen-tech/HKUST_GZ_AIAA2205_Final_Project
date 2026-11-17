"""Retrieve compact, training-only support captions by global and local image match."""

import torch
from torch.nn import functional as F


class FewShotSupport:
    """Keep full captions and compressed visual keys for the course training images."""

    def __init__(self, visual_train, captions):
        captions = torch.as_tensor(captions, device="cpu")
        if visual_train.ndim != 3 or len(visual_train) < 2:
            raise ValueError("Supply at least two training images as [N, 1 + regions, width]")
        if (captions.ndim != 2 or len(captions) != len(visual_train)
                or captions.shape[1] == 0 or captions.dtype not in (torch.int16, torch.int32, torch.int64)
                or captions.min() < 0 or captions.max() > 32767):
            raise ValueError("Supply aligned integer caption IDs in [0, 32767]")
        width = visual_train.shape[-1]
        if width < 1:
            raise ValueError("Visual features must have positive width")
        # A fixed random orthonormal basis keeps the gallery small and avoids
        # learning a projection from validation images. The actual matrix is
        # saved, so future readers need not reproduce a QR decomposition.
        rng = torch.Generator().manual_seed(2026)
        self.projection = torch.linalg.qr(
            torch.randn(width, min(width, 256), generator=rng),
            mode="reduced",
        ).Q.half().contiguous()
        self._projection = self.projection.float()
        globals_, locals_ = [], []
        for batch in visual_train.split(128):
            global_key, local_keys = self._describe(batch)
            globals_.append(global_key.half())
            locals_.append((local_keys * 127).round().clamp(-127, 127).to(torch.int8))
        self._load(torch.cat(globals_), torch.cat(locals_), captions.to(torch.int16))

    def _load(self, keys, local, captions):
        self.keys = keys.detach().cpu().contiguous()
        self.local = local.detach().cpu().contiguous()
        self.captions = captions.detach().cpu().contiguous()
        self._search_keys = F.normalize(self.keys.float(), dim=1).T.contiguous()

    @torch.no_grad()
    def _describe(self, visual):
        if visual.ndim != 3 or visual.shape[-1] != len(self.projection):
            raise ValueError("Query and training visual feature widths must match")
        side = int((visual.shape[1] - 1) ** 0.5)
        if side < 2 or side * side != visual.shape[1] - 1:
            raise ValueError("Expected a whole-image token followed by a square region grid")
        visual = visual.detach().to(device="cpu", dtype=torch.float32)
        regions = visual[:, 1:]
        global_token = F.normalize(visual[:, 0], dim=-1)
        region_mean = F.normalize(regions.mean(1), dim=-1)
        global_key = F.normalize((0.8 * global_token + 0.2 * region_mean) @ self._projection, dim=-1)
        # Pool four quadrants, then compare them without requiring that the
        # corresponding object occupy the same part of the training image.
        patches = regions.transpose(1, 2).reshape(len(visual), visual.shape[-1], side, side)
        quadrants = F.adaptive_avg_pool2d(patches, 2).flatten(2).transpose(1, 2)
        local_keys = F.normalize(quadrants @ self._projection[:, :64], dim=-1)
        if not torch.isfinite(global_key).all() or not torch.isfinite(local_keys).all():
            raise ValueError("Non-finite visual features in the support index")
        return global_key, local_keys

    def state_dict(self):
        return {"projection": self.projection, "keys": self.keys,
                "local": self.local, "captions": self.captions}

    @classmethod
    def from_state_dict(cls, state):
        index = cls.__new__(cls)
        projection, keys, local, captions = (state[name] for name in ("projection", "keys", "local", "captions"))
        if (projection.ndim != 2 or projection.shape[1] == 0 or projection.dtype != torch.float16
                or keys.ndim != 2 or len(keys) < 2 or keys.shape[1] != projection.shape[1]
                or keys.dtype != torch.float16 or local.shape != (len(keys), 4, min(64, keys.shape[1]))
                or local.dtype != torch.int8 or captions.ndim != 2 or len(captions) != len(keys)
                or captions.dtype != torch.int16):
            raise ValueError("Invalid few-shot support index")
        index.projection = projection.detach().cpu().contiguous()
        index._projection = index.projection.float()
        index._load(keys, local, captions)
        return index

    @torch.no_grad()
    def search(self, visual, shots=4, exclude_indices=None):
        """Return training row IDs and cosine scores, sorted by combined similarity."""
        if shots < 1 or shots > len(self.keys) - (exclude_indices is not None):
            raise ValueError("Shot count exceeds the number of eligible training images")
        global_query, local_query = self._describe(visual)
        scores = global_query @ self._search_keys
        shortlist = len(self.keys)
        if exclude_indices is not None:
            exclude_indices = torch.as_tensor(exclude_indices, device="cpu")
            if (exclude_indices.shape != (len(visual),) or exclude_indices.dtype != torch.long
                    or (exclude_indices < 0).any() or (exclude_indices >= len(self.keys)).any()):
                raise ValueError("Supply one valid training row index per query")
            scores.scatter_(1, exclude_indices[:, None], -torch.inf)
            shortlist -= 1
        global_scores, candidates = scores.topk(min(shortlist, max(24, shots)), dim=1)
        neighborhood = F.normalize(self.local[candidates].float(), dim=-1)
        similarities = torch.einsum("bpd,bkqd->bkpq", local_query, neighborhood)
        local_scores = (similarities.max(dim=-1).values.mean(-1)
                        + similarities.max(dim=-2).values.mean(-1)) * 0.5
        combined = 0.8 * global_scores + 0.2 * local_scores
        best_scores, best = combined.topk(shots, dim=1)
        return candidates.gather(1, best), best_scores

    @torch.no_grad()
    def retrieve(self, visual, shots=4, exclude_indices=None):
        """Return encoded support captions and similarity scores on the query device."""
        indices, scores = self.search(visual, shots=shots, exclude_indices=exclude_indices)
        return self.captions[indices].to(device=visual.device, dtype=torch.long), scores.to(visual.device)
