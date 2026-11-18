"""Read frozen DINO regions twice and adapt them to a fixed caption decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F


COARSE_GRID = 8
FINE_GRID = 12
COARSE_TOKENS = 1 + COARSE_GRID**2


class VisualFeedback(nn.Module):
    def __init__(self, feature_dim, regions, facts):
        super().__init__()
        width = 128
        self.width = width
        self.project = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width), nn.GELU())
        self.position = nn.Parameter(torch.zeros(1, regions, width))
        self.query = nn.Linear(width, width)
        self.keys = nn.Linear(width, width)
        self.revise = nn.GRUCell(width, width)
        self.facts = nn.Linear(width, facts)
        self.gate = nn.Linear(width, width)
        self.delta = nn.Linear(width, feature_dim, bias=False)
        nn.init.zeros_(self.delta.weight)

    def observe(self, visual, mask=None):
        hidden = self.project(visual)
        query, regions = hidden[:, 0], hidden[:, 1:] + self.position
        if mask is not None:
            regions = torch.where(mask.unsqueeze(-1), self.position, regions)
            visible = (~mask).unsqueeze(-1)
            query = (regions * visible).sum(1) / visible.sum(1).clamp_min(1)
        return self.refine(query, regions, mask), regions

    def refine(self, query, regions, mask=None):
        keys = self.keys(regions)
        for _ in range(2):
            scores = (keys * self.query(query).unsqueeze(1)).sum(-1) / math.sqrt(self.width)
            if mask is not None:
                scores = scores.masked_fill(mask, -torch.inf)
            evidence = torch.bmm(scores.softmax(-1).unsqueeze(1), regions).squeeze(1)
            query = self.revise(evidence, query)
        return query

    def forward(self, visual):
        query, regions = self.observe(visual)
        return self.adapt(visual, query, regions)

    def adapt(self, visual, query, regions):
        hidden = torch.cat((query.unsqueeze(1), regions), dim=1)
        update = self.delta(hidden * self.gate(query).sigmoid().unsqueeze(1))
        return visual + update, self.facts(query)


class FineVisualFeedback(VisualFeedback):
    """Read 2×2 pooled patches while keeping the 3×3 pooled decoder input."""

    def forward(self, visual):
        if visual.shape[1] != COARSE_TOKENS + FINE_GRID**2:
            raise ValueError("Fine feedback requires one global token and both regional grids")
        coarse = visual[:, :COARSE_TOKENS]
        hidden = self.project(visual)
        query = hidden[:, 0]
        regions = hidden[:, 1:COARSE_TOKENS] + self.position
        grid = self.position.transpose(1, 2).reshape(1, self.width, COARSE_GRID, COARSE_GRID)
        position = F.interpolate(grid, size=(FINE_GRID, FINE_GRID), mode="bilinear", align_corners=False)
        detail = hidden[:, COARSE_TOKENS:] + position.flatten(2).transpose(1, 2)
        query = self.refine(query, detail)
        return self.adapt(coarse, query, regions)
