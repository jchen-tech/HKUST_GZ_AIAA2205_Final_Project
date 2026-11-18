"""Spatially contextualize dense image regions before autoregressive captioning."""

import math

import torch
from torch import nn

from caption_models import BOS, MAX_WORDS, PAD, beam_search


class RelationalCaptioner(nn.Module):
    def __init__(self, vocab_size, *, grid=12, width=384, layers=3):
        super().__init__()
        self.grid = grid
        self.width = width
        self.visual_projection = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width))
        self.row_position = nn.Parameter(torch.randn(grid, width) * .02)
        self.col_position = nn.Parameter(torch.randn(grid, width) * .02)
        self.global_position = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, 6, dim_feedforward=1024, dropout=.15,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.visual_layers = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(width),
                                                   enable_nested_tensor=False)
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.position = nn.Embedding(MAX_WORDS + 1, width)
        self.dropout = nn.Dropout(.15)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(width, 6, dim_feedforward=1024, dropout=.15,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(width)
        self.output_bias = nn.Parameter(torch.zeros(vocab_size))
        nn.init.normal_(self.embedding.weight, std=.02)
        self.register_buffer("causal_mask", torch.ones(MAX_WORDS + 1, MAX_WORDS + 1,
                                                       dtype=torch.bool).triu(1), persistent=False)

    def memory(self, visual):
        if visual.shape[1:] != (1 + self.grid**2, 768):
            raise ValueError("Input must contain a global token and the configured dense spatial grid")
        regions = (self.row_position[:, None] + self.col_position[None, :]).flatten(0, 1)
        position = torch.cat((self.global_position, regions.unsqueeze(0)), dim=1)
        hidden = self.visual_projection(visual) + position
        return self.visual_layers(hidden)

    def decode(self, memory, words):
        positions = torch.arange(words.shape[1], device=words.device)
        hidden = self.dropout(self.embedding(words) * math.sqrt(self.width) + self.position(positions))
        for layer in self.layers:
            hidden = layer(hidden, memory, tgt_mask=self.causal_mask[:len(positions), :len(positions)])
        # Share the input and output word representation.
        return self.norm(hidden) @ self.embedding.weight.T + self.output_bias

    def forward(self, visual, words):
        return self.decode(self.memory(visual), words)

    @torch.no_grad()
    def generate_candidates(self, visual, width=12):
        vocab_size = len(self.embedding.weight)
        width = min(width, vocab_size - 4)
        if width < 1:
            raise ValueError("Beam width must be positive")
        memory = self.memory(visual).repeat_interleave(width, dim=0)
        start = torch.full((len(memory), 1), BOS, device=visual.device)

        def step(_words, sequences):
            prefix = torch.cat((start, sequences.flatten(0, 1)), dim=1)
            return self.decode(memory, prefix)[:, -1]

        sequences, scores = beam_search(len(visual), vocab_size, visual.device, step, width=width)
        return sequences.cpu().tolist(), scores.cpu().tolist()

    def generate(self, visual):
        options, _ = self.generate_candidates(visual, width=3)
        return [group[0] for group in options]
