"""A small decoder that attends to the generated words and frozen DINO image tokens."""

import torch
from torch import nn

from caption_models import BOS, MAX_WORDS, PAD, beam_search


class TransformerCaptionDecoder(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        width = 256
        self.visual_projection = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, width))
        # Token 0 is the full image. Tokens 1–16 follow the 4×4 grid order.
        self.visual_position = nn.Parameter(torch.zeros(1, 17, width))
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.position = nn.Embedding(MAX_WORDS + 1, width)
        self.dropout = nn.Dropout(0.15)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(d_model=width, nhead=4, dim_feedforward=768,
                                       dropout=0.15, activation="gelu", batch_first=True,
                                       norm_first=True)
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)
        self.register_buffer("causal_mask", torch.ones(MAX_WORDS + 1, MAX_WORDS + 1,
                                                       dtype=torch.bool).triu(1), persistent=False)

    def _decode(self, memory, words):
        length = words.shape[1]
        positions = torch.arange(length, device=words.device)
        states = self.dropout(self.embedding(words) + self.position(positions))
        # Training captions are right padded. The causal mask already hides pads
        # from every position with a supervised next word.
        mask = self.causal_mask[:length, :length]
        for layer in self.layers:
            states = layer(states, memory, tgt_mask=mask)
        return self.norm(states)

    def forward(self, features, words):
        memory = self.visual_projection(features) + self.visual_position
        return self.output(self._decode(memory, words))

    @torch.no_grad()
    def generate_candidates(self, features, width=8):
        vocab_size = self.output.out_features
        width = min(width, vocab_size - 4)
        if width < 1:
            raise ValueError("Beam width and content vocabulary size must be positive")
        memory = self.visual_projection(features) + self.visual_position
        memory = memory.repeat_interleave(width, dim=0)
        start = torch.full((len(memory), 1), BOS, device=features.device)

        def step(_words, sequences):
            prefixes = torch.cat((start, sequences.flatten(0, 1)), dim=1)
            return self.output(self._decode(memory, prefixes)[:, -1])

        sequences, scores = beam_search(len(features), vocab_size, features.device, step, width=width)
        return sequences.cpu().tolist(), scores.cpu().tolist()

    def generate(self, features):
        sequences, _ = self.generate_candidates(features, width=3)
        return [candidates[0] for candidates in sequences]
