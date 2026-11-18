"""Transformer caption decoder for the full-image token and a fixed DINO grid."""

import torch
from torch import nn

from dino_transformer import TransformerCaptionDecoder


class GroundedTransformer(TransformerCaptionDecoder):
    """Reuse causal decoding and beam search with the checkpoint's visual shape."""

    def __init__(self, vocab_size, feature_dim, visual_tokens):
        if feature_dim < 1 or visual_tokens < 1:
            raise ValueError("Visual token count and feature dimension must be positive")
        super().__init__(vocab_size)
        if self.visual_projection[1].in_features != feature_dim:
            self.visual_projection = nn.Sequential(
                nn.LayerNorm(feature_dim), nn.Linear(feature_dim, self.embedding.embedding_dim)
            )
        if self.visual_position.shape[1] != visual_tokens:
            # Keep position 0 for the full-image token. Remaining positions
            # follow the frozen feature extractor's row-major region order.
            self.visual_position = nn.Parameter(
                torch.zeros(1, visual_tokens, self.embedding.embedding_dim)
            )
