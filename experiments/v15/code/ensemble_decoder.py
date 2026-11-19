"""Mix a course-trained GRU and Transformer over one frozen image encoder.

The runner must put ``experiments/v14/code`` before the legacy root ``code``
directory on sys.path. That version of caption_models exposes beam_search, and
AdaptiveDecoder from that directory loads the original V6 GRU weights unchanged.
This module does not load an encoder or a pretrained text model.
"""

import math
import operator

import torch
from torch import nn

from caption_models import BOS, beam_search


class EnsembleDecoder(nn.Module):
    """Average next-word probabilities while sharing image features and beams.

    Both decoders must use exactly the same vocabulary and token ordering. The
    caller verifies this against the checkpoints before constructing the model.
    ``gru_weight`` is the probability mass assigned to the GRU, not a weight on
    raw logits. Zero and one expose the corresponding single-model baseline.

    Call ``eval()`` before generation. No trainable parameters are added beyond
    the two supplied decoders, so a checkpoint need only store each decoder once
    and one copy of the shared frozen encoder.
    """

    def __init__(self, gru, transformer, *, gru_weight=0.5, beam_search_fn=beam_search):
        super().__init__()
        if not math.isfinite(gru_weight) or not 0 <= gru_weight <= 1:
            raise ValueError("GRU probability weight must be finite and between zero and one")
        if gru.output.out_features != transformer.output.out_features:
            raise ValueError("Both decoders must have the same vocabulary size and token ordering")
        self.gru = gru
        self.transformer = transformer
        self.gru_weight = float(gru_weight)
        self._beam_search = beam_search_fn

    def _mix(self, gru_logits, transformer_logits):
        if self.gru_weight == 1:
            return gru_logits
        if self.gru_weight == 0:
            return transformer_logits
        return torch.logaddexp(
            gru_logits.log_softmax(-1) + math.log(self.gru_weight),
            transformer_logits.log_softmax(-1) + math.log1p(-self.gru_weight),
        )

    def forward(self, features, words, transformer_features=None):
        """Return combined logits/log probabilities for teacher-forced prefixes."""
        gru_logits = self.gru(features, words) if self.gru_weight > 0 else None
        transformer_visual = features if transformer_features is None else transformer_features
        transformer_logits = self.transformer(transformer_visual, words) if self.gru_weight < 1 else None
        return self._mix(gru_logits, transformer_logits)

    @torch.inference_mode()
    def generate_candidates(self, features, width=3, transformer_features=None):
        """Return beams and normalized log-probability scores as Python lists."""
        if self.training or self.gru.training or self.transformer.training:
            raise ValueError("Call eval() before generating ensemble captions")
        width = operator.index(width)
        vocab_size = self.gru.output.out_features
        width = min(width, vocab_size - 4)
        if width < 1:
            raise ValueError("Beam width and content vocabulary size must be positive")
        if len(features) == 0:
            return [], []
        transformer_visual = features if transformer_features is None else transformer_features
        if len(transformer_visual) != len(features) or transformer_visual.device != features.device:
            raise ValueError("Both visual inputs must have matching batches and devices")

        use_gru = self.gru_weight > 0
        use_transformer = self.gru_weight < 1
        hidden = regions = keys = bias = memory = start = None
        if use_gru:
            # Vocabulary rewards are a different decoding algorithm from a
            # probability mixture. V6 has no rewards; reject accidental use of
            # a keyword model rather than silently dropping its behavior.
            if self.gru.generation_rewards(features) is not None:
                raise ValueError("Probability ensembling requires a GRU without keyword rewards")
            regions = self.gru.regions(features).relu()
            hidden = self.gru.initial(regions.mean(1)).tanh().unsqueeze(0)
            hidden = hidden.repeat_interleave(width, dim=1)
            regions = regions.repeat_interleave(width, dim=0)
            keys = regions.transpose(1, 2)
            bias = self.gru.word_bias(features)
            if bias is not None:
                bias = bias.repeat_interleave(width, dim=0)
        if use_transformer:
            memory = self.transformer.visual_projection(transformer_visual) + self.transformer.visual_position
            memory = memory.repeat_interleave(width, dim=0)
            start = torch.full((len(memory), 1), BOS, dtype=torch.long, device=features.device)

        def step(words, sequences):
            nonlocal hidden
            gru_logits = transformer_logits = None
            if use_gru:
                logits, hidden = self.gru.decode(words, hidden, regions, keys, bias)
                gru_logits = logits[:, 0]
            if use_transformer:
                # Beam search has already reordered sequences. Visual memory
                # is constant across the beams of each image, so only the GRU
                # recurrent hidden state needs an explicit parent gather.
                prefixes = torch.cat((start, sequences.flatten(0, 1)), dim=1)
                states = self.transformer._decode(memory, prefixes)
                transformer_logits = self.transformer.output(states[:, -1])
            return self._mix(gru_logits, transformer_logits)

        def reorder(parents):
            nonlocal hidden
            if use_gru:
                hidden = hidden.index_select(1, parents)

        sequences, scores = self._beam_search(
            len(features), vocab_size, features.device, step, reorder=reorder, width=width
        )
        return sequences.cpu().tolist(), scores.cpu().tolist()

    def generate(self, features, transformer_features=None):
        """Match the existing caption decoder's width-three generation API."""
        sequences, _ = self.generate_candidates(features, width=3, transformer_features=transformer_features)
        return [candidates[0] for candidates in sequences]
