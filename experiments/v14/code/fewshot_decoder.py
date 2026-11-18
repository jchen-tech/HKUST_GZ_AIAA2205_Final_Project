"""Condition a frozen DINO caption decoder on a few related training descriptions."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from caption_models import MAX_WORDS, UNK, beam_search


class SupportAdapter(nn.Module):
    """Read ordered support tokens and produce bounded adjustments to next-word scores."""

    def __init__(self, input_size, embedding_size, vocab_size, width=96):
        super().__init__()
        self.positions = nn.Embedding(MAX_WORDS + 2, width)
        self.embedding = nn.Linear(embedding_size, width)
        self.phrases = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.memory_norm = nn.LayerNorm(width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.query = nn.Sequential(nn.LayerNorm(input_size), nn.Linear(input_size, width))
        self.gate = nn.Linear(2 * width + 1, 1)
        self.output = nn.Linear(width, vocab_size, bias=False)
        self.strength = 1.0
        self.attention_scale = width ** -0.5
        nn.init.zeros_(self.output.weight)

    def encode(self, embeddings, support_tokens, similarities):
        batch, neighbors, length, _ = embeddings.shape
        valid = support_tokens.gt(UNK) & torch.isfinite(similarities).unsqueeze(-1)
        positions = self.positions(torch.arange(length, device=embeddings.device))
        words = self.embedding(embeddings) + positions
        # Mix only neighboring tokens from the same example, keeping word order
        # and preventing a convolution across the boundary of two descriptions.
        words = words.masked_fill(~valid.unsqueeze(-1), 0)
        local = words.flatten(0, 1).transpose(1, 2)
        local = self.phrases(local).transpose(1, 2).reshape(batch, neighbors, length, -1)
        memory = self.memory_norm(words + F.gelu(local)).flatten(1, 2)
        bias = (4.0 * similarities.nan_to_num().clamp(-1, 1)).unsqueeze(-1)
        bias = bias.expand_as(valid).masked_fill(~valid, torch.finfo(memory.dtype).min).flatten(1)
        match = similarities.clamp(-1, 1).masked_fill(~valid.any(-1), -1).amax(1)
        has_support = valid.flatten(1).any(1)
        keys = self.key(memory).transpose(1, 2)
        values = self.value(memory)
        return keys, values, bias, match, has_support

    def forward(self, decoder_context, support):
        keys, values, bias, match, has_support = support
        query = self.query(decoder_context)
        attention = torch.bmm(query, keys) * self.attention_scale + bias.unsqueeze(1)
        context = torch.bmm(attention.softmax(dim=-1), values)
        quality = match[:, None, None].expand(-1, query.shape[1], -1)
        gate = self.gate(torch.cat((query, context, quality), dim=-1)).sigmoid()
        # The initial decoder is identical to the base. After training, no
        # single logit is adjusted by more than one unit, even at full gate.
        residual = gate * self.output(context).tanh()
        return (self.strength * residual).masked_fill(~has_support[:, None, None], 0)


class FewShotDecoder(nn.Module):
    """Use fixed visual/GRU features and a trainable module for support evidence."""

    def __init__(self, base):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.adapter = SupportAdapter(base.output.in_features, base.embedding.embedding_dim,
                                      base.output.out_features)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def _support_memory(self, visual, support_tokens, support_scores):
        if support_tokens is None:
            if support_scores is not None:
                raise ValueError("Pass support tokens with their similarity scores")
            return None
        if support_tokens.ndim != 3 or support_tokens.shape[0] != len(visual):
            raise ValueError("Expected support tokens [batch, neighbors, length]")
        if support_tokens.shape[-1] > MAX_WORDS + 2:
            raise ValueError("Support captions are longer than the course token limit")
        if support_scores is not None and support_scores.shape != support_tokens.shape[:2]:
            raise ValueError("Expected one similarity score per support caption")
        if 0 in support_tokens.shape[1:]:
            return None
        support_tokens = support_tokens.to(device=visual.device, dtype=torch.long)
        if support_scores is None:
            support_scores = visual.new_zeros(support_tokens.shape[:2])
        else:
            support_scores = support_scores.to(device=visual.device, dtype=visual.dtype)
        return self.adapter.encode(self.base.embedding(support_tokens), support_tokens, support_scores)

    def _step(self, words, hidden, regions, keys, bias, memory):
        # Mirrors the shared DINO attention GRU to access its per-token context
        # before projecting it to the vocabulary. Keep base dropout disabled.
        inputs = torch.cat((self.base.embedding(words), regions[:, :1].expand(-1, words.shape[1], -1)), dim=-1)
        states, hidden = self.base.decoder(inputs, hidden)
        attention = (torch.bmm(self.base.query(states), keys) / math.sqrt(states.shape[-1])).softmax(dim=-1)
        context = torch.cat((states, torch.bmm(attention, regions)), dim=-1)
        logits = self.base.output(context)
        if bias is not None:
            logits = logits + bias.unsqueeze(1)
        return logits + self.adapter(context, memory), hidden

    def forward(self, visual, words, support_tokens=None, support_scores=None):
        memory = self._support_memory(visual, support_tokens, support_scores)
        if memory is None:
            return self.base(visual, words)
        regions = self.base.regions(visual).relu()
        hidden = self.base.initial(regions.mean(dim=1)).tanh().unsqueeze(0)
        logits, _ = self._step(words, hidden, regions, regions.transpose(1, 2),
                               self.base.word_bias(visual), memory)
        return logits

    @torch.no_grad()
    def generate_candidates(self, visual, support_tokens=None, support_scores=None, width=3):
        memory = self._support_memory(visual, support_tokens, support_scores)
        if memory is None:
            return self.base.generate_candidates(visual, width=width)
        vocab_size = self.base.output.out_features
        width = min(width, vocab_size - 4)
        if width < 1:
            raise ValueError("Beam width and content vocabulary size must be positive")

        regions = self.base.regions(visual).relu()
        hidden = self.base.initial(regions.mean(dim=1)).tanh().unsqueeze(0).repeat_interleave(width, dim=1)
        regions = regions.repeat_interleave(width, dim=0)
        keys = regions.transpose(1, 2)
        bias = self.base.word_bias(visual)
        if bias is not None:
            bias = bias.repeat_interleave(width, dim=0)
        memory = tuple(tensor.repeat_interleave(width, dim=0) for tensor in memory)

        def step(words, _sequences):
            nonlocal hidden
            logits, hidden = self._step(words, hidden, regions, keys, bias, memory)
            return logits[:, 0]

        def reorder(parents):
            nonlocal hidden
            hidden = hidden.index_select(1, parents)

        sequences, scores = beam_search(len(visual), vocab_size, visual.device, step, reorder,
                                        self.base.generation_rewards(visual), width)
        return sequences.cpu().tolist(), scores.cpu().tolist()

    def generate(self, visual, support_tokens=None, support_scores=None, width=3):
        sequences, _ = self.generate_candidates(visual, support_tokens, support_scores, width)
        return [candidates[0] for candidates in sequences]
