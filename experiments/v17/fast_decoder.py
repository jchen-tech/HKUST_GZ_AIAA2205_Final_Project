"""Beam search for V16 with image projections shared by all hypotheses."""

import math
import operator

import torch
from torch.nn import functional as F

from caption_models import beam_search


class CachedBeamDecoder:
    """Run an unmodified eval-mode RelationalCaptioner using its existing parameters.

    Each beam has its own causal text history. Cross-attention instead treats the
    beams for one image as independent queries against a single visual memory.
    No parameters or buffers are added to the checkpoint.
    """

    def __init__(self, model):
        self.model = model

    @staticmethod
    def _visual_kv(layer, memory):
        attn = layer.multihead_attn
        size = attn.embed_dim
        bias = attn.in_proj_bias[size:] if attn.in_proj_bias is not None else None
        kv = F.linear(memory, attn.in_proj_weight[size:], bias)
        batch, regions = memory.shape[:2]
        k, v = kv.view(batch, regions, 2, attn.num_heads, attn.head_dim).unbind(2)
        return k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()

    def _one_width(self, visual_kv, batch, width, device):
        model = self.model
        past = [None] * len(model.layers)

        def step(words, sequences):
            # Only the new token needs a hidden representation: in a causal
            # decoder the previous positions cannot change when this one is added.
            x = (model.embedding(words[:, 0]) * math.sqrt(model.width)
                 + model.position.weight[sequences.shape[-1]])
            for i, (layer, (visual_k, visual_v)) in enumerate(zip(model.layers, visual_kv)):
                attn = layer.self_attn
                qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
                q, k, v = qkv.reshape(batch * width, 3, attn.num_heads, 1, attn.head_dim).unbind(1)
                if past[i] is not None:
                    k = torch.cat((past[i][0], k), dim=2)
                    v = torch.cat((past[i][1], v), dim=2)
                past[i] = k, v
                # All cached keys are at or before this query; an is_causal mask
                # for a length-one query would incorrectly hide the later keys.
                attended = F.scaled_dot_product_attention(q, k, v)
                x = x + attn.out_proj(attended.reshape(batch * width, model.width))

                cross = layer.multihead_attn
                bias = cross.in_proj_bias[:model.width] if cross.in_proj_bias is not None else None
                q = F.linear(layer.norm2(x), cross.in_proj_weight[:model.width], bias)
                # [image, head, beam, channel], with one visual K/V per image.
                q = q.view(batch, width, cross.num_heads, cross.head_dim).transpose(1, 2).contiguous()
                attended = F.scaled_dot_product_attention(q, visual_k, visual_v)
                x = x + cross.out_proj(attended.transpose(1, 2).reshape(batch * width, model.width))
                x = x + layer.linear2(layer.activation(layer.linear1(layer.norm3(x))))
            return F.linear(model.norm(x), model.embedding.weight, model.output_bias)

        def reorder(parents):
            for i, (k, v) in enumerate(past):
                past[i] = k.index_select(0, parents), v.index_select(0, parents)

        sequences, scores = beam_search(batch, model.embedding.num_embeddings, device, step,
                                        reorder=reorder, width=width)
        return sequences.cpu().tolist(), scores.cpu().tolist()

    @torch.inference_mode()
    def decode_many(self, visual, widths=(3, 12)):
        """Return the original generator's (token sequences, scores) for each width."""
        model = self.model
        if model.training:
            raise ValueError("Cached generation requires an eval-mode decoder")
        if any(not layer.norm_first for layer in model.layers):
            raise ValueError("This decoder requires V16 pre-norm Transformer layers")
        widths = tuple(dict.fromkeys(operator.index(w) for w in widths))
        if not widths or min(widths) < 1 or max(widths) > model.embedding.num_embeddings - 4:
            raise ValueError("Beam widths must fit the content vocabulary")
        if not len(visual):
            return {w: ([], []) for w in widths}
        memory = model.memory(visual)
        projected = [self._visual_kv(layer, memory) for layer in model.layers]
        return {w: self._one_width(projected, len(visual), w, visual.device) for w in widths}
