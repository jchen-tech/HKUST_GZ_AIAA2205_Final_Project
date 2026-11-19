"""Load the shared attention GRU and measure confidence in its captions."""

from pathlib import Path

import torch
from torch import nn
from transformers import Dinov2Config, Dinov2Model

from caption_models import BOS, EOS, PAD
from dino_captioner import Decoder, ENCODER_ID, ENCODER_REVISION, build_decoder, encoder_digest, load_checkpoint_encoder


BASE_ENCODER = "facebook/dinov2-base"
BASE_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
ENCODER_SOURCES = {384: (ENCODER_ID, ENCODER_REVISION), 768: (BASE_ENCODER, BASE_REVISION)}
CAPTION_SIGNAL_NAMES = (
    "beam_score", "beam_margin", "word_count", "unfinished", "repeated_bigrams",
    "mean_token_logprob", "min_token_logprob", "region_support",
)


def _legacy_attention_names(weights):
    """Reconstruct the names used when the shared V6 encoder hash was made."""
    replacements = {
        ".attention.q_proj.": ".attention.attention.query.",
        ".attention.k_proj.": ".attention.attention.key.",
        ".attention.v_proj.": ".attention.attention.value.",
        ".attention.o_proj.": ".attention.output.dense.",
    }
    result = {}
    for name, value in weights.items():
        for new, old in replacements.items():
            if new in name:
                name = name.replace(new, old)
                break
        result[name] = value
    return result


class AdaptiveDecoder(Decoder):
    """The shared V6 decoder with a checkpoint-dependent input feature width."""

    def __init__(self, vocab_size, feature_dim):
        super().__init__(vocab_size)
        if feature_dim != 384:
            self.regions = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 256))


def load_adaptive_models(state, encoder_source=None):
    """Build frozen models and a portable checkpoint from an exported or full V6 state."""
    config = Dinov2Config.from_dict(state["config"])
    if (state.get("image_size") != 336 or state.get("grid_size") != 8
            or config.patch_size != 14 or config.hidden_size not in ENCODER_SOURCES):
        raise ValueError("Expected a DINOv2 patch14 checkpoint trained with image_size=336 and grid_size=8")
    if state.get("decoder_type", "gru") != "gru" or ("keyword_ids" in state and config.hidden_size != 384):
        raise ValueError("Expected a compatible DINO attention GRU")

    if "keyword_ids" in state:
        decoder = build_decoder(state)
    else:
        decoder = AdaptiveDecoder(len(state["vocab"]), config.hidden_size)
        decoder.load_state_dict(state["decoder"])
    decoder.eval().requires_grad_(False)
    if "encoder" in state:
        return load_checkpoint_encoder(state), decoder, state

    expected_digest = state.get("encoder_sha256")
    if not expected_digest:
        raise ValueError("The decoder export must provide a verified encoder SHA-256")
    model_id, revision = ENCODER_SOURCES[config.hidden_size]
    source = str(encoder_source) if encoder_source is not None else model_id
    if source != model_id and not Path(source).is_dir():
        raise ValueError(f"Use {model_id} or a local directory with its pinned encoder weights")
    encoder = Dinov2Model.from_pretrained(source, revision=revision if source == model_id else None).cpu()
    use_half = state.get("half_encoder_checkpoint", False)
    weights = {name: value.half() if use_half and value.is_floating_point() else value
               for name, value in encoder.state_dict().items()}
    if encoder_digest(weights) != expected_digest and encoder_digest(_legacy_attention_names(weights)) != expected_digest:
        raise ValueError("Encoder weights do not match the SHA-256 saved with the decoder")
    # The Base run extracted features in float32 after rounding the frozen
    # encoder weights to float16. Recreate that inference behavior here.
    encoder.float()
    encoder.load_state_dict(weights)
    encoder.eval().requires_grad_(False)
    package = dict(state, encoder=weights)
    del package["encoder_sha256"]
    return encoder, decoder, package


@torch.inference_mode()
def decode_captions(decoder, visual, vocab, device):
    """Return shared-V6 top captions and an aligned CPU tensor of proxy signals."""
    if len(visual) == 0:
        return [], torch.empty((0, len(CAPTION_SIGNAL_NAMES)), dtype=torch.float32)
    image = visual.to(device=device, dtype=torch.float32)
    sequences, scores = decoder.generate_candidates(image, width=3)
    captions, token_rows, signals = [], [], []
    for beams, values in zip(sequences, scores, strict=True):
        top = beams[0]
        has_end = EOS in top
        words = top[:top.index(EOS)] if has_end else top
        if not words:
            raise ValueError("The decoder produced an empty caption")
        pairs = list(zip(words, words[1:]))
        repeats = len(pairs) - len(set(pairs))
        margin = values[0] - values[1] if len(values) > 1 else 0.0
        captions.append(" ".join(vocab[token] for token in words))
        token_rows.append([*words, EOS] if has_end else words)
        signals.append([values[0], margin, len(words), int(not has_end), repeats])

    length = max(map(len, token_rows))
    targets = torch.tensor([row + [PAD] * (length - len(row)) for row in token_rows], device=image.device)
    prefix = torch.cat((torch.full_like(targets[:, :1], BOS), targets[:, :-1]), dim=1)
    keep = targets.ne(PAD)
    count = keep.sum(1)

    def log_probs(features):
        logp = decoder(features, prefix).log_softmax(-1)
        return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    actual = log_probs(image)
    mean = actual.masked_fill(~keep, 0).sum(1) / count
    minimum = actual.masked_fill(~keep, torch.inf).amin(1)
    # Preserve the whole-image token, but remove variation between regions.
    # A positive difference indicates that local visual distinctions help the
    # decoder predict these particular words. This is a routing feature.
    collapsed = image.clone()
    collapsed[:, 1:] = image[:, 1:].mean(1, keepdim=True)
    region_gain = (actual - log_probs(collapsed)).masked_fill(~keep, 0).sum(1) / count
    values = torch.cat((torch.tensor(signals, dtype=torch.float32),
                        torch.stack((mean, minimum, region_gain), dim=-1).cpu()), dim=-1)
    if not torch.isfinite(values).all():
        raise ValueError("The decoder produced non-finite confidence signals")
    return captions, values
