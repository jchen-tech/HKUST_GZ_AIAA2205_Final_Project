"""CPU correctness checks for shared-encoder probability ensembling.

Uses the real decoder classes with random weights and a small synthetic feature
batch. No course data, checkpoints, network access or GPU are required. Run this
separately from training to avoid loading another PyTorch process concurrently.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "v14" / "code"))

import torch

from adaptive_decoder import AdaptiveDecoder
import caption_models
from caption_models import BOS, EOS, beam_search
from ensemble_decoder import EnsembleDecoder
from grounded_transformer import GroundedTransformer


def trim(sequence):
    """Ignore repeated EOS padding caused by other images finishing later."""
    return sequence[:sequence.index(EOS) + 1] if EOS in sequence else sequence


def compare(actual, expected, name):
    actual_sequences, actual_scores = actual
    expected_sequences, expected_scores = expected
    actual_tokens = [[trim(sequence) for sequence in group] for group in actual_sequences]
    expected_tokens = [[trim(sequence) for sequence in group] for group in expected_sequences]
    if actual_tokens != expected_tokens:
        raise AssertionError(f"{name}: beam token sequences differ")
    first = torch.tensor(actual_scores, dtype=torch.float64)
    second = torch.tensor(expected_scores, dtype=torch.float64)
    torch.testing.assert_close(first, second, rtol=1e-8, atol=1e-9, msg=f"{name}: beam scores differ")
    return float((first - second).abs().max())


@torch.inference_mode()
def reference_beams(model, features, width, transformer_features=None):
    """Independent, uncached reference: recompute both complete word prefixes."""
    repeated = features.repeat_interleave(width, dim=0)
    repeated_transformer = (None if transformer_features is None
                            else transformer_features.repeat_interleave(width, dim=0))
    start = torch.full((len(repeated), 1), BOS, dtype=torch.long)

    def step(_words, sequences):
        prefixes = torch.cat((start, sequences.flatten(0, 1)), dim=1)
        return model(repeated, prefixes, transformer_features=repeated_transformer)[:, -1]

    sequences, scores = beam_search(
        len(features), model.gru.output.out_features, features.device, step, width=width
    )
    return sequences.tolist(), scores.tolist()


def run_checks():
    torch.manual_seed(7319)
    vocab_size, feature_dim, visual_tokens, batch = 23, 32, 9, 3
    # Double precision makes the exact-token checks insensitive to harmless
    # float32 differences between batched and single-image matrix products.
    gru = AdaptiveDecoder(vocab_size, feature_dim).double().eval()
    transformer = GroundedTransformer(vocab_size, feature_dim, visual_tokens).double().eval()
    features = torch.randn(batch, visual_tokens, feature_dim, dtype=torch.float64)
    checks, score_errors = [], {}
    with torch.no_grad():
        # Require several expansion/reordering steps before the EOS checks.
        gru.output.bias[EOS] = -8
        transformer.output.bias[EOS] = -8

    for width in (3, 5):
        for weight, single, label in ((1., gru, "gru"), (0., transformer, "transformer")):
            ensemble = EnsembleDecoder(gru, transformer, gru_weight=weight).eval()
            name = f"{label}_endpoint_width_{width}"
            score_errors[name] = compare(ensemble.generate_candidates(features, width=width),
                                         single.generate_candidates(features, width=width), name)
            checks.append(name)

    reorders = []

    def tracked_search(*args, reorder=None, **kwargs):
        def track(parents):
            reorders.append(parents.clone())
            if reorder is not None:
                reorder(parents)
        return beam_search(*args, reorder=track, **kwargs)

    ensemble = EnsembleDecoder(gru, transformer, gru_weight=.5, beam_search_fn=tracked_search).eval()
    cached = ensemble.generate_candidates(features, width=3)
    score_errors["cached_vs_full_prefix"] = compare(
        cached, reference_beams(ensemble, features, 3), "cached_vs_full_prefix")
    checks.append("cached_vs_full_prefix")
    # Exclude the first expansion, where every beam necessarily has parent 0.
    changed = sum(not torch.equal(parents, torch.arange(len(parents))) for parents in reorders[1:])
    if not changed:
        raise AssertionError("Synthetic beam search did not exercise later hidden-state reordering")
    checks.append("nontrivial_parent_reordering")

    ensemble = EnsembleDecoder(gru, transformer, gru_weight=.5).eval()
    split_sequences, split_scores = [], []
    for image in features.split(1):
        sequences, scores = ensemble.generate_candidates(image, width=3)
        split_sequences.extend(sequences)
        split_scores.extend(scores)
    score_errors["batch_partition"] = compare(cached, (split_sequences, split_scores), "batch_partition")
    checks.append("batch_partition")
    if [trim(sequence) for sequence in ensemble.generate(features)] != [trim(group[0]) for group in cached[0]]:
        raise AssertionError("generate() did not return the width-three winning beam")
    checks.append("generate_winning_beam")

    # V16 feeds the GRU the raw regions and the Transformer the adapted regions.
    # Make the second input independently random, so accidentally reusing the
    # GRU's features cannot pass as an equivalent implementation.
    transformer_features = torch.randn_like(features)
    with torch.inference_mode():
        prefixes = torch.full((batch, 1), BOS, dtype=torch.long)
        raw_logits = transformer(features, prefixes)
        adapted_logits = transformer(transformer_features, prefixes)
        if torch.allclose(raw_logits, adapted_logits):
            raise AssertionError("Two-input fixture did not affect the Transformer predictions")
    checks.append("distinct_transformer_input_fixture")
    for width in (3, 5):
        for weight, single, single_features, label in (
            (1., gru, features, "gru"),
            (0., transformer, transformer_features, "transformer"),
        ):
            dual = EnsembleDecoder(gru, transformer, gru_weight=weight).eval()
            name = f"separate_features_{label}_endpoint_width_{width}"
            score_errors[name] = compare(
                dual.generate_candidates(features, width=width, transformer_features=transformer_features),
                single.generate_candidates(single_features, width=width), name)
            checks.append(name)
    dual = EnsembleDecoder(gru, transformer, gru_weight=.5).eval()
    dual_cached = dual.generate_candidates(features, width=3, transformer_features=transformer_features)
    name = "separate_features_cached_vs_full_prefix"
    score_errors[name] = compare(
        dual_cached, reference_beams(dual, features, 3, transformer_features), name)
    checks.append(name)
    split_sequences, split_scores = [], []
    for raw, adapted in zip(features.split(1), transformer_features.split(1), strict=True):
        sequences, scores = dual.generate_candidates(raw, width=3, transformer_features=adapted)
        split_sequences.extend(sequences)
        split_scores.extend(scores)
    name = "separate_features_batch_partition"
    score_errors[name] = compare(dual_cached, (split_sequences, split_scores), name)
    checks.append(name)
    dual_winners = dual.generate(features, transformer_features=transformer_features)
    if [trim(sequence) for sequence in dual_winners] != [trim(group[0]) for group in dual_cached[0]]:
        raise AssertionError("Two-input generate() did not return its width-three winning beam")
    checks.append("separate_features_generate_winning_beam")

    # Exercise completed-beam retention, rather than testing only max-length
    # captions. EOS is forbidden at position 0 by the production beam helper.
    with torch.no_grad():
        gru.output.bias[EOS] = 8
        transformer.output.bias[EOS] = 8
    ended = ensemble.generate_candidates(features, width=3)
    if not all(EOS in sequence for group in ended[0] for sequence in group):
        raise AssertionError("EOS test did not produce completed captions")
    if not all(sequence[0] != EOS for group in ended[0] for sequence in group):
        raise AssertionError("EOS was emitted before any content word")
    score_errors["completed_beams"] = compare(ended, reference_beams(ensemble, features, 3), "completed_beams")
    checks.append("completed_beams")

    if ensemble.generate_candidates(features[:0]) != ([], []):
        raise AssertionError("An empty batch must return empty outputs")
    checks.append("empty_batch")
    return dict(status="passed", device="cpu", dtype="float64", torch_version=str(torch.__version__),
                batch=batch, feature_dim=feature_dim, visual_tokens=visual_tokens,
                search_horizon=caption_models.MAX_WORDS, checks=checks,
                later_nonidentity_reorders=changed, maximum_score_errors=score_errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    original_horizon = caption_models.MAX_WORDS
    try:
        # Eight real beam expansions suffice to expose recurrent-state errors;
        # reducing this process-local bound keeps the CPU check inexpensive.
        caption_models.MAX_WORDS = 8
        print(json.dumps(run_checks(), indent=2))
    finally:
        caption_models.MAX_WORDS = original_horizon


if __name__ == "__main__":
    main()
