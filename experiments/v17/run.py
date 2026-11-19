"""Run fixed V17 decoding comparisons on the team's DINOv3 V16-257 model."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from prepare_features import prepare, sha  # Also configures the team's model imports.
from caption_reranker import CaptionRanker, write_predictions
from dino_captioner import write_checkpoint
from fast_decoder import CachedBeamDecoder
from keyword_prior import RANK_WEIGHT, evidence, fit, summarize
from run_v14_selection import choices, collect
from run_v16_relational import decoder_from
from train_and_predict import atomic_write


BASE_HASH = "6335310a91612612f8bd90f03ff66a62e7af6ff8f18865d046da15064d5a6e36"
DEPLOYABLE = ("v16", "wide", "keywords")


class BeamPool:
    """Expose the shared beam searches through V16's pair of collect() callbacks."""

    def __init__(self, model, wide):
        self.decoder = CachedBeamDecoder(model)
        self.widths = (3, 12, 24) if wide else (3, 12)
        self.pending = None

    def generate_candidates(self, image, width):
        if width == 3:
            self.pending = self.decoder.decode_many(image, self.widths)
            return self.pending.pop(3)
        if width != 12 or self.pending is None:
            raise ValueError("Unexpected beam collection order")
        sequences, scores = self.pending.pop(12)
        if 24 in self.pending:
            extra_sequences, extra_scores = self.pending.pop(24)
            sequences = [a + b for a, b in zip(sequences, extra_sequences, strict=True)]
            scores = [a + b for a, b in zip(scores, extra_scores, strict=True)]
        self.pending = None
        return sequences, scores


def save_output(args, split, name, rows, groups, options):
    captions = [group[0][index] for group, index in zip(groups, options, strict=True)]
    if len(captions) != len(rows) or any(not caption.strip() for caption in captions):
        raise ValueError("Invalid caption coverage")
    filename = f"validation_{name}.csv" if split == "Validation" else "test_predictions.csv"
    output = args.run / filename
    write_predictions(output, [(image.stem, caption) for (image, _), caption
                               in zip(rows, captions, strict=True)])
    return sha(output)


def keyword_choices(head, visual, groups, weights):
    # The Training feature cache stores these same summaries in half precision.
    summaries = summarize(visual).half().float()
    support = evidence(head, summaries, [group[0] for group in groups])
    ranker_weight, consensus_weight = weights
    return [int(np.argmax(beam + ranker_weight * image + consensus_weight * agreement
                          + RANK_WEIGHT * words))
            for (_, beam, image, agreement), words in zip(groups, support, strict=True)]


@torch.inference_mode()
def infer(args, state, split, visual, rows, systems, head):
    device = torch.device(args.device)
    model = decoder_from(state, device)
    ranker = CaptionRanker(len(state["vocab"]), feature_dim=768, visual_tokens=257).to(device).eval()
    ranker.load_state_dict(state["v14"]["ranker"])
    weights = state["v14"]["weights"]
    hashes, timings = {}, {}
    for name in systems:
        wide = name in ("wide", "keywords", "wide_and_keywords")
        decoder = model if name == "v16" else BeamPool(model, wide)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        groups = collect(args, decoder, ranker, visual, state["vocab"], device, width=12)
        if name != "keywords":
            label = "wide" if wide else name
            hashes[label] = save_output(args, split, label, rows, groups, choices(groups, weights))
            timings[label] = time.perf_counter() - started
        if name in ("keywords", "wide_and_keywords"):
            selected = keyword_choices(head, visual, groups, weights)
            hashes["keywords"] = save_output(args, split, "keywords", rows, groups, selected)
            timings["keywords"] = time.perf_counter() - started
        print(f"{split} {name}: {len(rows)} predictions, {time.perf_counter() - started:.1f}s", flush=True)
    return dict(sha256=hashes, seconds=timings, rows=len(rows), device=str(device),
                decode_batch=args.decode_batch, image_batch=args.image_batch)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_upgrade(args, base_hash):
    report = read_json(args.results / "scores.json")
    lock = read_json(args.results / "selection.json")
    manifest = read_json(args.run / "validation_manifest.json")
    selected, deployed = lock["selected"], report["deployed"]
    if selected not in DEPLOYABLE or deployed not in DEPLOYABLE or selected != report["selected"]:
        raise ValueError("Unknown or inconsistent selection in the evaluator output")
    if selected != "v16":
        comparison = report["confirmation"]["systems"][selected]["vs_v16"]
        expected = selected if comparison["mean_delta"] > 0 else "v16"
    else:
        expected = "v16"
    if deployed != expected:
        raise ValueError("Deployment differs from the confirmation rule")
    if manifest["checkpoint_sha256"] != base_hash:
        raise ValueError("Validation used a different V16 checkpoint")
    hashes = manifest["sha256"]
    if (hashes != lock["prediction_sha256"] or hashes[deployed] != report["deployed_csv_sha256"]
            or hashes[selected] != lock["selected_sha256"] or hashes["v16"] != lock["baseline_sha256"]):
        raise ValueError("Validation predictions differ from the evaluation lock")
    if sha(args.run / f"validation_{deployed}.csv") != hashes[deployed]:
        raise ValueError("The deployed prediction file changed after validation")
    head = None
    if deployed == "keywords":
        head_path = args.run / "keyword_head.pt"
        if sha(head_path) != manifest["head_sha256"]:
            raise ValueError("The trained keyword head changed after validation")
        head = torch.load(head_path, map_location="cpu", weights_only=True)
    return dict(base_sha256=base_hash, system=deployed, keyword_head=head,
                validation_sha256=hashes[deployed])


def validate_upgrade(bundle):
    if bundle["base_sha256"] != BASE_HASH or bundle["system"] not in DEPLOYABLE:
        raise ValueError("Upgrade must target the team's V16-257 checkpoint and a selected system")
    if (bundle["system"] == "keywords") != (bundle["keyword_head"] is not None):
        raise ValueError("Keyword head does not match the selected system")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validation", "finalize", "test", "verify", "assemble"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=Path("runs/v17"))
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--feature-dir", type=Path, default=Path("runs/v17-features"))
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--image-batch", type=int, default=12)
    parser.add_argument("--decode-batch", type=int, default=8)
    parser.add_argument("--results", type=Path, default=Path("results/v17"))
    parser.add_argument("--output", type=Path, default=Path("runs/v17/model/final_model.pt"))
    args = parser.parse_args()
    if not args.checkpoint.is_file() or min(args.image_batch, args.decode_batch) < 1:
        parser.error("Provide a checkpoint file and positive batch sizes")
    if args.mode in ("assemble", "finalize"):
        paths = (args.checkpoint, args.output, args.results / "upgrade.pt")
        if len({path.resolve() for path in paths}) != len(paths):
            parser.error("The base model, upgrade and output paths must be distinct")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(3)
    args.run.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = sha(args.checkpoint)
    if args.mode in ("validation", "assemble", "finalize") and checkpoint_hash != BASE_HASH:
        raise ValueError("Supply the original V16-257 checkpoint specified in the protocol")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("v16", {}).get("grid") != 16 or state.get("v14", {}).get("width") != 12:
        raise ValueError("Expected team DINOv3 V16-257 with width-12 ranker")

    if args.mode in ("assemble", "finalize"):
        path = args.results / "upgrade.pt"
        if args.mode == "finalize":
            write_checkpoint(make_upgrade(args, checkpoint_hash), path)
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        validate_upgrade(bundle)
        state["v17"] = bundle
        write_checkpoint(state, args.output)
        print(args.output, args.output.stat().st_size, flush=True)
        return

    split = "Test" if args.mode == "test" else "Validation"
    if args.mode == "validation":
        training, train_rows = prepare(args, state, "Training")
        head = fit(training, train_rows, state["vocab"])
        del training
        write_checkpoint(head, args.run / "keyword_head.pt")
        systems = ["v16", "cached", "wide_and_keywords"]
    else:
        if "v17" not in state:
            raise ValueError("Verify and test require a finalized or assembled V17 checkpoint")
        validate_upgrade(state["v17"])
        systems = [state["v17"]["system"]]
        head = state["v17"]["keyword_head"]

    visual, rows = prepare(args, state, split)
    manifest = infer(args, state, split, visual, rows, systems, head)
    manifest.update(checkpoint_sha256=checkpoint_hash, base_sha256=BASE_HASH)
    if args.mode == "validation":
        manifest["head_sha256"] = sha(args.run / "keyword_head.pt")
    if args.mode == "verify" and manifest["sha256"][systems[0]] != state["v17"]["validation_sha256"]:
        raise ValueError("Rebuilt model predictions differ from the selected validation CSV")
    atomic_write(args.run / f"{args.mode}_manifest.json", lambda path: path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"))


if __name__ == "__main__":
    main()
