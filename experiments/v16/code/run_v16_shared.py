"""Verify V14 and mix its adapted Transformer with V6 over one frozen encoder."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(EXPERIMENTS / "v14" / "code"), str(EXPERIMENTS / "v15" / "code")]
import torch
import numpy as np
from torch import nn
from adaptive_decoder import AdaptiveDecoder, BASE_REVISION, _legacy_attention_names
from adaptive_visual import extract_features
from caption_reranker import write_predictions
from dino_captioner import encoder_digest, load_checkpoint_encoder, write_checkpoint
from ensemble_decoder import EnsembleDecoder
from fewshot_captioner import as_text
from run_v11_feedback import load_adapter
from run_v13_language import decoder_from
from run_v14_selection import collect, choices, ranker_from
from train_and_predict import atomic_write, device_for


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class VisualDecoder(nn.Module):
    def __init__(self, transformer, ensemble=None):
        super().__init__()
        self.transformer, self.ensemble = transformer, ensemble

    def generate_candidates(self, image, width=3):
        if self.ensemble is None:
            return self.transformer.generate_candidates(image[:, 65:], width=width)
        return self.ensemble.generate_candidates(image[:, :65], width=width,
                                                  transformer_features=image[:, 65:])

    def generate(self, image):
        sequences, _ = self.generate_candidates(image, width=3)
        return [row[0] for row in sequences]


class VisualRanker(nn.Module):
    def __init__(self, ranker):
        super().__init__()
        self.ranker = ranker

    def forward(self, image, words):
        return self.ranker(image[:, 65:], words)


@torch.inference_mode()
def features(args, state, rows, split, device):
    cache = args.feature_dir / f"{split}.npy"
    metadata = args.feature_dir / f"{split}.json"
    identity = dict(ids=[path.stem for path, _ in rows], encoder_sha256=encoder_digest(state["encoder"]),
                    adapter_sha256=encoder_digest(state["v11"]["adapter"]), image_size=336,
                    coarse_grid=8, detail_grid=12, layout="raw65+adapted65", dtype="float32")
    if cache.exists() and metadata.exists():
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        values = np.load(cache, mmap_mode="r+")
        if saved != identity or values.shape != (len(rows), 130, 768) or values.dtype != np.float32:
            raise ValueError("Incompatible dual-visual cache")
        return torch.from_numpy(values)
    encoder = load_checkpoint_encoder(state).to(device)
    adapter = load_adapter(state["v11"], device)
    args.feature_dir.mkdir(parents=True, exist_ok=True)
    # File-backed storage avoids committing ~1 GB of RAM on Windows.
    mapped = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float32, shape=(len(rows), 130, 768))
    visual = torch.from_numpy(mapped)
    for start in range(0, len(rows), 64):
        raw = extract_features(encoder, rows[start:start + 64], device, args.image_batch, 336, detail_grid=12)
        for offset in range(0, len(raw), args.decode_batch):
            block = raw[offset:offset + args.decode_batch].to(device=device, dtype=torch.float32)
            adapted, _ = adapter(block)
            end = start + offset + len(block)
            visual[start + offset:end] = torch.cat((block[:, :65], adapted), dim=1).cpu()
        print(f"{split}: dual visual features {min(start + len(raw), len(rows))}/{len(rows)}", flush=True)
    encoder.cpu()
    adapter.cpu()
    mapped.flush()
    atomic_write(metadata, lambda path: path.write_text(json.dumps(identity), encoding="utf-8"))
    return visual


def make_state(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "v14" not in state or state.get("v13", {}).get("arm") != "sft":
        raise ValueError("Use the supplied V14 SFT/ranker checkpoint")
    if "encoder" in state:
        state["encoder"] = _legacy_attention_names(state["encoder"])
    if "v16" not in state:
        if args.mode != "validation" or args.gru is None:
            raise ValueError("Initial validation requires --gru pointing to the full V6 checkpoint")
        base = torch.load(args.gru, map_location="cpu", weights_only=True)
        if (state["vocab"] != base["vocab"] or state["image_size"] != 336 or state["grid_size"] != 8
                or state["config"]["hidden_size"] != 768 or state["v11"].get("detail_grid") != 12
                or encoder_digest(state["encoder"]) != encoder_digest(_legacy_attention_names(base["encoder"]))):
            raise ValueError("V14 and V6 must share exactly the encoder, vocabulary and image geometry")
        state["v16"] = dict(gru=base["decoder"], gru_weight=.5,
                            v14_sha256=file_hash(args.checkpoint), v6_sha256=file_hash(args.gru))
        floating = [tensor for tensor in state["encoder"].values() if tensor.is_floating_point()]
        if not all(tensor.dtype == torch.float16 for tensor in floating):
            raise ValueError("The shared encoder must use its verified FP16 stored weights")
        state["half_encoder_checkpoint"] = True
    if state["v16"]["gru_weight"] != .5:
        raise ValueError("This fixed V16 protocol requires a 50:50 probability mixture")
    return state


@torch.inference_mode()
def infer(args, state, visual, rows, device):
    transformer = decoder_from(state, device)
    gru = AdaptiveDecoder(len(state["vocab"]), 768).to(device).eval()
    gru.load_state_dict(state["v16"]["gru"])
    ensemble = EnsembleDecoder(gru, transformer, gru_weight=.5).eval()
    check = visual[:4].to(device)
    for weight, model, image in ((1., gru, check[:, :65]), (0., transformer, check[:, 65:])):
        endpoint = EnsembleDecoder(gru, transformer, gru_weight=weight).eval()
        actual = endpoint.generate(check[:, :65], transformer_features=check[:, 65:])
        if as_text(actual, state["vocab"]) != as_text(model.generate(image), state["vocab"]):
            raise ValueError(f"Dual-visual endpoint {weight} disagrees with its single decoder")
    original = VisualDecoder(transformer).eval()
    mixed = VisualDecoder(transformer, ensemble).eval()
    ranker = VisualRanker(ranker_from(state, device).eval()).eval()
    systems = (["v14", "ensemble", "reranked"] if args.mode == "validation" and not args.selected_only
               else [state["v16"]["selected_system"]])
    outputs, timings = {}, {}
    for name in systems:
        started = time.monotonic()
        if name == "ensemble":
            texts = []
            for block in visual.split(args.decode_batch):
                texts.extend(as_text(mixed.generate(block.to(device)), state["vocab"]))
        else:
            model = original if name == "v14" else mixed
            groups = collect(args, model, ranker, visual, state["vocab"], device, width=state["v14"]["width"])
            selected = choices(groups, state["v14"]["weights"])
            texts = [row[0][choice] for row, choice in zip(groups, selected, strict=True)]
        if len(texts) != len(rows) or any(not text.strip() for text in texts):
            raise ValueError("Invalid prediction coverage")
        path = args.run / (f"validation_{name}.csv" if args.mode == "validation" else "test_predictions.csv")
        write_predictions(path, [(image.stem, text) for (image, _), text in zip(rows, texts, strict=True)])
        outputs[name] = file_hash(path)
        timings[name] = time.monotonic() - started
        print(f"{name}: {len(texts)} captions in {timings[name]:.1f}s", flush=True)
    if args.mode == "validation" and not args.selected_only:
        checkpoint = args.run / "candidate.pt"
        write_checkpoint(state, checkpoint)
    else:
        checkpoint = args.checkpoint
    manifest = dict(checkpoint_sha256=file_hash(checkpoint), images=len(rows), predictions_sha256=outputs,
                    seconds=timings, gru_weight=.5, ranker_weights=list(state["v14"]["weights"]),
                    image_batch=args.image_batch, decode_batch=args.decode_batch)
    atomic_write(args.run / f"{args.mode}_manifest.json", lambda path: path.write_text(json.dumps(manifest, indent=2), encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validation", "test", "finalize", "export", "assemble"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gru", type=Path)
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--run", type=Path, default=Path("runs/v16"))
    parser.add_argument("--feature-dir", type=Path, default=Path("runs/v16-features"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--selected-only", action="store_true", help="Reproduce only a finalized validation candidate")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu", "mps", "auto"))
    parser.add_argument("--image-batch", type=int, default=12)
    parser.add_argument("--decode-batch", type=int, default=16)
    args = parser.parse_args()
    if min(args.image_batch, args.decode_batch) < 1:
        parser.error("Batch sizes must be positive")
    if args.mode in {"finalize", "export", "assemble"} and args.output is None:
        parser.error("Supply --output")
    if args.output and args.output.resolve() == args.checkpoint.resolve():
        parser.error("Use a distinct output checkpoint")
    torch.set_num_threads(3)
    device = device_for(args.device)
    state = make_state(args)
    if args.mode == "finalize":
        if args.selection is None:
            parser.error("Supply the locked --selection")
        selected = json.loads(args.selection.read_text(encoding="utf-8"))
        chosen = Path(selected["selected"].replace("\\", "/"))
        names = {str((args.run / f"validation_{name}.csv").resolve()): name for name in ("v14", "ensemble", "reranked")}
        if str(chosen.resolve()) not in names or file_hash(chosen) != selected["selected_sha256"]:
            raise ValueError("Selection must be an unchanged candidate from this V16 run")
        name = names[str(chosen.resolve())]
        manifest = json.loads((args.run / "validation_manifest.json").read_text(encoding="utf-8"))
        if (manifest["checkpoint_sha256"] != file_hash(args.checkpoint)
                or manifest["predictions_sha256"][name] != selected["selected_sha256"]
                or manifest["gru_weight"] != .5
                or manifest["ranker_weights"] != list(state["v14"]["weights"])
                or file_hash(args.run / "validation_v14.csv") != selected["baseline_sha256"]):
            raise ValueError("Selection does not match this model")
        state["v16"].update(selected_system=name, selection_sha256=file_hash(args.selection),
                            selected_predictions_sha256=selected["selected_sha256"])
        write_checkpoint(state, args.output)
        return
    if args.mode == "export":
        state["encoder_sha256"] = encoder_digest(state.pop("encoder"))
        write_checkpoint(state, args.output)
        return
    if args.mode == "assemble":
        from transformers import Dinov2Model
        model = Dinov2Model.from_pretrained(str(args.encoder) if args.encoder else "facebook/dinov2-base",
                                           revision=None if args.encoder else BASE_REVISION)
        weights = {name: value.half() if value.is_floating_point() else value for name, value in model.state_dict().items()}
        weights = _legacy_attention_names(weights)
        if encoder_digest(weights) != state["encoder_sha256"]:
            raise ValueError("Frozen encoder does not match the exported SHA-256")
        state["encoder"] = weights
        del state["encoder_sha256"]
        write_checkpoint(state, args.output)
        return
    if (args.mode == "test" or args.selected_only) and "selected_system" not in state["v16"]:
        parser.error("Finalize the selected configuration before Test inference")
    split = args.mode.title()
    rows = [(path, "") for path in sorted((args.data / split).glob("*.jpg"))]
    if len(rows) != {"Validation": 2500, "Test": 2625}[split] or len({path.stem for path, _ in rows}) != len(rows):
        raise ValueError("Incomplete or duplicate image IDs")
    visual = features(args, state, rows, split, device)
    infer(args, state, visual, rows, device)


if __name__ == "__main__":
    main()
