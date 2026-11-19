"""Transfer V14 caption generation to a DINOv3-Base visual encoder."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import timm
import torch
from torch import nn
from torch.nn import functional as F

from caption_models import PAD
from caption_reranker import write_predictions
from dino_captioner import load_checkpoint_encoder, samples, write_checkpoint
from fewshot_captioner import subset
from fewshot_evaluation import evaluate_fewshot
from run_v11_feedback import load_adapter
from run_v13_language import adapted_features, decoder_from
from run_v14_selection import collect, choices, ranker_from
from score_validation import paired_summary
from train_and_predict import atomic_write, device_for, encode_caption


ARCHITECTURE = "vit_base_patch16_dinov3"
MODEL_ID = "timm/vit_base_patch16_dinov3.lvd1689m"
SIZE = 384


class FeatureBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(768)
        self.map = nn.Linear(768, 768)

    def forward(self, visual):
        return self.map(self.norm(visual))


def new_encoder(weights=None):
    encoder = timm.create_model(ARCHITECTURE, pretrained=False, num_classes=0, dynamic_img_size=True)
    if weights is not None:
        from safetensors.torch import load_file
        encoder.load_state_dict(load_file(str(weights)))
    # Match the FP16 encoder values embedded in the final checkpoint, while
    # running LayerNorm and CPU operations in FP32.
    for value in encoder.state_dict().values():
        if value.is_floating_point():
            value.copy_(value.half().float())
    return encoder.eval().requires_grad_(False)


@torch.inference_mode()
def extract(encoder, rows, args, device, split, *, grid_size=8):
    if grid_size not in (8, 12, 16, 18, 24):
        raise ValueError("Use an output grid of 8, 12, 16, 18 or 24")
    output = torch.empty((len(rows), 1 + grid_size**2, 768), dtype=torch.float16)
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    encoder.to(device)
    for start in range(0, len(rows), args.image_batch):
        batch = rows[start:start + args.image_batch]
        pixels = []
        for path, _ in batch:
            with Image.open(path) as image:
                pixels.append(np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)))
        rgb = torch.from_numpy(np.stack(pixels)).to(device)
        values = (rgb.permute(0, 3, 1, 2).float() / 255 - mean) / std
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            visual = encoder.forward_features(values)
        # Four DINOv3 storage tokens follow CLS. They are not image patches.
        patches = visual[:, encoder.num_prefix_tokens:]
        grid = patches.transpose(1, 2).reshape(len(batch), 768, SIZE // 16, SIZE // 16)
        if (SIZE // 16) % grid_size:
            # Equal-area resampling weighted by patch overlap.
            side = SIZE // 16
            region = torch.arange(grid_size, device=device)[:, None] * side
            patch = torch.arange(side, device=device)[None, :] * grid_size
            overlap = ((region + side).minimum(patch + grid_size)
                       - region.maximum(patch)).clamp_min(0).float() / side
            pooled = overlap @ grid.float() @ overlap.T
        else:
            pooled = F.avg_pool2d(grid.float(), (SIZE // 16) // grid_size)
        regions = pooled.flatten(2).transpose(1, 2)
        output[start:start + len(batch)] = torch.cat((visual[:, :1], regions), dim=1).half().cpu()
        if start == 0 or start // args.image_batch % 32 == 0 or start + len(batch) == len(rows):
            print(f"DINOv3 {split}: {start + len(batch)}/{len(rows)}", flush=True)
    return output


def fit_bridge(args, features, teacher, rows, decoder, vocab, device):
    torch.manual_seed(2026)
    bridge = FeatureBridge().to(device)
    lookup = {word: i for i, word in enumerate(vocab)}
    targets = torch.tensor([encode_caption(text, lookup) for _, text in rows])
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=.001, weight_decay=.01)
    history = []
    decoder.requires_grad_(False)
    order = torch.Generator().manual_seed(2026)
    for epoch in range(1, args.align_epochs + 1):
        total = 0.
        for idx in torch.randperm(len(rows), generator=order).split(args.batch):
            inputs = features[idx].to(device=device, dtype=torch.float32)
            reference = teacher[idx].to(device=device, dtype=torch.float32)
            caption = targets[idx].to(device)
            mapped = bridge(inputs)
            loss = F.mse_loss(mapped, reference) + (1 - F.cosine_similarity(mapped, reference, dim=-1)).mean()
            loss += .25 * F.cross_entropy(decoder(mapped, caption[:, :-1]).transpose(1, 2),
                                          caption[:, 1:], ignore_index=PAD)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(bridge.parameters(), 1.)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        history.append(total / len(rows))
        print(f"Bridge {epoch}/{args.align_epochs}: {history[-1]:.5f}", flush=True)
    return bridge.eval(), targets, history


def fine_tune(args, features, targets, bridge, decoder, device, *, label="DINOv3 decoder"):
    torch.manual_seed(2026)
    decoder.requires_grad_(True).train()
    parameters = list(bridge.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.AdamW([
        {"params": bridge.parameters(), "lr": .00015},
        {"params": decoder.parameters(), "lr": .00005}], weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00001)
    generator = torch.Generator().manual_seed(2026)
    history = []
    for epoch in range(1, args.epochs + 1):
        total = 0.
        for idx in torch.randperm(len(features), generator=generator).split(args.batch):
            visual = features[idx].to(device=device, dtype=torch.float32)
            caption = targets[idx].to(device)
            logits = decoder(bridge(visual), caption[:, :-1])
            loss = F.cross_entropy(logits.transpose(1, 2), caption[:, 1:], ignore_index=PAD, label_smoothing=.04)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        schedule.step()
        history.append(total / len(features))
        print(f"{label} {epoch}/{args.epochs}: {history[-1]:.5f}", flush=True)
    return decoder.eval(), history


@torch.inference_mode()
def mapped_features(bridge, visual, device, batch):
    return torch.cat([bridge(block.to(device=device, dtype=torch.float32)).cpu()
                      for block in visual.split(batch)])


def predict(args, decoder, ranker, features, state, device):
    config = state["v14"]
    groups = collect(args, decoder, ranker, features, state["vocab"], device, width=config["width"])
    indices = choices(groups, config["weights"])
    return [row[0][idx] for row, idx in zip(groups, indices, strict=True)]


def export(args, source, encoder, bridge, decoder, history):
    # Store a single encoder, the trained bridge, decoder and the V14 selector.
    encoder_state = {name: tensor.detach().cpu().half() if tensor.is_floating_point()
                     else tensor.detach().cpu() for name, tensor in encoder.state_dict().items()}
    weights = encoder_state["blocks.0.attn.qkv.weight"]
    digest = hashlib.sha256(args.encoder_weights.read_bytes()).hexdigest()
    state = dict(vocab=source["vocab"], config=source["config"], image_size=SIZE,
                 decoder={k: v.detach().cpu() for k, v in decoder.state_dict().items()},
                 v14=source["v14"], encoder_v15=encoder_state,
                 v15=dict(architecture=ARCHITECTURE, model_id=MODEL_ID, weights_sha256=digest,
                          timm_version=timm.__version__, input_size=SIZE, patch_size=16,
                          hidden_size=weights.shape[1], history=history,
                          bridge={k: v.detach().cpu() for k, v in bridge.state_dict().items()}))
    write_checkpoint(state, args.run / "v15.pt")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "test"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--encoder-weights", type=Path)
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--align-epochs", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--image-batch", type=int, default=12)
    parser.add_argument("--decode-batch", type=int, default=8)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    args = parser.parse_args()
    if min(args.align_epochs, args.epochs, args.batch, args.image_batch, args.decode_batch) < 1:
        parser.error("Epochs and batch sizes must be positive")
    for value, upper in ((args.train_limit, 12000), (args.validation_limit, 2500)):
        if value is not None and not 2 <= value <= upper:
            parser.error(f"Sample limit must be between 2 and {upper}")
    if args.mode == "test" and (args.train_limit is not None or args.validation_limit is not None):
        parser.error("Test requires the full official split")
    if args.mode == "test" and args.encoder_weights is not None:
        parser.error("Test loads the encoder embedded in the checkpoint")
    torch.set_num_threads(4)
    device = device_for(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "v14" not in state or (args.mode == "test") != ("v15" in state):
        parser.error("Use a V14 checkpoint for compare or a V15 checkpoint for test")
    ranker = ranker_from(state, device).eval()
    decoder = decoder_from(state, device)
    bridge = FeatureBridge().to(device).eval()
    if args.mode == "test":
        encoder = new_encoder()
        encoder.load_state_dict(state["encoder_v15"])
        bridge.load_state_dict(state["v15"]["bridge"])
        rows = samples(args.data, "Test")
        visual = extract(encoder, rows, args, device, "Test")
        encoder.cpu()
        captions = predict(args, decoder, ranker, mapped_features(bridge, visual, device, args.batch), state, device)
        write_predictions(args.run / "test_predictions.csv",
                          [(path.stem, text) for (path, _), text in zip(rows, captions, strict=True)])
        return
    if args.encoder_weights is None or not args.encoder_weights.is_file():
        parser.error("--encoder-weights must name the downloaded DINOv3 safetensors file")
    train, valid = samples(args.data, "Training"), samples(args.data, "Validation")
    if args.train_limit is not None:
        train = [train[i] for i in subset(train, args.train_limit, 2026)]
    if args.validation_limit is not None:
        valid = [valid[i] for i in subset(valid, args.validation_limit, 2027)]
    old_encoder = load_checkpoint_encoder(state)
    adapter = load_adapter(state["v11"], device)
    teacher = adapted_features(args, old_encoder, adapter, train, "Training", device, torch.float16)
    baseline = adapted_features(args, old_encoder, adapter, valid, "Validation", device, torch.float32)
    old_encoder.cpu()
    del old_encoder, adapter
    baseline_text = predict(args, decoder, ranker, baseline, state, device)
    encoder = new_encoder(args.encoder_weights)
    training = extract(encoder, train, args, device, "Training")
    validation = extract(encoder, valid, args, device, "Validation")
    encoder.cpu()
    bridge, targets, alignment_history = fit_bridge(args, training, teacher, train, decoder, state["vocab"], device)
    control, control_history = fine_tune(args, teacher, targets, nn.Identity(), decoder_from(state, device),
                                         device, label="DINOv2 control")
    control_text = predict(args, control, ranker, baseline, state, device)
    del control, baseline
    del teacher
    aligned = predict(args, decoder, ranker, mapped_features(bridge, validation, device, args.batch), state, device)
    decoder, decoder_history = fine_tune(args, training, targets, bridge, decoder, device)
    exported = export(args, state, encoder, bridge, decoder, dict(alignment=alignment_history, decoder=decoder_history))
    # Validate the serialized weights so the published score matches inference.
    decoder = decoder_from(exported, device)
    bridge.load_state_dict(exported["v15"]["bridge"])
    captions = predict(args, decoder, ranker, mapped_features(bridge, validation, device, args.batch), state, device)
    systems = dict(base=baseline_text, continued=control_text, aligned=aligned, dinov3=captions)
    report = evaluate_fewshot(args.data, valid, systems, args.run, candidate="dinov3")
    with (args.run / "validation_per_image.csv").open(encoding="utf-8") as stream:
        scored_rows = list(csv.DictReader(stream))
    values = {name: np.array([float(row[f"{name}_cosine"]) for row in scored_rows]) for name in systems}
    report["comparisons"]["dinov3_vs_continued"] = paired_summary(values["dinov3"], values["continued"])
    report.update(training_images=len(train), encoder=MODEL_ID,
                  encoder_weights_sha256=exported["v15"]["weights_sha256"],
                  history=exported["v15"]["history"], checkpoint_bytes=(args.run / "v15.pt").stat().st_size)
    report["continued_training_loss"] = control_history
    atomic_write(args.run / "scores.json", lambda path: path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
