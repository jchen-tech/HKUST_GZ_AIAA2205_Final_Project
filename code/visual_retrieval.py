"""ImageNet EfficientNet-B3 with a training-caption retrieval decoder.

Run "train" to fit the word predictor and write a self-contained checkpoint.
Run "validation" or "test" with that checkpoint to export image descriptions.
"""

import argparse
import csv
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3
from torchvision.transforms import InterpolationMode, Normalize, Resize, ToTensor, Compose


STOP_WORDS = set("a an the is are of with from and to it that this there its".split())
PREPROCESS = Compose([
    Resize((288, 288), interpolation=InterpolationMode.BICUBIC),
    ToTensor(),
    Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def rows_for(data, split):
    if split == "Test":
        files = sorted((data / split).glob("*.jpg"))
        return [(f.stem, f, "") for f in files]
    with (data / f"{split}_Labels.csv").open(encoding="utf-8-sig", newline="") as handle:
        return [(Path(row["image_filename"]).stem, data / split / row["image_filename"], row["description"])
                for row in csv.DictReader(handle)]


def read_rgb(path):
    with Image.open(path) as image:
        return PREPROCESS(image.convert("RGB"))


def atomic_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, staging)
    staging.replace(path)


@torch.inference_mode()
def encode(backbone, rows, device, batch_size, region_cache):
    global_features, regions = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = iter(row[1] for row in rows)
        pending = [pool.submit(read_rgb, path) for path in islice(paths, batch_size)]
        while pending:
            current = pending
            pending = [pool.submit(read_rgb, path) for path in islice(paths, batch_size)]
            images = torch.stack([job.result() for job in current]).to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                fmap = backbone.features[:-1](images)
                feature = backbone.avgpool(backbone.features[-1](fmap)).flatten(1)
            global_features.append(feature.half().cpu())
            if region_cache:
                regions.append(F.adaptive_avg_pool2d(fmap.float(), (4, 4)).flatten(2).transpose(1, 2).half().cpu())
            if len(global_features) % 24 == 0:
                print(f"Encoded {len(global_features) * batch_size}/{len(rows)}", flush=True)
    features = torch.cat(global_features)
    if region_cache:
        atomic_save({"ids": [r[0] for r in rows], "global_features": features,
                     "regions": torch.cat(regions)}, region_cache)
    return features


def caption_terms(caption):
    words = [w for w in re.findall(r"[a-z]+", caption.lower()) if w not in STOP_WORDS]
    return set(words) | {u + " " + v for u, v in zip(words, words[1:])}


def text_gallery(captions):
    terms = [caption_terms(caption) for caption in captions]
    counts = Counter(term for doc in terms for term in doc)
    vocab = {term: i for i, term in enumerate(sorted(t for t, count in counts.items() if count >= 4))}
    weights = torch.tensor([(len(captions) + 1) / (counts[t] + 1) for t in vocab]).log().add(1).sqrt()
    for term, i in vocab.items():
        if " " in term:
            weights[i] *= 0.6
    gallery = torch.zeros(len(captions), len(vocab))
    for i, doc in enumerate(terms):
        cols = [vocab[t] for t in doc if t in vocab]
        gallery[i, cols] = weights[cols]
    return F.normalize(gallery)


def fit_head(features, captions):
    text = text_gallery(captions)
    image = F.normalize(features.float())
    x_mean, y_mean = image.mean(0), text.mean(0)
    centered = image - x_mean
    gram = centered.T @ centered
    gram.diagonal().add_(3.0)
    projection = torch.linalg.solve(gram, centered.T @ (text - y_mean))
    return {"projection": projection.half(), "offset": (y_mean - x_mean @ projection),
            "visual_bank": image.half(), "captions": captions}


def rank(features, head, device):
    # Each training image supplies one paired English sentence. Linear ridge
    # predicts its content terms, and local neighbours contribute a second vote.
    gallery = text_gallery(head["captions"]).to(device)
    bank = head["visual_bank"].float().to(device)
    proj = head["projection"].float().to(device)
    offset = head["offset"].to(device)
    answers = []
    for batch in features.split(64):
        image = F.normalize(batch.float().to(device))
        scores = image @ bank.T
        val, idx = scores.topk(min(32, len(bank)), dim=1)
        local = ((val / 0.065).softmax(1).unsqueeze(-1) * gallery[idx]).sum(1)
        lexical = (0.72 * (image @ proj + offset) + 0.28 * local) @ gallery.T
        ids = (lexical + 0.08 * scores).argmax(1).tolist()
        answers.extend(head["captions"][i] for i in ids)
    return answers


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(args.threads)
    print(f"Visual retrieval using {device}", flush=True)
    train = args.mode == "train"
    if train:
        weights = None if args.encoder_weights else EfficientNet_B3_Weights.IMAGENET1K_V1
        backbone = efficientnet_b3(weights=weights)
        if args.encoder_weights:
            backbone.load_state_dict(torch.load(args.encoder_weights, weights_only=True, map_location="cpu"))
        backbone.classifier = torch.nn.Identity()
    else:
        saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        backbone = efficientnet_b3(weights=None)
        backbone.classifier = torch.nn.Identity()
        backbone.load_state_dict(saved["encoder"])
    backbone.to(device).eval()
    split = {"train": "Training", "validation": "Validation", "test": "Test"}[args.mode]
    rows = rows_for(args.data, split)
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError(f"{split}: missing images or duplicate ids")
    # Export optional feature cache for experiments; never reuse a cache
    # implicitly with a different encoder or preprocessing configuration.
    cache = args.feature_dir / f"{split}.pt" if args.feature_dir else None
    features = encode(backbone, rows, device, args.batch_size, cache)
    if train:
        head = fit_head(features, [r[2].strip() for r in rows])
        atomic_save({"encoder": backbone.cpu().state_dict(), "head": head}, args.checkpoint)
        if args.checkpoint.stat().st_size >= 200_000_000:
            raise ValueError("Course checkpoint size limit exceeded")
        print(f"Saved {args.checkpoint} ({args.checkpoint.stat().st_size:,} bytes)", flush=True)
    else:
        answers = rank(features, saved["head"], device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        staging = args.output.with_suffix(".csv.tmp")
        with staging.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["image_id", "description"])
            writer.writerows((r[0], answer) for r, answer in zip(rows, answers))
        staging.replace(args.output)
        print(f"Wrote {len(answers)} predictions to {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "validation", "test"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--encoder-weights", type=Path, help="Optional torchvision ImageNet-B3 state_dict for offline training")
    parser.add_argument("--feature-dir", type=Path, help="Export global and 4x4 spatial features")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.mode != "train" and not args.output:
        parser.error("--output required when predicting")
    run(args)
