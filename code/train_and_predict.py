"""Train, inspect, or run inference with an AIAA 2205 captioner."""
import argparse
from collections import Counter, defaultdict
import csv
from contextlib import contextmanager
import os
import json
from pathlib import Path
import re
import signal
import time

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms
from torchvision.transforms import functional as image_ops

from caption_models import ARCHITECTURES, BOS, EOS, MAX_WORDS, PAD, UNK, WEIGHTS, build_captioner
from image_hierarchy import DEFAULT_THRESHOLDS, MIN_S1_IMAGES, MIN_S2_IMAGES

RAW_TRANSFORM = transforms.Compose([transforms.Resize((224, 224), antialias=True), transforms.ToTensor()])
DEFAULT_RESTORATION_EPOCHS = 2
STOP = False


def stop_requested(*_):
    global STOP
    STOP = True


def tokens(sentence):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", sentence.lower())


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    write(temporary)
    temporary.replace(path)


class Images(Dataset):
    def __init__(self, root, split, architecture="baseline"):
        self.folder = root / split
        self.transform = WEIGHTS.transforms() if architecture == "baseline" else RAW_TRANSFORM
        if split == "Test":
            self.rows = [(path.name, "") for path in sorted(self.folder.glob("*.jpg"))]
        else:
            with (root / f"{split}_Labels.csv").open(encoding="utf-8-sig", newline="") as file:
                self.rows = [(row["image_filename"], row["description"]) for row in csv.DictReader(file)]
        expected = {"Training": 12000, "Validation": 2500, "Test": 2625}[split]
        ids = {Path(name).stem for name, _ in self.rows}
        if len(self.rows) != expected or len(ids) != expected:
            raise ValueError(f"{split} must contain {expected} unique image IDs")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        name, _ = self.rows[index]
        with Image.open(self.folder / name) as image:
            return self.transform(image.convert("RGB"))


def device_for(request):
    if request != "auto":
        return torch.device(request)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode_caption(sentence, lookup):
    ids = [lookup.get(word, UNK) for word in tokens(sentence)[:MAX_WORDS]]
    sequence = [BOS, *ids, EOS]
    return sequence + [PAD] * (MAX_WORDS + 2 - len(sequence))


def predict(model, images, vocab, args, path, report, cached_features=None):
    model.eval()
    rows = []
    device = next(model.parameters()).device
    source = images if cached_features is None else cached_features
    for batch in DataLoader(source, batch_size=args.batch_size):
        if STOP:
            return False
        with torch.no_grad():
            visual = batch.to(device)
            if cached_features is None:
                visual = model.encode_images(visual)
            sequences = model.generate(visual)
        for sequence in sequences:
            words = []
            for token in sequence:
                if token == EOS:
                    break
                words.append(vocab[token])
            rows.append((Path(images.rows[len(rows)][0]).stem, " ".join(words)))
        report("predicting", processed=len(rows), total=len(images))
    if STOP:
        return False

    def write_csv(target):
        with target.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["image_id", "description"])
            writer.writerows(rows)

    atomic_write(path, write_csv)
    return True


def corrupted_patches(images, generator):
    """Use unmodified training pixels as targets for synthetic corruption."""
    patch_size = 96
    top = int(torch.randint(images.shape[-2] - patch_size + 1, (), generator=generator))
    left = int(torch.randint(images.shape[-1] - patch_size + 1, (), generator=generator))
    targets = images[..., top:top + patch_size, left:left + patch_size]
    shape = (len(targets), 1, 1, 1)
    # 0: identity, 1: noise, 2: blur, 3: both.
    kind = torch.randint(4, shape, generator=generator)
    blur = image_ops.gaussian_blur(targets, [5, 5], [1.05, 1.05])
    blend = (0.35 + 0.65 * torch.rand(shape, generator=generator)) * kind.ge(2)
    sigma = (0.01 + 0.05 * torch.rand(shape, generator=generator)) * kind.remainder(2)
    noise = torch.randn(targets.shape, generator=generator) * sigma
    return (torch.lerp(targets, blur, blend) + noise).clamp(0, 1), targets


def epoch_indices(size, epoch):
    generator = torch.Generator().manual_seed(2026 + epoch)
    return torch.randperm(size, generator=generator).tolist()


def fit_restorer(restorer, training, args, device, epochs, saved, save_resume, report):
    optimizer = torch.optim.AdamW(restorer.parameters(), lr=0.001)
    epoch_start = saved["epoch"] if saved else 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
    steps = (len(training) + args.batch_size - 1) // args.batch_size
    restorer.train()
    print(f"图像复原 CNN · {epochs} 轮。训练 token 在描述生成阶段开始统计。", flush=True)
    for epoch in range(epoch_start, epochs):
        offset = saved["batch"] if saved and epoch == epoch_start else 0
        indices = epoch_indices(len(training), epoch)[offset * args.batch_size:]
        loader = DataLoader(training, batch_size=args.batch_size, sampler=indices)
        loss_sum = saved["loss_sum"] if saved and epoch == epoch_start else 0.0
        image_count = saved["loss_count"] if saved and epoch == epoch_start else 0
        for batch_index, images in enumerate(loader, offset):
            if STOP:
                save_resume(optimizer, "restoration", epoch, batch_index,
                            loss_sum=loss_sum, loss_count=image_count)
                return False
            generator = torch.Generator().manual_seed(12026 + epoch * steps + batch_index)
            degraded, targets = corrupted_patches(images, generator)
            optimizer.zero_grad(set_to_none=True)
            restored = restorer(degraded.to(device))
            loss = nn.functional.l1_loss(restored, targets.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(images)
            image_count += len(images)
            report("loading_encoder", stage="restoration",
                   processed=epoch * steps + batch_index + 1, total=epochs * steps)
        save_resume(optimizer, "restoration", epoch + 1, 0)
        print(f"复原 CNN 第 {epoch + 1}/{epochs} 轮 · 像素 L1 {loss_sum / image_count:.5f}", flush=True)
        if STOP:
            return False
    return True


@torch.no_grad()
def extract_features(model, images, args, device, report, *, offset, total, dtype):
    stored = None
    processed = 0
    for batch in DataLoader(images, batch_size=args.batch_size):
        if STOP:
            return None
        features = model.encode_images(batch.to(device)).to(device="cpu", dtype=dtype)
        if stored is None:
            stored = torch.empty((len(images), *features.shape[1:]), dtype=dtype)
        stored[processed:processed + len(features)] = features
        processed += len(features)
        report("extracting_features", stage="features", processed=offset + processed, total=total)
    return stored


@torch.no_grad()
def validation_loss(model, dataset, batch_size, device, loss_fn):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for features, text in DataLoader(dataset, batch_size=batch_size):
        if STOP:
            return None
        total_tokens += int(text[:, 1:].ne(PAD).sum())
        text = text.to(device)
        logits = model(features.to(device), text[:, :-1])
        total_loss += loss_fn(logits.flatten(0, 1), text[:, 1:].flatten()).item()
    return total_loss / total_tokens


@torch.no_grad()
def routing_summary(hierarchy, features, images, device, *, include_examples=False,
                    include_assignments=False):
    s1_members, s2_members = defaultdict(list), defaultdict(list)
    assignments = []
    s1_scores, s2_scores = [], []
    for start, batch in enumerate(features.split(128)):
        if STOP:
            return None
        s1, s2, batch_s1_scores, batch_s2_scores = hierarchy.route_with_scores(batch.to(device))
        parents, children = s1.cpu().tolist(), s2.cpu().tolist()
        first_scores = batch_s1_scores.float().cpu().tolist()
        second_scores = batch_s2_scores.float().cpu().tolist()
        for index, (parent, child, first_score, second_score) in enumerate(
                zip(parents, children, first_scores, second_scores), start * 128):
            s1_members[parent].append(index)
            s2_members[child].append(index)
            if parent:
                s1_scores.append(first_score)
            if child:
                s2_scores.append(second_score)
            if include_assignments:
                assignments.append(dict(
                    image_id=Path(images.rows[index][0]).stem,
                    s1=parent,
                    s2=child,
                    s1_cosine=round(first_score, 6),
                    s2_cosine=round(second_score, 6) if parent else None,
                ))
    s1_total = len(features) - len(s1_members[0])
    s2_total = len(features) - len(s2_members[0])

    def score_summary(values):
        if not values:
            return dict(mean=None, p10=None, median=None, p90=None)
        values = torch.tensor(values)
        quantiles = torch.quantile(values, torch.tensor([0.1, 0.5, 0.9])).tolist()
        return dict(mean=round(values.mean().item(), 6), p10=round(quantiles[0], 6),
                    median=round(quantiles[1], 6), p90=round(quantiles[2], 6))

    summary = dict(images=len(features), s1_routed=s1_total, s2_routed=s2_total,
                   s1_only=s1_total - s2_total, global_fallback=len(features) - s1_total,
                   s1_cosine=score_summary(s1_scores), s2_cosine=score_summary(s2_scores))
    if include_assignments:
        summary["assignments"] = assignments
    if include_examples:
        stopwords = set("a an the of in on is are and with to as at by from that this for its".split())

        def examples(groups):
            details = []
            for group_id, indices in sorted(groups.items()):
                if STOP:
                    return None
                if group_id == 0:
                    continue
                words = Counter(word for index in indices for word in tokens(images.rows[index][1])
                                if word not in stopwords)
                details.append(dict(id=group_id, images=len(indices),
                                    examples=[Path(images.rows[index][0]).stem for index in indices[:3]],
                                    frequent_caption_words=words.most_common(5)))
            return details

        summary["s1_groups"] = examples(s1_members)
        summary["s2_groups"] = examples(s2_members)
        if STOP:
            return None
        parents = hierarchy.s2_parents.cpu().tolist()
        for group in summary["s2_groups"]:
            group["parent"] = parents[group["id"] - 1]
    return summary


def train(args, report, device):
    resume_path = args.run / "resume.pt"
    saved = torch.load(resume_path, map_location="cpu", weights_only=True) if args.resume else None
    saved_architecture = saved.get("architecture", "baseline") if saved else "baseline"
    architecture = args.architecture or saved_architecture
    if saved and architecture != saved_architecture:
        raise ValueError(f"Run contains a {saved_architecture} checkpoint. Use its architecture or a new run path.")
    saved_restoration_epochs = saved.get("restoration_epochs", DEFAULT_RESTORATION_EPOCHS) if saved else None
    restoration_epochs = args.restoration_epochs or saved_restoration_epochs or DEFAULT_RESTORATION_EPOCHS
    if saved and architecture in {"restoration", "hierarchical"} and restoration_epochs != saved_restoration_epochs:
        raise ValueError("Resume requires the same number of restoration epochs.")
    stage = saved.get("stage", "caption") if saved else "caption"
    if saved and stage == "caption" and saved["epoch"] + bool(saved["batch"]) > args.epochs:
        raise ValueError("Requested epochs cannot be smaller than the saved training progress.")

    training = Images(args.data, "Training", architecture)
    validation = Images(args.data, "Validation", architecture)
    vocab_counts = Counter(word for _, text in training.rows for word in tokens(text))
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(
        word for word, count in vocab_counts.items() if count >= 3
    )
    if len(vocab) <= 4:
        raise ValueError("The training labels did not yield any words for the decoder.")
    lookup = {word: index for index, word in enumerate(vocab)}
    if saved and (saved["vocab"] != vocab or saved["batch_size"] != args.batch_size):
        raise ValueError("Resume requires the same training vocabulary and batch size.")

    state = saved["model"] if saved else None
    model_version = saved.get("model_version", 1) if saved else (2 if architecture == "hierarchical" else 1)
    thresholds = DEFAULT_THRESHOLDS
    if architecture == "hierarchical":
        requested = (args.s1_threshold, args.s2_threshold)
        reference = state["hierarchy.thresholds"].tolist() if saved else DEFAULT_THRESHOLDS
        if saved and any(value is not None and abs(value - old) > 1e-7 for value, old in zip(requested, reference)):
            raise ValueError("Resume requires the same S1 and S2 thresholds. Use a new run path to compare thresholds.")
        thresholds = tuple(old if value is None else value for value, old in zip(requested, reference))

    report("loading_encoder", stage="loading", tokens=saved["tokens"] if saved else 0)
    model = build_captioner(architecture, len(vocab), pretrained=not saved, thresholds=thresholds, state=state,
                            confidence_gating=model_version >= 2).to(device)
    if saved:
        model.load_state_dict(saved["model"])

    def save_resume(optimizer, stage, epoch, batch, *, tokens=0, loss_sum=0.0, loss_count=0):
        snapshot = dict(architecture=architecture, model_version=model_version,
                        restoration_epochs=restoration_epochs,
                        model=model.state_dict(), vocab=vocab, optimizer=optimizer.state_dict(),
                        stage=stage, epoch=epoch, batch=batch, tokens=tokens,
                        batch_size=args.batch_size, loss_sum=loss_sum, loss_count=loss_count)
        atomic_write(resume_path, lambda path: torch.save(snapshot, path))

    if model.restorer is not None:
        if not saved or stage == "restoration":
            if not fit_restorer(model.restorer, training, args, device, restoration_epochs,
                                saved, save_resume, report):
                return False
            saved = None
        model.restorer.requires_grad_(False)

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
    epoch_start, batch_start, token_count = 0, 0, 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        epoch_start, batch_start, token_count = saved["epoch"], saved["batch"], saved["tokens"]
    else:
        save_resume(optimizer, "caption", 0, 0)

    predictions_path = args.run / "validation_predictions.csv"
    if epoch_start == args.epochs:
        return predict(model, validation, vocab, args, predictions_path, report)

    model.eval()
    total_images = len(training) + len(validation)
    print(f"{architecture} · 提取训练和验证图像特征。", flush=True)
    storage_dtype = torch.float32 if architecture == "baseline" else torch.float16
    features = extract_features(model, training, args, device, report,
                                offset=0, total=total_images, dtype=storage_dtype)
    if features is None or STOP:
        return False
    validation_features = extract_features(model, validation, args, device, report,
                                           offset=len(training), total=total_images, dtype=torch.float32)
    if validation_features is None or STOP:
        return False

    if architecture == "hierarchical":
        hierarchy = model.hierarchy
        routing_path = args.run / "routing.json"
        needs_fit = not bool(hierarchy.fitted)
        if needs_fit:
            print(f"学习 S1/S2 图像分组 · 余弦阈值 {thresholds[0]:.3f} / {thresholds[1]:.3f}。", flush=True)

            def cluster_progress(done, total):
                report("extracting_features", stage="clustering", processed=done, total=total)

            if not hierarchy.fit(features, lambda: STOP, cluster_progress):
                return False
            save_resume(optimizer, "caption", 0, 0)
        if needs_fit or not routing_path.exists():
            training_routes = routing_summary(hierarchy, features, training, device, include_examples=True)
            validation_routes = routing_summary(hierarchy, validation_features, validation, device,
                                                include_assignments=True)
            if training_routes is None or validation_routes is None or STOP:
                return False
            summary = dict(s1_threshold=round(thresholds[0], 6), s2_threshold=round(thresholds[1], 6),
                           s1_min_images=MIN_S1_IMAGES, s2_min_images=MIN_S2_IMAGES,
                           training=training_routes, validation=validation_routes)
            atomic_write(routing_path, lambda path: path.write_text(json.dumps(summary, indent=2) + "\n"))
            print(f"验证路由 · S1 {validation_routes['s1_routed']}/{len(validation)} · "
                  f"S2 {validation_routes['s2_routed']}/{len(validation)} · {routing_path}", flush=True)

    captions = torch.tensor([encode_caption(text, lookup) for _, text in training.rows])
    validation_captions = torch.tensor([encode_caption(text, lookup) for _, text in validation.rows])
    dataset = TensorDataset(features, captions)
    validation_data = TensorDataset(validation_features, validation_captions)
    epoch_tokens = int(captions[:, 1:].ne(PAD).sum())
    batch_total = (len(dataset) + args.batch_size - 1) // args.batch_size
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    metrics_path = args.run / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    for epoch in range(epoch_start, args.epochs):
        model.train()
        offset = batch_start if epoch == epoch_start else 0
        indices = epoch_indices(len(dataset), epoch)[offset * args.batch_size:]
        loader = DataLoader(dataset, batch_size=args.batch_size, sampler=indices)
        loss_sum = saved.get("loss_sum", 0.0) if saved and epoch == epoch_start else 0.0
        loss_count = saved.get("loss_count", 0) if saved and epoch == epoch_start else 0
        for batch_index, (visual, text) in enumerate(loader, offset):
            if STOP:
                save_resume(optimizer, "caption", epoch, batch_index, tokens=token_count,
                            loss_sum=loss_sum, loss_count=loss_count)
                print(f"Saved checkpoint before epoch {epoch + 1}, batch {batch_index + 1}.", flush=True)
                return False
            batch_tokens = int(text[:, 1:].ne(PAD).sum())
            text = text.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(visual.to(device=device, dtype=torch.float32), text[:, :-1])
            batch_loss = loss_fn(logits.flatten(0, 1), text[:, 1:].flatten())
            (batch_loss / batch_tokens).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch_loss_value = batch_loss.item()
            loss_sum += batch_loss_value
            loss_count += batch_tokens
            token_count += batch_tokens
            report("training", stage="caption", epoch=epoch + 1, epochs=args.epochs,
                   processed=epoch * batch_total + batch_index + 1, total=args.epochs * batch_total,
                   tokens=token_count, loss=round(batch_loss_value / batch_tokens, 4))

        validation_mean = validation_loss(model, validation_data, args.batch_size, device, loss_fn)
        if validation_mean is None:
            save_resume(optimizer, "caption", epoch, batch_total, tokens=token_count,
                        loss_sum=loss_sum, loss_count=loss_count)
            return False

        checkpoint = args.run / "model" / f"epoch-{epoch + 1}.pt"

        def save_model(path):
            torch.save(dict(architecture=architecture, model_version=model_version,
                            model=model.state_dict(), vocab=vocab), path)
            if path.stat().st_size >= 200_000_000:
                raise ValueError("Checkpoint exceeds the course size limit.")

        atomic_write(checkpoint, save_model)
        # Old checkpoints can resume from the middle of an epoch without loss totals.
        train_mean = loss_sum / loss_count if loss_count == epoch_tokens else None
        metrics[str(epoch + 1)] = dict(train_loss=train_mean, validation_loss=validation_mean, tokens=token_count)
        atomic_write(metrics_path, lambda path: path.write_text(json.dumps(metrics, indent=2) + "\n"))
        save_resume(optimizer, "caption", epoch + 1, 0, tokens=token_count)
        training_text = f"{train_mean:.4f}" if train_mean is not None else "n/a"
        print(f"第 {epoch + 1}/{args.epochs} 轮 · 训练 CE {training_text} · 验证 CE {validation_mean:.4f}"
              f" · {checkpoint}", flush=True)
        if STOP:
            return False

    return predict(model, validation, vocab, args, predictions_path, report,
                   cached_features=validation_features)


@torch.no_grad()
def preview_restoration(model, images, image_id, folder):
    if model.restorer is None:
        raise ValueError("Preview requires a checkpoint with an image restoration CNN.")
    index = next((index for index, (name, _) in enumerate(images.rows) if Path(name).stem == image_id), None)
    if index is None:
        raise ValueError(f"No validation image with ID {image_id}.")
    original = images[index]
    device = next(model.parameters()).device
    model.eval()
    restored = model.restorer(original.unsqueeze(0).to(device))[0].cpu()
    for name, image in (("input.png", original), ("restored.png", restored)):
        atomic_write(folder / name, lambda path: image_ops.to_pil_image(image).save(path, format="PNG"))
    print(f"Saved input.png and restored.png for {image_id} in {folder}.", flush=True)


@contextmanager
def exclusive_run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".run.lock").open("a") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (PermissionError, BlockingIOError) as error:
            raise SystemExit(f"Another process is using {folder}") from error
        yield


def run(args):
    if args.mode == "train" and not args.resume and (args.run / "resume.pt").exists():
        raise SystemExit("Run already has a checkpoint; use --resume or a new --run path.")
    torch.manual_seed(2026)
    device = device_for(args.device)
    status = dict(device=str(device), tokens=0)

    def report(phase, **fields):
        if phase not in {"complete", "stopped", "failed"} and phase != status.get("phase"):
            for key in ("processed", "total", "epoch", "epochs"):
                status.pop(key, None)
        status.update(phase=phase, updated_at=time.time(), **fields)
        if device.type == "mps":
            status["gpu_bytes"] = torch.mps.current_allocated_memory()
        elif device.type == "cuda":
            status["gpu_bytes"] = torch.cuda.memory_allocated(device)
        atomic_write(args.run / "status.json", lambda path: path.write_text(json.dumps(status)))

    try:
        if args.mode == "train":
            completed = train(args, report, device)
        else:
            saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
            architecture = saved.get("architecture", "baseline")
            if args.architecture and args.architecture != architecture:
                raise ValueError(f"Checkpoint uses {architecture}, not {args.architecture}.")
            model = build_captioner(
                architecture, len(saved["vocab"]), state=saved["model"],
                confidence_gating=saved.get("model_version", 1) >= 2,
            ).to(device)
            model.load_state_dict(saved["model"])
            if args.mode == "preview":
                preview_restoration(model, Images(args.data, "Validation", architecture), args.image_id, args.run)
                completed = True
            else:
                split = args.mode.capitalize()
                completed = predict(model, Images(args.data, split, architecture), saved["vocab"], args,
                                    args.run / f"{args.mode}_predictions.csv", report)
        report("complete" if completed else "stopped")
    except Exception as error:
        report("failed", error=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "validation", "test", "preview"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES,
                        help="defaults to baseline for new CLI runs or reads the architecture from a checkpoint")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--restoration-epochs", type=int, help="defaults to 2 for models with image restoration")
    parser.add_argument("--s1-threshold", type=float, help="coarse cosine threshold for hierarchical runs (default 0.75)")
    parser.add_argument("--s2-threshold", type=float, help="fine cosine threshold for hierarchical runs (default 0.85)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--image-id", default="validation_00001", help="validation image to use in preview mode")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.restoration_epochs is not None and args.restoration_epochs < 1:
        parser.error("restoration epochs must be positive")
    if any(value is not None and not 0 <= value <= 1 for value in (args.s1_threshold, args.s2_threshold)):
        parser.error("S1 and S2 cosine thresholds must be between 0 and 1")
    if args.mode != "train" and not args.checkpoint:
        parser.error("--checkpoint is required for inference and previews")
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)
    with exclusive_run(args.run):
        run(args)


if __name__ == "__main__":
    main()
