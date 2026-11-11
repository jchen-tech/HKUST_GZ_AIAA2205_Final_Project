"""Visual nearest-neighbour baseline fitted to the course training pairs."""

import argparse
import csv
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


class Data:
    def __init__(self, path):
        self.path = path
        self.archive = zipfile.ZipFile(path) if path.is_file() else None
        if self.archive:
            prefixes = [name[:-len("Training_Labels.csv")] for name in self.archive.namelist()
                        if name.split("/")[-1] == "Training_Labels.csv"]
            self.prefix, = prefixes

    def read(self, name):
        if self.archive:
            return self.archive.read(self.prefix + name)
        return (self.path / name).read_bytes()

    def images(self, split):
        if self.archive:
            prefix = self.prefix + split + "/"
            return sorted(name[len(prefix):] for name in self.archive.namelist()
                          if name.startswith(prefix) and name.lower().endswith(".jpg"))
        return sorted(path.name for path in (self.path / split).glob("*.jpg"))


def unit(array):
    return array / max(float(np.linalg.norm(array)), 1e-8)


def descriptor(rgb):
    """Combine coarse spatial colour, regional colour histograms and edge orientation."""
    grey = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    dy, dx = np.gradient(grey)
    bins = ((np.arctan2(dy, dx) % np.pi) * (8 / np.pi)).astype(int) % 8
    edges = np.hypot(dx, dy)
    grid = np.arange(48) // 12
    cell = 4 * grid[:, None] + grid[None, :]
    counts = np.bincount((8 * cell + bins).ravel(), weights=edges.ravel(), minlength=128).reshape(16, 8)
    hist = counts / np.maximum(np.linalg.norm(counts, axis=1, keepdims=True), 1e-8)
    colors = np.minimum((rgb * 4).astype(int), 3)
    colors = colors[..., 0] * 16 + colors[..., 1] * 4 + colors[..., 2]
    quadrant = 2 * (grid[:, None] // 2) + (grid[None, :] // 2)
    palette = np.sqrt(np.bincount((64 * quadrant + colors).ravel(), minlength=256))
    coarse = rgb.reshape(8, 6, 8, 6, 3).mean(axis=(1, 3))
    tone = unit((coarse - 0.5).ravel())
    return unit(np.concatenate([tone, unit(hist.ravel()), unit(palette)]).astype(np.float32))


def features(data, split, names, mirror, workers):
    def encode(name):
        with Image.open(io.BytesIO(data.read(split + "/" + name))) as image:
            image.draft("RGB", (96, 96))
            rgb = np.asarray(image.convert("RGB").resize((48, 48), Image.Resampling.BILINEAR),
                             dtype=np.float32) / 255
        first = descriptor(rgb)
        return [first, descriptor(rgb[:, ::-1])] if mirror else first

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.asarray(list(pool.map(encode, names)), dtype=np.float32)


def fit(data, checkpoint, workers):
    rows = list(csv.DictReader(io.StringIO(data.read("Training_Labels.csv").decode("utf-8-sig"))))
    names = [row["image_filename"] for row in rows]
    vectors = features(data, "Training", names, False, workers)
    with checkpoint.open("wb") as destination:
        np.savez_compressed(destination, features=vectors.astype(np.float16),
                            captions=np.asarray([row["description"] for row in rows]),
                            ids=np.asarray([Path(name).stem for name in names]))


def predict(data, split, model, run, workers):
    names = data.images(split)
    queries = features(data, split, names, True, workers)
    keys = model["features"].astype(np.float32)
    keys /= np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-8)
    captions, ids = model["captions"], model["ids"]
    pred_path = run / f"{split.lower()}_predictions.csv"
    matches_path = run / f"{split.lower()}_matches.csv"
    with pred_path.open("w", encoding="utf-8", newline="") as out, matches_path.open(
            "w", encoding="utf-8", newline="") as matches:
        predictions, diagnostics = csv.writer(out), csv.writer(matches)
        predictions.writerow(["image_id", "description"])
        diagnostics.writerow(["image_id", "training_id", "cosine", "margin"])
        for start in range(0, len(names), 64):
            batch = queries[start:start + 64]
            scores = np.clip(np.maximum(batch[:, 0] @ keys.T, batch[:, 1] @ keys.T), -1, 1)
            for name, row in zip(names[start:], scores):
                best = row.argmax()
                runner_up = np.partition(row, -2)[-2]
                predictions.writerow([Path(name).stem, captions[best]])
                diagnostics.writerow([Path(name).stem, ids[best], f"{row[best]:.7f}",
                                      f"{row[best] - runner_up:.7f}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Previously fitted retrieval model")
    parser.add_argument("--split", choices=["Validation", "Test"], default="Validation")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    data = Data(args.data)
    checkpoint = args.checkpoint or (args.run / "retrieval.npz")
    if not args.checkpoint:
        print("Fitting on training images", flush=True)
        fit(data, checkpoint, args.workers)
    print(f"Retrieving captions for {args.split}", flush=True)
    with np.load(checkpoint, allow_pickle=False) as model:
        predict(data, args.split, model, args.run, args.workers)
    if data.archive:
        data.archive.close()


if __name__ == "__main__":
    main()
