"""Continue the fourth-version decoder from epoch 12 using its cached image features."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from dino_captioner import Decoder, PAD, encode_caption, predictions, samples, write_checkpoint


def cache(path, expected_count):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    ids, visual = raw["ids"], raw["features"]
    if len(set(ids)) != expected_count or len(ids) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} unique image IDs")
    if visual.shape != (expected_count, 17, 384):
        raise ValueError(f"{path}: expected v4 global + 4x4 regional tokens")
    return ids, visual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/v4-selected/model/final_model.pt"))
    parser.add_argument("--data", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--feature-dir", type=Path, default=Path("runs/dino-features"))
    parser.add_argument("--run", type=Path, default=Path("runs/v4-continued"))
    args = parser.parse_args()
    if any(args.run.glob("epoch-*.pt")):
        parser.error("Choose a new run directory; existing checkpoints found.")
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if state["epoch"] != 12:
        raise ValueError("Expected the original 12-epoch v4 checkpoint")
    train_ids, visual = cache(args.feature_dir / "Training.pt", 12000)
    valid_ids, valid = cache(args.feature_dir / "Validation.pt", 2500)
    captions = {p.stem: text for p, text in samples(args.data, "Training")}
    if set(train_ids) != captions.keys():
        raise ValueError("Cached training image IDs differ from training captions")
    valid_rows = [(Path(name), "") for name in valid_ids]
    vocab = state["vocab"]
    lookup = {w: i for i, w in enumerate(vocab)}
    targets = torch.tensor([encode_caption(captions[name], lookup) for name in train_ids])
    model = Decoder(len(vocab)).to(device)
    model.load_state_dict(state["decoder"])
    # The shared v4 checkpoint contains model weights only. Restart AdamW at
    # the previous schedule's terminal learning rate and decay it over 8 epochs.
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00022, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8, eta_min=0.00006)
    for epoch in range(13, 21):
        model.train()
        loss_sum = token_count = 0
        for idx in torch.randperm(len(visual)).split(64):
            y = targets[idx].to(device)
            logits = model(visual[idx].to(device).float(), y[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), y[:, 1:].flatten(),
                                   ignore_index=PAD, label_smoothing=0.04)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tokens_in_batch = int(targets[idx, 1:].ne(PAD).sum())
            loss_sum += loss.detach().item() * tokens_in_batch
            token_count += tokens_in_batch
        print(f"Epoch {epoch}/20, training loss {loss_sum / token_count:.5f}", flush=True)
        scheduler.step()
        if epoch in (16, 20):
            decoder = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            payload = {**state, "epoch": epoch, "decoder": decoder}
            write_checkpoint(payload, args.run / f"epoch-{epoch}.pt")
            predictions(model, valid, valid_rows, vocab, args.run / f"validation-{epoch}.csv", device)


if __name__ == "__main__":
    main()
