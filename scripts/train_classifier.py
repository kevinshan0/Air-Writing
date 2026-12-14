"""Train the baseline CNN on rasterized trajectories.

    uv run python scripts/train_classifier.py
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from airwriting import load_config
from airwriting.datasets import ImageDataset, load, split_by_recording
from airwriting.models import DigitCNN


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/dataset.npz")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="checkpoints/classifier.pt")
    args = ap.parse_args()

    cfg = load_config(args.config)["train"]
    torch.manual_seed(cfg["seed"])
    data = load(args.data)
    tr, va = split_by_recording(data["recording"], cfg["val_fraction"], cfg["seed"])
    print(f"train {len(tr)} digits, val {len(va)} digits "
          f"({len(np.unique(data['recording']))} recordings)")

    train_dl = DataLoader(ImageDataset(data, tr), batch_size=cfg["batch_size"], shuffle=True)
    val_dl = DataLoader(ImageDataset(data, va), batch_size=256)

    model = DigitCNN()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(cfg["epochs"]):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        if (epoch + 1) % 5 == 0 or epoch == cfg["epochs"] - 1:
            val = evaluate(model, val_dl) if len(va) else float("nan")
            print(f"epoch {epoch + 1:3d}  loss {loss.item():.3f}  "
                  f"train acc {evaluate(model, train_dl):.3f}  val acc {val:.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
