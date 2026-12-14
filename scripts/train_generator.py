"""Train the baseline trajectory generator (conditional VAE) and draw samples of each digit.

    uv run python scripts/train_generator.py
    uv run python scripts/train_generator.py --classifier checkpoints/classifier.pt

With --classifier, the generated digits are rasterized and scored by the trained CNN:
the fraction it recognizes as the requested digit is a rough measure of quality.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from airwriting import load_config
from airwriting.datasets import SequenceDataset, load
from airwriting.models import DigitCNN, TrajectoryCVAE
from airwriting.trajectory import rasterize
from airwriting.viz import plot_trajectories


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/dataset.npz")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="checkpoints/generator.pt")
    ap.add_argument("--classifier", default=None)
    ap.add_argument("--epochs", type=int, default=200)
    args = ap.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg["train"]["seed"])
    data = load(args.data)
    ds = SequenceDataset(data, torch.arange(len(data["labels"])).numpy())
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True)

    model = TrajectoryCVAE(n_points=cfg["trajectory"]["resample_points"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    for epoch in range(args.epochs):
        model.train()
        for x, y in dl:
            opt.zero_grad()
            recon, mu, logvar = model(x, y)
            loss, rec, kl = model.loss(recon, x, mu, logvar)
            loss.backward()
            opt.step()
        if (epoch + 1) % 25 == 0:
            print(f"epoch {epoch + 1:4d}  recon {rec.item():.3f}  kl {kl.item():.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)

    model.eval()
    labels = torch.arange(10).repeat(3)
    samples = model.sample(labels).numpy()
    Path("figures").mkdir(exist_ok=True)
    plot_trajectories(list(samples), labels.tolist(), "generated digits",
                      "figures/generated_digits.png", cols=10)
    print("saved figures/generated_digits.png")

    if args.classifier:
        clf = DigitCNN()
        clf.load_state_dict(torch.load(args.classifier))
        clf.eval()
        r = cfg["raster"]
        imgs = torch.from_numpy(np.stack([rasterize(s, r["size"], r["margin"], r["line_width"])
                                          for s in samples])).unsqueeze(1)
        acc = (clf(imgs).argmax(1) == labels).float().mean().item()
        print(f"classifier agrees with the requested digit on {acc:.0%} of samples")


if __name__ == "__main__":
    main()
