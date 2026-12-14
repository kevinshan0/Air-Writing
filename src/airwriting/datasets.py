"""Build and load the processed dataset (data/processed/dataset.npz)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from airwriting.trajectory import normalize, rasterize, resample


def pack(trajectories, labels, recording_ids, cfg) -> dict[str, np.ndarray]:
    """Resample every labelled trajectory to a fixed length and rasterize it."""
    n_pts, r = cfg["trajectory"]["resample_points"], cfg["raster"]
    seqs = np.stack([resample(normalize(t), n_pts) for t in trajectories]).astype(np.float32)
    imgs = np.stack([rasterize(t, r["size"], r["margin"], r["line_width"])
                     for t in trajectories]).astype(np.float32)
    return {"sequences": seqs, "images": imgs, "labels": np.asarray(labels, dtype=np.int64),
            "recording": np.asarray(recording_ids)}


def save(data: dict, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def split_by_recording(recording: np.ndarray, val_fraction: float, seed: int = 0):
    """Train/val indices with whole recordings on one side, so no person/session leaks."""
    names = np.unique(recording)
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    n_val = max(1, round(len(names) * val_fraction)) if len(names) > 1 else 0
    val_names = set(names[:n_val])
    is_val = np.array([r in val_names for r in recording])
    return np.where(~is_val)[0], np.where(is_val)[0]


class ImageDataset(Dataset):
    """28x28 drawings for the CNN classifier."""

    def __init__(self, data: dict, idx: np.ndarray):
        self.x = torch.from_numpy(data["images"][idx]).unsqueeze(1)
        self.y = torch.from_numpy(data["labels"][idx])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class SequenceDataset(Dataset):
    """Fixed-length (x, y) point sequences for the generator."""

    def __init__(self, data: dict, idx: np.ndarray):
        self.x = torch.from_numpy(data["sequences"][idx])
        self.y = torch.from_numpy(data["labels"][idx])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]
