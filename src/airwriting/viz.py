"""Plots for checking segmentation against the drawn trajectories."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from airwriting.pipeline import ProcessedRecording
from airwriting.trajectory import normalize

DIGIT_COLOR = "#2a9d8f"
RESET_COLOR = "#e76f51"


def plot_segments(rec: ProcessedRecording, path=None):
    """Raw gyro, motion energy with thresholds, and the kept (green) / dropped (red) parts."""
    df, seg = rec.df, rec.seg
    t = df["t"].to_numpy()
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    for axis in ("x", "y", "z"):
        col = f"gyro_{axis}"
        if col in df:
            ax0.plot(t, df[col], lw=0.8, label=col)
    ax0.set_ylabel("angular velocity (rad/s)")
    ax0.legend(loc="upper right", fontsize=8)

    ax1.plot(t, seg.energy, color="k", lw=0.8, label="motion energy")
    for y, name, ls in ((seg.high, "high", "--"), (seg.low, "low", ":"),
                        (seg.split, "split", "-.")):
        ax1.axhline(y, color="gray", ls=ls, lw=0.8, label=f"{name} threshold")
    ax1.set_ylabel("moving RMS")
    ax1.set_xlabel("time (s)")
    ax1.legend(loc="upper right", fontsize=8)

    for s in seg.segments:
        for p in s.parts:
            if p.kind == "reset" or s.kind == "reset":
                for ax in (ax0, ax1):
                    ax.axvspan(t[p.start], t[min(p.end, len(t) - 1)], color=RESET_COLOR, alpha=0.25)
        if s.kind == "digit":
            for ax in (ax0, ax1):
                ax.axvspan(t[s.start], t[min(s.end, len(t) - 1)], color=DIGIT_COLOR, alpha=0.3)
            if s.label is not None:
                ax0.text(t[s.start], ax0.get_ylim()[1] * 0.85, str(s.label), fontsize=12,
                         color=DIGIT_COLOR, weight="bold")

    status = "OK" if seg.ok else f"found {len(seg.digits)} digits"
    fig.suptitle(f"{rec.name}: segmentation ({status})")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
        plt.close(fig)
    return fig


def plot_trajectories(trajs, labels=None, title="", path=None, cols=5):
    """Grid of 2D trajectories. Start of the stroke is a dot, end is an x."""
    n = len(trajs)
    if n == 0:
        return None
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.4 * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if i >= n:
            ax.axis("off")
            continue
        tr = normalize(np.asarray(trajs[i]))
        ax.plot(tr[:, 0], tr[:, 1], color="k", lw=1.5)
        ax.plot(*tr[0], "o", color=DIGIT_COLOR)
        ax.plot(*tr[-1], "x", color=RESET_COLOR)
        ax.set_aspect("equal")
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.15, 1.15)
        if labels is not None and labels[i] is not None:
            ax.set_title(str(labels[i]))
    fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
        plt.close(fig)
    return fig
