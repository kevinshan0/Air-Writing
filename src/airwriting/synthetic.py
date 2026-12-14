"""Fake Sensor Logger recordings, for tests and for trying the pipeline before real data.

The fake phone is a laser pointer: we draw each digit from a hand-made template,
turn the pointer path into angular velocity, and add the pauses, a reset move between
digits, sensor noise and a small gyro bias. The ground-truth digit boundaries are
returned so tests can check the segmentation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

# Rough single-stroke templates in a unit box (x right, y up).
TEMPLATES = {
    0: [(0.5 + 0.38 * np.sin(a), 0.5 + 0.5 * np.cos(a)) for a in np.linspace(0, -2 * np.pi, 40)],
    1: [(0.45, 1.0), (0.5, 0.0)],
    2: [(0.1, 0.75), (0.3, 0.95), (0.7, 0.95), (0.85, 0.75), (0.75, 0.5), (0.1, 0.0), (0.9, 0.0)],
    3: [(0.1, 0.9), (0.7, 0.95), (0.85, 0.75), (0.45, 0.5), (0.85, 0.3), (0.7, 0.05), (0.1, 0.1)],
    4: [(0.7, 0.0), (0.7, 1.0), (0.1, 0.35), (0.9, 0.35)],
    5: [(0.85, 1.0), (0.2, 1.0), (0.15, 0.55), (0.6, 0.6), (0.85, 0.35), (0.65, 0.05), (0.15, 0.1)],
    6: [(0.75, 0.95), (0.3, 0.7), (0.15, 0.3), (0.4, 0.0), (0.75, 0.15), (0.7, 0.45), (0.3, 0.45),
        (0.17, 0.3)],
    7: [(0.1, 1.0), (0.9, 1.0), (0.35, 0.0)],
    8: [(0.5, 0.5), (0.8, 0.75), (0.5, 1.0), (0.2, 0.75), (0.5, 0.5), (0.85, 0.25), (0.5, 0.0),
        (0.15, 0.25), (0.5, 0.5)],
    9: [(0.8, 0.75), (0.5, 1.0), (0.2, 0.75), (0.5, 0.5), (0.8, 0.75), (0.8, 0.0)],
}


def _stroke(points, n, rng, jitter=0.02):
    """Smooth path through the template points, `n` samples, minimum-jerk timing."""
    p = np.asarray(points, float) + rng.normal(0, jitter, (len(points), 2))
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    tau = np.linspace(0, 1, n)
    s = (10 * tau**3 - 15 * tau**4 + 6 * tau**5) * d[-1]
    path = np.column_stack([np.interp(s, d, p[:, k]) for k in range(2)])
    return gaussian_filter1d(path, sigma=max(1, n // 60), axis=0, mode="nearest")


def _move(a, b, n):
    tau = np.linspace(0, 1, n)[:, None]
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return a + (b - a) * s


def make_recording(seed: int = 0, fs: float = 100.0, scale_rad: float = 0.6,
                   reset_gap_s: tuple[float, float] = (0.1, 0.6)):
    """Return (gyro DataFrame, accel DataFrame, ground-truth digit spans in seconds)."""
    rng = np.random.default_rng(seed)
    pos = [np.zeros((int(1.5 * fs), 2))]         # lead-in pause at the center
    spans, cursor = [], np.zeros(2)
    for digit in range(10):
        dur = rng.uniform(1.0, 1.8)
        stroke = (_stroke(TEMPLATES[digit], int(dur * fs), rng) - 0.5) * scale_rad
        stroke = stroke - stroke[0] + cursor      # start where the pointer currently is
        t_start = sum(len(p) for p in pos) / fs
        pos.append(stroke)
        spans.append((t_start, t_start + len(stroke) / fs))
        cursor = stroke[-1]
        pos.append(np.repeat(cursor[None], int(rng.uniform(2.0, 3.0) * fs), axis=0))  # pause
        if digit < 9:
            # slight adjustment back toward the center, then a short still gap
            target = rng.normal(0, 0.03, 2)
            reset = _move(cursor, target, int(rng.uniform(0.4, 0.6) * fs))
            pos.append(reset)
            cursor = reset[-1]
            pos.append(np.repeat(cursor[None], int(rng.uniform(*reset_gap_s) * fs), axis=0))
    pos = np.vstack(pos)
    n = len(pos)
    t = np.arange(n) / fs

    # pointer x = -integral(omega_y), pointer y = +integral(omega_x)
    vel = np.gradient(pos, 1 / fs, axis=0)
    bias = rng.normal(0, 0.004, 3)
    gyro = np.column_stack([vel[:, 1], -vel[:, 0], np.zeros(n)])
    gyro += bias + rng.normal(0, 0.01, (n, 3))
    gyro[:, 2] += gaussian_filter1d(rng.normal(0, 0.05, n), 10)   # some wrist roll

    arm = 0.4  # metres from shoulder to phone
    acc_xy = np.gradient(vel * arm, 1 / fs, axis=0)
    accel = np.column_stack([acc_xy, np.zeros(n)]) + rng.normal(0, 0.03, (n, 3))

    epoch_ns = 1_765_000_000_000_000_000
    time_ns = epoch_ns + (t * 1e9).astype(np.int64)

    def frame(v):
        return pd.DataFrame({"time": time_ns, "seconds_elapsed": t,
                             "z": v[:, 2], "y": v[:, 1], "x": v[:, 0]})

    return frame(gyro), frame(accel), spans


def write_recording(out_dir: str | Path, seed: int = 0, **kw) -> list[tuple[float, float]]:
    """Write Gyroscope.csv and Accelerometer.csv like a Sensor Logger export."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gyro, accel, spans = make_recording(seed, **kw)
    gyro.to_csv(out_dir / "Gyroscope.csv", index=False)
    accel.to_csv(out_dir / "Accelerometer.csv", index=False)
    return spans
