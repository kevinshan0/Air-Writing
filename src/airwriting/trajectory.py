"""Turn a segment of sensor data into a 2D drawing.

Three methods:

* world (default): rotate the linear acceleration into a fixed world frame using the
  phone's orientation, double-integrate it with zero velocity forced at both ends of
  the stroke (every digit starts and ends in a pause), and project the 3D path onto
  the vertical plane the person was writing on. The plane is fitted once per
  recording from all of its digits. This is the method that works on our data,
  because we draw with the arm, not just the wrist.
* angular: treat the phone like a laser pointer. Integrating the angular
  velocity about two body axes gives how far the phone turned left/right and up/down,
  which is what a person sees as the shape of the digit. This avoids double
  integration and so drifts very little over a 1-2 s stroke.
* inertial: the world method without the rotation, in the phone's own axes. Only valid
  if the phone barely rotates during a stroke; kept for comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 0.0, 1.0])


def gyro_bias(df: pd.DataFrame, still: np.ndarray) -> np.ndarray:
    """Median gyro reading while the phone is still (should be ~0 on a calibrated phone)."""
    cols = ["gyro_x", "gyro_y", "gyro_z"]
    if still.sum() < 10:
        return np.zeros(3)
    return np.median(df.loc[still, cols].to_numpy(), axis=0)


def angular_trajectory(seg: pd.DataFrame, cfg_traj: dict, bias: np.ndarray | None = None):
    t = seg["t"].to_numpy()
    b = dict(zip(["gyro_x", "gyro_y", "gyro_z"], bias if bias is not None else np.zeros(3)))
    wx = seg[cfg_traj["x_axis"]].to_numpy() - b[cfg_traj["x_axis"]]
    wy = seg[cfg_traj["y_axis"]].to_numpy() - b[cfg_traj["y_axis"]]
    x = cfg_traj["x_sign"] * cumulative_trapezoid(wx, t, initial=0.0)
    y = cfg_traj["y_sign"] * cumulative_trapezoid(wy, t, initial=0.0)
    return np.column_stack([x, y])


def inertial_trajectory(seg: pd.DataFrame, cfg_traj: dict):
    t = seg["t"].to_numpy()
    axes = cfg_traj["inertial_plane"]
    pts = []
    for ax in axes:
        a = seg[f"accel_{ax}"].to_numpy()
        pts.append(zero_velocity_displacement(a[:, None], t)[:, 0])
    return np.column_stack(pts)


def phone_to_world(df: pd.DataFrame, signs=(-1.0, 1.0, -1.0)) -> Rotation:
    """Rotation taking phone-frame vectors to a world frame with +z pointing up.

    Sensor Logger's (iOS) quaternion needs the sign flips in `signs` applied to
    (qx, qy, qz) before scipy reads it; with them, the Gravity sensor maps to a constant
    (0, 0, 9.81). tests/test_pipeline.py checks this on any real recording in data/raw.
    """
    sx, sy, sz = signs
    q = np.column_stack([sx * df["orient_qx"], sy * df["orient_qy"], sz * df["orient_qz"],
                         df["orient_qw"]])
    return Rotation.from_quat(q)


def zero_velocity_displacement(a: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Double-integrate acceleration (n, k), forcing velocity to 0 at the first and last sample."""
    v = cumulative_trapezoid(a, t, axis=0, initial=0.0)
    v = v - np.linspace(0.0, 1.0, len(v))[:, None] * v[-1]
    return cumulative_trapezoid(v, t, axis=0, initial=0.0)


def writing_plane(paths: list[np.ndarray], forward: np.ndarray) -> np.ndarray:
    """Horizontal in-plane axis x of the vertical plane that best fits all strokes.

    `forward` is the horizontal direction the top of the phone points (away from the
    person); it fixes the left/right sign so digits are not mirrored.
    """
    horiz = np.vstack([p[:, :2] - p[:, :2].mean(0) for p in paths])
    _, _, vt = np.linalg.svd(horiz, full_matrices=False)
    x = np.r_[vt[0], 0.0]
    normal = np.cross(x, UP)               # horizontal, perpendicular to the plane
    if normal @ forward > 0:               # make the normal point toward the person
        normal = -normal
    return np.cross(UP, normal)            # x axis to the person's right


def world_trajectories(df: pd.DataFrame, spans: list[tuple[int, int]], cfg: dict):
    """2D trajectories (x right, y up, in metres) for every (start, end) span of a recording."""
    c = cfg["trajectory"]
    rot = phone_to_world(df, c.get("orientation_signs", (-1.0, 1.0, -1.0)))
    acc = rot.apply(df[["accel_x", "accel_y", "accel_z"]].to_numpy())
    t = df["t"].to_numpy()
    paths = [zero_velocity_displacement(acc[s:e], t[s:e]) for s, e in spans]
    if not paths:
        return []
    top = rot.apply(np.tile([0.0, 1.0, 0.0], (len(df), 1)))
    forward = top.mean(0) * np.array([1.0, 1.0, 0.0])
    x = writing_plane(paths, forward)
    return [np.column_stack([p @ x, p[:, 2]]) for p in paths]


def segment_trajectory(df: pd.DataFrame, start: int, end: int, cfg: dict,
                       bias: np.ndarray | None = None) -> np.ndarray:
    seg = df.iloc[start:end]
    c = cfg["trajectory"]
    if c["method"] == "angular":
        return angular_trajectory(seg, c, bias if c.get("remove_gyro_bias", True) else None)
    if c["method"] == "inertial":
        return inertial_trajectory(seg, c)
    if c["method"] == "world":
        return world_trajectories(df, [(start, end)], cfg)[0]
    raise ValueError(f"unknown trajectory method {c['method']!r}")


# --------------------------------------------------------------------------- shape utilities

def normalize(traj: np.ndarray) -> np.ndarray:
    """Center on the bounding box and scale so the longer side spans [-1, 1]."""
    lo, hi = traj.min(axis=0), traj.max(axis=0)
    span = float((hi - lo).max())
    center = (lo + hi) / 2
    return (traj - center) / (span / 2 if span > 0 else 1.0)


def resample(traj: np.ndarray, n: int) -> np.ndarray:
    """Resample to `n` points equally spaced along the path (removes speed differences)."""
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(traj, axis=0), axis=1))]
    if d[-1] == 0:
        return np.repeat(traj[:1], n, axis=0)
    s = np.linspace(0.0, d[-1], n)
    return np.column_stack([np.interp(s, d, traj[:, k]) for k in range(2)])


def rasterize(traj: np.ndarray, size: int = 28, margin: int = 3, line_width: float = 1.5):
    """Draw a normalized trajectory into a size x size grayscale image (y up)."""
    pts = resample(normalize(traj), size * 8)
    scale = (size - 1 - 2 * margin) / 2
    cols = (pts[:, 0] * scale + (size - 1) / 2)
    rows = (-pts[:, 1] * scale + (size - 1) / 2)
    img = np.zeros((size, size), dtype=np.float32)
    r0, c0 = np.floor(rows).astype(int), np.floor(cols).astype(int)
    fr, fc = rows - r0, cols - c0
    for dr, dc, w in ((0, 0, (1 - fr) * (1 - fc)), (1, 0, fr * (1 - fc)),
                      (0, 1, (1 - fr) * fc), (1, 1, fr * fc)):
        r, c = np.clip(r0 + dr, 0, size - 1), np.clip(c0 + dc, 0, size - 1)
        np.add.at(img, (r, c), w)
    img = gaussian_filter(np.minimum(img, 1.0), sigma=line_width / 2)
    return img / img.max() if img.max() > 0 else img
