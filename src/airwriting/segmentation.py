"""Split a long recording into digit segments, and throw away the reset-to-center moves.

The baseline works in two passes over a "motion energy" signal (moving RMS of the
angular speed, by default):

1. Hysteresis thresholding finds every stretch of motion between the 2-3 s pauses.
   Thresholds are multiples of the noise floor, which is measured from the pauses
   themselves, so the same factors work across phones and people.
2. Each motion stretch is split again with a stricter threshold into sub-motions.
   A sub-motion that brings the pointer back to the rest position ("center") is
   labelled a reset. Within each stretch we keep the digit and drop the resets.

This is meant as a starting point to tune against the trajectory plots, not as the
final answer to the reset problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d


@dataclass
class Segment:
    start: int                      # first sample index (inclusive)
    end: int                        # last sample index (exclusive)
    kind: str = "digit"             # "digit" or "reset"
    path: float = 0.0               # angular path length (rad) or accel integral
    label: int | None = None        # digit class, filled in once the count checks out
    parts: list[Segment] = field(default_factory=list)  # sub-motions before reset removal

    def duration(self, fs: float) -> float:
        return (self.end - self.start) / fs


# --------------------------------------------------------------------------- energy

def motion_magnitude(df: pd.DataFrame, signal: str = "gyro") -> np.ndarray:
    """Per-sample magnitude of the chosen sensor: |omega| (rad/s) or |a| (m/s^2)."""
    cols = [f"{signal}_{a}" for a in ("x", "y", "z")]
    return np.linalg.norm(df[cols].to_numpy(), axis=1)


def motion_energy(df: pd.DataFrame, signal: str, window_s: float) -> np.ndarray:
    """Moving RMS of the motion magnitude."""
    fs = df.attrs["sample_rate_hz"]
    mag = motion_magnitude(df, signal)
    win = max(1, round(window_s * fs))
    return np.sqrt(uniform_filter1d(mag**2, size=win, mode="nearest"))


def noise_floor(energy: np.ndarray, percentile: float = 20.0) -> float:
    """Typical energy while the phone is held still.

    Pauses take up a large share of each recording, so a low percentile of the
    energy is a robust estimate of the still-hand level.
    """
    return float(max(np.percentile(energy, percentile), 1e-6))


# --------------------------------------------------------------------------- pass 1

def hysteresis(energy: np.ndarray, high: float, low: float) -> list[tuple[int, int]]:
    """Regions that rise above `high` and last until energy drops below `low`."""
    regions, active, start = [], False, 0
    for i, e in enumerate(energy):
        if not active and e > high:
            active, start = True, i
            # walk back to where the motion actually began
            while start > 0 and energy[start - 1] > low:
                start -= 1
        elif active and e < low:
            regions.append((start, i))
            active = False
    if active:
        regions.append((start, len(energy)))
    return regions


def merge_and_filter(regions, fs, merge_gap_s, min_duration_s, pad_s, n):
    merged: list[list[int]] = []
    for s, e in regions:
        if merged and (s - merged[-1][1]) / fs < merge_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    pad = round(pad_s * fs)
    out = []
    for s, e in merged:
        if (e - s) / fs >= min_duration_s:
            out.append((max(0, s - pad), min(n, e + pad)))
    return out


# --------------------------------------------------------------------------- pass 2

def _path(mag: np.ndarray, s: int, e: int, fs: float) -> float:
    return float(mag[s:e].sum() / fs)


def split_submotions(energy, mag, s, e, fs, thr, min_gap_s) -> list[Segment]:
    """Split one motion stretch at dips below `thr` that last at least `min_gap_s`."""
    above = energy[s:e] > thr
    parts, i, n = [], 0, e - s
    min_gap = max(1, round(min_gap_s * fs))
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < n:
            if above[j]:
                j += 1
                continue
            k = j
            while k < n and not above[k]:
                k += 1
            if k - j >= min_gap or k == n:
                break
            j = k
        parts.append(Segment(s + i, s + j, path=_path(mag, s + i, s + j, fs)))
        i = j
    if not parts:
        parts = [Segment(s, e, path=_path(mag, s, e, fs))]
    return parts


def pointer_position(df: pd.DataFrame, cfg: dict, still: np.ndarray) -> np.ndarray:
    """Laser-pointer position over the whole recording (integrated, bias-corrected gyro)."""
    c = cfg["trajectory"]
    t = df["t"].to_numpy()
    out = []
    for axis, sign in ((c["x_axis"], c["x_sign"]), (c["y_axis"], c["y_sign"])):
        w = df[axis].to_numpy()
        if still.sum() > 10:
            w = w - np.median(w[still])
        out.append(sign * np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(t))]))
    return np.column_stack(out)


def remove_resets(segments: list[Segment], cfg_reset: dict, fs: float,
                  pointer: np.ndarray | None = None) -> list[Segment]:
    """Label sub-motions as digit or reset and shrink each segment to its digit part.

    Methods
    -------
    none           keep everything.
    path_ratio     a sub-motion is a reset if its angular path is short compared to a
                   typical digit. Simple, but a "1" can be as short as a reset.
    toward_center  a sub-motion is a reset if it brings the pointer back near the rest
                   position ("center", taken from the still period before the first
                   motion). Uses the integrated gyro, so it relies on low drift.
    """
    method = cfg_reset["method"]
    if method == "none":
        return segments

    largest = [max(p.path for p in seg.parts) for seg in segments if seg.parts]
    if not largest:
        return segments
    reference = float(np.median(largest))          # path length of a typical digit

    if method == "path_ratio":
        cutoff = cfg_reset["path_ratio"] * reference
        for seg in segments:
            for p in seg.parts:
                p.kind = "reset" if p.path < cutoff else "digit"
    elif method == "toward_center":
        if pointer is None:
            raise ValueError("toward_center needs the pointer position")
        first = segments[0].start
        center = np.median(pointer[: max(first, 1)], axis=0)
        # size of a typical digit in pointer units, to make the tolerance scale-free
        spans = [np.ptp(pointer[p.start:p.end], axis=0).max() for seg in segments
                 for p in seg.parts if p.path >= 0.5 * reference]
        scale = float(np.median(spans)) if spans else 1.0
        for seg in segments:
            for p in seg.parts:
                d0 = np.linalg.norm(pointer[p.start] - center)
                d1 = np.linalg.norm(pointer[min(p.end, len(pointer) - 1)] - center)
                returning = d1 < (1 - cfg_reset["toward_fraction"]) * d0
                lands_home = d1 < cfg_reset["center_tolerance"] * scale
                p.kind = "reset" if (returning and lands_home) or p.path < 0.1 * reference \
                    else "digit"
    else:
        raise ValueError(f"unknown reset method {method!r}")

    out = []
    for seg in segments:
        digits = [p for p in seg.parts if p.kind == "digit"]
        if not digits:
            seg.kind = "reset"
            out.append(seg)
            continue
        if cfg_reset["keep"] == "largest":
            best = max(digits, key=lambda p: p.path)
            s, e = best.start, best.end
        elif cfg_reset["keep"] == "all_non_reset":
            s, e = digits[0].start, digits[-1].end
        else:
            raise ValueError(f"unknown keep rule {cfg_reset['keep']!r}")
        out.append(Segment(s, e, kind="digit", path=sum(p.path for p in digits), parts=seg.parts))
    return out


# --------------------------------------------------------------------------- entry point

@dataclass
class SegmentationResult:
    segments: list[Segment]         # after reset removal; kind tells digit vs reset
    energy: np.ndarray
    floor: float
    high: float
    low: float
    split: float
    ok: bool                        # True when the number of digits matches the expectation

    @property
    def digits(self) -> list[Segment]:
        return [s for s in self.segments if s.kind == "digit"]


def segment_recording(df: pd.DataFrame, cfg: dict) -> SegmentationResult:
    c = cfg["segmentation"]
    fs = df.attrs["sample_rate_hz"]
    energy = motion_energy(df, c["signal"], c["window_s"])
    mag = motion_magnitude(df, c["signal"])
    floor = noise_floor(energy)
    high, low = c["high_factor"] * floor, c["low_factor"] * floor
    split = c["reset"]["split_low_factor"] * floor

    regions = hysteresis(energy, high, low)
    regions = merge_and_filter(regions, fs, c["merge_gap_s"], c["min_duration_s"],
                               c["pad_s"], len(df))

    segments = []
    for s, e in regions:
        parts = split_submotions(energy, mag, s, e, fs, split, c["reset"]["split_min_gap_s"])
        segments.append(Segment(s, e, path=_path(mag, s, e, fs), parts=parts))
    still = np.ones(len(df), dtype=bool)
    for s_, e_ in regions:
        still[s_:e_] = False
    pointer = pointer_position(df, cfg, still) if c["signal"] == "gyro" else None
    segments = remove_resets(segments, c["reset"], fs, pointer)

    digits = [s for s in segments if s.kind == "digit"]
    ok = len(digits) == c["expected_digits"]
    if ok:
        for i, seg in enumerate(digits):
            seg.label = i
    return SegmentationResult(segments, energy, floor, high, low, split, ok)


def stationary_mask(result: SegmentationResult, n: int) -> np.ndarray:
    """True for samples outside every motion stretch (the pauses)."""
    mask = np.ones(n, dtype=bool)
    for seg in result.segments:
        mask[seg.start:seg.end] = False
    return mask
