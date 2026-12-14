"""Light cleanup applied to every recording before segmentation."""

from __future__ import annotations

import pandas as pd
from scipy.signal import butter, filtfilt

from airwriting.io import NO_FILTER_PREFIXES


def lowpass(df: pd.DataFrame, cutoff_hz: float | None) -> pd.DataFrame:
    """Zero-phase Butterworth low-pass on the motion channels (no time shift)."""
    if not cutoff_hz:
        return df
    fs = df.attrs["sample_rate_hz"]
    b, a = butter(4, cutoff_hz / (fs / 2), btype="low")
    out = df.copy()
    for col in df.columns:
        if col == "t" or col.startswith(NO_FILTER_PREFIXES):
            continue
        if len(df) > 3 * max(len(a), len(b)):
            out[col] = filtfilt(b, a, df[col].to_numpy())
    out.attrs = dict(df.attrs)
    return out


def preprocess(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    return lowpass(df, cfg["preprocess"].get("lowpass_hz"))
