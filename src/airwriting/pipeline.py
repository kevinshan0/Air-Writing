"""Recording in, labelled digit trajectories out. Used by the scripts and notebooks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from airwriting.io import load_recording
from airwriting.preprocess import preprocess
from airwriting.segmentation import SegmentationResult, segment_recording, stationary_mask
from airwriting.trajectory import gyro_bias, segment_trajectory, world_trajectories


@dataclass
class ProcessedRecording:
    name: str
    df: pd.DataFrame
    seg: SegmentationResult
    trajectories: list[np.ndarray]   # one raw 2D trajectory per digit segment, in order
    labels: list[int | None]


def process_recording(path: str | Path, cfg: dict) -> ProcessedRecording:
    df = load_recording(path, cfg["preprocess"]["sample_rate_hz"])
    df = preprocess(df, cfg)
    seg = segment_recording(df, cfg)
    bias = gyro_bias(df, stationary_mask(seg, len(df)))
    if cfg["trajectory"]["method"] == "world":
        # the writing plane is fitted once from all digits in the recording
        trajs = world_trajectories(df, [(s.start, s.end) for s in seg.digits], cfg)
    else:
        trajs = [segment_trajectory(df, s.start, s.end, cfg, bias) for s in seg.digits]
    return ProcessedRecording(df.attrs["name"], df, seg, trajs, [s.label for s in seg.digits])
