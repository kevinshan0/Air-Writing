"""Segment one recording and plot the result, for tuning the segmentation by eye.

    uv run python scripts/inspect_recording.py data/raw/kevin_01.zip
    uv run python scripts/inspect_recording.py data/raw/kevin_01 --config configs/kevin.yaml

Writes figures/<name>_segments.png (where the cuts are) and
figures/<name>_trajectories.png (what each kept segment looks like as a drawing).
"""

import argparse
from pathlib import Path

from airwriting import load_config
from airwriting.pipeline import process_recording
from airwriting.viz import plot_segments, plot_trajectories


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("recording", help="recording folder or .zip from Sensor Logger")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rec = process_recording(args.recording, cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fs = rec.df.attrs["sample_rate_hz"]
    print(f"{rec.name}: {len(rec.df) / fs:.1f} s, noise floor {rec.seg.floor:.4f}")
    for s in rec.seg.segments:
        parts = ", ".join(f"{p.kind} {p.start / fs:.2f}-{p.end / fs:.2f}s" for p in s.parts)
        print(f"  {s.kind:5s} {s.start / fs:6.2f}-{s.end / fs:6.2f}s  label={s.label}  [{parts}]")
    expected = cfg["segmentation"]["expected_digits"]
    print(f"found {len(rec.seg.digits)} digits (expected {expected})"
          + ("" if rec.seg.ok else "  <-- tune the config or check this recording"))

    plot_segments(rec, out / f"{rec.name}_segments.png")
    plot_trajectories(rec.trajectories, rec.labels, rec.name, out / f"{rec.name}_trajectories.png")
    print(f"figures written to {out}/")


if __name__ == "__main__":
    main()
