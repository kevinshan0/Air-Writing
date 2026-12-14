"""Segment every recording in data/raw and save the labelled digits to one .npz file.

    uv run python scripts/build_dataset.py
    uv run python scripts/build_dataset.py --config configs/kevin.yaml --raw data/raw

Recordings where the number of digits found is not 10 are skipped and listed at the
end, so they can be inspected with scripts/inspect_recording.py.
"""

import argparse

from tqdm import tqdm

from airwriting import load_config
from airwriting.datasets import pack, save
from airwriting.io import list_recordings
from airwriting.pipeline import process_recording


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/dataset.npz")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    trajs, labels, rec_ids, skipped = [], [], [], []
    recordings = list_recordings(args.raw)
    if not recordings:
        raise SystemExit(f"no recordings found in {args.raw}")

    for path in tqdm(recordings, desc="recordings"):
        rec = process_recording(path, cfg)
        if not rec.seg.ok:
            skipped.append((rec.name, len(rec.seg.digits)))
            continue
        trajs += rec.trajectories
        labels += rec.labels
        rec_ids += [rec.name] * len(rec.labels)

    if trajs:
        save(pack(trajs, labels, rec_ids, cfg), args.out)
        print(f"saved {len(trajs)} digits from {len(set(rec_ids))} recordings to {args.out}")
    if skipped:
        print("skipped (wrong number of digits found):")
        for name, n in skipped:
            print(f"  {name}: {n}")


if __name__ == "__main__":
    main()
