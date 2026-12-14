"""Write fake Sensor Logger recordings, to try the pipeline before real data is in.

    uv run python scripts/make_synthetic.py --n 20 --out data/raw/synthetic

Then point the other scripts at that folder, e.g.
    uv run python scripts/build_dataset.py --raw data/raw/synthetic
"""

import argparse
from pathlib import Path

from airwriting.synthetic import write_recording


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="data/raw/synthetic")
    args = ap.parse_args()
    for i in range(args.n):
        write_recording(Path(args.out) / f"synthetic_{i:03d}", seed=i)
    print(f"wrote {args.n} recordings to {args.out}")


if __name__ == "__main__":
    main()
