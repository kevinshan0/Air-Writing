"""Read a Sensor Logger recording (zipped CSV export) into one table on a shared clock.

Sensor Logger writes one CSV per sensor, e.g. Gyroscope.csv, with a `time` column
(nanoseconds since the Unix epoch), a `seconds_elapsed` column, and the sensor's values
(`x`, `y`, `z` for the vector sensors). Each sensor runs on its own clock, so we
interpolate every sensor onto one uniform time grid before doing anything else.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# file stem (lowercase) -> (column prefix, columns to keep)
SENSORS: dict[str, tuple[str, list[str]]] = {
    "accelerometer": ("accel", ["x", "y", "z"]),            # user acceleration, gravity removed
    "totalacceleration": ("total_accel", ["x", "y", "z"]),  # includes gravity
    "gyroscope": ("gyro", ["x", "y", "z"]),                 # rad/s, phone body frame
    "gravity": ("gravity", ["x", "y", "z"]),
    "orientation": ("orient", ["qw", "qx", "qy", "qz", "roll", "pitch", "yaw"]),
    "magnetometer": ("mag", ["x", "y", "z"]),
    "compass": ("compass", ["magneticbearing"]),
    "barometer": ("baro", ["pressure", "relativealtitude"]),
}

# Columns that are angles or unit quaternions and should not be low-pass filtered blindly.
NO_FILTER_PREFIXES = ("orient_", "compass_")


def _read_tables(path: Path) -> dict[str, pd.DataFrame]:
    """Return {lowercase file stem: DataFrame} from a recording folder or .zip."""
    tables: dict[str, pd.DataFrame] = {}
    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                stem = Path(name).stem.lower()
                if name.lower().endswith(".csv") and stem in SENSORS and zf.getinfo(name).file_size:
                    tables[stem] = pd.read_csv(io.BytesIO(zf.read(name)))
    elif path.is_dir():
        for csv in path.glob("*.csv"):
            if csv.stem.lower() in SENSORS and csv.stat().st_size:
                tables[csv.stem.lower()] = pd.read_csv(csv)
    else:
        raise FileNotFoundError(f"Expected a recording folder or .zip, got {path}")
    return tables


def _sensor_frame(df: pd.DataFrame, prefix: str, cols: list[str]) -> pd.DataFrame | None:
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    if "time" not in df.columns:
        return None
    keep = [c for c in cols if c in df.columns]
    if not keep:
        return None
    out = pd.DataFrame({"time_ns": df["time"].astype("int64")})
    for c in keep:
        out[f"{prefix}_{c}"] = df[c].astype(float)
    return out.sort_values("time_ns").drop_duplicates("time_ns")


def load_recording(path: str | Path, sample_rate_hz: float = 100.0) -> pd.DataFrame:
    """Load one recording and resample every sensor onto a uniform grid.

    Returns a DataFrame with a `t` column (seconds from the start of the recording)
    and one column per sensor channel, e.g. `gyro_x`, `accel_z`, `orient_qw`.
    The recording name is stored in `df.attrs["name"]`.
    """
    path = Path(path)
    tables = _read_tables(path)

    frames = {}
    for stem, (prefix, cols) in SENSORS.items():
        if stem in tables:
            f = _sensor_frame(tables[stem], prefix, cols)
            if f is not None and len(f) > 1:
                frames[prefix] = f
    if "gyro" not in frames and "accel" not in frames:
        raise ValueError(f"{path} has neither Gyroscope.csv nor Accelerometer.csv")

    # Use the time span covered by the motion sensors.
    motion = [frames[k] for k in ("gyro", "accel") if k in frames]
    t0 = max(f["time_ns"].iloc[0] for f in motion)
    t1 = min(f["time_ns"].iloc[-1] for f in motion)
    n = int(np.floor((t1 - t0) / 1e9 * sample_rate_hz)) + 1
    grid_ns = t0 + np.arange(n) * (1e9 / sample_rate_hz)

    out = pd.DataFrame({"t": (grid_ns - t0) / 1e9})
    for f in frames.values():
        src_t = f["time_ns"].to_numpy(dtype=float)
        for col in f.columns:
            if col == "time_ns":
                continue
            out[col] = np.interp(grid_ns, src_t, f[col].to_numpy())

    if {"orient_qw", "orient_qx", "orient_qy", "orient_qz"} <= set(out.columns):
        q = out[["orient_qw", "orient_qx", "orient_qy", "orient_qz"]].to_numpy()
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        out[["orient_qw", "orient_qx", "orient_qy", "orient_qz"]] = q

    out.attrs["name"] = path.stem
    out.attrs["sample_rate_hz"] = sample_rate_hz
    return out


def list_recordings(raw_dir: str | Path) -> list[Path]:
    """Every recording under data/raw: either an unzipped folder of CSVs or a .zip."""
    raw_dir = Path(raw_dir)
    recs = [p for p in sorted(raw_dir.iterdir()) if not p.name.startswith((".", "_")) and (p.suffix == ".zip" or
            (p.is_dir() and any(p.glob("*.csv"))))]
    return recs
