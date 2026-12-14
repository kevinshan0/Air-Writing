import numpy as np
import pytest
import torch

from airwriting import load_config, load_recording
from airwriting.config import REPO_ROOT
from airwriting.datasets import pack, split_by_recording
from airwriting.models import DigitCNN, TrajectoryCVAE
from airwriting.pipeline import process_recording
from airwriting.segmentation import hysteresis
from airwriting.synthetic import write_recording
from airwriting.trajectory import phone_to_world, rasterize, resample


@pytest.fixture(scope="module")
def cfg():
    # The synthetic phone only rotates (laser-pointer model) and has no orientation
    # sensor, so it uses the gyro-based settings rather than the defaults for real data.
    c = load_config()
    c["segmentation"]["signal"] = "gyro"
    c["segmentation"]["reset"]["method"] = "toward_center"
    c["trajectory"]["method"] = "angular"
    return c


REAL = sorted(p for p in (REPO_ROOT / "data" / "raw").glob("*.zip") if not p.name.startswith("."))


@pytest.mark.skipif(not REAL, reason="no real recordings in data/raw")
def test_orientation_maps_gravity_to_world_up():
    df = load_recording(REAL[0])
    g = phone_to_world(df).apply(df[["gravity_x", "gravity_y", "gravity_z"]].to_numpy())
    assert np.allclose(g.mean(0), [0, 0, 9.81], atol=0.2)
    assert g.std(0).max() < 0.1


@pytest.mark.skipif(not REAL, reason="no real recordings in data/raw")
def test_default_config_runs_on_real_recording():
    rec = process_recording(REAL[0], load_config())
    assert len(rec.trajectories) == len(rec.seg.digits) > 0


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    path = tmp_path_factory.mktemp("rec") / "synthetic_000"
    spans = write_recording(path, seed=0)
    return path, spans


def test_loader_resamples_to_uniform_grid(synthetic):
    df = load_recording(synthetic[0], sample_rate_hz=100)
    assert {"t", "gyro_x", "gyro_y", "gyro_z", "accel_x"} <= set(df.columns)
    assert np.allclose(np.diff(df["t"]), 0.01, atol=1e-5)


def test_hysteresis_finds_two_bumps():
    e = np.zeros(100)
    e[10:20] = 5
    e[60:75] = 5
    assert hysteresis(e, high=3, low=1) == [(10, 20), (60, 75)]


def test_segmentation_matches_ground_truth(synthetic, cfg):
    path, spans = synthetic
    rec = process_recording(path, cfg)
    assert rec.seg.ok, f"found {len(rec.seg.digits)} digits"
    fs = rec.df.attrs["sample_rate_hz"]
    for (t0, t1), seg in zip(spans, rec.seg.digits):
        assert abs(seg.start / fs - t0) < 0.15
        assert abs(seg.end / fs - t1) < 0.15
    assert rec.labels == list(range(10))


def test_trajectory_of_a_one_is_vertical(synthetic, cfg):
    rec = process_recording(synthetic[0], cfg)
    one = rec.trajectories[1]
    width, height = np.ptp(one, axis=0)
    assert height > 3 * width
    assert one[-1, 1] < one[0, 1]          # drawn top to bottom


def test_raster_and_models_shapes(synthetic, cfg):
    rec = process_recording(synthetic[0], cfg)
    data = pack(rec.trajectories, rec.labels, [rec.name] * 10, cfg)
    assert data["images"].shape == (10, 28, 28)
    assert data["sequences"].shape == (10, 64, 2)

    logits = DigitCNN()(torch.from_numpy(data["images"]).unsqueeze(1))
    assert logits.shape == (10, 10)

    vae = TrajectoryCVAE()
    x, y = torch.from_numpy(data["sequences"]), torch.from_numpy(data["labels"])
    recon, _, _ = vae(x, y)
    assert recon.shape == x.shape
    assert vae.sample(torch.arange(10)).shape == (10, 64, 2)


def test_split_keeps_recordings_together():
    rec = np.repeat(np.array(["a", "b", "c", "d", "e"]), 10)
    tr, va = split_by_recording(rec, 0.2, seed=1)
    assert set(rec[tr]).isdisjoint(set(rec[va]))
    assert len(tr) + len(va) == len(rec)


def test_resample_and_rasterize_basics():
    line = np.array([[0.0, 0.0], [0.0, 1.0]])
    pts = resample(line, 11)
    assert np.allclose(pts[:, 1], np.linspace(0, 1, 11))
    img = rasterize(line)
    assert img.shape == (28, 28) and img.max() == pytest.approx(1.0)
