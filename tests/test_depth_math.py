"""Tests for depth conversion, back-projection and point-cloud helpers."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.calibration import Calibration  # noqa: E402
from stereo_core.depth import (  # noqa: E402
    backproject,
    depth_stats,
    disparity_to_depth,
    pointcloud_arrays,
    write_ply,
)

MB = Calibration(
    f_px=3997.684,
    cx_px=1176.728,
    cy_px=1011.728,
    doffs_px=131.111,
    baseline_m=0.193001,
    width=2964,
    height=1988,
    ndisp=280,
    dataset="middlebury",
)
KITTI = Calibration(
    f_px=721.5377,
    cx_px=609.5593,
    cy_px=172.8540,
    doffs_px=0.0,
    baseline_m=0.5372,
    width=1242,
    height=375,
    ndisp=128,
    dataset="kitti",
)


def test_middlebury_depth_formula():
    d = np.array([100.0, 200.0], dtype=np.float32)
    z = disparity_to_depth(d, MB)
    expected = MB.baseline_m * MB.f_px / (d + MB.doffs_px)
    np.testing.assert_allclose(z, expected, rtol=1e-6)
    assert z[0] == pytest.approx(0.193001 * 3997.684 / 231.111, rel=1e-6)


def test_kitti_depth_formula():
    d = np.array([50.0], dtype=np.float32)
    z = disparity_to_depth(d, KITTI)
    assert z[0] == pytest.approx(0.5372 * 721.5377 / 50.0, rel=1e-5)


def test_invalid_disparities_produce_nan():
    d = np.array([np.nan, -500.0, 100.0], dtype=np.float32)
    z = disparity_to_depth(d, MB)
    assert np.isnan(z[:2]).all()
    assert np.isfinite(z[2])
    # d = 0 still satisfies the Middlebury convention (d + doffs > 0)
    assert np.isfinite(disparity_to_depth(np.array([0.0], dtype=np.float32), MB)[0])


def test_backproject_geometry():
    from dataclasses import replace

    calib = replace(KITTI, cx_px=600.0, cy_px=170.0)
    depth = np.full((calib.height, calib.width), np.nan, dtype=np.float32)
    cx, cy = 600, 170
    depth[cy, cx] = 10.0
    depth[cy, cx + 100] = 10.0
    depth[cy - 50, cx] = 10.0
    pts = backproject(depth, calib)
    np.testing.assert_allclose(pts[cy, cx], [0.0, 0.0, 10.0], atol=1e-4)
    # 100 px to the right at depth 10 m -> X = 10 * 100 / f (metres)
    assert pts[cy, cx + 100, 0] == pytest.approx(10.0 * 100.0 / calib.f_px, abs=1e-3)
    assert pts[cy, cx + 100, 1] == pytest.approx(0.0, abs=1e-4)
    # 50 px above the principal point (image y grows downward) -> Y negative
    assert pts[cy - 50, cx, 1] == pytest.approx(-10.0 * 50.0 / calib.f_px, abs=1e-3)


def test_pointcloud_subsamples_and_colours():
    calib = KITTI
    depth = np.full((40, 60), 5.0, dtype=np.float32)
    colors = np.zeros((40, 60, 3), dtype=np.uint8)
    colors[..., 2] = 255  # red in BGR
    pts, cols = pointcloud_arrays(depth, calib, colors, max_points=600)
    assert pts.shape[0] <= 700
    assert pts.shape[1] == 3
    assert cols is not None and cols.shape[0] == pts.shape[0]
    assert (cols[:, 0] == 255).all()  # converted to RGB


def test_pointcloud_skips_nan():
    calib = KITTI
    depth = np.full((10, 10), np.nan, dtype=np.float32)
    depth[0, 0] = 2.0
    pts, cols = pointcloud_arrays(depth, calib, None, max_points=100)
    assert pts.shape == (1, 3) and cols is None


def test_write_ply(tmp_path):
    pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    cols = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
    path = tmp_path / "cloud.ply"
    write_ply(path, pts, cols)
    lines = path.read_text().splitlines()
    assert lines[0] == "ply"
    assert "element vertex 2" in lines
    assert "property uchar red" in lines
    assert lines[-1].startswith("4.00000 5.00000 6.00000")


def test_depth_stats():
    depth = np.array([[np.nan, 1.0], [2.0, 3.0]], dtype=np.float32)
    stats = depth_stats(depth)
    assert stats["valid_ratio"] == pytest.approx(0.75)
    assert stats["min_m"] == pytest.approx(1.0)
    assert stats["max_m"] == pytest.approx(3.0)
    assert stats["median_m"] == pytest.approx(2.0)
