"""Tests for rectification and alignment checking on synthetic pairs."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.calibration import Calibration  # noqa: E402
from stereo_core.rectification import check_alignment, rectify_pair  # noqa: E402

CALIB = Calibration(
    f_px=500.0,
    cx_px=200.0,
    cy_px=150.0,
    doffs_px=0.0,
    baseline_m=0.1,
    width=400,
    height=300,
    ndisp=64,
    dataset="synthetic",
)


def _make_pair(disparity: int = 20, h: int = 300, w: int = 400):
    rng = np.random.default_rng(0)
    texture = rng.integers(30, 225, size=(h, w), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (5, 5), 1.2)
    texture = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
    left = texture.copy()
    right = np.zeros_like(texture)
    right[:, : w - disparity] = texture[:, disparity:]
    right[:, w - disparity :] = texture[:, w - disparity : w - disparity + 1]
    return left, right


def test_rectify_already_rectified_pair_is_near_identity():
    left, right = _make_pair()
    l_r, r_r, info = rectify_pair(left, right, CALIB)
    assert l_r.shape == left.shape and r_r.shape == right.shape
    diff_l = np.abs(l_r.astype(np.float32) - left.astype(np.float32)).mean()
    diff_r = np.abs(r_r.astype(np.float32) - right.astype(np.float32)).mean()
    assert diff_l < 2.0 and diff_r < 2.0
    assert info["identity_deviation"] < 1e-6


def test_alignment_detects_horizontal_shift_only():
    left, right = _make_pair(disparity=20)
    align = check_alignment(left, right)
    assert align["tiles"] > 0
    assert abs(align["dy_median_px"]) < 0.5
    assert align["dy_max_px"] < 1.0
    assert align["dx_median_px"] == pytest.approx(-20.0, abs=2.0)


def test_alignment_detects_vertical_misalignment():
    left, right = _make_pair(disparity=20)
    shifted = np.roll(right, 6, axis=0)  # 6 px vertical offset
    align = check_alignment(left, shifted)
    assert abs(align["dy_median_px"]) >= 3.0


def test_rectify_rejects_mismatched_dimensions():
    left, _ = _make_pair()
    with pytest.raises(ValueError):
        rectify_pair(left, left[:100], CALIB)
