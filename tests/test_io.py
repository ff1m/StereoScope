"""Tests for PFM, KITTI disparity and image IO helpers."""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.io import (  # noqa: E402
    read_kitti_disparity,
    read_pfm,
    valid_disparity_mask,
    write_pfm,
)


def test_pfm_roundtrip(tmp_path):
    img = np.array([[1.0, 2.5], [3.25, 4.75]], dtype=np.float32)
    path = tmp_path / "disp.pfm"
    write_pfm(path, img)
    out = read_pfm(path)
    np.testing.assert_allclose(out, img, rtol=1e-6)
    assert out.shape == img.shape


def test_pfm_header(tmp_path):
    img = np.zeros((3, 5), dtype=np.float32)
    path = tmp_path / "disp.pfm"
    write_pfm(path, img)
    raw = path.read_bytes()
    assert raw.startswith(b"Pf\n5 3\n-1.0\n")


def test_kitti_disparity_decode(tmp_path):
    raw = np.array([[0, 256, 1280]], dtype=np.uint16)
    path = tmp_path / "disp.png"
    cv2.imwrite(str(path), raw)
    disp = read_kitti_disparity(path)
    assert np.isnan(disp[0, 0])
    assert disp[0, 1] == 1.0
    assert disp[0, 2] == 5.0


def test_valid_mask():
    d = np.array([0.0, np.nan, 0.3, 2.0, np.inf])
    m = valid_disparity_mask(d)
    assert m.tolist() == [False, False, False, True, False]
