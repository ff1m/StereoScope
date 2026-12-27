"""Tests for calibration parsing, scaling and the depth formula."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.calibration import (  # noqa: E402
    parse_kitti_calib,
    parse_middlebury_calib,
)

MB_SAMPLE = """cam0=[3997.684 0 1176.728; 0 3997.684 1011.728; 0 0 1]
cam1=[3997.684 0 1307.839; 0 3997.684 1011.728; 0 0 1]
doffs=131.111
baseline=193.001
width=2964
height=1988
ndisp=280
isint=0
vmin=31
vmax=257
dyavg=0.918
dymax=1.516
"""

KITTI_ROWS = {
    "P0": "7.215377e+02 0 6.095593e+02 0 0 7.215377e+02 1.728540e+02 0 0 0 1 0",
    "P1": "7.215377e+02 0 6.095593e+02 -3.875744e+02 0 7.215377e+02 1.728540e+02 0 0 0 1 0",
    "P2": "7.215377e+02 0 6.095593e+02 4.485728e+01 0 7.215377e+02 1.728540e+02 "
    "2.163791e-01 0 0 1 2.745884e-03",
    "P3": "7.215377e+02 0 6.095593e+02 -3.372877e+02 0 7.215377e+02 1.728540e+02 "
    "2.369057e+00 0 0 1 4.915215e-03",
}
KITTI_SAMPLE = "\n".join(f"{k}: {v}" for k, v in KITTI_ROWS.items()) + "\n"


def test_parse_middlebury_calib():
    c = parse_middlebury_calib(MB_SAMPLE, scene="Test")
    assert c.f_px == pytest.approx(3997.684)
    assert c.cx_px == pytest.approx(1176.728)
    assert c.cy_px == pytest.approx(1011.728)
    assert c.doffs_px == pytest.approx(131.111)
    assert c.baseline_m == pytest.approx(0.193001)
    assert (c.width, c.height) == (2964, 1988)
    assert c.ndisp == 280
    assert c.dyavg == pytest.approx(0.918)
    assert c.dataset == "middlebury"


def test_parse_kitti_calib():
    c = parse_kitti_calib(KITTI_SAMPLE, scene="000000")
    assert c.f_px == pytest.approx(721.5377)
    assert c.cx_px == pytest.approx(609.5593)
    assert c.cy_px == pytest.approx(172.8540)
    assert c.doffs_px == 0.0
    assert c.baseline_m == pytest.approx(387.5744 / 721.5377, rel=1e-5)
    assert c.baseline_m == pytest.approx(0.5372, abs=1e-3)
    assert c.dataset == "kitti"


def _depth(disp: np.ndarray, f: float, doffs: float, baseline: float) -> np.ndarray:
    return baseline * f / (disp + doffs)


def test_scale_preserves_depth():
    c = parse_middlebury_calib(MB_SAMPLE)
    s = 0.5
    cs = c.scale(s)
    d_full = np.array([40.0, 120.0, 200.0])
    d_scaled = d_full * s
    z_full = _depth(d_full, c.f_px, c.doffs_px, c.baseline_m)
    z_scaled = _depth(d_scaled, cs.f_px, cs.doffs_px, cs.baseline_m)
    np.testing.assert_allclose(z_full, z_scaled, rtol=1e-9)
    assert cs.width == round(c.width * s)
    assert cs.height == round(c.height * s)
    assert cs.baseline_m == c.baseline_m
    assert cs.ndisp % 16 == 0


def test_scaled_calib_roundtrip_dict():
    c = parse_middlebury_calib(MB_SAMPLE).scale(0.5)
    assert c.from_dict(c.to_dict()) == c


def test_depth_formula_example():
    # Design doc example: f=721.5 px, B=0.537 m, d=50 px -> ~7.75 m
    z = _depth(np.array([50.0]), 721.5377, 0.0, 0.5372)[0]
    assert z == pytest.approx(7.75, abs=0.01)


def test_reject_garbage():
    with pytest.raises(ValueError):
        parse_middlebury_calib("not a calib file")
    with pytest.raises(ValueError):
        parse_kitti_calib("P0: 1 2 3")
