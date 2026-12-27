"""Tests for evaluation metrics and KITTI cam_to_cam calibration parsing."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.calibration import Calibration, parse_kitti_calib  # noqa: E402
from stereo_core.evaluation import (  # noqa: E402
    bad_pixel_rate,
    coverage,
    d1_all_proxy,
    epe,
    epe_valid,
    evaluate_disparity,
    median_depth_in_box,
    object_depth_error,
    resize_gt_disparity,
    rmse,
)

KITTI_CAM_TO_CAM = """calib_time: 09-Jan-2012 13:57:47
corner_dist: 9.950000e-02
S_02: 1.392000e+03 5.120000e+02
K_02: 9.597910e+02 0.000000e+00 6.960217e+02 0.000000e+00 9.569251e+02 2.241806e+02 0 0 1
D_02: 0 0 0 0 0
R_rect_02: 1 0 0 0 1 0 0 0 1
P_rect_02: 7.215377e+02 0 6.095593e+02 4.485728e+01 0 7.215377e+02 \
1.728540e+02 2.163791e-01 0 0 1 2.745884e-03
S_03: 1.392000e+03 5.120000e+02
K_03: 9.037596e+02 0.000000e+00 6.957519e+02 0.000000e+00 9.019653e+02 2.242509e+02 0 0 1
D_03: 0 0 0 0 0
R_rect_03: 1 0 0 0 1 0 0 0 1
P_rect_03: 7.215377e+02 0 6.095593e+02 -3.395242e+02 0 7.215377e+02 \
1.728540e+02 2.199936e+00 0 0 1 4.915215e-03
"""


def test_parse_kitti_cam_to_cam():
    c = parse_kitti_calib(KITTI_CAM_TO_CAM, scene="000000")
    assert c.f_px == pytest.approx(721.5377)
    assert c.cx_px == pytest.approx(609.5593)
    assert c.cy_px == pytest.approx(172.8540)
    assert c.doffs_px == 0.0
    expected_b = abs(-339.5242 - 44.85728) / 721.5377
    assert c.baseline_m == pytest.approx(expected_b, rel=1e-5)
    assert c.baseline_m == pytest.approx(0.5327, abs=1e-3)
    assert c.dataset == "kitti"


def test_bad_pixel_rate_counts_invalid_as_bad():
    gt = np.ones((2, 2), dtype=np.float32) * 10.0
    mask = np.ones((2, 2), dtype=bool)
    pred = np.array([[10.0, 10.5], [np.nan, 8.0]], dtype=np.float32)
    # errors: 0, 0.5, invalid, 2.0 -> bad@1.0: invalid + 2.0 = 2/4 = 50 %
    assert bad_pixel_rate(pred, gt, mask, 1.0) == pytest.approx(50.0)
    # bad@2.0: only invalid = 25 %
    assert bad_pixel_rate(pred, gt, mask, 2.0) == pytest.approx(25.0)
    # valid-only EPE: mean(0, 0.5, 2.0) = 0.833
    assert epe_valid(pred, gt, mask) == pytest.approx((0 + 0.5 + 2.0) / 3)
    # full EPE treats NaN as predicted 0 -> errors 0, 0.5, 10, 2
    assert epe(pred, gt, mask) == pytest.approx((0 + 0.5 + 10.0 + 2.0) / 4)
    assert coverage(pred, mask) == pytest.approx(0.75)


def test_rmse_and_d1_all():
    gt = np.full((1, 4), 10.0, dtype=np.float32)
    mask = np.ones((1, 4), dtype=bool)
    pred = np.array([[10.0, 12.0, 10.4, np.nan]], dtype=np.float32)
    # valid rmse: errors 0, 2, 0.4 -> sqrt((0+4+0.16)/3)
    assert rmse(pred, gt, mask) == pytest.approx(np.sqrt((0 + 4 + 0.16 + 100) / 4))
    # d1-all: 12.0 -> err 2 < 3 not outlier; 10.4 ok; NaN outlier -> 25 %
    assert d1_all_proxy(pred, gt, mask) == pytest.approx(25.0)


def test_d1_all_requires_both_conditions():
    gt = np.full((1, 2), 100.0, dtype=np.float32)
    mask = np.ones((1, 2), dtype=bool)
    # err 4 px (>3) but 4 % (<5 %) -> not outlier; err 6 px and 6 % -> outlier
    pred = np.array([[104.0, 106.0]], dtype=np.float32)
    assert d1_all_proxy(pred, gt, mask) == pytest.approx(50.0)


def test_resize_gt_disparity():
    gt = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = resize_gt_disparity(gt, 0.5)
    assert out.shape == (2, 2)
    # nearest-neighbour picks original rows/cols 0 and 2, disparity scales by 0.5
    np.testing.assert_allclose(out, gt[::2, ::2] * 0.5)


def test_evaluate_disparity_keys():
    gt = np.full((2, 2), 5.0, dtype=np.float32)
    pred = np.full((2, 2), 5.0, dtype=np.float32)
    res = evaluate_disparity(pred, gt, np.ones((2, 2), dtype=bool))
    for k in ("coverage", "bad1", "bad2", "epe", "rmse", "d1_all"):
        assert k in res
    assert res["bad1"] == 0.0 and res["coverage"] == 1.0


def test_median_depth_in_box_and_object_error():
    depth = np.full((10, 10), np.nan, dtype=np.float32)
    depth[2:5, 2:5] = 2.0
    med, iqr, ratio = median_depth_in_box(depth, (2, 2, 5, 5))
    assert med == pytest.approx(2.0) and iqr == 0.0 and ratio == 1.0
    calib = Calibration(500.0, 5.0, 5.0, 0.0, 0.5, 10, 10, dataset="synthetic")
    gt_disp = np.where(np.isnan(depth), np.nan, 0.5 * 500.0 / depth)
    errs = object_depth_error(depth, gt_disp, calib, [(2, 2, 5, 5)])
    assert errs[0]["abs_error_m"] == pytest.approx(0.0, abs=1e-4)
    assert errs[0]["rel_error"] == pytest.approx(0.0, abs=1e-4)
