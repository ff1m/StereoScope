"""End-to-end smoke test of the stereo_core pipeline on a real Middlebury scene."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.bundle import PipelineBundle  # noqa: E402
from stereo_core.calibration import Calibration  # noqa: E402
from stereo_core.io import read_image  # noqa: E402
from stereo_core.pipeline import AnalysisOptions, analyze  # noqa: E402

SCENE_DIR = ROOT / "data" / "middlebury" / "Adirondack"
CALIB_JSON = ROOT / "configs" / "calibration" / "middlebury_adirondack.json"

pytestmark = pytest.mark.skipif(
    not (SCENE_DIR / "im0.png").exists(), reason="Middlebury data not downloaded"
)


@pytest.fixture(scope="module")
def pair_and_calib():
    left = read_image(SCENE_DIR / "im0.png", grayscale=False)
    right = read_image(SCENE_DIR / "im1.png", grayscale=False)
    calib = Calibration.load_json(CALIB_JSON)
    return left, right, calib


def _safe_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(np.nan_to_num(a, nan=-999.0), np.nan_to_num(b, nan=-999.0)))


def test_pipeline_end_to_end(pair_and_calib):
    left, right, calib = pair_and_calib
    bundle = PipelineBundle.load()
    opts = AnalysisOptions(scale=0.25, engine="sgbm", detect_objects=False)
    res = analyze(left, right, calib, opts, bundle)

    assert res.depth.shape == (round(calib.height * 0.25), round(calib.width * 0.25))
    assert res.calibration.f_px == pytest.approx(calib.f_px * 0.25)
    assert res.calibration.baseline_m == calib.baseline_m
    assert res.stats["disparity_valid_ratio"] > 0.3
    assert 0.5 < res.stats["median_m"] < 10.0
    assert res.alignment["ok"] is True
    assert res.timings_ms["total"] > 0

    # determinism
    res2 = analyze(left, right, calib, opts, bundle)
    assert _safe_equal(res.disparity, res2.disparity)
    assert _safe_equal(res.depth, res2.depth)


def test_bm_baseline_runs(pair_and_calib):
    left, right, calib = pair_and_calib
    bundle = PipelineBundle.load()
    opts = AnalysisOptions(scale=0.25, engine="bm", detect_objects=False)
    res = analyze(left, right, calib, opts, bundle)
    assert res.engine == "bm"
    assert res.stats["disparity_valid_ratio"] > 0.2
