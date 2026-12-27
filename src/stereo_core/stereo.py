"""Stereo matching engines (StereoBM / StereoSGBM) and disparity post-filters."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .calibration import Calibration

# OpenCV SGBM mode names accepted in config files
_SGBM_MODES = {
    "MODE_SGBM": cv2.StereoSGBM_MODE_SGBM,
    "MODE_SGBM_3WAY": cv2.StereoSGBM_MODE_SGBM_3WAY,
    "MODE_HH": cv2.StereoSGBM_MODE_HH,
    "MODE_HH4": cv2.StereoSGBM_MODE_HH4,
}

_BM_PREFILTER = {
    0: cv2.STEREO_BM_PREFILTER_NORMALIZED_RESPONSE,
    1: cv2.STEREO_BM_PREFILTER_XSOBEL,
}


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def effective_params(params: dict[str, Any], calib: Calibration | None = None) -> dict[str, Any]:
    """Resolve parameters: derive numDisparities from calibration when requested.

    `params["numDisparities"]` may be:
      - an int: used as-is (rounded up to a multiple of 16)
      - "auto": derived from `calib.ndisp` (rounded up to a multiple of 16)
      - `None`: same as "auto" when a calibration is given, else 128
    P1/P2 default to OpenCV's recommended 8*C^2*bs^2 and 32*C^2*bs^2.
    """
    p = dict(params)
    raw = p.get("numDisparities")
    if raw in (None, "auto"):
        if calib is None or calib.ndisp <= 0:
            num = 128
        else:
            num = int(np.ceil(calib.ndisp / 16.0)) * 16
    else:
        num = int(np.ceil(int(raw) / 16.0)) * 16
    p["numDisparities"] = max(16, num)

    block_size = int(p.get("blockSize", 5))
    if block_size % 2 == 0:
        block_size += 1
    p["blockSize"] = max(3, block_size)

    cn = 1  # grayscale matching
    if p.get("P1") is None:
        p["P1"] = 8 * cn * p["blockSize"] ** 2
    if p.get("P2") is None:
        p["P2"] = 32 * cn * p["blockSize"] ** 2
    return p


def create_matcher(engine: str, params: dict[str, Any], calib: Calibration | None = None):
    """Instantiate an OpenCV stereo matcher from a config dict."""
    p = effective_params(params, calib)
    engine = engine.lower()
    if engine == "sgbm":
        mode = p.get("mode", "MODE_SGBM_3WAY")
        mode_val = _SGBM_MODES.get(mode, mode) if isinstance(mode, str) else int(mode)
        return cv2.StereoSGBM_create(
            minDisparity=int(p.get("minDisparity", 0)),
            numDisparities=int(p["numDisparities"]),
            blockSize=int(p["blockSize"]),
            P1=int(p["P1"]),
            P2=int(p["P2"]),
            disp12MaxDiff=int(p.get("disp12MaxDiff", 1)),
            preFilterCap=int(p.get("preFilterCap", 63)),
            uniquenessRatio=int(p.get("uniquenessRatio", 10)),
            speckleWindowSize=int(p.get("speckleWindowSize", 100)),
            speckleRange=int(p.get("speckleRange", 2)),
            mode=mode_val,
        )
    if engine == "bm":
        return cv2.StereoBM_create(
            numDisparities=int(p["numDisparities"]),
            blockSize=int(p["blockSize"]),
        )
    raise ValueError(f"Unknown stereo engine: {engine}")


def apply_bm_params(matcher: cv2.StereoBM, p: dict[str, Any]) -> cv2.StereoBM:
    """Set the extra StereoBM knobs not exposed by the constructor."""
    matcher.setMinDisparity(int(p.get("minDisparity", 0)))
    matcher.setPreFilterType(_BM_PREFILTER.get(int(p.get("preFilterType", 1)), 1))
    matcher.setPreFilterSize(int(p.get("preFilterSize", 9)))
    matcher.setPreFilterCap(int(p.get("preFilterCap", 31)))
    matcher.setTextureThreshold(int(p.get("textureThreshold", 10)))
    matcher.setUniquenessRatio(int(p.get("uniquenessRatio", 15)))
    matcher.setSpeckleWindowSize(int(p.get("speckleWindowSize", 100)))
    matcher.setSpeckleRange(int(p.get("speckleRange", 4)))
    matcher.setDisp12MaxDiff(int(p.get("disp12MaxDiff", 1)))
    return matcher


def compute_disparity(
    left: np.ndarray,
    right: np.ndarray,
    engine: str,
    params: dict[str, Any],
    calib: Calibration | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a float32 disparity map (pixels) and its validity mask.

    OpenCV returns 16-bit fixed point disparities (scale 16); invalid pixels are
    encoded as `minDisparity - 1`. We convert to pixels and mask anything <= 0.5.
    """
    lg = _to_gray(left)
    rg = _to_gray(right)
    p = effective_params(params, calib)
    matcher = create_matcher(engine, p, calib)
    if engine.lower() == "bm":
        matcher = apply_bm_params(matcher, p)

    raw = matcher.compute(lg, rg)
    disp = raw.astype(np.float32) / 16.0
    min_disp = float(p.get("minDisparity", 0))
    valid = np.isfinite(disp) & (disp >= max(0.5, min_disp + 0.5))
    disp = np.where(valid, disp, np.nan).astype(np.float32)
    return disp, valid


def right_disparity(
    left: np.ndarray,
    right: np.ndarray,
    engine: str,
    params: dict[str, Any],
    calib: Calibration | None = None,
) -> np.ndarray:
    """Disparity for the right view (computed by swapping the pair)."""
    disp_r, _ = compute_disparity(right, left, engine, params, calib)
    return disp_r


def left_right_consistency(
    disp_l: np.ndarray, disp_r: np.ndarray, max_diff: float = 2.0
) -> np.ndarray:
    """Mask pixels of the left view consistent with the right-view disparity."""
    h, w = disp_l.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h))
    diff = disp_l
    valid = np.isfinite(disp_l)
    xr = np.where(valid, xs - np.nan_to_num(disp_l, nan=0.0), 0)
    xr_i = np.clip(np.round(xr).astype(np.int32), 0, w - 1)
    yi = ys.astype(np.int32)
    dr = disp_r[yi, xr_i]
    ok = valid & np.isfinite(dr) & (np.abs(diff - dr) <= max_diff)
    return ok


def remove_speckles(
    disp: np.ndarray, valid: np.ndarray, max_size: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Remove small connected components of (nearly) constant disparity.

    Implemented with OpenCV's `filterSpeckles` on the 16-bit fixed-point encoding
    it expects; pixels are grouped by value and small blobs are set invalid.
    """
    if max_size <= 0:
        return disp, valid
    fixed = np.where(valid, np.round(np.nan_to_num(disp, nan=0.0) * 16.0), 0.0).astype(np.int16)
    new_val = int(-16)  # sentinel invalid value for filterSpeckles
    cv2.filterSpeckles(fixed, new_val, int(max_size), 2)
    out_valid = valid & (fixed >= 0)
    out = np.where(out_valid, fixed.astype(np.float32) / 16.0, np.nan).astype(np.float32)
    return out, out_valid
