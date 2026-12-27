"""Evaluation metrics for stereo disparity and depth predictions.

Conventions
-----------
- Masks select ground-truth-valid pixels (`M`).
- Bad-pixel rates count invalid predictions (NaN / missing) as errors, following
  the Middlebury convention: a missing disparity is a wrong pixel.
- EPE / RMSE also treat invalid predictions as fully wrong (predicted disparity 0),
  so they are directly comparable across engines with different coverage.
  `epe_valid` / `rmse_valid` are reported additionally on valid predictions only.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .calibration import Calibration
from .depth import disparity_to_depth
from .io import read_image, read_kitti_disparity, read_pfm

# --------------------------------------------------------------------------- #
# Ground truth loading
# --------------------------------------------------------------------------- #


def resize_gt_disparity(gt: np.ndarray, scale: float) -> np.ndarray:
    """Resize a full-resolution ground-truth disparity map to `scale` (nearest)."""
    if scale == 1.0:
        return gt.astype(np.float32)
    h, w = gt.shape
    new = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    out = cv2.resize(gt.astype(np.float32), new, interpolation=cv2.INTER_NEAREST)
    return out * np.float32(scale)


def load_middlebury_gt(scene_dir: str | Path, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (gt_disparity_at_scale, gt_valid_mask) for a Middlebury scene."""
    scene_dir = Path(scene_dir)
    gt_full = read_pfm(scene_dir / "disp0.pfm")
    gt = resize_gt_disparity(gt_full, scale)
    mask = np.isfinite(gt) & (gt > 0.0)
    count_path = scene_dir / "disp0-n.pgm"
    if count_path.exists():
        count = read_image(count_path, grayscale=True)
        count = cv2.resize(
            count, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        mask &= count >= 1
    return gt, mask


def load_kitti_gt(
    scene_dir: str | Path, scene_id: str, variant: str = "noc"
) -> tuple[np.ndarray, np.ndarray]:
    """Return (gt_disparity, gt_valid_mask) for a KITTI 2015 scene.

    variant: "noc" (non-occluded, disp_noc_0) or "occ" (all, disp_occ_0).
    """
    sub = "disp_noc_0" if variant == "noc" else "disp_occ_0"
    path = Path(scene_dir) / "disp_occ_0" / f"{scene_id}_10.png"
    if sub == "disp_noc_0":
        path = Path(scene_dir) / "disp_noc_0" / f"{scene_id}_10.png"
    gt = read_kitti_disparity(path)
    mask = np.isfinite(gt) & (gt > 0.0)
    return gt, mask


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def _prep(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pred, dtype=np.float32)
    g = np.asarray(gt, dtype=np.float32)
    return p, g


def bad_pixel_rate(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, threshold: float) -> float:
    """Percentage of mask pixels whose disparity error exceeds `threshold`.

    Invalid predictions count as bad pixels.
    """
    p, g = _prep(pred, gt)
    m = mask & np.isfinite(g)
    n = int(m.sum())
    if n == 0:
        return float("nan")
    valid = np.isfinite(p)
    err = np.where(valid, np.abs(p - g), np.inf)
    bad = (~valid) | (err > threshold)
    return float(100.0 * bad[m].sum() / n)


def epe(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute disparity error over `mask`; invalid predictions -> pred 0."""
    p, g = _prep(pred, gt)
    m = mask & np.isfinite(g)
    if not m.any():
        return float("nan")
    p_filled = np.where(np.isfinite(p), p, 0.0)
    return float(np.abs(p_filled - g)[m].mean())


def rmse(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """Root mean squared disparity error over `mask`; invalid predictions -> pred 0."""
    p, g = _prep(pred, gt)
    m = mask & np.isfinite(g)
    if not m.any():
        return float("nan")
    p_filled = np.where(np.isfinite(p), p, 0.0)
    d = (p_filled - g)[m]
    return float(np.sqrt(np.mean(d * d)))


def epe_valid(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute disparity error over pixels with a valid prediction."""
    p, g = _prep(pred, gt)
    m = mask & np.isfinite(g) & np.isfinite(p)
    if not m.any():
        return float("nan")
    return float(np.abs(p - g)[m].mean())


def rmse_valid(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    p, g = _prep(pred, gt)
    m = mask & np.isfinite(g) & np.isfinite(p)
    if not m.any():
        return float("nan")
    d = (p - g)[m]
    return float(np.sqrt(np.mean(d * d)))


def d1_all_proxy(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    abs_thresh: float = 3.0,
    rel_thresh: float = 0.05,
) -> float:
    """KITTI-style outlier percentage (computed locally, not a server submission).

    A pixel is an outlier if it is invalid or if the error is larger than both
    `abs_thresh` pixels and `rel_thresh` fraction of the ground truth disparity.
    """
    p, g = _prep(pred, gt)
    m = mask & np.isfinite(g) & (g > 0)
    n = int(m.sum())
    if n == 0:
        return float("nan")
    valid = np.isfinite(p)
    err = np.where(valid, np.abs(p - g), np.inf)
    outlier = (~valid) | ((err > abs_thresh) & (err / np.abs(g) > rel_thresh))
    return float(100.0 * outlier[m].sum() / n)


def coverage(pred: np.ndarray, mask: np.ndarray) -> float:
    """Fraction (0-1) of mask pixels with a valid prediction."""
    m = mask
    if not m.any():
        return float("nan")
    return float(np.isfinite(pred)[m].mean())


def evaluate_disparity(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    """All disparity metrics in one dict."""
    return {
        "coverage": coverage(pred, mask),
        "bad1": bad_pixel_rate(pred, gt, mask, 1.0),
        "bad2": bad_pixel_rate(pred, gt, mask, 2.0),
        "epe": epe(pred, gt, mask),
        "rmse": rmse(pred, gt, mask),
        "epe_valid": epe_valid(pred, gt, mask),
        "rmse_valid": rmse_valid(pred, gt, mask),
        "d1_all": d1_all_proxy(pred, gt, mask),
        "gt_pixels": int((mask & np.isfinite(gt)).sum()),
    }


# --------------------------------------------------------------------------- #
# Object / region depth error
# --------------------------------------------------------------------------- #


def median_depth_in_box(
    depth: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[float, float, float]:
    """Return (median_depth_m, half_IQR_m, valid_ratio) inside a box [x0,y0,x1,y1]."""
    h, w = depth.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, x1 = max(0, min(x0, w)), max(0, min(x1, w))
    y0, y1 = max(0, min(y0, h)), max(0, min(y1, h))
    region = depth[y0:y1, x0:x1]
    if region.size == 0:
        return float("nan"), float("nan"), 0.0
    vals = region[np.isfinite(region)]
    ratio = float(vals.size / region.size)
    if vals.size == 0:
        return float("nan"), float("nan"), 0.0
    med = float(np.median(vals))
    q1, q3 = np.percentile(vals, [25, 75])
    return med, float(0.5 * (q3 - q1)), ratio


def object_depth_error(
    pred_depth: np.ndarray,
    gt_disparity: np.ndarray,
    calib: Calibration,
    boxes: list[tuple[int, int, int, int]],
) -> list[dict]:
    """Compare predicted vs GT-derived median depth inside boxes."""
    gt_depth = disparity_to_depth(gt_disparity, calib)
    out = []
    for box in boxes:
        dp, _, rp = median_depth_in_box(pred_depth, box)
        dg, _, rg = median_depth_in_box(gt_depth, box)
        abs_err = abs(dp - dg) if np.isfinite(dp) and np.isfinite(dg) else float("nan")
        rel_err = abs_err / dg if np.isfinite(abs_err) and dg else float("nan")
        out.append(
            {
                "box": list(box),
                "pred_depth_m": dp,
                "gt_depth_m": dg,
                "abs_error_m": abs_err,
                "rel_error": rel_err,
                "valid_ratio_pred": rp,
                "valid_ratio_gt": rg,
            }
        )
    return out
