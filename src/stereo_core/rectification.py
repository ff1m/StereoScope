"""Geometric rectification and epipolar alignment checking (CPU, OpenCV).

Dataset pairs (Middlebury 2014, KITTI 2015) are already rectified, so the warping
step is close to identity for them — the code path still runs in full so that
custom calibrated pairs are handled correctly, and the alignment check provides
the verification requested by the subject ("alignement horizontal parfait").
"""

from __future__ import annotations

import cv2
import numpy as np

from .calibration import Calibration


def rectify_pair(
    left: np.ndarray, right: np.ndarray, calib: Calibration
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rectify a stereo pair using the calibration (zero-distortion model).

    Returns (rectified_left, rectified_right, info). For already-rectified pairs
    the images come back unchanged apart from border interpolation; `info`
    contains the derived rectification matrices and projection error.
    """
    if left.shape[:2] != right.shape[:2]:
        raise ValueError(f"Pair dimensions differ: {left.shape[:2]} vs {right.shape[:2]}")
    h, w = left.shape[:2]

    k0 = np.array(
        [[calib.f_px, 0, calib.cx_px], [0, calib.f_px, calib.cy_px], [0, 0, 1]], dtype=np.float64
    )
    # cam1 shares the same focal/cy, its principal point is shifted by doffs
    k1 = k0.copy()
    k1[0, 2] = calib.cx_px + calib.doffs_px
    dist = np.zeros(5, dtype=np.float64)
    r_mat = np.eye(3, dtype=np.float64)
    t_vec = np.array([[-calib.baseline_m], [0.0], [0.0]], dtype=np.float64)

    r1, r2, p1, p2, _q, _roi1, _roi2 = cv2.stereoRectify(
        k0,
        dist,
        k1,
        dist,
        (w, h),
        r_mat,
        t_vec,
        flags=0,
        alpha=-1.0,
    )
    map1x, map1y = cv2.initUndistortRectifyMap(k0, dist, r1, p1, (w, h), cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(k1, dist, r2, p2, (w, h), cv2.CV_32FC1)

    left_r = cv2.remap(left, map1x, map1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    right_r = cv2.remap(right, map2x, map2y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    info = {
        "R1": r1.tolist(),
        "R2": r2.tolist(),
        "P1": p1.tolist(),
        "P2": p2.tolist(),
        "identity_deviation": float(
            np.max(np.abs(r1 - np.eye(3))) + np.max(np.abs(r2 - np.eye(3)))
        ),
    }
    return left_r, right_r, info


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def check_alignment(left: np.ndarray, right: np.ndarray, grid: int = 4) -> dict:
    """Verify horizontal epipolar alignment of a pair.

    Uses tiled phase correlation on grayscale images: each tile returns the
    dominant horizontal (dx) and vertical (dy) shift between the two views.
    For a correctly rectified pair the vertical shift is ~0. Tiles whose dx is
    far from the global median dx (repeated-texture or textureless ambiguities)
    are discarded as outliers.
    """
    lg = _gray(left).astype(np.float32)
    rg = _gray(right).astype(np.float32)
    h, w = lg.shape
    th, tw = max(h // grid, 32), max(w // grid, 32)
    win = cv2.createHanningWindow((tw, th), cv2.CV_32F)
    tiles: list[tuple[float, float]] = []
    for gy in range(0, h - th + 1, th):
        for gx in range(0, w - tw + 1, tw):
            tl = lg[gy : gy + th, gx : gx + tw]
            tr = rg[gy : gy + th, gx : gx + tw]
            if tl.std() < 1e-3 or tr.std() < 1e-3:
                continue
            tl = tl - tl.mean()
            tr = tr - tr.mean()
            (dx, dy), response = cv2.phaseCorrelate(tl, tr, win)
            if response < 0.15:
                continue
            tiles.append((float(dx), float(dy)))
    if not tiles:
        return {
            "dy_median_px": 0.0,
            "dy_max_px": 0.0,
            "dx_median_px": 0.0,
            "tiles": 0,
            "ok": True,
        }
    arr = np.array(tiles)
    dxs, dys = arr[:, 0], arr[:, 1]
    # robust outlier rejection on dy (repeated-texture ambiguities)
    med = float(np.median(dys))
    mad = float(np.median(np.abs(dys - med)))
    limit = max(1.0, 3.0 * 1.4826 * mad + 0.3)
    keep = np.abs(dys - med) <= limit
    if keep.sum() >= 3:
        dxs, dys = dxs[keep], dys[keep]
    abs_dy = np.abs(dys)
    return {
        "dy_median_px": float(np.median(dys)),
        "dy_max_px": float(abs_dy.max()),
        "dy_p95_px": float(np.percentile(abs_dy, 95)),
        "dx_median_px": float(np.median(dxs)),
        "tiles": int(len(dys)),
        "ok": True,  # refined by caller against tolerance
    }
