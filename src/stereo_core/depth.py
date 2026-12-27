"""Depth conversion, 3D back-projection and point-cloud export."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .calibration import Calibration


def disparity_to_depth(disp: np.ndarray, calib: Calibration) -> np.ndarray:
    """Convert disparity (px, NaN invalid) to metric depth (m, NaN invalid).

    Middlebury: Z = baseline * f / (d + doffs)
    KITTI:      Z = baseline * f / d           (doffs = 0)
    """
    d = np.asarray(disp, dtype=np.float32)
    denom = d + np.float32(calib.doffs_px)
    valid = np.isfinite(d) & (denom > 0.5)
    depth = np.full(d.shape, np.nan, dtype=np.float32)
    depth[valid] = np.float32(calib.baseline_m * calib.f_px) / denom[valid]
    return depth


def backproject(depth: np.ndarray, calib: Calibration) -> np.ndarray:
    """Back-project a depth map into camera-frame 3D points (H, W, 3), NaN invalid."""
    h, w = depth.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    valid = np.isfinite(depth)
    pts = np.full((h, w, 3), np.nan, dtype=np.float32)
    z = depth[valid]
    x = (xs[valid] - np.float32(calib.cx_px)) * z / np.float32(calib.f_px)
    y = (ys[valid] - np.float32(calib.cy_px)) * z / np.float32(calib.f_px)
    pts[valid] = np.stack([x, y, z], axis=1)
    return pts


def pointcloud_arrays(
    depth: np.ndarray,
    calib: Calibration,
    colors_bgr: np.ndarray | None = None,
    max_points: int = 150_000,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (N, 3) float32 points and optional (N, 3) uint8 RGB colours.

    Sub-samples uniformly (stride on the depth grid) when the cloud is larger
    than `max_points`.
    """
    h, w = depth.shape
    valid = np.isfinite(depth)
    n_valid = int(valid.sum())
    stride = 1
    if n_valid > max_points > 0:
        stride = int(np.ceil(np.sqrt(n_valid / float(max_points))))
    ys, xs = np.where(valid)
    keep = (ys % stride == 0) & (xs % stride == 0)
    ys, xs = ys[keep], xs[keep]
    z = depth[ys, xs].astype(np.float32)
    x = (xs.astype(np.float32) - np.float32(calib.cx_px)) * z / np.float32(calib.f_px)
    y = (ys.astype(np.float32) - np.float32(calib.cy_px)) * z / np.float32(calib.f_px)
    points = np.stack([x, y, z], axis=1).astype(np.float32)
    colors = None
    if colors_bgr is not None:
        rgb = cv2.cvtColor(colors_bgr, cv2.COLOR_BGR2RGB)
        colors = rgb[ys, xs].astype(np.uint8)
    return points, colors


def write_ply(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    """Write an ASCII PLY point cloud."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32)
    has_color = colors is not None
    n = len(points)
    with open(path, "w") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {n}\n")
        fh.write("property float x\nproperty float y\nproperty float z\n")
        if has_color:
            fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        fh.write("end_header\n")
        if has_color:
            cols = np.asarray(colors, dtype=np.uint8)
            for p, c in zip(points, cols):
                fh.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
        else:
            for p in points:
                fh.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")


def depth_stats(depth: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """Summary statistics of a depth map (metres, valid pixels only)."""
    m = np.isfinite(depth) if valid is None else (np.isfinite(depth) & valid)
    if not m.any():
        return {"valid_ratio": 0.0, "min_m": None, "median_m": None, "max_m": None}
    vals = depth[m]
    return {
        "valid_ratio": float(m.mean()),
        "min_m": float(vals.min()),
        "median_m": float(np.median(vals)),
        "max_m": float(vals.max()),
    }
