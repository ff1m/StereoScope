"""Image / disparity / calibration file IO utilities.

Supported formats:
- PNG / PGM / plain images through OpenCV
- PFM (portable float map, Middlebury ground-truth disparities)
- KITTI 16-bit PNG disparity maps (disparity = pixel_value / 256.0, 0 = invalid)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Generic images
# --------------------------------------------------------------------------- #


def read_image(path: str | Path, grayscale: bool = False) -> np.ndarray:
    """Read an image with OpenCV. Lightness values are kept in the native dtype."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(str(path), flag)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def write_image(path: str | Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise ValueError(f"Could not write image: {path}")


# --------------------------------------------------------------------------- #
# PFM (Middlebury disparity ground truth)
# --------------------------------------------------------------------------- #


def read_pfm(path: str | Path) -> np.ndarray:
    """Read a Middlebury `.pfm` file into a float32 array (H, W) or (H, W, 3).

    Header: `PF` (colour) or `Pf` (grayscale), then width height, then scale
    (negative = little endian, positive = big endian). Rows are stored bottom-up.
    """
    with open(path, "rb") as fh:
        header = fh.readline().rstrip()
        if header not in (b"PF", b"Pf"):
            raise ValueError(f"Not a PFM file: {path}")
        channels = 3 if header == b"PF" else 1
        dims = fh.readline().split()
        if len(dims) != 2:
            raise ValueError(f"Malformed PFM header: {path}")
        width, height = int(dims[0]), int(dims[1])
        scale = float(fh.readline().rstrip())
        dtype = "<f4" if scale < 0 else ">f4"
        n_values = width * height * channels
        data = np.frombuffer(fh.read(n_values * 4), dtype=dtype)
    if data.size != n_values:
        raise ValueError(f"Truncated PFM file: {path}")
    if channels == 3:
        data = data.reshape((height, width, channels))
    else:
        data = data.reshape((height, width))
    data = np.ascontiguousarray(data[::-1])  # stored bottom-up
    return data.astype(np.float32)


def write_pfm(path: str | Path, array: np.ndarray) -> None:
    """Write a 2D (or HxWx3) float array as a little-endian PFM file."""
    arr = np.asarray(array)
    if arr.ndim == 2:
        header = b"Pf"
    elif arr.ndim == 3 and arr.shape[2] == 3:
        header = b"PF"
    else:
        raise ValueError("PFM supports 2D arrays or HxWx3 images")
    height, width = arr.shape[:2]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(header + b"\n")
        fh.write(f"{width} {height}\n".encode())
        fh.write(b"-1.0\n")
        fh.write(arr[::-1].astype("<f4").tobytes())


# --------------------------------------------------------------------------- #
# KITTI disparity maps
# --------------------------------------------------------------------------- #


def read_kitti_disparity(path: str | Path) -> np.ndarray:
    """Read a KITTI 16-bit PNG disparity map.

    Disparity in pixels is `value / 256.0`; pixels equal to 0 mean "no ground truth"
    and are returned as NaN.
    """
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Could not read KITTI disparity: {path}")
    if raw.ndim != 2:
        raise ValueError(f"KITTI disparity must be a single-channel 16-bit PNG: {path}")
    disp = raw.astype(np.float32) / 256.0
    disp[raw == 0] = np.nan
    return disp


# --------------------------------------------------------------------------- #
# Valid-mask helpers
# --------------------------------------------------------------------------- #


def valid_disparity_mask(disp: np.ndarray, min_disp: float = 0.5) -> np.ndarray:
    """Boolean mask of pixels with a usable (finite, non-trivial) disparity."""
    d = np.asarray(disp)
    return np.isfinite(d) & (d > min_disp)
