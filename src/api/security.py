"""Input validation and HTTP security helpers."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi import Header, HTTPException, Request
from PIL import Image, ImageFile

from stereo_core.calibration import Calibration, parse_kitti_calib, parse_middlebury_calib

ALLOWED_FORMATS = {"PNG", "JPEG", "PPM", "BMP"}
MAX_CALIB_BYTES = 64 * 1024

ImageFile.LOAD_TRUNCATED_IMAGES = False


def decode_image_bytes(
    data: bytes, filename: str = "", max_file_mb: int = 15, max_mpix: int = 12
) -> np.ndarray:
    """Validate uploaded image bytes and decode them as a BGR uint8 array."""
    if not data:
        raise HTTPException(status_code=400, detail="Empty image upload")
    if len(data) > max_file_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large (limit {max_file_mb} MB)")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ALLOWED_FORMATS:
            raise HTTPException(status_code=415, detail=f"Unsupported image format: {img.format}")
        img.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
    w, h = img.size
    if w * h > max_mpix * 1_000_000:
        raise HTTPException(status_code=413, detail=f"Image too large ({w}x{h} > {max_mpix} MP)")
    if w < 16 or h < 16:
        raise HTTPException(status_code=400, detail="Image too small")
    rgb = np.asarray(img.convert("RGB"))
    return rgb[:, :, ::-1].copy()  # RGB -> BGR


def parse_calib_bytes(data: bytes, filename: str = "") -> Calibration:
    """Parse an uploaded calibration text file (Middlebury or KITTI format)."""
    if len(data) > MAX_CALIB_BYTES:
        raise HTTPException(status_code=413, detail="Calibration file too large")
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Calibration file must be text") from exc
    scene = Path(filename).stem or "uploaded"
    try:
        if "P_rect_" in text or "P0:" in text or "P0=" in text:
            return parse_kitti_calib(text, scene=scene)
        return parse_middlebury_calib(text, scene=scene)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid calibration file: {exc}") from exc


def relative_calibration(width: int, height: int, scene: str = "uploaded") -> Calibration:
    """Pseudo-calibration used when no calib is supplied: depths become relative."""
    return Calibration(
        f_px=float(max(width, height)),
        cx_px=width / 2.0,
        cy_px=height / 2.0,
        doffs_px=0.0,
        baseline_m=1.0,
        width=width,
        height=height,
        ndisp=128,
        dataset="unknown",
        scene=scene,
    )


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    key = getattr(request.app.state.settings, "api_key", None)
    if key and x_api_key != key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline' 'unsafe-eval'; connect-src 'self'"
    ),
}
