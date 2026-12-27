"""High-level StereoScope analysis pipeline (deterministic, CPU only)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .bundle import PipelineBundle
from .calibration import Calibration
from .depth import depth_stats, disparity_to_depth
from .rectification import check_alignment, rectify_pair
from .stereo import compute_disparity, left_right_consistency, remove_speckles, right_disparity


@dataclass
class AnalysisOptions:
    scale: float | None = None  # None -> dataset default from bundle
    engine: str = "sgbm"
    detect_objects: bool = True
    lr_check: bool = False
    remove_speckles: bool = True
    keep_rectified: bool = True


@dataclass
class AnalysisResult:
    calibration: Calibration
    options: AnalysisOptions
    engine: str
    params: dict[str, Any]
    bundle_version: str
    rectified_left: np.ndarray | None
    rectified_right: np.ndarray | None
    disparity_raw: np.ndarray
    disparity: np.ndarray
    valid_mask: np.ndarray
    depth: np.ndarray
    alignment: dict[str, Any]
    stats: dict[str, Any] = field(default_factory=dict)
    objects: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


def _tick(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 2)


def _resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def analyze(
    left: np.ndarray,
    right: np.ndarray,
    calib: Calibration,
    options: AnalysisOptions | None = None,
    bundle: PipelineBundle | None = None,
) -> AnalysisResult:
    """Run the full pipeline: resize -> rectify -> stereo -> filter -> depth -> objects."""
    options = options or AnalysisOptions()
    bundle = bundle or PipelineBundle.load()
    timings: dict[str, float] = {}
    warnings: list[str] = []

    if left.shape[:2] != right.shape[:2]:
        raise ValueError(f"Pair dimensions differ: {left.shape[:2]} vs {right.shape[:2]}")

    # --- 1. scale ---------------------------------------------------------- #
    t0 = time.perf_counter()
    scale = options.scale if options.scale else bundle.auto_scale(calib.dataset)
    scale = float(scale)
    if scale <= 0:
        raise ValueError("scale must be positive")
    calib_s = calib.scale(scale) if scale != 1.0 else calib
    if scale != 1.0:
        left_s = _resize(left, calib_s.width, calib_s.height)
        right_s = _resize(right, calib_s.width, calib_s.height)
    else:
        left_s, right_s = left, right
    timings["load_resize"] = _tick(t0)

    # --- 2. rectification -------------------------------------------------- #
    t0 = time.perf_counter()
    rect_cfg = bundle.preprocessing.get("rectification", {}) or {}
    do_rect = bool(rect_cfg.get("enabled", True))
    if do_rect:
        left_r, right_r, _info = rectify_pair(left_s, right_s, calib_s)
    else:
        left_r, right_r = left_s, right_s
    timings["rectify"] = _tick(t0)

    # --- 3. alignment check ------------------------------------------------ #
    t0 = time.perf_counter()
    alignment = check_alignment(left_r, right_r)
    tol = float(rect_cfg.get("alignment_tolerance_px", 1.0))
    alignment["tolerance_px"] = tol
    alignment["ok"] = bool(
        abs(alignment["dy_median_px"]) <= tol
        and alignment.get("dy_p95_px", alignment["dy_max_px"]) <= 1.5 * tol
    )
    if not alignment["ok"]:
        warnings.append(
            f"Vertical misalignment detected (dy_max={alignment['dy_max_px']:.2f}px > {tol}px)"
        )
    timings["alignment"] = _tick(t0)

    # --- 4. stereo matching ------------------------------------------------ #
    t0 = time.perf_counter()
    params = bundle.engine_params(options.engine, calib_s)
    disp_raw, valid_raw = compute_disparity(left_r, right_r, options.engine, params, calib_s)
    timings["stereo"] = _tick(t0)

    # --- 5. post-filtering ------------------------------------------------- #
    t0 = time.perf_counter()
    disp = disp_raw
    valid = valid_raw
    if options.remove_speckles:
        disp, valid = remove_speckles(disp, valid)
    if options.lr_check:
        disp_r = right_disparity(left_r, right_r, options.engine, params, calib_s)
        consistent = left_right_consistency(disp, disp_r, float(params.get("disp12MaxDiff", 2)))
        valid = valid & consistent
        disp = np.where(valid, disp, np.nan).astype(np.float32)
    disp = np.where(valid, disp, np.nan).astype(np.float32)
    timings["filter"] = _tick(t0)

    # --- 6. depth ---------------------------------------------------------- #
    t0 = time.perf_counter()
    depth = disparity_to_depth(disp, calib_s)
    depth_valid = np.isfinite(depth)
    timings["depth"] = _tick(t0)

    # --- 7. statistics ----------------------------------------------------- #
    stats = depth_stats(depth, depth_valid)
    stats["disparity_valid_ratio"] = float(valid.mean())
    if valid.any():
        stats["disparity_median_px"] = float(np.nanmedian(disp))
        stats["disparity_max_px"] = float(np.nanmax(disp))
    # --- 8. objects ------------------------------------------------------- #
    objects: list[dict[str, Any]] = []
    if options.detect_objects:
        try:
            from .objects import detect_and_measure

            t0 = time.perf_counter()
            objects = detect_and_measure(left_r, depth, depth_valid, bundle)
            timings["detect"] = _tick(t0)
        except ImportError:
            warnings.append("Object detection module not available")
    timings["total"] = round(sum(timings.values()), 2)

    return AnalysisResult(
        calibration=calib_s,
        options=options,
        engine=options.engine,
        params=params,
        bundle_version=bundle.version,
        rectified_left=left_r if options.keep_rectified else None,
        rectified_right=right_r if options.keep_rectified else None,
        disparity_raw=disp_raw,
        disparity=disp,
        valid_mask=depth_valid,
        depth=depth,
        alignment=alignment,
        stats=stats,
        objects=objects,
        warnings=warnings,
        timings_ms=timings,
    )


__all__ = ["AnalysisOptions", "AnalysisResult", "analyze"]
