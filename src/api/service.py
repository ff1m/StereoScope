"""Analysis service: runs the core pipeline and materialises job artifacts."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from typing import Any

import cv2
import numpy as np

from stereo_core.bundle import PipelineBundle
from stereo_core.calibration import Calibration
from stereo_core.depth import pointcloud_arrays, write_ply
from stereo_core.io import read_image
from stereo_core.pipeline import AnalysisOptions, AnalysisResult, analyze

from .jobs import JobStore
from .schemas import AnalysisResultOut, AnalyzeOptions, Sample
from .settings import Settings

INVALID_COLOR = (40, 40, 40)


def _colormap_8bit(values: np.ndarray, vmin: float, vmax: float, cmap: int) -> np.ndarray:
    """Map float values (NaN = invalid) to a BGR colour image."""
    h, w = values.shape
    valid = np.isfinite(values)
    if vmax <= vmin:
        vmax = vmin + 1.0
    norm = np.clip((np.nan_to_num(values, nan=vmin) - vmin) / (vmax - vmin), 0, 1)
    grey = (norm * 255).astype(np.uint8)
    color = cv2.applyColorMap(grey, cmap)
    color[~valid] = INVALID_COLOR
    return color.reshape(h, w, 3)


class AnalysisService:
    def __init__(
        self, settings: Settings, store: JobStore, bundle: PipelineBundle | None = None
    ) -> None:
        self.settings = settings
        self.store = store
        self.bundle = bundle or PipelineBundle.load(settings.config_dir)

    # ------------------------------------------------------------------ #
    # Samples
    # ------------------------------------------------------------------ #
    def list_samples(self) -> list[Sample]:
        if not self.settings.samples_manifest.exists():
            return []
        data = json.loads(self.settings.samples_manifest.read_text())
        return [Sample(**s) for s in data.get("samples", [])]

    def get_sample(self, sample_id: str) -> Sample | None:
        for s in self.list_samples():
            if s.id == sample_id:
                return s
        return None

    # ------------------------------------------------------------------ #
    # Analysis
    # ------------------------------------------------------------------ #
    def analyze_pair(
        self,
        left: np.ndarray,
        right: np.ndarray,
        calib: Calibration,
        options: AnalyzeOptions,
        *,
        metric: bool = True,
        sample_id: str | None = None,
        forced_scale: float | None = None,
        extra_warnings: list[str] | None = None,
    ) -> AnalysisResultOut:
        if left.shape[:2] != right.shape[:2]:
            raise ValueError(f"Left/right dimensions differ: {left.shape[:2]} vs {right.shape[:2]}")

        scale = options.scale if options.scale is not None else forced_scale
        core_opts = AnalysisOptions(
            scale=scale,
            engine=options.engine,
            detect_objects=options.detect_objects,
        )
        res = analyze(left, right, calib, core_opts, self.bundle)
        warnings = list(extra_warnings or []) + list(res.warnings)
        if not metric:
            warnings.insert(
                0,
                "No calibration provided: depth values are relative (arbitrary units), not metres.",
            )

        job_id = self.store.create()
        artifacts = self._write_artifacts(job_id, res, metric)
        payload = self._build_result(
            job_id, res, options, metric, sample_id, warnings, artifacts
        )
        self.store.write_json(job_id, "result.json", payload)
        return AnalysisResultOut(**payload)

    def analyze_sample(self, sample_id: str, options: AnalyzeOptions) -> AnalysisResultOut | None:
        s = self.get_sample(sample_id)
        if s is None:
            return None
        if not (s.left and s.right and s.calib):
            raise FileNotFoundError("Sample files missing from manifest")
        left = read_image(self.settings.samples_dir / s.left)
        right = read_image(self.settings.samples_dir / s.right)
        calib = Calibration.load_json(self.settings.samples_dir / s.calib)
        return self.analyze_pair(
            left,
            right,
            calib,
            options,
            metric=True,
            sample_id=s.id,
            forced_scale=1.0,  # sample images are already stored at their operating resolution
        )

    def measure(self, job_id: str, box: list[int]) -> dict[str, Any]:
        depth_path = self.store.path(job_id, "depth.npy")
        if not depth_path.exists():
            raise FileNotFoundError(job_id)
        depth = np.load(depth_path)
        from stereo_core.objects import measure_box

        out = measure_box(depth, box)
        out["job_id"] = job_id
        return out

    # ------------------------------------------------------------------ #
    # Artifact writing
    # ------------------------------------------------------------------ #
    def _write_artifacts(self, job_id: str, res: AnalysisResult, metric: bool) -> dict[str, str]:
        d = self.store.dir(job_id)
        calib = res.calibration
        w, h = calib.width, calib.height

        # rectified images
        if res.rectified_left is not None:
            cv2.imwrite(str(d / "rectified_left.png"), res.rectified_left)
            cv2.imwrite(str(d / "rectified_right.png"), res.rectified_right)

        # disparity visualisations (same scale for raw and filtered)
        if calib.vmax > 0:
            disp_vmax = calib.vmax
        elif np.isfinite(res.disparity_raw).any():
            disp_vmax = float(np.nanpercentile(res.disparity_raw, 99))
        else:
            disp_vmax = 128.0
        disp_vmin = calib.vmin if calib.vmax > 0 else 0.0
        raw_vis = _colormap_8bit(res.disparity_raw, disp_vmin, disp_vmax, cv2.COLORMAP_TURBO)
        flt_vis = _colormap_8bit(res.disparity, disp_vmin, disp_vmax, cv2.COLORMAP_TURBO)
        cv2.imwrite(str(d / "disparity_raw.png"), raw_vis)
        cv2.imwrite(str(d / "disparity_filtered.png"), flt_vis)

        # depth: colormap + 16-bit millimetres (0 = invalid) + npy for /measure
        depth = res.depth
        valid = np.isfinite(depth)
        if valid.any():
            dmin, dmax = np.percentile(depth[valid], [2, 98])
        else:
            dmin, dmax = 0.0, 1.0
        if metric:
            cmap = cv2.COLORMAP_VIRIDIS
            dvis = _colormap_8bit(depth, float(dmin), float(dmax), cmap)
        else:
            dvis = _colormap_8bit(depth, float(dmin), float(dmax), cv2.COLORMAP_VIRIDIS)
        cv2.imwrite(str(d / "depth_colormap.png"), dvis)
        mm = np.zeros((h, w), dtype=np.uint16)
        if valid.any():
            mm[valid] = np.clip(np.round(depth[valid] * 1000.0), 1, 65535).astype(np.uint16)
        cv2.imwrite(str(d / "depth_16bit.png"), mm)
        np.save(d / "depth.npy", depth.astype(np.float32))

        # point cloud (export <= 150k points, viewer <= 30k points)
        colors = res.rectified_left if res.rectified_left is not None else None
        pts, cols = pointcloud_arrays(depth, calib, colors, max_points=150_000)
        write_ply(d / "pointcloud.ply", pts, cols)
        vp, vc = pointcloud_arrays(depth, calib, colors, max_points=30_000)
        viewer = {
            "points": np.round(vp, 2).tolist(),
            "colors": vc.tolist() if vc is not None else None,
            "depth_range_m": [float(dmin), float(dmax)] if metric else None,
        }
        (d / "viewer_points.json").write_text(json.dumps(viewer))

        # objects csv
        with open(d / "objects.csv", "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["id", "label", "source", "confidence", "x0", "y0", "x1", "y1",
                             "distance_m", "iqr_m", "valid_ratio"])
            for o in res.objects:
                b = o.get("box", [0, 0, 0, 0])
                writer.writerow([o.get("id"), o.get("label"), o.get("source"), o.get("confidence"),
                                 b[0], b[1], b[2], b[3], o.get("distance_m"), o.get("iqr_m"),
                                 o.get("valid_ratio")])

        names = ["rectified_left.png", "rectified_right.png", "disparity_raw.png",
                 "disparity_filtered.png", "depth_colormap.png", "depth_16bit.png",
                 "pointcloud.ply", "viewer_points.json", "result.json", "objects.csv"]
        return {n.split(".")[0]: f"/api/v1/jobs/{job_id}/artifacts/{n}" for n in names}

    def _build_result(
        self,
        job_id: str,
        res: AnalysisResult,
        options: AnalyzeOptions,
        metric: bool,
        sample_id: str | None,
        warnings: list[str],
        artifacts: dict[str, str],
    ) -> dict[str, Any]:
        calib_dict = asdict(res.calibration)
        calib_out = {
            k: calib_dict[k]
            for k in ("f_px", "cx_px", "cy_px", "doffs_px", "baseline_m", "width", "height",
                      "dataset", "scene", "ndisp")
        }
        alignment = res.alignment
        return {
            "job_id": job_id,
            "sample_id": sample_id,
            "bundle_version": res.bundle_version,
            "metric": metric,
            "calibration": calib_out,
            "options": options.model_dump(),
            "alignment": {
                "dy_median_px": alignment.get("dy_median_px", 0.0),
                "dy_max_px": alignment.get("dy_max_px", 0.0),
                "dy_p95_px": alignment.get("dy_p95_px"),
                "dx_median_px": alignment.get("dx_median_px"),
                "tiles": alignment.get("tiles"),
                "tolerance_px": alignment.get("tolerance_px", 1.0),
                "ok": bool(alignment.get("ok", True)),
            },
            "objects": res.objects,
            "stats": res.stats,
            "timings_ms": res.timings_ms,
            "warnings": warnings,
            "artifacts": artifacts,
        }
