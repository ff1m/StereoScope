#!/usr/bin/env python
"""Complete data analysis of the Middlebury 2014 and KITTI 2015 stereo subsets.

Produces CSV tables, a summary markdown and figures under outputs/analysis/.
    python scripts/analyze_data.py
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.calibration import (  # noqa: E402
    MIDDLEBURY_TRAINING_SCENES,
    Calibration,
)
from stereo_core.io import read_image, read_kitti_disparity, read_pfm  # noqa: E402

OUT = ROOT / "outputs" / "analysis"
FIG = OUT / "figures"


def _save_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _low_texture_fraction(gray: np.ndarray, thresh: float = 1.5) -> float:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return float((mag < thresh).mean())


def analyze_middlebury(fig, rows_calib: list, rows_stats: list, hist_data: dict) -> None:
    for scene in MIDDLEBURY_TRAINING_SCENES:
        sdir = ROOT / "data" / "middlebury" / scene
        if not (sdir / "disp0.pfm").exists():
            continue
        calib = Calibration.load_json(
            ROOT / "configs" / "calibration" / f"middlebury_{scene.lower()}.json"
        )
        rows_calib.append(
            {
                "scene": scene,
                "width": calib.width,
                "height": calib.height,
                "f_px": round(calib.f_px, 2),
                "cx_px": round(calib.cx_px, 2),
                "cy_px": round(calib.cy_px, 2),
                "doffs_px": round(calib.doffs_px, 2),
                "baseline_mm": round(calib.baseline_m * 1000, 2),
                "ndisp": calib.ndisp,
                "ndisp_halfres": int(np.ceil(calib.ndisp * 0.5 / 16) * 16),
                "vmin": calib.vmin,
                "vmax": calib.vmax,
                "dyavg": calib.dyavg,
                "dymax": calib.dymax,
                "z_min_m": round(calib.baseline_m * calib.f_px / (calib.vmax + calib.doffs_px), 3)
                if calib.vmax
                else None,
                "z_max_m": round(calib.baseline_m * calib.f_px / (calib.vmin + calib.doffs_px), 3)
                if calib.vmin
                else None,
            }
        )
        disp = read_pfm(sdir / "disp0.pfm")
        count = read_image(sdir / "disp0-n.pgm", grayscale=True)
        img = read_image(sdir / "im0.png", grayscale=True)
        valid = np.isfinite(disp) & (disp > 0.5)
        dvals = disp[valid]
        n_vals, n_counts = np.unique(count, return_counts=True)
        depth = calib.baseline_m * calib.f_px / (dvals + calib.doffs_px)
        rows_stats.append(
            {
                "scene": scene,
                "disp_valid_frac": round(float(valid.mean()), 4),
                "disp_min": round(float(dvals.min()), 2),
                "disp_p01": round(float(np.percentile(dvals, 1)), 2),
                "disp_median": round(float(np.median(dvals)), 2),
                "disp_p99": round(float(np.percentile(dvals, 99)), 2),
                "disp_max": round(float(dvals.max()), 2),
                "depth_p01_m": round(float(np.percentile(depth, 1)), 3),
                "depth_median_m": round(float(np.median(depth)), 3),
                "depth_p99_m": round(float(np.percentile(depth, 99)), 3),
                "gt_samples_p50": int(np.median(count)),
                "gt_samples_zero_frac": round(float((count == 0).mean()), 4),
                "low_texture_frac": round(_low_texture_fraction(img), 4),
            }
        )
        hist_data["middlebury"][scene] = np.histogram(dvals, bins=60, range=(0, 600))[0]

    # figure: disparity p99 vs ndisp (half-res bound)
    if rows_calib and rows_stats:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        names = [r["scene"] for r in rows_stats]
        p99 = [r["disp_p99"] for r in rows_stats]
        nd = [r["ndisp_halfres"] for r in rows_calib]
        x = np.arange(len(names))
        ax.bar(x - 0.2, p99, width=0.4, label="GT p99 disparity (full res)")
        ax.bar(x + 0.2, nd, width=0.4, label="calib ndisp (half-res bound)")
        ax.set_xticks(x, names, rotation=40, ha="right")
        ax.set_ylabel("pixels")
        ax.set_title("Middlebury 2014: GT disparity range vs calibration bound")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG / "middlebury_disparity_range.png", dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        for scene in names[:5]:
            ax.plot(hist_data["middlebury"][scene], label=scene)
        ax.set_title("Disparity histograms (first 5 scenes, GT full res)")
        ax.set_xlabel("bin (10 px each)")
        ax.set_ylabel("pixels")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "middlebury_disparity_hist.png", dpi=120)
        plt.close(fig)


def analyze_kitti(fig, rows_stats: list) -> None:
    kdir = ROOT / "data" / "kitti" / "training"
    if not (kdir / "image_2").exists():
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = None
    for calib_path in sorted((ROOT / "configs" / "calibration").glob("kitti_*.json")):
        calib = Calibration.load_json(calib_path)
        sid = calib.scene
        occ_p = kdir / "disp_occ_0" / f"{sid}_10.png"
        noc_p = kdir / "disp_noc_0" / f"{sid}_10.png"
        img_p = kdir / "image_2" / f"{sid}_10.png"
        if not (occ_p.exists() and noc_p.exists() and img_p.exists()):
            continue
        occ = read_kitti_disparity(occ_p)
        noc = read_kitti_disparity(noc_p)
        img = read_image(img_p, grayscale=True)
        m_occ = np.isfinite(occ) & (occ > 0)
        m_noc = np.isfinite(noc) & (noc > 0)
        vals = noc[m_noc]
        depth = calib.baseline_m * calib.f_px / vals
        rows_stats.append(
            {
                "scene": sid,
                "gt_occ_valid_frac": round(float(m_occ.mean()), 4),
                "gt_noc_valid_frac": round(float(m_noc.mean()), 4),
                "disp_noc_p50": round(float(np.median(vals)), 2),
                "disp_noc_p99": round(float(np.percentile(vals, 99)), 2),
                "disp_noc_max": round(float(vals.max()), 2),
                "depth_p01_m": round(float(np.percentile(depth, 1)), 2),
                "depth_median_m": round(float(np.median(depth)), 2),
                "depth_p99_m": round(float(np.percentile(depth, 99)), 2),
                "low_texture_frac": round(_low_texture_fraction(img), 4),
            }
        )
        if hist is None:
            hist = np.zeros(120)
        h, _ = np.histogram(vals, bins=120, range=(0, 120))
        hist += h

    if hist is not None:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.bar(np.arange(120), hist, width=1.0)
        ax.set_title("KITTI 2015: non-occluded GT disparity histogram (all scenes)")
        ax.set_xlabel("disparity (px)")
        ax.set_ylabel("pixels")
        fig.tight_layout()
        fig.savefig(FIG / "kitti_disparity_hist.png", dpi=120)
        plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows_calib: list[dict] = []
    rows_mb: list[dict] = []
    rows_ki: list[dict] = []
    hist_data: dict[str, dict] = {"middlebury": {}}

    analyze_middlebury(plt, rows_calib, rows_mb, hist_data)
    analyze_kitti(plt, rows_ki)

    _save_rows(OUT / "middlebury_calibration.csv", rows_calib)
    _save_rows(OUT / "middlebury_stats.csv", rows_mb)
    _save_rows(OUT / "kitti_stats.csv", rows_ki)

    summary = {
        "generated": date.today().isoformat(),
        "middlebury": {
            "scenes": len(rows_mb),
            "total_pixels_MP": round(sum(r["width"] * r["height"] for r in rows_calib) / 1e6, 2),
            "baseline_mm_range": [
                min(r["baseline_mm"] for r in rows_calib) if rows_calib else None,
                max(r["baseline_mm"] for r in rows_calib) if rows_calib else None,
            ],
            "ndisp_halfres_range": [
                min(r["ndisp_halfres"] for r in rows_calib) if rows_calib else None,
                max(r["ndisp_halfres"] for r in rows_calib) if rows_calib else None,
            ],
            "gt_valid_frac_mean": round(float(np.mean([r["disp_valid_frac"] for r in rows_mb])), 4)
            if rows_mb
            else None,
            "low_texture_frac_mean": round(
                float(np.mean([r["low_texture_frac"] for r in rows_mb])), 4
            )
            if rows_mb
            else None,
        },
        "kitti": {
            "scenes": len(rows_ki),
            "gt_noc_valid_frac_mean": round(
                float(np.mean([r["gt_noc_valid_frac"] for r in rows_ki])), 4
            )
            if rows_ki
            else None,
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["# Data analysis summary", "", f"Generated {summary['generated']}", "", "```json"]
    lines.append(json.dumps(summary, indent=2))
    lines.append("```")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
