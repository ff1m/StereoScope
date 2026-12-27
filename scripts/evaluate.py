#!/usr/bin/env python
"""Evaluation of the tuned SGBM against the StereoBM baseline.

- Middlebury 2014 evaluation split (5 scenes), half resolution, GT dense.
- KITTI 2015 subset (if downloaded), native resolution, non-occluded GT.
Outputs outputs/evaluation/metrics.csv, summary.json, summary.md and figures.

    python scripts/evaluate.py
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.bundle import PipelineBundle  # noqa: E402
from stereo_core.calibration import MIDDLEBURY_EVAL_SCENES, Calibration  # noqa: E402
from stereo_core.evaluation import evaluate_disparity, load_kitti_gt, load_middlebury_gt  # noqa: E402
from stereo_core.io import read_image  # noqa: E402
from stereo_core.pipeline import AnalysisOptions, analyze  # noqa: E402

OUT = ROOT / "outputs" / "evaluation"
FIG = OUT / "figures"
ENGINES = ["sgbm", "bm"]


def _figures(fig_samples: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for s in fig_samples:
        gt, preds = s["gt"], s["preds"]
        n = len(ENGINES)
        fig, axes = plt.subplots(2, n + 1, figsize=(4 * (n + 1), 6))
        axes = np.atleast_2d(axes)
        vmin, vmax = 0, float(np.nanpercentile(gt, 99)) if np.isfinite(gt).any() else 100
        im = axes[0, 0].imshow(gt, vmin=vmin, vmax=vmax, cmap="viridis")
        axes[0, 0].set_title("Ground truth")
        axes[1, 0].axis("off")
        fig.colorbar(im, ax=axes[0, 0], fraction=0.046)
        for i, eng in enumerate(ENGINES, start=1):
            p = preds[eng]
            im = axes[0, i].imshow(p, vmin=vmin, vmax=vmax, cmap="viridis")
            axes[0, i].set_title(f"{eng.upper()} disparity")
            fig.colorbar(im, ax=axes[0, i], fraction=0.046)
            err = np.abs(p - gt)
            im2 = axes[1, i].imshow(err, vmin=0, vmax=5, cmap="magma")
            axes[1, i].set_title(f"{eng.upper()} |error| (0-5 px)")
            fig.colorbar(im2, ax=axes[1, i], fraction=0.046)
        fig.suptitle(f"{s['dataset']} / {s['scene']}")
        fig.tight_layout()
        fig.savefig(FIG / f"{s['dataset']}_{s['scene']}_comparison.png", dpi=110)
        plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    bundle = PipelineBundle.load()
    scale = bundle.auto_scale("middlebury")
    print(f"Evaluating engines {ENGINES} | bundle v{bundle.version} | Middlebury scale {scale}")

    rows: list[dict] = []
    fig_samples: list[dict] = []

    # ---------------- Middlebury evaluation split ------------------------- #
    for scene in MIDDLEBURY_EVAL_SCENES:
        sdir = ROOT / "data" / "middlebury" / scene
        if not (sdir / "im0.png").exists():
            print(f"  skip {scene} (not downloaded)")
            continue
        calib = Calibration.load_json(
            ROOT / "configs" / "calibration" / f"middlebury_{scene.lower()}.json"
        )
        left = read_image(sdir / "im0.png")
        right = read_image(sdir / "im1.png")
        gt, mask = load_middlebury_gt(sdir, scale)
        preds = {}
        for engine in ENGINES:
            opts = AnalysisOptions(scale=scale, engine=engine, detect_objects=False)
            res = analyze(left, right, calib, opts, bundle)
            metrics = evaluate_disparity(res.disparity, gt, mask)
            metrics["runtime_ms"] = res.timings_ms.get("total", 0.0)
            rows.append({"dataset": "middlebury", "scene": scene, "engine": engine, **metrics})
            preds[engine] = res.disparity
            print(f"  MB {scene:11s} {engine:4s} bad2={metrics['bad2']:5.1f}% "
                  f"bad1={metrics['bad1']:5.1f}% EPE={metrics['epe']:5.2f}px "
                  f"t={metrics['runtime_ms']:.0f}ms cov={metrics['coverage']*100:.0f}%")
        if scene in MIDDLEBURY_EVAL_SCENES[:2]:
            fig_samples.append({"dataset": "middlebury", "scene": scene, "gt": gt, "preds": preds})

    # ---------------- KITTI subset ---------------------------------------- #
    kdir = ROOT / "data" / "kitti" / "training"
    k_scenes = sorted((ROOT / "configs" / "calibration").glob("kitti_*.json"))
    for kp in k_scenes:
        calib = Calibration.load_json(kp)
        sid = calib.scene
        left_p = kdir / "image_2" / f"{sid}_10.png"
        right_p = kdir / "image_3" / f"{sid}_10.png"
        if not (left_p.exists() and right_p.exists()):
            continue
        left = read_image(left_p)
        right = read_image(right_p)
        try:
            gt, mask = load_kitti_gt(kdir, sid, variant="noc")
        except Exception as exc:  # noqa: BLE001
            print(f"  skip KITTI {sid}: {exc}")
            continue
        preds = {}
        for engine in ENGINES:
            opts = AnalysisOptions(scale=1.0, engine=engine, detect_objects=False)
            res = analyze(left, right, calib, opts, bundle)
            metrics = evaluate_disparity(res.disparity, gt, mask)
            metrics["runtime_ms"] = res.timings_ms.get("total", 0.0)
            rows.append({"dataset": "kitti", "scene": sid, "engine": engine, **metrics})
            preds[engine] = res.disparity
            print(f"  KI {sid} {engine:4s} D1-all={metrics['d1_all']:5.1f}% "
                  f"bad2={metrics['bad2']:5.1f}% EPE={metrics['epe']:5.2f}px "
                  f"t={metrics['runtime_ms']:.0f}ms cov={metrics['coverage']*100:.0f}% "
                  f"gt_cov={metrics['coverage']*100:.0f}%")
        if int(sid) == int(k_scenes[0].stem.split("_")[-1]):
            fig_samples.append({"dataset": "kitti", "scene": sid, "gt": gt, "preds": preds})

    if not rows:
        print("No data found - run scripts/download_data.py first.")
        return

    # ---------------- write results --------------------------------------- #
    metrics_path = OUT / "metrics.csv"
    with open(metrics_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def agg(dataset: str, engine: str) -> dict:
        sel = [r for r in rows if r["dataset"] == dataset and r["engine"] == engine]
        if not sel:
            return {}

        def mean(k: str) -> float:
            return round(float(np.mean([r[k] for r in sel])), 4)

        return {
            "scenes": len(sel),
            "bad1": mean("bad1"),
            "bad2": mean("bad2"),
            "epe": mean("epe"),
            "rmse": mean("rmse"),
            "epe_valid": mean("epe_valid"),
            "d1_all": mean("d1_all"),
            "coverage": mean("coverage"),
            "runtime_ms": mean("runtime_ms"),
        }

    summary = {
        "generated": date.today().isoformat(),
        "bundle_version": bundle.version,
        "middlebury_scale": scale,
        "results": {
            ds: {eng: agg(ds, eng) for eng in ENGINES}
            for ds in ("middlebury", "kitti")
            if any(r["dataset"] == ds for r in rows)
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    md = [
        "# Evaluation summary",
        "",
        f"Bundle v{bundle.version} — generated {summary['generated']}",
        "",
    ]
    for ds, engines in summary["results"].items():
        md += [f"## {ds}", "",
               "| Engine | Scenes | bad-1.0 % | bad-2.0 % | EPE px | RMSE px "
               "| D1-all % | Coverage | Runtime ms |",
               "|---|---|---|---|---|---|---|---|---|"]
        for eng, m in engines.items():
            md.append(f"| {eng.upper()} | {m['scenes']} | {m['bad1']:.2f} | {m['bad2']:.2f} | "
                      f"{m['epe']:.2f} | {m['rmse']:.2f} | {m['d1_all']:.2f} | "
                      f"{m['coverage'] * 100:.1f} % | {m['runtime_ms']:.0f} |")
        md.append("")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md))

    if fig_samples:
        _figures(fig_samples)
        print(f"Figures written to {FIG}")


if __name__ == "__main__":
    main()
