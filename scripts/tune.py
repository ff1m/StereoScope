#!/usr/bin/env python
"""Staged hyper-parameter search of StereoSGBM on the Middlebury tuning split.

Protocol: the 5 tuning scenes are evaluated at half
resolution; a coordinate search over SGBM parameters is run for two passes and the
best configuration (bad-2.0 primary, EPE secondary, runtime tertiary) is written to
configs/stereo/sgbm_tuned.json.

    python scripts/tune.py [--passes 2] [--scale 0.5]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.bundle import PipelineBundle  # noqa: E402
from stereo_core.calibration import MIDDLEBURY_TUNING_SCENES, Calibration  # noqa: E402
from stereo_core.evaluation import evaluate_disparity, load_middlebury_gt  # noqa: E402
from stereo_core.io import read_image  # noqa: E402
from stereo_core.pipeline import AnalysisOptions, analyze  # noqa: E402

OUT = ROOT / "outputs" / "tuning"


def load_scene(scene: str, scale: float) -> dict:
    sdir = ROOT / "data" / "middlebury" / scene
    calib = Calibration.load_json(
        ROOT / "configs" / "calibration" / f"middlebury_{scene.lower()}.json"
    )
    left = read_image(sdir / "im0.png")
    right = read_image(sdir / "im1.png")
    gt, mask = load_middlebury_gt(sdir, scale)
    return {"scene": scene, "left": left, "right": right, "calib": calib, "gt": gt, "mask": mask}


def evaluate_params(
    scenes: list[dict], params: dict, pre: dict, scale: float, remove_speckles: bool
) -> dict:
    bundle = PipelineBundle(
        version="tune",
        preprocessing=pre,
        stereo_params={"sgbm": dict(params)},
        config_dir=ROOT / "configs",
    )
    opts = AnalysisOptions(
        scale=scale, engine="sgbm", detect_objects=False, remove_speckles=remove_speckles
    )
    rows = []
    for sc in scenes:
        res = analyze(sc["left"], sc["right"], sc["calib"], opts, bundle)
        m = evaluate_disparity(res.disparity, sc["gt"], sc["mask"])
        m["runtime_ms"] = res.timings_ms.get("total", 0.0)
        rows.append(m)
    return {
        "bad1": float(np.mean([r["bad1"] for r in rows])),
        "bad2": float(np.mean([r["bad2"] for r in rows])),
        "epe": float(np.mean([r["epe"] for r in rows])),
        "rmse": float(np.mean([r["rmse"] for r in rows])),
        "coverage": float(np.mean([r["coverage"] for r in rows])),
        "runtime_ms": float(np.mean([r["runtime_ms"] for r in rows])),
    }


def score(m: dict) -> tuple[float, float, float]:
    return (m["bad2"], m["epe"], m["runtime_ms"])


def apply_param(params: dict, key: str, value) -> dict:
    p = dict(params)
    if key == "P1P2":
        bs = int(p.get("blockSize", 5))
        mult = float(value)
        p["P1"] = int(round(mult * 8 * bs * bs))
        p["P2"] = int(round(mult * 32 * bs * bs))
    elif key == "remove_speckles":
        p["_remove_speckles"] = bool(value)
    else:
        p[key] = value
    return p


STAGES: list[tuple[str, list]] = [
    ("blockSize", [3, 5, 7, 9, 11]),
    ("mode", ["MODE_SGBM", "MODE_SGBM_3WAY", "MODE_HH"]),
    ("uniquenessRatio", [0, 2, 5, 10, 15]),
    ("P1P2", [0.5, 1.0, 2.0, 4.0]),
    ("preFilterCap", [31, 63, 95]),
    ("disp12MaxDiff", [0, 1, 2]),
    ("speckleWindowSize", [0, 50, 100, 200]),
    ("speckleRange", [1, 2]),
    ("remove_speckles", [True, False]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--scenes", default=",".join(MIDDLEBURY_TUNING_SCENES))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    bundle = PipelineBundle.load()
    pre = dict(bundle.preprocessing)
    scenes = [load_scene(s.strip(), args.scale) for s in args.scenes.split(",") if s.strip()]
    print(f"Tuning on {len(scenes)} scenes at scale {args.scale}: {[s['scene'] for s in scenes]}")

    base = dict(bundle.stereo_params.get("sgbm", {}))
    base["numDisparities"] = "auto"
    tuned_meta = json.loads((ROOT / "configs" / "stereo" / "sgbm_tuned.json").read_text())
    base["_remove_speckles"] = bool(
        (tuned_meta.get("tuned_on") or {}).get("remove_speckles", True)
    )
    best_params = dict(base)
    best_metrics = evaluate_params(scenes, best_params, pre, args.scale, True)
    print(f"start: bad2={best_metrics['bad2']:.2f} bad1={best_metrics['bad1']:.2f} "
          f"epe={best_metrics['epe']:.2f} t={best_metrics['runtime_ms']:.0f}ms")
    runs_path = OUT / "runs.jsonl"
    runs_path.write_text("")
    best_score = score(best_metrics)
    t_start = time.time()

    for pass_idx in range(1, args.passes + 1):
        for key, values in STAGES:
            for value in values:
                cand = apply_param(best_params, key, value)
                remove_speckles = cand.pop("_remove_speckles", True)
                metrics = evaluate_params(scenes, cand, pre, args.scale, remove_speckles)
                cand["_remove_speckles"] = remove_speckles
                s = score(metrics)
                with open(runs_path, "a") as fh:
                    fh.write(json.dumps({"pass": pass_idx, "param": key, "value": value,
                                         "score": s, **metrics}) + "\n")
                improved = s < best_score
                print(f"  p{pass_idx} {key}={value!r}: bad2={metrics['bad2']:.2f} "
                      f"epe={metrics['epe']:.2f} t={metrics['runtime_ms']:.0f}ms"
                      + ("  <-- best" if improved else ""))
                if improved:
                    best_score = s
                    best_metrics = metrics
                    best_params = cand
    duration = time.time() - t_start

    resolved = {k: v for k, v in best_params.items() if k != "_remove_speckles"}
    # resolve P1/P2 explicitly for the saved bundle
    bs = int(resolved.get("blockSize", 5))
    if resolved.get("P1") is None:
        resolved["P1"] = 8 * bs * bs
    if resolved.get("P2") is None:
        resolved["P2"] = 32 * bs * bs
    p1 = int(resolved["P1"])
    mult = round(p1 / (8 * bs * bs), 2)
    saved = {
        "engine": "sgbm",
        "status": "tuned",
        "version": bundle.version,
        "tuned_on": {
            "split": "middlebury-tuning",
            "scenes": [s["scene"] for s in scenes],
            "scale": args.scale,
            "passes": args.passes,
            "duration_s": round(duration, 1),
            "p1p2_multiplier": mult,
            "remove_speckles": bool(best_params.get("_remove_speckles", True)),
        },
        "tuning_metrics": {k: round(v, 4) for k, v in best_metrics.items()},
        "params": resolved,
    }
    with open(ROOT / "configs" / "stereo" / "sgbm_tuned.json", "w") as fh:
        json.dump(saved, fh, indent=2)
    print("Best config written to configs/stereo/sgbm_tuned.json")
    print(json.dumps(saved["tuning_metrics"], indent=2))
    print(json.dumps(saved["params"], indent=2))


if __name__ == "__main__":
    main()
