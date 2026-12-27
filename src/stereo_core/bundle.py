"""Saved pipeline bundle: preprocessing config + tuned stereo parameters.

This is StereoScope's equivalent of a "saved model": there are no trained weights
for classical stereo, so the reproducible artefact is the configuration bundle
(calibration files + tuned hyper-parameters + preprocessing settings), echoed in
every analysis result.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .calibration import Calibration
from .stereo import effective_params


def _default_config_dir() -> Path:
    env = os.environ.get("STEREOSCOPE_CONFIG_DIR")
    if env:
        return Path(env)
    for parent in Path(__file__).resolve().parents:
        if (parent / "configs").is_dir():
            return parent / "configs"
    return Path(__file__).resolve().parents[2] / "configs"


DEFAULT_CONFIG_DIR = _default_config_dir()


@dataclass
class PipelineBundle:
    version: str = "0.1.0"
    preprocessing: dict[str, Any] = field(default_factory=dict)
    stereo_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    models: dict[str, Any] = field(default_factory=dict)
    config_dir: Path = DEFAULT_CONFIG_DIR

    @classmethod
    def load(cls, config_dir: str | Path | None = None) -> "PipelineBundle":
        cdir = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
        with open(cdir / "preprocessing.yaml") as fh:
            pre = yaml.safe_load(fh) or {}
        params: dict[str, dict[str, Any]] = {}
        for engine, fname in (("sgbm", "sgbm_tuned.json"), ("bm", "bm_baseline.json")):
            fpath = cdir / "stereo" / fname
            if fpath.exists():
                with open(fpath) as fh:
                    params[engine] = json.load(fh).get("params", {})
        models: dict[str, Any] = {}
        mpath = cdir / "models.json"
        if mpath.exists():
            with open(mpath) as fh:
                models = json.load(fh)
        return cls(
            version=str(pre.get("version", "0.1.0")),
            preprocessing=pre,
            stereo_params=params,
            models=models,
            config_dir=cdir,
        )

    def auto_scale(self, dataset: str) -> float:
        """Operating scale for a dataset. Unknown/custom uploads default to 1.0."""
        res = self.preprocessing.get("resolution", {}) or {}
        if dataset in res:
            return float(res[dataset])
        if dataset in ("middlebury", "kitti"):
            return float(res.get("default", 0.5))
        return 1.0

    def engine_params(self, engine: str, calib: Calibration | None = None) -> dict[str, Any]:
        engine = engine.lower()
        if engine not in self.stereo_params:
            raise ValueError(f"No parameters in bundle for engine: {engine}")
        return effective_params(self.stereo_params[engine], calib)

    def model_path(self, key: str = "yolo") -> Path:
        entry = (self.models or {}).get(key, {})
        rel = entry.get("path", f"models/{key}.onnx")
        return self.config_dir.parent / rel
