"""Job store: per-analysis output directories, artifact registry, TTL cleanup."""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")

# Artifact names that may be served to clients (allowlist, prevents path traversal)
DOWNLOADABLE_ARTIFACTS = {
    "rectified_left.png",
    "rectified_right.png",
    "disparity_raw.png",
    "disparity_filtered.png",
    "depth_colormap.png",
    "depth_16bit.png",
    "pointcloud.ply",
    "viewer_points.json",
    "result.json",
    "objects.csv",
}
INTERNAL_ARTIFACTS = {"depth.npy", "valid_mask.npy"}


class JobStore:
    def __init__(self, root: Path, ttl_seconds: int = 3600) -> None:
        self.root = Path(root)
        self.ttl_seconds = ttl_seconds
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self) -> str:
        self.sweep()
        job_id = uuid.uuid4().hex
        (self.root / job_id).mkdir(parents=True, exist_ok=False)
        return job_id

    def sweep(self) -> int:
        """Remove job directories older than the TTL. Returns number removed."""
        if not self.root.exists():
            return 0
        now = time.time()
        removed = 0
        for child in self.root.iterdir():
            if not child.is_dir():
                continue
            try:
                age = now - child.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > self.ttl_seconds:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        return removed

    def _job_dir(self, job_id: str) -> Path:
        if not JOB_ID_RE.match(job_id or ""):
            raise FileNotFoundError(job_id)
        d = self.root / job_id
        if not d.is_dir():
            raise FileNotFoundError(job_id)
        return d

    def exists(self, job_id: str) -> bool:
        try:
            self._job_dir(job_id)
            return True
        except FileNotFoundError:
            return False

    def dir(self, job_id: str) -> Path:
        return self._job_dir(job_id)

    def path(self, job_id: str, name: str) -> Path:
        d = self._job_dir(job_id)
        safe_name = Path(name).name
        return d / safe_name

    def write_json(self, job_id: str, name: str, obj: Any) -> Path:
        p = self.path(job_id, name)
        p.write_text(json.dumps(obj, indent=2, default=_json_default))
        return p

    def read_result(self, job_id: str) -> dict:
        p = self.path(job_id, "result.json")
        if not p.exists():
            raise FileNotFoundError(job_id)
        return json.loads(p.read_text())

    def artifact_path(self, job_id: str, name: str) -> Path:
        if name not in DOWNLOADABLE_ARTIFACTS:
            raise FileNotFoundError(name)
        p = self.path(job_id, name)
        if not p.exists():
            raise FileNotFoundError(name)
        return p


def _json_default(obj: Any):
    try:
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return None if not np.isfinite(obj) else float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    raise TypeError(f"Not JSON serialisable: {type(obj)}")
