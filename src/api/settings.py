"""Runtime settings read from environment variables (with safe defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _find_root() -> Path:
    env = os.environ.get("STEREOSCOPE_ROOT")
    if env:
        return Path(env)
    for parent in Path(__file__).resolve().parents:
        if (parent / "configs").is_dir():
            return parent
    return Path(__file__).resolve().parents[2]


ROOT = _find_root()


@dataclass
class Settings:
    output_dir: Path
    max_file_mb: int
    max_mpix: int
    max_concurrency: int
    job_ttl_seconds: int
    api_key: str | None
    config_dir: Path
    samples_dir: Path
    samples_manifest: Path

    @classmethod
    def from_env(cls) -> "Settings":
        cfg = ROOT / "configs"
        out = os.environ.get("STEREOSCOPE_OUTPUT_DIR", str(ROOT / "outputs"))
        return cls(
            output_dir=Path(out) / "jobs",
            max_file_mb=int(os.environ.get("STEREOSCOPE_MAX_FILE_MB", "15")),
            max_mpix=int(os.environ.get("STEREOSCOPE_MAX_MPIX", "12")),
            max_concurrency=int(os.environ.get("STEREOSCOPE_MAX_CONCURRENCY", "1")),
            job_ttl_seconds=int(os.environ.get("STEREOSCOPE_JOB_TTL_SECONDS", "3600")),
            api_key=os.environ.get("STEREOSCOPE_API_KEY") or None,
            config_dir=cfg,
            samples_dir=ROOT / "samples",
            samples_manifest=cfg / "samples_manifest.json",
        )
