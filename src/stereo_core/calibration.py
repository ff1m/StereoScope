"""Calibration parsing, scaling and serialisation for Middlebury & KITTI stereo.

Conventions
-----------
Middlebury 2014 `calib.txt`:
    cam0=[f 0 cx; 0 f cy; 0 0 1]   (rectified left camera)
    cam1=[f 0 cx; 0 f cy; 0 0 1]   (rectified right camera)
    doffs     = cx1 - cx0
    baseline  = camera baseline in millimetres
    ndisp     = conservative bound on disparity levels
    Depth: Z = baseline * f / (d + doffs)

KITTI 2015 `calib.txt`:
    P0..P3 = 3x4 projection matrices (rectified)
    f = P0[0,0], cx = P0[0,2], cy = P0[1,2]
    baseline = |P1[0,3]| / P1[0,0]   (metres)
    Depth: Z = baseline * f / d   (equivalent to doffs = 0)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

MIDDLEBURY_TRAINING_SCENES = [
    "Adirondack",
    "Jadeplant",
    "Motorcycle",
    "Piano",
    "Pipes",
    "Playroom",
    "Playtable",
    "Recycle",
    "Shelves",
    "Vintage",
]
MIDDLEBURY_TUNING_SCENES = ["Adirondack", "Jadeplant", "Motorcycle", "Piano", "Pipes"]
MIDDLEBURY_EVAL_SCENES = ["Playroom", "Playtable", "Recycle", "Shelves", "Vintage"]
MIDDLEBURY_ADDITIONAL_SCENES = [
    "Backpack",
    "Bicycle1",
    "Cable",
    "Classroom1",
    "Couch",
    "Flowers",
    "Mask",
    "Shopvac",
    "Sticks",
    "Storage",
    "Sword1",
    "Sword2",
    "Umbrella",
]


@dataclass(frozen=True)
class Calibration:
    """Rectified stereo calibration in metric units (metres, pixels)."""

    f_px: float
    cx_px: float
    cy_px: float
    doffs_px: float
    baseline_m: float
    width: int
    height: int
    ndisp: int = 128
    vmin: float = 0.0
    vmax: float = 0.0
    dyavg: float = 0.0
    dymax: float = 0.0
    dataset: str = "unknown"
    scene: str = "unknown"

    # -- derived ----------------------------------------------------------- #
    def scale(self, factor: float) -> "Calibration":
        """Return calibration rescaled to images resized by `factor`.

        depth invariance holds: Z = B*f'/(d' + doffs') == B*f/(d + doffs)
        with f' = s*f, doffs' = s*doffs, d' = s*d.
        """
        if factor <= 0:
            raise ValueError("scale factor must be positive")
        num_disp_scaled = int(np.ceil(self.ndisp * factor / 16.0)) * 16
        return Calibration(
            f_px=self.f_px * factor,
            cx_px=self.cx_px * factor,
            cy_px=self.cy_px * factor,
            doffs_px=self.doffs_px * factor,
            baseline_m=self.baseline_m,
            width=int(round(self.width * factor)),
            height=int(round(self.height * factor)),
            ndisp=num_disp_scaled,
            vmin=self.vmin * factor,
            vmax=self.vmax * factor,
            dyavg=self.dyavg * factor,
            dymax=self.dymax * factor,
            dataset=self.dataset,
            scene=self.scene,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Calibration":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "Calibration":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


# --------------------------------------------------------------------------- #
# Middlebury parser
# --------------------------------------------------------------------------- #

_MB_MATRIX_RE = re.compile(r"cam([01])\s*=\s*\[([^\]]+)\]")
_MB_KV_RE = re.compile(r"^(\w+)\s*=\s*(.+)$")


def _parse_matrix(text: str) -> np.ndarray:
    rows = [r.strip() for r in text.split(";") if r.strip()]
    return np.array([[float(x) for x in r.split()] for r in rows], dtype=np.float64)


def parse_middlebury_calib(text: str, scene: str = "unknown") -> Calibration:
    cam0 = cam1 = None
    kv: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _MB_MATRIX_RE.match(line)
        if m:
            if m.group(1) == "0":
                cam0 = _parse_matrix(m.group(2))
            else:
                cam1 = _parse_matrix(m.group(2))
            continue
        m = _MB_KV_RE.match(line)
        if m:
            kv[m.group(1)] = m.group(2).split("#")[0].strip()
    if cam0 is None or cam1 is None:
        raise ValueError("Middlebury calib must contain cam0 and cam1 matrices")
    f = float(cam0[0, 0])
    cx0, cy0 = float(cam0[0, 2]), float(cam0[1, 2])
    cx1 = float(cam1[0, 2])
    doffs = float(kv.get("doffs", cx1 - cx0))
    baseline_m = float(kv["baseline"]) / 1000.0  # mm -> m
    return Calibration(
        f_px=f,
        cx_px=cx0,
        cy_px=cy0,
        doffs_px=doffs,
        baseline_m=baseline_m,
        width=int(float(kv.get("width", 0))),
        height=int(float(kv.get("height", 0))),
        ndisp=int(float(kv.get("ndisp", 128))),
        vmin=float(kv.get("vmin", 0.0)),
        vmax=float(kv.get("vmax", 0.0)),
        dyavg=float(kv.get("dyavg", 0.0)),
        dymax=float(kv.get("dymax", 0.0)),
        dataset="middlebury",
        scene=scene,
    )


# --------------------------------------------------------------------------- #
# KITTI parser
# --------------------------------------------------------------------------- #


def parse_kitti_calib(
    text: str, scene: str = "unknown", width: int = 1242, height: int = 375, ndisp: int = 128
) -> Calibration:
    """Parse KITTI calibration.

    Supports both:
    - `calib_cam_to_cam.txt` (KITTI 2015 scene flow): uses the rectified colour
      cameras `P_rect_02` (left) and `P_rect_03` (right); the baseline is the
      difference of their translation columns divided by the focal length.
    - `calib.txt` with `P0..P3` (stereo 2012 convention): uses P0/P1.
    """
    mats: dict[str, np.ndarray] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        key, _, rest = line.partition(":")
        key = key.strip()
        if key.startswith("P_rect_0") or key in ("P0", "P1", "P2", "P3"):
            vals = np.fromstring(rest, sep=" ", dtype=np.float64)
            if vals.size == 12:
                mats[key] = vals.reshape(3, 4)
    if "P_rect_02" in mats and "P_rect_03" in mats:
        left, right = mats["P_rect_02"], mats["P_rect_03"]
    elif "P0" in mats and "P1" in mats:
        left, right = mats["P0"], mats["P1"]
    else:
        raise ValueError("KITTI calib must contain P_rect_02/P_rect_03 or P0/P1")
    f = float(left[0, 0])
    cx = float(left[0, 2])
    cy = float(left[1, 2])
    baseline_m = abs(float(right[0, 3]) - float(left[0, 3])) / f
    return Calibration(
        f_px=f,
        cx_px=cx,
        cy_px=cy,
        doffs_px=0.0,
        baseline_m=baseline_m,
        width=width,
        height=height,
        ndisp=ndisp,
        dataset="kitti",
        scene=scene,
    )


def load_calibration_file(
    path: str | Path, dataset: str | None = None, scene: str | None = None
) -> Calibration:
    """Auto-detect Middlebury vs KITTI calibration files."""
    path = Path(path)
    text = path.read_text()
    scene = scene or path.parent.name
    ds = dataset
    if ds is None:
        ds = "kitti" if "P0:" in text or "P0=" in text else "middlebury"
    if ds == "kitti":
        return parse_kitti_calib(text, scene=scene)
    if ds == "middlebury":
        return parse_middlebury_calib(text, scene=scene)
    raise ValueError(f"Unknown dataset: {ds}")
