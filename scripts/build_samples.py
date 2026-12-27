#!/usr/bin/env python
"""Build the bundled sample gallery (samples/ + configs/samples_manifest.json).

Takes 3 Middlebury scenes (half resolution, JPEG q92) and 2 KITTI scenes (native
resolution, PNG) with their calibration files, and writes thumbnails + manifest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.calibration import Calibration  # noqa: E402
from stereo_core.io import read_image  # noqa: E402

SAMPLES = ROOT / "samples"
MB_SCENES = [
    ("Adirondack", "Adirondack (Middlebury 2014)"),
    ("Playroom", "Playroom (Middlebury 2014)"),
    ("Piano", "Piano (Middlebury 2014)"),
]
KITTI_SCENES = ["000000", "000008"]
MB_SCALE = 0.5


def _thumbnail(img_bgr, path: Path, width: int = 420) -> None:
    h, w = img_bgr.shape[:2]
    th = int(round(h * width / w))
    thumb = cv2.resize(img_bgr, (width, th), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    (SAMPLES / "calib").mkdir(parents=True, exist_ok=True)
    entries = []

    for scene, title in MB_SCENES:
        sdir = ROOT / "data" / "middlebury" / scene
        if not (sdir / "im0.png").exists():
            print(f"skip Middlebury {scene} (not downloaded)")
            continue
        calib = Calibration.load_json(
            ROOT / "configs" / "calibration" / f"middlebury_{scene.lower()}.json"
        ).scale(MB_SCALE)
        size = (calib.width, calib.height)
        left = cv2.resize(read_image(sdir / "im0.png"), size, interpolation=cv2.INTER_AREA)
        right = cv2.resize(read_image(sdir / "im1.png"), size, interpolation=cv2.INTER_AREA)
        sid = f"middlebury-{scene.lower()}"
        out = SAMPLES / "pairs" / sid
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "left.jpg"), left, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / "right.jpg"), right, [cv2.IMWRITE_JPEG_QUALITY, 92])
        calib.save_json(SAMPLES / "calib" / f"{sid}.json")
        _thumbnail(left, out / "thumb.jpg")
        entries.append({
            "id": sid, "title": title, "dataset": "middlebury", "scene": scene,
            "description": (
                f"Indoor tabletop scene, {calib.width}x{calib.height} (half resolution), "
                f"baseline {calib.baseline_m * 1000:.0f} mm"
            ),
            "width": calib.width, "height": calib.height,
            "thumbnail": f"pairs/{sid}/thumb.jpg", "left": f"pairs/{sid}/left.jpg",
            "right": f"pairs/{sid}/right.jpg", "calib": f"calib/{sid}.json",
        })

    for sid in KITTI_SCENES:
        kdir = ROOT / "data" / "kitti" / "training"
        lp, rp = kdir / "image_2" / f"{sid}_10.png", kdir / "image_3" / f"{sid}_10.png"
        cp = ROOT / "configs" / "calibration" / f"kitti_{sid}.json"
        if not (lp.exists() and rp.exists() and cp.exists()):
            print(f"skip KITTI {sid} (not downloaded)")
            continue
        calib = Calibration.load_json(cp)
        left = read_image(lp)
        right = read_image(rp)
        out_id = f"kitti-{sid}"
        out = SAMPLES / "pairs" / out_id
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "left.png"), left)
        cv2.imwrite(str(out / "right.png"), right)
        calib.save_json(SAMPLES / "calib" / f"{out_id}.json")
        _thumbnail(left, out / "thumb.jpg")
        entries.append({
            "id": out_id, "title": f"KITTI 2015 scene {sid}", "dataset": "kitti", "scene": sid,
            "description": (
                f"Outdoor driving scene, {calib.width}x{calib.height}, "
                f"baseline {calib.baseline_m * 1000:.0f} mm"
            ),
            "width": calib.width, "height": calib.height,
            "thumbnail": f"pairs/{out_id}/thumb.jpg", "left": f"pairs/{out_id}/left.png",
            "right": f"pairs/{out_id}/right.png", "calib": f"calib/{out_id}.json",
        })

    manifest = {"samples": entries}
    (ROOT / "configs" / "samples_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(entries)} samples, manifest configs/samples_manifest.json")


if __name__ == "__main__":
    main()
