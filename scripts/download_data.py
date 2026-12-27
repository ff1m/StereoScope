#!/usr/bin/env python
"""Download StereoScope datasets.

Middlebury 2014 stereo: per-file download (much smaller than the ~100 MB scene zips).
    python scripts/download_data.py --dataset middlebury --scenes tuning
    python scripts/download_data.py --dataset middlebury --scenes all-training

KITTI 2015 stereo: downloads the 1.68 GB official scene-flow archive and extracts
only the requested scenes (image_0, image_1, image_2, disp_0, calib.txt).
    python scripts/download_data.py --dataset kitti --kitti-scenes 0,1,2,3,4

Every scene's parsed calibration is written to configs/calibration/<dataset>_<scene>.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.calibration import (  # noqa: E402
    MIDDLEBURY_ADDITIONAL_SCENES,
    MIDDLEBURY_EVAL_SCENES,
    MIDDLEBURY_TRAINING_SCENES,
    MIDDLEBURY_TUNING_SCENES,
    parse_kitti_calib,
    parse_middlebury_calib,
)

MB_BASE = "https://vision.middlebury.edu/stereo/data/scenes2014/datasets"
# Required for the app + evaluation. disp1/disp0-sd/disp0-n-extras are optional (--full).
MB_FILES = ["im0.png", "im1.png", "disp0.pfm", "disp0-n.pgm", "calib.txt"]
MB_FILES_FULL = MB_FILES + ["disp1.pfm", "disp0-sd.pfm"]

KITTI_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_scene_flow.zip"
KITTI_CALIB_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_scene_flow_calib.zip"
KITTI_DEFAULT_SCENES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def _download(url: str, dst: Path, retries: int = 3) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  skip (exists) {dst.name}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            headers = {"User-Agent": "Mozilla/5.0 (StereoScope-downloader)"}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
                total = int(resp.headers.get("Content-Length", 0))
                got = 0
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    got += len(chunk)
            if total and got != total:
                raise IOError(f"incomplete download ({got}/{total} bytes)")
            tmp.replace(dst)
            dt = time.time() - t0
            print(f"  ok {dst.name}: {got / 1e6:.1f} MB in {dt:.1f}s")
            return
        except Exception as exc:  # noqa: BLE001
            print(f"  attempt {attempt}/{retries} failed for {url}: {exc}")
            if tmp.exists():
                tmp.unlink()
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def download_middlebury(
    scenes: list[str], data_dir: Path, cfg_dir: Path, full: bool = False
) -> None:
    files = MB_FILES_FULL if full else MB_FILES
    for scene in scenes:
        print(f"[Middlebury] {scene}")
        dst_dir = data_dir / "middlebury" / scene
        dst_dir.mkdir(parents=True, exist_ok=True)
        base = f"{MB_BASE}/{scene}-perfect"
        for name in files:
            _download(f"{base}/{name}", dst_dir / name)
        calib_text = (dst_dir / "calib.txt").read_text()
        calib = parse_middlebury_calib(calib_text, scene=scene)
        calib.save_json(cfg_dir / f"middlebury_{scene.lower()}.json")
        (dst_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "dataset": "middlebury",
                    "scene": scene,
                    "variant": "perfect",
                    "source": base,
                    "files": files,
                    "calibration": calib.to_dict(),
                },
                indent=2,
            )
        )
    print(f"[Middlebury] done: {len(scenes)} scene(s) under {data_dir / 'middlebury'}")


def download_kitti(
    scene_ids: list[int], data_dir: Path, cfg_dir: Path, keep_archive: bool = False
) -> None:
    """Download the KITTI 2015 scene-flow archive and extract a subset.

    Archive layout: image_2/*_10.png (left colour), image_3/*_10.png (right colour),
    disp_occ_0/*_10.png (GT all pixels), disp_noc_0/*_10.png (GT non-occluded).
    Calibration comes from the separate calib archive (calib_cam_to_cam).
    """
    kitti_root = data_dir / "kitti"
    dl_dir = kitti_root / "_download"
    archive = dl_dir / "data_scene_flow.zip"
    print("[KITTI] downloading archive (1.68 GB, one-time)...")
    _download(KITTI_URL, archive)

    wanted: list[str] = []
    for idx in scene_ids:
        tag = f"{idx:06d}"
        for sub in ("image_2", "image_3", "disp_occ_0", "disp_noc_0"):
            wanted.append(f"training/{sub}/{tag}_10.png")

    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        for prefix in wanted:
            if prefix not in names:
                print(f"  WARNING: missing in archive: {prefix}")
                continue
            target = kitti_root / prefix
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(prefix) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)

    if not keep_archive:
        archive.unlink()
        print("[KITTI] archive removed (use --keep-archive to keep it)")

    # calibration archive (1.6 MB)
    calib_zip = dl_dir / "data_scene_flow_calib.zip"
    print("[KITTI] downloading calibration archive...")
    _download(KITTI_CALIB_URL, calib_zip)
    with zipfile.ZipFile(calib_zip) as zf:
        for idx in scene_ids:
            tag = f"{idx:06d}"
            member = f"training/calib_cam_to_cam/{tag}.txt"
            if member not in zf.namelist():
                print(f"  WARNING: missing calibration for {tag}")
                continue
            target = kitti_root / "training" / "calib_cam_to_cam" / f"{tag}.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            calib = parse_kitti_calib(target.read_text(), scene=tag)
            calib.save_json(cfg_dir / f"kitti_{tag}.json")
    calib_zip.unlink()
    print(f"[KITTI] done: {len(scene_ids)} scene(s) under {kitti_root / 'training'}")


def resolve_middlebury_scenes(spec: str) -> list[str]:
    if spec == "tuning":
        return list(MIDDLEBURY_TUNING_SCENES)
    if spec == "eval":
        return list(MIDDLEBURY_EVAL_SCENES)
    if spec == "all-training":
        return list(MIDDLEBURY_TRAINING_SCENES)
    if spec == "all":
        return MIDDLEBURY_TRAINING_SCENES + MIDDLEBURY_ADDITIONAL_SCENES
    # comma separated scene names
    return [s.strip() for s in spec.split(",") if s.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=["middlebury", "kitti", "all"], required=True)
    parser.add_argument(
        "--scenes", default="all-training", help="Middlebury: tuning|eval|all-training|all|csv list"
    )
    parser.add_argument("--kitti-scenes", default=",".join(map(str, KITTI_DEFAULT_SCENES)))
    parser.add_argument(
        "--full", action="store_true", help="Middlebury: also download disp1.pfm and disp0-sd.pfm"
    )
    parser.add_argument(
        "--keep-archive", action="store_true", help="KITTI: keep the 1.68 GB archive"
    )
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--config-dir", default=str(ROOT / "configs" / "calibration"))
    args = parser.parse_args()

    data_dir, cfg_dir = Path(args.data_dir), Path(args.config_dir)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("middlebury", "all"):
        download_middlebury(
            resolve_middlebury_scenes(args.scenes), data_dir, cfg_dir, full=args.full
        )
    if args.dataset in ("kitti", "all"):
        ids = [int(x) for x in args.kitti_scenes.split(",") if x.strip()]
        download_kitti(ids, data_dir, cfg_dir, keep_archive=args.keep_archive)


if __name__ == "__main__":
    main()
