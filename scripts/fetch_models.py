#!/usr/bin/env python
"""Fetch / verify the pretrained YOLOv8-nano ONNX model.

The ONNX file is committed to the repository (12.8 MB). This script verifies its
SHA-256 and, if missing, attempts to export it from `yolov8n.pt` using ultralytics
(requires `pip install ultralytics onnx` in a throwaway environment).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    meta = json.loads((ROOT / "configs" / "models.json").read_text())["yolo"]
    target = ROOT / meta["path"]
    if target.exists():
        got = sha256(target)
        ok = got == meta["sha256"]
        print(f"{target.name}: {'OK' if ok else 'SHA MISMATCH'} ({got[:16]}...)")
        return 0 if ok else 1
    print(f"{target} missing. Exporting from yolov8n.pt requires `ultralytics` and `onnx`:")
    print(
        "  uv venv /tmp/yolox --python 3.12 && "
        "uv pip install --python /tmp/yolox/bin/python ultralytics onnx"
    )
    print("  /tmp/yolox/bin/python -c \"from ultralytics import YOLO; "
          "YOLO('yolov8n.pt').export(format='onnx', imgsz=640, opset=12)\"")
    print(f"  then copy yolov8n.onnx to {target}")
    try:
        from ultralytics import YOLO  # type: ignore

        exported = YOLO("yolov8n.pt").export(format="onnx", imgsz=640, opset=12)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(exported).read_bytes())
        print("exported:", sha256(target))
        return 0 if sha256(target) == meta["sha256"] else 1
    except ImportError:
        return 1


if __name__ == "__main__":
    sys.exit(main())
