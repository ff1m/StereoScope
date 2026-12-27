"""Tests for object detection (ONNX) and ROI distance measurement."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stereo_core.bundle import PipelineBundle  # noqa: E402
from stereo_core.io import read_image  # noqa: E402
from stereo_core.objects import (  # noqa: E402
    COCO_CLASSES,
    detect_and_measure,
    detect_objects,
    measure_box,
)

MODEL = ROOT / "models" / "yolov8n.onnx"
KITTI_IMG = ROOT / "data" / "kitti" / "training" / "image_2" / "000000_10.png"


def test_coco_classes():
    assert len(COCO_CLASSES) == 80
    assert COCO_CLASSES[0] == "person" and COCO_CLASSES[2] == "car"


def test_measure_box_synthetic():
    depth = np.full((20, 20), np.nan, dtype=np.float32)
    depth[5:10, 5:15] = 3.0
    out = measure_box(depth, [5, 5, 15, 10])
    assert out["distance_m"] == pytest.approx(3.0)
    assert out["iqr_m"] == pytest.approx(0.0)
    assert out["valid_ratio"] == pytest.approx(1.0)
    assert out["pixel_count"] == 50

    # box with only invalid pixels
    empty = measure_box(depth, [0, 0, 4, 4])
    assert empty["distance_m"] is None
    assert empty["valid_ratio"] == 0.0


@pytest.mark.skipif(not MODEL.exists(), reason="YOLO ONNX model missing")
def test_missing_model_raises(tmp_path):
    bundle = PipelineBundle.load()
    bundle.models = {"yolo": {"path": "models/nope.onnx"}}
    with pytest.raises(FileNotFoundError):
        detect_objects(np.zeros((64, 64, 3), dtype=np.uint8), bundle)


@pytest.mark.skipif(
    not (MODEL.exists() and KITTI_IMG.exists()), reason="model or KITTI sample missing"
)
def test_detection_and_distance_on_kitti_sample():
    img = read_image(KITTI_IMG)
    dets = detect_objects(img)
    assert len(dets) >= 1
    labels = {d["label"] for d in dets}
    assert "car" in labels
    h, w = img.shape[:2]
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        assert 0 <= x0 < x1 <= w and 0 <= y0 <= y1 <= h
        assert 0.25 <= d["confidence"] <= 1.0

    depth = np.full((h, w), 10.0, dtype=np.float32)
    objs = detect_and_measure(img, depth)
    assert len(objs) == len(dets)
    assert all(o["distance_m"] == pytest.approx(10.0) for o in objs)
    assert all(o["source"] == "yolo" for o in objs)
