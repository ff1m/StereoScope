"""Object recognition (pretrained YOLOv8-nano, ONNX Runtime CPU) and distance measurement.

No training happens here: the COCO-pretrained model is frozen and used only to
propose bounding boxes. Each object's distance is the median metric depth of the
valid pixels inside its box. A manual ROI fallback works for any object/class.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .bundle import PipelineBundle
from .evaluation import median_depth_in_box

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

_SESSION_CACHE: dict[str, Any] = {}


def _get_session(model_path: Path):
    key = str(model_path)
    if key not in _SESSION_CACHE:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        _SESSION_CACHE[key] = ort.InferenceSession(
            key, sess_options=opts, providers=["CPUExecutionProvider"]
        )
    return _SESSION_CACHE[key]


def _letterbox(image: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, int, int]:
    h, w = image.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_y, pad_x = (size - nh) // 2, (size - nw) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, r, pad_x, pad_y


def detect_objects(
    image_bgr: np.ndarray,
    bundle: PipelineBundle | None = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_detections: int = 50,
) -> list[dict[str, Any]]:
    """Run YOLOv8-nano ONNX inference and return detections.

    Each detection: {label, confidence, box: [x0, y0, x1, y1]} in image pixels.
    """
    bundle = bundle or PipelineBundle.load()
    model_path = bundle.model_path("yolo")
    if not model_path.exists():
        raise FileNotFoundError(
            f"YOLO ONNX model not found at {model_path}; run scripts/fetch_models.py"
        )
    sess = _get_session(model_path)
    input_name = sess.get_inputs()[0].name

    canvas, r, pad_x, pad_y = _letterbox(image_bgr, 640)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    output = sess.run(None, {input_name: blob})[0]  # (1, 84, 8400)
    pred = output[0].T  # (8400, 84)

    scores_all = pred[:, 4:]
    class_ids = scores_all.argmax(axis=1)
    scores = scores_all[np.arange(len(pred)), class_ids]
    keep = scores >= conf_threshold
    if not keep.any():
        return []
    pred, scores, class_ids = pred[keep], scores[keep], class_ids[keep]

    xywh = pred[:, :4]
    h, w = image_bgr.shape[:2]
    x0 = (xywh[:, 0] - xywh[:, 2] / 2 - pad_x) / r
    y0 = (xywh[:, 1] - xywh[:, 3] / 2 - pad_y) / r
    bw = xywh[:, 2] / r
    bh = xywh[:, 3] / r
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    bw = np.clip(bw, 1, w - x0)
    bh = np.clip(bh, 1, h - y0)

    nms_boxes = np.stack([x0, y0, bw, bh], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_threshold, iou_threshold)
    if len(idxs) == 0:
        return []
    idxs = np.array(idxs).reshape(-1)[:max_detections]
    detections = []
    for i in idxs:
        cid = int(class_ids[i])
        detections.append(
            {
                "label": COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else str(cid),
                "confidence": float(scores[i]),
                "box": [
                    int(round(x0[i])),
                    int(round(y0[i])),
                    int(round(x0[i] + bw[i])),
                    int(round(y0[i] + bh[i])),
                ],
            }
        )
    return detections


def measure_box(depth: np.ndarray, box: list[int] | tuple[int, int, int, int]) -> dict[str, Any]:
    """Distance statistics for a manual ROI box [x0, y0, x1, y1] on the depth map."""
    x0, y0, x1, y1 = [int(v) for v in box]
    med, iqr, ratio = median_depth_in_box(depth, (x0, y0, x1, y1))
    h, w = depth.shape
    bw, bh = max(0, min(x1, w) - max(0, x0)), max(0, min(y1, h) - max(0, y0))
    return {
        "box": [x0, y0, x1, y1],
        "distance_m": None if not np.isfinite(med) else float(med),
        "iqr_m": None if not np.isfinite(iqr) else float(iqr),
        "valid_ratio": float(ratio),
        "pixel_count": int(bw * bh),
    }


def detect_and_measure(
    image_bgr: np.ndarray,
    depth: np.ndarray,
    valid_mask: np.ndarray | None = None,
    bundle: PipelineBundle | None = None,
) -> list[dict[str, Any]]:
    """Detect objects and attach their median distance (metres) and confidence."""
    del valid_mask  # depth is already NaN outside valid pixels
    detections = detect_objects(image_bgr, bundle)
    objects = []
    for i, det in enumerate(detections):
        meas = measure_box(depth, det["box"])
        objects.append(
            {
                "id": f"yolo:{i}",
                "label": det["label"],
                "source": "yolo",
                "confidence": round(det["confidence"], 3),
                "box": det["box"],
                "distance_m": meas["distance_m"],
                "iqr_m": meas["iqr_m"],
                "valid_ratio": round(meas["valid_ratio"], 3),
            }
        )
    return objects
