"""API tests using FastAPI TestClient with a temporary output directory."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from api.main import create_app  # noqa: E402
from api.settings import Settings  # noqa: E402

KITTI_LEFT = ROOT / "samples" / "pairs" / "kitti-000000" / "left.png"
KITTI_RIGHT = ROOT / "samples" / "pairs" / "kitti-000000" / "right.png"
KITTI_CALIB = ROOT / "data" / "kitti" / "training" / "calib_cam_to_cam" / "000000.txt"


@pytest.fixture()
def settings(tmp_path):
    return Settings(
        output_dir=tmp_path / "jobs",
        max_file_mb=15,
        max_mpix=12,
        max_concurrency=1,
        job_ttl_seconds=3600,
        api_key=None,
        config_dir=ROOT / "configs",
        samples_dir=ROOT / "samples",
        samples_manifest=ROOT / "configs" / "samples_manifest.json",
    )


@pytest.fixture()
def client(settings):
    return TestClient(create_app(settings))


def test_health_and_headers(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "bundle_version" in body
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" in r.headers


def test_samples_endpoints(client):
    r = client.get("/api/v1/samples")
    assert r.status_code == 200
    samples = r.json()
    ids = {s["id"] for s in samples}
    assert "kitti-000000" in ids and "middlebury-playroom" in ids

    r = client.get("/api/v1/samples/kitti-000000")
    assert r.status_code == 200
    assert r.json()["dataset"] == "kitti"

    assert client.get("/api/v1/samples/nope").status_code == 404


def test_analyze_sample_job_artifacts_and_measure(client):
    r = client.post(
        "/api/v1/samples/kitti-000000/analyze",
        json={"engine": "sgbm", "detect_objects": False},
    )
    assert r.status_code == 200, r.text
    res = r.json()
    job_id = res["job_id"]
    assert res["metric"] is True
    assert res["sample_id"] == "kitti-000000"
    assert res["calibration"]["baseline_m"] == pytest.approx(0.5327, abs=1e-3)
    assert res["calibration"]["width"] == 1242
    assert res["stats"]["disparity_valid_ratio"] > 0.3
    assert "depth_colormap" in res["artifacts"]

    r = client.get(f"/api/v1/jobs/{job_id}")
    assert r.status_code == 200
    assert r.json()["job_id"] == job_id

    r = client.get(f"/api/v1/jobs/{job_id}/artifacts/depth_colormap.png")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/png")

    r = client.get(f"/api/v1/jobs/{job_id}/artifacts/result.json")
    assert r.status_code == 200

    # internal and unknown artifacts are not accessible
    assert client.get(f"/api/v1/jobs/{job_id}/artifacts/depth.npy").status_code == 404
    assert client.get(f"/api/v1/jobs/{job_id}/artifacts/evil.txt").status_code == 404

    r = client.post("/api/v1/measure", json={"job_id": job_id, "box": [168, 178, 385, 308]})
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["distance_m"] is not None and 1.0 < m["distance_m"] < 100.0
    assert m["valid_ratio"] > 0.0

    assert client.get("/api/v1/jobs/doesnotexist").status_code == 404
    assert client.post("/api/v1/measure", json={"job_id": job_id, "box": [1, 2]}).status_code == 422


def test_analyze_sample_with_objects(client):
    r = client.post(
        "/api/v1/samples/kitti-000000/analyze",
        json={"engine": "sgbm", "detect_objects": True},
    )
    assert r.status_code == 200, r.text
    res = r.json()
    assert len(res["objects"]) >= 1
    first = res["objects"][0]
    assert first["source"] == "yolo"
    assert first["label"] and len(first["box"]) == 4


def test_upload_with_calibration(client):
    if not KITTI_CALIB.exists():
        pytest.skip("KITTI calibration file missing")
    files = {
        "left": ("left.png", KITTI_LEFT.read_bytes(), "image/png"),
        "right": ("right.png", KITTI_RIGHT.read_bytes(), "image/png"),
        "calib": ("calib.txt", KITTI_CALIB.read_text().encode(), "text/plain"),
    }
    data = {"options": json.dumps({"scale": 1.0, "engine": "sgbm", "detect_objects": False})}
    r = client.post("/api/v1/analyze", files=files, data=data)
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["metric"] is True
    assert res["sample_id"] is None
    assert res["calibration"]["dataset"] == "kitti"


def test_upload_without_calibration_is_relative(client):
    files = {
        "left": ("left.png", KITTI_LEFT.read_bytes(), "image/png"),
        "right": ("right.png", KITTI_RIGHT.read_bytes(), "image/png"),
    }
    data = {"options": json.dumps({"scale": 1.0, "engine": "sgbm", "detect_objects": False})}
    r = client.post("/api/v1/analyze", files=files, data=data)
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["metric"] is False
    assert any("relative" in w.lower() for w in res["warnings"])


def test_upload_validation_errors(client):
    # mismatched dimensions
    small = np.zeros((40, 60, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", small)
    files = {
        "left": ("left.png", KITTI_LEFT.read_bytes(), "image/png"),
        "right": ("small.png", buf.tobytes(), "image/png"),
    }
    r = client.post("/api/v1/analyze", files=files)
    assert r.status_code == 400

    # not an image
    files = {
        "left": ("left.png", b"this is not an image", "image/png"),
        "right": ("right.png", KITTI_RIGHT.read_bytes(), "image/png"),
    }
    r = client.post("/api/v1/analyze", files=files)
    assert r.status_code == 400

    # invalid options JSON
    files = {
        "left": ("left.png", KITTI_LEFT.read_bytes(), "image/png"),
        "right": ("right.png", KITTI_RIGHT.read_bytes(), "image/png"),
    }
    r = client.post("/api/v1/analyze", files=files, data={"options": "{not json"})
    assert r.status_code == 422

    # file too large
    big = b"\x00" * (16 * 1024 * 1024)
    files = {
        "left": ("big.png", big, "image/png"),
        "right": ("right.png", KITTI_RIGHT.read_bytes(), "image/png"),
    }
    r = client.post("/api/v1/analyze", files=files)
    assert r.status_code == 413


def test_api_key_protection(tmp_path):
    s = Settings(
        output_dir=tmp_path / "jobs",
        max_file_mb=15,
        max_mpix=12,
        max_concurrency=1,
        job_ttl_seconds=3600,
        api_key="topsecret",
        config_dir=ROOT / "configs",
        samples_dir=ROOT / "samples",
        samples_manifest=ROOT / "configs" / "samples_manifest.json",
    )
    c = TestClient(create_app(s))
    assert c.get("/api/v1/health").status_code == 200
    assert c.get("/api/v1/samples").status_code == 401
    assert c.get("/api/v1/samples", headers={"X-API-Key": "topsecret"}).status_code == 200


def test_error_body_shape(client):
    r = client.get("/api/v1/samples/nope")
    assert r.status_code == 404
    body = r.json()
    assert "error" in body and "code" in body["error"] and "message" in body["error"]


# --------------------------------------------------------------------------- #
# Web UI routes
# --------------------------------------------------------------------------- #


def test_web_index(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "StereoScope" in r.text
    assert "Analyse sample" in r.text
    assert "kitti-000000" in r.text or "KITTI" in r.text


def test_web_analyze_sample_renders_results(client):
    r = client.post(
        "/web/analyze/sample/kitti-000000", json={"engine": "sgbm", "detect_objects": True}
    )
    assert r.status_code == 200
    assert "Analysis result" in r.text
    assert "Objects &amp; distances" in r.text
    assert "depth_colormap" in r.text
    assert "pc-canvas" in r.text
    # viewer endpoint used by the point cloud tab
    import re

    m = re.search(r'data-job="([0-9a-f]{32})"', r.text)
    assert m
    job_id = m.group(1)
    v = client.get(f"/web/jobs/{job_id}/viewer.json")
    assert v.status_code == 200
    data = v.json()
    assert len(data["points"]) > 100


def test_web_upload_and_error(client):
    files = {
        "left": ("left.png", KITTI_LEFT.read_bytes(), "image/png"),
        "right": ("right.png", KITTI_RIGHT.read_bytes(), "image/png"),
    }
    data = {"engine": "sgbm", "scale": "1", "detect_objects": "on"}
    r = client.post("/web/analyze", files=files, data=data)
    assert r.status_code == 200
    assert "Analysis result" in r.text
    assert "relative depth" in r.text

    # mismatched dimensions -> friendly error partial (HTTP 200 for HTMX)
    small = np.zeros((40, 60, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", small)
    files = {
        "left": ("left.png", KITTI_LEFT.read_bytes(), "image/png"),
        "right": ("small.png", buf.tobytes(), "image/png"),
    }
    r = client.post("/web/analyze", files=files, data=data)
    assert r.status_code == 200
    assert "Could not analyse" in r.text


def test_web_measure_returns_row(client):
    r = client.post(
        "/web/analyze/sample/kitti-000000", json={"engine": "sgbm", "detect_objects": False}
    )
    import re

    job_id = re.search(r'data-job="([0-9a-f]{32})"', r.text).group(1)
    r = client.post("/web/measure", json={"job_id": job_id, "box": [168, 178, 385, 308]})
    assert r.status_code == 200
    assert "manual ROI" in r.text
    assert "<tr" in r.text
