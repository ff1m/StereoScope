# StereoScope

Classical stereo vision on CPU: turn a calibrated pair of images into a disparity map, a metric depth map, a 3D point cloud and the distance of recognised objects. Web interface and REST API, no GPU, no trained depth model.

![StereoScope interface](docs/screenshots/home.png)

## What it does

- **Disparity** — StereoSGBM with tuned parameters, StereoBM available as a baseline for comparison.
- **Metric depth** — `Z = f·B / (d + doffs)` using the calibration (Middlebury and KITTI conventions), with invalid pixels masked; optional relative depth when no calibration is supplied.
- **3D** — back-projected point cloud, PLY export and an interactive canvas viewer in the browser.
- **Objects** — YOLOv8-nano (frozen COCO weights, ONNX Runtime, CPU) proposes boxes; each distance is the median of valid depths inside its box, with IQR and valid-pixel ratio as confidence indicators. A manual region tool covers anything the detector does not know.
- **Exports** — depth PNG (colour-mapped and 16-bit millimetres), point cloud `.ply`, result JSON, objects CSV.
- **Interface** — sample gallery, drag-and-drop upload, tabs for overview, disparity, depth, 3D, objects and how-it-works.
- **API** — REST endpoints with OpenAPI documentation at `/docs`, per-job artifacts and manual ROI measurement.

## How it works

![Pipeline](docs/images/diagram_pipeline.png)

1. **Validate** the uploaded pair and parse the calibration (`calib.txt` for Middlebury, `calib_cam_to_cam` for KITTI).
2. **Scale** images and intrinsics together (`f' = s·f`, `doffs' = s·doffs`, baseline unchanged) so the CPU budget stays bounded without changing depth.
3. **Rectify** and verify horizontal alignment with tiled phase correlation (a warning is emitted above 1 px).
4. **Match** with StereoSGBM to obtain a disparity map; speckle filtering and left-right consistency are available.
5. **Convert** disparity to metric depth, back-project each valid pixel, and build the point cloud.
6. **Detect** objects with YOLOv8-nano ONNX and attach each object's median depth and confidence indicators.

### The idea: two views, one shift

![Stereo geometry](docs/images/diagram_stereo_geometry.png)

Two cameras separated by a baseline `B` observe the same scene. A point `P` does not land at the same place in the two images: its horizontal shift is the **disparity** `d`, in pixels. The relationship between `d` and the distance `Z` comes from similar triangles: `Z = f·B / (d + doffs)`, where `f` is the focal length in pixels and `doffs` a principal-point offset (zero for KITTI).

![Disparity on real images](docs/images/disparity_example.png)

On a real KITTI pair, the near car (~5 m) is shifted by 71 pixels between the left and right views, while the far car (~76 m) is shifted by only 5 pixels. Same calculation, a difference of a factor of 14 — that shift is the whole signal.

### Finding the shift

![Block matching](docs/images/block_matching.png)

For each pixel of the left image, a small patch is slid along the same row in the right image; the shift with the lowest difference is kept. In textureless areas the choice is ambiguous: StereoSGBM adds a smoothness penalty so confident matches propagate from textured neighbours. StereoBM, purely local, leaves those areas full of holes — it is kept as a reference baseline, not as the default engine.

### From pixels to metres

![Pixel to metre](docs/images/pixel_to_metre.png)

The same pixel followed through the whole chain: its disparity in the depth map (65.0 px) gives `Z = 384.4 / 65.0 = 5.9 m`. Back-projection gives `X = (x − cx)·Z / f` and `Y = (y − cy)·Z / f`. Pixels without a valid disparity stay masked and produce holes in the point cloud.

![Depth error](docs/images/error_law.png)

Because depth is inversely proportional to disparity, a one-pixel error in disparity costs a few centimetres at 8 m but several metres beyond 40 m (`|ΔZ| ≈ Z²·Δd / (f·B)`). The interface never hides this: each object distance comes with an IQR and a valid-pixel ratio, and the error law is shown in the "How it works" panel.

## Screenshots

| Overview | Objects and distances | 3D point cloud |
|---|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Objects](docs/screenshots/objects.png) | ![Point cloud](docs/screenshots/pointcloud.png) |

## Installation and running

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/) (or a plain virtualenv with pip). No GPU, no Node toolchain.

```bash
make install        # creates .venv (Python 3.12) and installs the project in editable mode
make run            # http://localhost:8000  —  Swagger API docs at /docs
make test           # 52 tests (a few need downloaded datasets and are skipped otherwise)
make lint
```

Without `uv`:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m uvicorn api.main:app --port 8000 --reload
```

With Docker (multi-stage image, non-root user `stereoscope`, healthcheck on `/api/v1/health`):

```bash
make build          # docker build -t stereoscope:latest .
make up             # docker compose up --build -d  -> http://localhost:8000
bash scripts/smoke_test.sh          # end-to-end check against a running server
```

## Using it

- **Samples** — five pairs are bundled in `samples/`: three Middlebury scenes at half resolution and two KITTI scenes at native resolution. Click *Analyse sample*.
- **Your own pair** — upload two images of the same static scene taken from two horizontally separated viewpoints with the same orientation. A calibration file is optional: without it, depth is shown as relative (arbitrary units); with it, distances are in metres. Accepted calibration formats: Middlebury `calib.txt` (`cam0`, `cam1`, `doffs`, `baseline` in mm, `width`, `height`, `ndisp`) and KITTI `calib_cam_to_cam` (`P_rect_02`, `P_rect_03`).
- **Files and limits** — PNG/JPEG/BMP, same dimensions for both images, at most 15 MB per file and 12 MPx per image. Jobs and artifacts live in `outputs/jobs/<uuid>/` and expire after 1 hour.

### API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/health` | status, app and bundle versions |
| GET | `/api/v1/samples` · `/samples/{id}` | bundled sample list and metadata |
| POST | `/api/v1/samples/{id}/analyze` | analyse a sample (`{"engine":"sgbm","detect_objects":true}`) |
| POST | `/api/v1/analyze` | analyse an uploaded pair (multipart: `left`, `right`, `calib?`, `options?`) |
| GET | `/api/v1/jobs/{id}` · `/jobs/{id}/artifacts/{name}` | stored result JSON and downloadable artifacts |
| POST | `/api/v1/measure` | depth of a manual ROI (`{"job_id":"…","box":[x0,y0,x1,y1]}`) |

```bash
curl -F left=@im0.png -F right=@im1.png -F calib=@calib.txt \
     -F 'options={"engine":"sgbm","detect_objects":true}' \
     http://localhost:8000/api/v1/analyze
```

Errors share one shape, `{"error": {"code": "...", "message": "..."}}`, with explicit status codes (400, 401, 404, 413, 415, 422, 429). Set `STEREOSCOPE_API_KEY` to require an `X-API-Key` header on `/api/v1/*`.

### Configuration

Environment variables (all optional): `STEREOSCOPE_API_KEY`, `STEREOSCOPE_OUTPUT_DIR` (default `outputs`), `STEREOSCOPE_JOB_TTL_SECONDS` (3600), `STEREOSCOPE_MAX_FILE_MB` (15), `STEREOSCOPE_MAX_MPIX` (12), `STEREOSCOPE_MAX_CONCURRENCY` (1). See `.env.example`.

All pipeline settings live in `configs/` and are loaded together as a versioned bundle:

| File | Content |
|---|---|
| `configs/preprocessing.yaml` | per-dataset scale, matching channel, alignment tolerance, limits |
| `configs/stereo/sgbm_tuned.json` | tuned StereoSGBM parameters and tuning metrics |
| `configs/stereo/bm_baseline.json` | StereoBM baseline parameters |
| `configs/calibration/*.json` | parsed calibration for the Middlebury and KITTI scenes |
| `configs/models.json` | YOLOv8-nano ONNX path, source and SHA-256 |
| `configs/samples_manifest.json` | sample gallery entries |

## Data and rebuilding

| Command | What it does | Output |
|---|---|---|
| `make download` | downloads the 10 Middlebury training scenes (images, ground truth, calibration) | `data/middlebury/` |
| `python scripts/download_data.py --dataset kitti --kitti-scenes 0,1,2,3,4,5,6,7,8,9` | downloads the official KITTI scene-flow archive (~1.7 GB) and extracts the 10-scene subset | `data/kitti/` |
| `make fetch-models` | verifies `models/yolov8n.onnx` against its pinned SHA-256 (prints export instructions if missing) | `models/` |
| `make samples` | rebuilds the sample gallery and manifest from the downloaded scenes | `samples/`, `configs/samples_manifest.json` |
| `make analyze` | dataset statistics: calibration tables, disparity/depth distributions, figures | `outputs/analysis/` |
| `make tune` | staged coordinate search of StereoSGBM on 5 Middlebury scenes (50 trials) | `configs/stereo/sgbm_tuned.json`, `outputs/tuning/` |
| `make evaluate` | evaluates SGBM against StereoBM on 5 held-out Middlebury scenes and 10 KITTI scenes | `outputs/evaluation/` |
| `make test` · `make lint` | test suite and linter | — |

Other Middlebury scenes are available with `--scenes all` (23 scenes with ground truth); the additional scenes are fetched as images and calibration only.

## Evaluation

Measured with `scripts/evaluate.py` on scenes never used for tuning (Middlebury: 5 scenes at half resolution; KITTI: 10 scenes at native resolution). Invalid pixels count as wrong, following the Middlebury convention.

![Evaluation](docs/images/evaluation.png)

| Dataset | Engine | bad-1.0 | bad-2.0 | EPE | RMSE | D1-all | Coverage | Time / pair |
|---|---|---|---|---|---|---|---|---|
| Middlebury (5 scenes) | StereoSGBM tuned | 43.4 % | 39.7 % | 24.1 px | 43.7 px | 37.3 % | 70.0 % | 394 ms |
| Middlebury (5 scenes) | StereoBM | 62.9 % | 61.4 % | 45.0 px | 62.2 px | 60.7 % | 41.9 % | 50 ms |
| KITTI (10 scenes) | StereoSGBM tuned | 53.9 % | 43.4 % | 15.8 px | 26.8 px | 40.8 % | 63.0 % | 93 ms |
| KITTI (10 scenes) | StereoBM | 74.5 % | 68.0 % | 26.9 px | 35.5 px | 66.9 % | 34.2 % | 18 ms |

StereoSGBM wins on every metric while staying well under one second per pair. The gap between tuning (31.3 % bad-2.0) and held-out evaluation (39.7 %) is reported as measured, and KITTI was never used for tuning. Per-scene results are written to `outputs/evaluation/metrics.csv`.

## Architecture

![Architecture](docs/images/diagram_architecture.png)

The browser talks to the FastAPI layer; the API calls `stereo_core`, which contains the vision code and knows nothing about HTTP or HTML. That separation keeps the core testable without a server and allows the same pipeline to be used from the web UI, the REST API and the tuning/evaluation scripts. A single analysis runs at a time on CPU (further requests get 429) and its artifacts are stored under `outputs/jobs/<uuid>/`.

## Project layout

```
src/stereo_core/   calibration, rectification, stereo matching, depth/point cloud, objects, evaluation, pipeline
src/api/           FastAPI app: REST routes, web routes, schemas, job store, service, security, settings
src/web/           Jinja2 templates, CSS, JavaScript (3D viewer, ROI tool), vendored htmx and Swagger UI
configs/           preprocessing, tuned stereo parameters, calibration files, model metadata, samples manifest
samples/           five bundled image pairs, thumbnails and calibration
models/            yolov8n.onnx (pinned SHA-256)
scripts/           download_data, build_samples, analyze_data, tune, evaluate, fetch_models, smoke_test
tests/             52 tests: calibration, IO, depth math, rectification, pipeline, evaluation, objects, API/UI
docs/              README screenshots and diagrams
```

## Limitations

- Classical block matching fails on textureless surfaces and object borders; valid coverage is around 60–70 %.
- Depth error grows with the square of distance: far objects are unreliable, which the interface shows through IQR and valid-pixel ratios.
- Metric depth requires a calibrated pair; uncalibrated uploads yield relative depth only.
- The object detector is limited to the 80 COCO classes; use the manual region tool for anything else.

## Third-party data and models

- **Middlebury 2014 stereo** — `vision.middlebury.edu/stereo/data/scenes2014/` (research use; cite the authors).
- **KITTI 2015 stereo** — `cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo` (CC BY-NC-SA 3.0).
- **YOLOv8-nano weights** — Ultralytics (AGPL-3.0), exported to ONNX; file hash recorded in `configs/models.json`.
