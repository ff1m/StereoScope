"""Server-rendered web UI routes (Jinja2 + HTMX partials)."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from .schemas import AnalyzeOptions
from .security import decode_image_bytes, parse_calib_bytes, relative_calibration


def _web_dir() -> Path:
    env = os.environ.get("STEREOSCOPE_ROOT")
    if env:
        return Path(env) / "src" / "web"
    for parent in Path(__file__).resolve().parents:
        if (parent / "src" / "web").is_dir():
            return parent / "src" / "web"
        if (parent / "web").is_dir():
            return parent / "web"
    return Path(__file__).resolve().parents[1] / "web"


WEB_DIR = _web_dir()
templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))
web_router = APIRouter(include_in_schema=False)


def _render(request: Request, name: str, context: dict, status_code: int = 200) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request, name=name, context=context, status_code=status_code
    )


def _results_context(res: dict) -> dict:
    """Adapt the API result dict into the template context."""
    return {"res": res}


@web_router.get("/", response_class=HTMLResponse)
def index(request: Request):
    svc = request.app.state.service
    return _render(request, "index.html", {"samples": svc.list_samples()})


@web_router.post("/web/analyze", response_class=HTMLResponse)
async def web_analyze(
    request: Request,
    left: UploadFile = File(...),
    right: UploadFile = File(...),
    calib: UploadFile | None = File(None),
    engine: str = Form("sgbm"),
    scale: str = Form("auto"),
    detect_objects: str | None = Form(None),
):
    settings = request.app.state.settings
    svc = request.app.state.service
    try:
        opts = AnalyzeOptions(
            scale=None if scale == "auto" else float(scale),
            engine=engine,
            detect_objects=detect_objects in ("on", "true", "1", True),
        )
        left_img = decode_image_bytes(
            await left.read(), left.filename or "", settings.max_file_mb, settings.max_mpix
        )
        right_img = decode_image_bytes(
            await right.read(), right.filename or "", settings.max_file_mb, settings.max_mpix
        )
        if left_img.shape[:2] != right_img.shape[:2]:
            raise HTTPException(
                status_code=400,
                detail=f"Image dimensions differ: {left_img.shape[1]}x{left_img.shape[0]} "
                f"vs {right_img.shape[1]}x{right_img.shape[0]}",
            )
        metric = True
        extra_warnings: list[str] = []
        if calib is not None and calib.filename:
            calib_obj = parse_calib_bytes(await calib.read(), calib.filename)
        else:
            metric = False
            h, w = left_img.shape[:2]
            calib_obj = relative_calibration(w, h)
            extra_warnings.append("No calibration file was uploaded.")
        res = await run_in_threadpool(
            svc.analyze_pair,
            left_img,
            right_img,
            calib_obj,
            opts,
            metric=metric,
            sample_id=None,
            forced_scale=1.0,
            extra_warnings=extra_warnings,
        )
        return _render(request, "partials/results.html", _results_context(res.model_dump()))
    except HTTPException as exc:
        return _render(request, "partials/error.html", {"message": exc.detail})
    except ValueError as exc:
        return _render(request, "partials/error.html", {"message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        return _render(request, "partials/error.html", {"message": f"unexpected error: {exc}"})


@web_router.post("/web/analyze/sample/{sample_id}", response_class=HTMLResponse)
async def web_analyze_sample(sample_id: str, request: Request):
    svc = request.app.state.service
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = {}
    try:
        opts = AnalyzeOptions(
            scale=None,
            engine=body.get("engine", "sgbm"),
            detect_objects=bool(body.get("detect_objects", True)),
        )
        res = await run_in_threadpool(svc.analyze_sample, sample_id, opts)
        if res is None:
            raise HTTPException(status_code=404, detail="Sample not found")
        return _render(request, "partials/results.html", _results_context(res.model_dump()))
    except HTTPException as exc:
        return _render(request, "partials/error.html", {"message": exc.detail})
    except Exception as exc:  # noqa: BLE001
        return _render(request, "partials/error.html", {"message": f"unexpected error: {exc}"})


@web_router.get("/web/jobs/{job_id}/viewer.json")
async def web_viewer_data(job_id: str, request: Request):
    store = request.app.state.store
    try:
        path = store.artifact_path(job_id, "viewer_points.json")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Viewer data not found") from exc
    return FileResponse(path, media_type="application/json")


@web_router.post("/web/measure", response_class=HTMLResponse)
async def web_measure(request: Request):
    svc = request.app.state.service
    store = request.app.state.store
    try:
        body = await request.json()
        job_id = str(body["job_id"])
        box = [int(v) for v in body["box"]]
        if len(box) != 4:
            raise ValueError("box must have four coordinates")
        out = await run_in_threadpool(svc.measure, job_id, box)
        result = store.read_result(job_id)
        out["metric"] = bool(result.get("metric", True))
    except FileNotFoundError:
        return _render(request, "partials/error.html", {"message": "Job not found or expired"})
    except Exception as exc:  # noqa: BLE001
        return _render(
            request, "partials/error.html", {"message": f"invalid measurement request: {exc}"}
        )
    return _render(request, "partials/measure_row.html", {"m": out})
