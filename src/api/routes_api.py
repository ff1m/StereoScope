"""REST API routes for StereoScope (v1)."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from .jobs import JobStore
from .schemas import (
    AnalysisResultOut,
    AnalyzeOptions,
    MeasureRequest,
    MeasureResponse,
    Sample,
)
from .security import (
    decode_image_bytes,
    parse_calib_bytes,
    relative_calibration,
    require_api_key,
)
from .service import AnalysisService

health_router = APIRouter(prefix="/api/v1", tags=["health"])
api_router = APIRouter(prefix="/api/v1", tags=["api"], dependencies=[Depends(require_api_key)])


def _service(request: Request) -> AnalysisService:
    return request.app.state.service


def _store(request: Request) -> JobStore:
    return request.app.state.store


def _settings(request: Request):
    return request.app.state.settings


async def _run_with_semaphore(request: Request, fn, *args, **kwargs):
    sem = request.app.state.semaphore
    if not sem.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Analysis engine busy, retry shortly")
    try:
        return await run_in_threadpool(fn, *args, **kwargs)
    finally:
        sem.release()


@health_router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    return {
        "status": "ok",
        "version": request.app.version,
        "bundle_version": request.app.state.service.bundle.version,
    }


@api_router.get("/samples", response_model=list[Sample])
async def list_samples(request: Request) -> list[Sample]:
    return _service(request).list_samples()


@api_router.get("/samples/{sample_id}", response_model=Sample)
async def get_sample(sample_id: str, request: Request) -> Sample:
    s = _service(request).get_sample(sample_id)
    if s is None:
        raise HTTPException(status_code=404, detail="Sample not found")
    return s


@api_router.post("/samples/{sample_id}/analyze", response_model=AnalysisResultOut)
async def analyze_sample(
    sample_id: str, body: AnalyzeOptions, request: Request
) -> AnalysisResultOut:
    svc = _service(request)
    if svc.get_sample(sample_id) is None:
        raise HTTPException(status_code=404, detail="Sample not found")
    try:
        return await _run_with_semaphore(request, svc.analyze_sample, sample_id, body)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=f"Sample files missing: {exc}") from exc


@api_router.post("/analyze", response_model=AnalysisResultOut)
async def analyze_upload(
    request: Request,
    left: UploadFile = File(...),
    right: UploadFile = File(...),
    calib: UploadFile | None = File(None),
    options: str | None = Form(None),
) -> AnalysisResultOut:
    settings = _settings(request)
    try:
        opts = AnalyzeOptions(**json.loads(options)) if options else AnalyzeOptions()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"Invalid options JSON: {exc}") from exc

    left_bytes = await left.read()
    right_bytes = await right.read()
    left_img = decode_image_bytes(
        left_bytes, left.filename or "", settings.max_file_mb, settings.max_mpix
    )
    right_img = decode_image_bytes(
        right_bytes, right.filename or "", settings.max_file_mb, settings.max_mpix
    )
    metric = True
    warnings: list[str] = []
    if calib is not None and calib.filename:
        calib_obj = parse_calib_bytes(await calib.read(), calib.filename)
    else:
        metric = False
        h, w = left_img.shape[:2]
        calib_obj = relative_calibration(w, h)
        warnings.append("No calibration file was uploaded.")

    svc = _service(request)
    try:
        return await _run_with_semaphore(
            request,
            svc.analyze_pair,
            left_img,
            right_img,
            calib_obj,
            opts,
            metric=metric,
            sample_id=None,
            forced_scale=1.0,
            extra_warnings=warnings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.get("/jobs/{job_id}")
async def get_job(job_id: str, request: Request) -> dict[str, Any]:
    try:
        return _store(request).read_result(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc


_ARTIFACT_MEDIA = {
    ".png": "image/png",
    ".ply": "application/octet-stream",
    ".json": "application/json",
    ".csv": "text/csv",
}


@api_router.get("/jobs/{job_id}/artifacts/{name}")
async def get_artifact(job_id: str, name: str, request: Request) -> FileResponse:
    try:
        path = _store(request).artifact_path(job_id, name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Artifact not found") from exc
    media = _ARTIFACT_MEDIA.get(path.suffix, "application/octet-stream")
    return FileResponse(path, media_type=media, filename=name)


@api_router.post("/measure", response_model=MeasureResponse)
async def measure(body: MeasureRequest, request: Request) -> MeasureResponse:
    try:
        out = _service(request).measure(body.job_id, body.box)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found or expired") from exc
    return MeasureResponse(**out)
