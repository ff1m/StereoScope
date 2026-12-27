"""Pydantic request / response schemas for the StereoScope API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Sample(BaseModel):
    id: str
    title: str
    dataset: str
    scene: str
    description: str = ""
    width: int
    height: int
    thumbnail: str | None = None
    left: str | None = None
    right: str | None = None
    calib: str | None = None


class ObjectResult(BaseModel):
    id: str
    label: str
    source: str = Field(description="'yolo' for automatic detections, 'roi' for manual boxes")
    confidence: float | None = None
    box: list[int] = Field(description="[x0, y0, x1, y1] in pixels of the analysed left image")
    distance_m: float | None = None
    iqr_m: float | None = None
    valid_ratio: float = 0.0


class AlignmentResult(BaseModel):
    dy_median_px: float
    dy_max_px: float
    dy_p95_px: float | None = None
    dx_median_px: float | None = None
    tiles: int | None = None
    tolerance_px: float
    ok: bool


class CalibrationOut(BaseModel):
    f_px: float
    cx_px: float
    cy_px: float
    doffs_px: float
    baseline_m: float
    width: int
    height: int
    dataset: str
    scene: str
    ndisp: int | None = None


class AnalysisResultOut(BaseModel):
    job_id: str
    sample_id: str | None = None
    bundle_version: str
    metric: bool = Field(description="True if depths are in metres (calibration available)")
    calibration: CalibrationOut
    options: dict[str, Any]
    alignment: AlignmentResult
    objects: list[ObjectResult] = []
    stats: dict[str, Any] = {}
    timings_ms: dict[str, float] = {}
    warnings: list[str] = []
    artifacts: dict[str, str] = {}


class AnalyzeOptions(BaseModel):
    scale: float | None = Field(default=None, ge=0.1, le=1.0)
    engine: str = Field(default="sgbm", pattern="^(sgbm|bm)$")
    detect_objects: bool = True


class MeasureRequest(BaseModel):
    job_id: str
    box: list[int] = Field(min_length=4, max_length=4)


class MeasureResponse(BaseModel):
    job_id: str
    box: list[int]
    distance_m: float | None = None
    iqr_m: float | None = None
    valid_ratio: float = 0.0
    pixel_count: int = 0


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorBody(BaseModel):
    error: ErrorDetail
