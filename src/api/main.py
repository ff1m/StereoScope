"""StereoScope FastAPI application factory."""

from __future__ import annotations

import threading

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .jobs import JobStore
from .routes_api import api_router, health_router
from .security import SECURITY_HEADERS
from .service import AnalysisService
from .settings import Settings

__version__ = "0.1.0"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(
        title="StereoScope API",
        version=__version__,
        description="Depth estimation and 3D vision from calibrated stereo image pairs.",
        docs_url=None,
        redoc_url=None,
    )
    store = JobStore(settings.output_dir, ttl_seconds=settings.job_ttl_seconds)
    store.sweep()
    app.state.settings = settings
    app.state.store = store
    app.state.service = AnalysisService(settings, store)
    app.state.semaphore = threading.Semaphore(settings.max_concurrency)

    app.include_router(health_router)
    app.include_router(api_router)

    from fastapi.openapi.docs import get_swagger_ui_html

    @app.get("/docs", include_in_schema=False)
    async def custom_swagger_ui():
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title="StereoScope API — documentation",
            swagger_js_url="/static/vendor/swagger/swagger-ui-bundle.js",
            swagger_css_url="/static/vendor/swagger/swagger-ui.css",
            swagger_favicon_url="",
        )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        for key, value in SECURITY_HEADERS.items():
            response.headers.setdefault(key, value)
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exc_handler(request: Request, exc: StarletteHTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": f"http_{exc.status_code}", "message": str(exc.detail)}},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exc_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "validation_error", "message": str(exc.errors())}},
        )

    # Web UI (templates + static) is mounted when present
    web_dir = settings.config_dir.parent / "src" / "web"
    static_dir = web_dir / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    if settings.samples_dir.is_dir():
        app.mount(
            "/sample-files",
            StaticFiles(directory=str(settings.samples_dir)),
            name="sample-files",
        )
    try:
        from .routes_web import templates, web_router

        app.state.templates = templates
        app.include_router(web_router)
    except ImportError:
        pass

    return app


app = create_app()
