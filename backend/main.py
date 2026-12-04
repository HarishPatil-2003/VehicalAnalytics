"""FastAPI application entrypoint for the Vehicle Analytics Backend REST API."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

try:
    from backend.api.v1.router import api_v1_router
    from backend.config import Settings, get_settings, redact_secrets
    from backend.database import (
        DatabaseUnavailableError,
        check_database_connection,
        close_shared_pool,
        init_shared_pool,
    )
    from backend.repositories.video_lab_repository import VideoLabRepository
    from backend.schemas.analytics import ApiErrorDetail, ApiErrorResponse
    from backend.services.job_runner import VideoAnalysisJobRunner
    from backend.services.video_library_service import VideoLibraryService
except ImportError:  # Allow running directly from inside backend/
    from api.v1.router import api_v1_router
    from config import Settings, get_settings, redact_secrets
    from database import (
        DatabaseUnavailableError,
        check_database_connection,
        close_shared_pool,
        init_shared_pool,
    )
    from repositories.video_lab_repository import VideoLabRepository
    from schemas.analytics import ApiErrorDetail, ApiErrorResponse
    from services.job_runner import VideoAnalysisJobRunner
    from services.video_library_service import VideoLibraryService

LOGGER = logging.getLogger("vehicle_analytics.api")


def configure_logging(settings: Settings) -> None:
    """Configure non-secret application logging consistently."""
    level = getattr(logging, settings.log_level, logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
    else:
        root_logger.setLevel(level)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Initialize shared PostgreSQL pool on startup and close it cleanly on shutdown."""
    settings = get_settings()
    configure_logging(settings)
    LOGGER.info("Starting %s (%s)", settings.app_name, settings.app_version)
    LOGGER.info("Runtime config: %s", settings.safe_summary())

    pool = None
    if settings.is_database_configured:
        try:
            pool = init_shared_pool()
        except DatabaseUnavailableError as exc:
            LOGGER.warning(
                "PostgreSQL unavailable on startup (%s); API running degraded until DB recovers.",
                redact_secrets(str(exc)),
            )
    fastapi_app.state.db_pool = pool
    job_runner = None
    if pool is not None:
        try:
            lab_repo = VideoLabRepository(pool=pool)
            stale_cleaned = lab_repo.mark_stale_active_jobs_failed()
            if stale_cleaned:
                LOGGER.info("Marked %d stale Video Test Lab job(s) failed after restart.", stale_cleaned)
            vid_lib = VideoLibraryService(repository=lab_repo, settings=settings)
            vid_lib.sync_builtin_videos()
            job_runner = VideoAnalysisJobRunner(
                repository=lab_repo, video_library=vid_lib, pool=pool, settings=settings
            )
        except Exception as exc:
            LOGGER.warning("Video Test Lab initialization deferred (%s).", redact_secrets(str(exc)))
    fastapi_app.state.job_runner = job_runner
    try:
        yield
    finally:
        if getattr(fastapi_app.state, "job_runner", None) is not None:
            fastapi_app.state.job_runner.stop_worker(timeout=5.0)
        fastapi_app.state.job_runner = None
        fastapi_app.state.db_pool = None
        close_shared_pool()


def create_app() -> FastAPI:
    """Construct and configure the Vehicle Analytics FastAPI application."""
    settings = get_settings()
    fastapi_app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Production-oriented REST API exposing PostgreSQL-persisted vehicle line-crossing "
            "events, vehicle-class & body-color distributions, directional analytics, and "
            "real-time health diagnostics."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del request
        safe_errors = []
        for item in exc.errors():
            err_copy = dict(item)
            if "ctx" in err_copy and isinstance(err_copy["ctx"], dict):
                err_copy["ctx"] = {k: str(v) for k, v in err_copy["ctx"].items()}
            safe_errors.append(err_copy)
        payload = ApiErrorResponse(
            error=ApiErrorDetail(
                code="VALIDATION_ERROR",
                message="Invalid request parameters.",
                details=safe_errors,
            )
        )
        return JSONResponse(status_code=422, content=payload.model_dump(mode="json"))

    @fastapi_app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        del request
        if isinstance(exc.detail, dict):
            code = str(exc.detail.get("code") or f"HTTP_{exc.status_code}")
            message = str(exc.detail.get("message") or "Request failed.")
            details: Any = exc.detail.get("details")
        else:
            code = f"HTTP_{exc.status_code}"
            message = str(exc.detail)
            details = None
        payload = ApiErrorResponse(
            error=ApiErrorDetail(code=code, message=message, details=details)
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump(mode="json"))

    @fastapi_app.exception_handler(DatabaseUnavailableError)
    async def database_unavailable_handler(
        request: Request, exc: DatabaseUnavailableError
    ) -> JSONResponse:
        del request
        LOGGER.warning("Database unavailable handling request: %s", redact_secrets(str(exc)))
        payload = ApiErrorResponse(
            error=ApiErrorDetail(
                code="DATABASE_UNAVAILABLE",
                message="PostgreSQL database is currently unavailable.",
                details=None,
            )
        )
        return JSONResponse(status_code=503, content=payload.model_dump(mode="json"))

    @fastapi_app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        del request
        LOGGER.exception("Unhandled API error: %s", redact_secrets(str(exc)))
        payload = ApiErrorResponse(
            error=ApiErrorDetail(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal error occurred.",
                details=None,
            )
        )
        return JSONResponse(status_code=500, content=payload.model_dump(mode="json"))

    @fastapi_app.get("/", tags=["Bootstrap"])
    def read_root() -> dict[str, str]:
        """Root service status endpoint preserved for bootstrap diagnostics."""
        cfg = get_settings()
        return {
            "service": cfg.app_name,
            "version": cfg.app_version,
            "phase": cfg.environment_phase,
            "status": "initialized",
        }

    @fastapi_app.get("/health", tags=["Bootstrap"])
    def health_check(request: Request) -> dict[str, object]:
        """Root health endpoint preserved for legacy checks while reusing shared pool."""
        cfg = get_settings()
        pool = getattr(request.app.state, "db_pool", None)
        db_status = check_database_connection(pool=pool)
        return {
            "status": "ok",
            "phase": cfg.environment_phase,
            "openvino_device": cfg.openvino_device,
            "rtsp_url": cfg.rtsp_url,
            "database_configured": db_status["configured"],
            "database_connected": db_status["connected"],
        }

    fastapi_app.include_router(api_v1_router)
    return fastapi_app


app = create_app()
