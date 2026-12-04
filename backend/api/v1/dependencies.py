"""Shared FastAPI dependencies for `/api/v1` endpoints."""

from __future__ import annotations

from datetime import datetime

from fastapi import Query, Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

try:
    from backend.config import get_settings
    from backend.database import get_shared_pool
    from backend.repositories.video_lab_repository import VideoLabRepository
    from backend.schemas.analytics import (
        AnalyticsFilterQuery,
        DirectionType,
        TimelineInterval,
    )
    from backend.services.analytics_service import AnalyticsService
    from backend.services.job_runner import VideoAnalysisJobRunner
    from backend.services.video_lab_service import VideoLabService
    from backend.services.video_library_service import VideoLibraryService
except ImportError:  # Allow running directly from inside backend/
    from config import get_settings
    from database import get_shared_pool
    from repositories.video_lab_repository import VideoLabRepository
    from schemas.analytics import AnalyticsFilterQuery, DirectionType, TimelineInterval
    from services.analytics_service import AnalyticsService
    from services.job_runner import VideoAnalysisJobRunner
    from services.video_lab_service import VideoLabService
    from services.video_library_service import VideoLibraryService


def _resolve_request_pool(request: Request):
    pool = getattr(request.app.state, "db_pool", None)
    if pool is None or getattr(pool, "closed", False):
        settings = get_settings()
        if settings.is_database_configured:
            try:
                pool = get_shared_pool(initialize=True)
                request.app.state.db_pool = pool
            except Exception:
                pool = None
    return pool


def get_analytics_service(request: Request) -> AnalyticsService:
    """Resolve `AnalyticsService` wired to the application's shared PostgreSQL pool."""
    return AnalyticsService(pool=_resolve_request_pool(request))


def get_video_lab_service(request: Request) -> VideoLabService:
    """Resolve `VideoLabService` wired to the shared PostgreSQL pool."""
    return VideoLabService(pool=_resolve_request_pool(request), settings=get_settings())


def get_job_runner(request: Request) -> VideoAnalysisJobRunner:
    """Resolve the single bounded `VideoAnalysisJobRunner` instance for this app."""
    runner = getattr(request.app.state, "job_runner", None)
    if runner is None:
        pool = _resolve_request_pool(request)
        settings = get_settings()
        repo = VideoLabRepository(pool=pool)
        lib = VideoLibraryService(repository=repo, settings=settings)
        runner = VideoAnalysisJobRunner(repository=repo, video_library=lib, pool=pool, settings=settings)
        request.app.state.job_runner = runner
    return runner


def parse_analytics_filters(
    start_time: datetime | None = Query(
        default=None,
        description="Inclusive UTC start timestamp filter (ISO-8601).",
    ),
    end_time: datetime | None = Query(
        default=None,
        description="Inclusive UTC end timestamp filter (ISO-8601).",
    ),
    camera_id: str | None = Query(
        default=None,
        min_length=1,
        max_length=64,
        description="Filter events by camera identifier (e.g. `camera-001`).",
    ),
    line_id: str | None = Query(
        default=None,
        min_length=1,
        max_length=64,
        description="Filter events by counting line identifier (e.g. `line-1`).",
    ),
    vehicle_class: str | None = Query(
        default=None,
        min_length=1,
        max_length=32,
        description="Filter by vehicle class (`Car`, `Motorcycle`, `Bus`, `Truck`).",
    ),
    vehicle_color: str | None = Query(
        default=None,
        min_length=1,
        max_length=32,
        description="Filter by classified body color (including `Unknown`).",
    ),
    direction: DirectionType | None = Query(
        default=None,
        description="Filter by crossing direction (`A_TO_B` or `B_TO_A`).",
    ),
    run_id: int | None = Query(
        default=None,
        ge=1,
        description="Filter events belonging to a specific pipeline run ID.",
    ),
) -> AnalyticsFilterQuery:
    """Parse and validate shared analytics filter parameters cleanly."""
    try:
        return AnalyticsFilterQuery(
            start_time=start_time,
            end_time=end_time,
            camera_id=camera_id,
            line_id=line_id,
            vehicle_class=vehicle_class,
            vehicle_color=vehicle_color,
            direction=direction,
            run_id=run_id,
        )
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


def parse_timeline_interval(
    interval: TimelineInterval = Query(
        default=TimelineInterval.HOUR,
        description="Aggregation bucket interval: `minute`, `hour`, or `day`.",
    ),
) -> TimelineInterval:
    """Validate allowed timeline truncation interval."""
    return interval
