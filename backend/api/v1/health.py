"""Health and database readiness endpoints for `/api/v1/health*`."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

try:
    from backend.api.v1.dependencies import get_analytics_service
    from backend.schemas.analytics import (
        ApiErrorDetail,
        ApiErrorResponse,
        ApiResponse,
        DatabaseHealthData,
        HealthStatusData,
        StreamHealthData,
    )
    from backend.services.analytics_service import AnalyticsService
except ImportError:  # Allow running directly from inside backend/
    from api.v1.dependencies import get_analytics_service
    from schemas.analytics import (
        ApiErrorDetail,
        ApiErrorResponse,
        ApiResponse,
        DatabaseHealthData,
        HealthStatusData,
        StreamHealthData,
    )
    from services.analytics_service import AnalyticsService

router = APIRouter(prefix="/health", tags=["Health"])


@router.get(
    "",
    response_model=ApiResponse[HealthStatusData],
    summary="Application liveness status",
)
def api_health(
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[HealthStatusData]:
    """Return lightweight API server liveness status and non-secret metadata."""
    return ApiResponse(data=service.get_app_health())


@router.get(
    "/database",
    response_model=ApiResponse[DatabaseHealthData],
    responses={503: {"model": ApiErrorResponse}},
    summary="Live PostgreSQL connectivity check",
)
def api_database_health(
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[DatabaseHealthData] | JSONResponse:
    """Verify PostgreSQL connectivity via `SELECT 1`, latency, and shared pool metrics."""
    is_healthy, payload, detail = service.get_database_health()
    if not is_healthy:
        err = ApiErrorResponse(
            error=ApiErrorDetail(
                code="DATABASE_UNAVAILABLE",
                message=detail or "PostgreSQL database is unavailable.",
                details=payload.model_dump(mode="json"),
            )
        )
        return JSONResponse(status_code=503, content=err.model_dump(mode="json"))
    return ApiResponse(data=payload)


@router.get(
    "/stream",
    response_model=ApiResponse[StreamHealthData],
    summary="MediaMTX, RTSP, WebRTC browser playback & pipeline runtime health",
)
def api_stream_health(
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[StreamHealthData]:
    """Return distinct MediaMTX, RTSP publisher, WebRTC playback, and pipeline run statuses."""
    return ApiResponse(data=service.get_stream_health())
