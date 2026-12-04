"""Aggregated vehicle crossing analytics endpoints under `/api/v1/analytics`."""

from __future__ import annotations

from fastapi import APIRouter, Depends

try:
    from backend.api.v1.dependencies import (
        get_analytics_service,
        parse_analytics_filters,
        parse_timeline_interval,
    )
    from backend.schemas.analytics import (
        AnalyticsFilterQuery,
        ApiResponse,
        DirectionBreakdownResponse,
        SummaryResponse,
        TimelineInterval,
        TimelineResponse,
        VehicleClassBreakdownResponse,
        VehicleColorBreakdownResponse,
    )
    from backend.services.analytics_service import AnalyticsService
except ImportError:  # Allow running directly from inside backend/
    from api.v1.dependencies import (
        get_analytics_service,
        parse_analytics_filters,
        parse_timeline_interval,
    )
    from schemas.analytics import (
        AnalyticsFilterQuery,
        ApiResponse,
        DirectionBreakdownResponse,
        SummaryResponse,
        TimelineInterval,
        TimelineResponse,
        VehicleClassBreakdownResponse,
        VehicleColorBreakdownResponse,
    )
    from services.analytics_service import AnalyticsService

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get(
    "/summary",
    response_model=ApiResponse[SummaryResponse],
    summary="Overall vehicle crossing analytics summary",
)
def get_analytics_summary(
    filters: AnalyticsFilterQuery = Depends(parse_analytics_filters),
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[SummaryResponse]:
    """Return total crossings, distinct `(run_id, track_id)` count, class/color/direction splits."""
    return ApiResponse(data=service.get_summary(filters))


@router.get(
    "/vehicle-classes",
    response_model=ApiResponse[VehicleClassBreakdownResponse],
    summary="Vehicle class distribution",
)
def get_vehicle_classes(
    filters: AnalyticsFilterQuery = Depends(parse_analytics_filters),
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[VehicleClassBreakdownResponse]:
    """Return crossing counts and percentages grouped by vehicle class."""
    return ApiResponse(data=service.get_vehicle_classes(filters))


@router.get(
    "/vehicle-colors",
    response_model=ApiResponse[VehicleColorBreakdownResponse],
    summary="Vehicle body color distribution",
)
def get_vehicle_colors(
    filters: AnalyticsFilterQuery = Depends(parse_analytics_filters),
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[VehicleColorBreakdownResponse]:
    """Return crossing counts grouped by body color while preserving `Unknown`."""
    return ApiResponse(data=service.get_vehicle_colors(filters))


@router.get(
    "/directions",
    response_model=ApiResponse[DirectionBreakdownResponse],
    summary="Bidirectional crossing counts",
)
def get_directions(
    filters: AnalyticsFilterQuery = Depends(parse_analytics_filters),
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[DirectionBreakdownResponse]:
    """Return crossing totals broken down by direction (`A_TO_B`, `B_TO_A`)."""
    return ApiResponse(data=service.get_directions(filters))


@router.get(
    "/timeline",
    response_model=ApiResponse[TimelineResponse],
    summary="Time-bucketed crossing counts (UTC)",
)
def get_timeline(
    interval: TimelineInterval = Depends(parse_timeline_interval),
    filters: AnalyticsFilterQuery = Depends(parse_analytics_filters),
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[TimelineResponse]:
    """Return chronological UTC crossing counts bucketed by `minute`, `hour`, or `day`."""
    return ApiResponse(data=service.get_timeline(filters, interval=interval))
