"""Vehicle crossing event list and detail lookup endpoints under `/api/v1/events`."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Query

try:
    from backend.api.v1.dependencies import get_analytics_service, parse_analytics_filters
    from backend.schemas.analytics import (
        AnalyticsFilterQuery,
        ApiErrorResponse,
        ApiResponse,
        RecentEventsResponse,
        VehicleCrossingEventItem,
    )
    from backend.services.analytics_service import AnalyticsService
except ImportError:  # Allow running directly from inside backend/
    from api.v1.dependencies import get_analytics_service, parse_analytics_filters
    from schemas.analytics import (
        AnalyticsFilterQuery,
        ApiErrorResponse,
        ApiResponse,
        RecentEventsResponse,
        VehicleCrossingEventItem,
    )
    from services.analytics_service import AnalyticsService

router = APIRouter(prefix="/events", tags=["Events"])


@router.get(
    "/recent",
    response_model=ApiResponse[RecentEventsResponse],
    summary="Paginated recent vehicle crossing events",
)
def get_recent_events(
    limit: int = Query(default=50, ge=1, le=500, description="Page size (1..500)."),
    offset: int = Query(default=0, ge=0, description="Zero-based pagination offset."),
    filters: AnalyticsFilterQuery = Depends(parse_analytics_filters),
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[RecentEventsResponse]:
    """Return recent vehicle crossing events ordered newest-first (`event_timestamp DESC, id DESC`)."""
    return ApiResponse(data=service.get_recent_events(filters, limit=limit, offset=offset))


@router.get(
    "/{event_id}",
    response_model=ApiResponse[VehicleCrossingEventItem],
    responses={404: {"model": ApiErrorResponse}},
    summary="Single crossing event lookup by UUID",
)
def get_event_detail(
    event_id: UUID = Path(..., description="Public UUID of the crossing event (`event_uuid`)."),
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[VehicleCrossingEventItem]:
    """Retrieve a single crossing event record by `event_uuid`."""
    item = service.get_event_by_uuid(event_id)
    if item is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "EVENT_NOT_FOUND",
                "message": f"Crossing event '{event_id}' was not found.",
            },
        )
    return ApiResponse(data=item)
