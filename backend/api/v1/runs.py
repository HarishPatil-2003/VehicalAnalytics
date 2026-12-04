"""Read-only pipeline execution history endpoints under `/api/v1/runs`."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query

try:
    from backend.api.v1.dependencies import get_analytics_service, get_video_lab_service
    from backend.api.v1.jobs import _parse_run_ids_csv
    from backend.schemas.analytics import (
        ApiErrorResponse,
        ApiResponse,
        PipelineRunItem,
        PipelineRunsResponse,
    )
    from backend.schemas.video_lab import RunComparisonResponse
    from backend.services.analytics_service import AnalyticsService
    from backend.services.video_lab_service import VideoLabService
except ImportError:  # Allow running directly from inside backend/
    from api.v1.dependencies import get_analytics_service, get_video_lab_service
    from api.v1.jobs import _parse_run_ids_csv
    from schemas.analytics import (
        ApiErrorResponse,
        ApiResponse,
        PipelineRunItem,
        PipelineRunsResponse,
    )
    from schemas.video_lab import RunComparisonResponse
    from services.analytics_service import AnalyticsService
    from services.video_lab_service import VideoLabService

router = APIRouter(prefix="/runs", tags=["Pipeline Runs"])


@router.get(
    "",
    response_model=ApiResponse[PipelineRunsResponse],
    summary="Paginated CV pipeline execution runs",
)
def list_pipeline_runs(
    limit: int = Query(default=50, ge=1, le=200, description="Page size (1..200)."),
    offset: int = Query(default=0, ge=0, description="Zero-based pagination offset."),
    camera_id: str | None = Query(default=None, min_length=1, max_length=64),
    status: Literal["queued", "running", "completed", "failed", "cancelled"] | None = Query(
        default=None
    ),
    source_type: Literal["mp4", "rtsp"] | None = Query(default=None),
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[PipelineRunsResponse]:
    """Return persisted pipeline execution sessions from PostgreSQL `pipeline_runs`."""
    return ApiResponse(
        data=service.get_pipeline_runs(
            limit=limit,
            offset=offset,
            camera_id=camera_id.strip() if camera_id else None,
            status=status,
            source_type=source_type,
        )
    )


@router.get(
    "/compare",
    response_model=ApiResponse[RunComparisonResponse],
    summary="Compare two or more pipeline runs side by side",
)
def compare_pipeline_runs(
    run_ids: str = Query(..., description="Comma-separated numeric run IDs (e.g. `19,20`)."),
    lab_service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[RunComparisonResponse]:
    """Return side-by-side comparison across two or more persisted runs."""
    parsed = _parse_run_ids_csv(run_ids)
    return ApiResponse(data=RunComparisonResponse(**lab_service.compare_runs(parsed)))


@router.get(
    "/{run_id}",
    response_model=ApiResponse[PipelineRunItem],
    responses={404: {"model": ApiErrorResponse}},
    summary="Single pipeline run details",
)
def get_pipeline_run_detail(
    run_id: int = Path(..., ge=1, description="Numeric ID of the pipeline run."),
    service: AnalyticsService = Depends(get_analytics_service),
) -> ApiResponse[PipelineRunItem]:
    """Retrieve a single `pipeline_runs` row by ID."""
    item = service.get_pipeline_run_by_id(run_id)
    if item is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "RUN_NOT_FOUND",
                "message": f"Pipeline run '{run_id}' was not found.",
            },
        )
    return ApiResponse(data=item)
