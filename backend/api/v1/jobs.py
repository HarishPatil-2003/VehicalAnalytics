"""Video Test Lab analysis job status, progress, overlays, evaluation, comparison & export API."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response

try:
    from backend.api.v1.dependencies import get_job_runner, get_video_lab_service
    from backend.schemas.analytics import ApiErrorResponse, ApiResponse, PaginationMeta
    from backend.schemas.video_lab import (
        AnalysisJobItem,
        AnalysisJobsResponse,
        AnalysisResultsResponse,
        EvaluationRequest,
        JobLifecycleStatus,
        RunComparisonResponse,
    )
    from backend.services.job_runner import VideoAnalysisJobRunner
    from backend.services.video_lab_service import VideoLabService
    from backend.services.video_library_service import stream_mp4_with_range
except ImportError:  # pragma: no cover
    from api.v1.dependencies import get_job_runner, get_video_lab_service
    from schemas.analytics import ApiErrorResponse, ApiResponse, PaginationMeta
    from schemas.video_lab import (
        AnalysisJobItem,
        AnalysisJobsResponse,
        AnalysisResultsResponse,
        EvaluationRequest,
        JobLifecycleStatus,
        RunComparisonResponse,
    )
    from services.job_runner import VideoAnalysisJobRunner
    from services.video_lab_service import VideoLabService
    from services.video_library_service import stream_mp4_with_range

router = APIRouter(prefix="/jobs", tags=["Analysis Jobs & Evaluation"])


def _parse_run_ids_csv(raw_ids: str) -> list[int]:
    parsed: list[int] = []
    for part in raw_ids.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        try:
            rid = int(cleaned)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "INVALID_RUN_IDS", "message": f"Invalid numeric run ID '{cleaned}'."},
            ) from exc
        if rid < 1:
            raise HTTPException(
                status_code=400,
                detail={"code": "INVALID_RUN_IDS", "message": "Run IDs must be positive integers."},
            )
        parsed.append(rid)
    if len(parsed) < 2:
        raise HTTPException(
            status_code=400,
            detail={"code": "MIN_RUNS_REQUIRED", "message": "Provide at least 2 run IDs to compare."},
        )
    return parsed


@router.get(
    "",
    response_model=ApiResponse[AnalysisJobsResponse],
    summary="List Video Test Lab analysis jobs",
)
def list_analysis_jobs(
    video_id: int | None = Query(default=None, ge=1),
    status: JobLifecycleStatus | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[AnalysisJobsResponse]:
    items, total = service.video_repo.list_jobs(
        video_id=video_id,
        status=status,
        limit=limit,
        offset=offset,
    )
    clean_items = [
        AnalysisJobItem(**{k: v for k, v in item.items() if k != "results_raw"})
        for item in items
    ]
    return ApiResponse(
        data=AnalysisJobsResponse(
            items=clean_items,
            pagination=PaginationMeta(
                total=total,
                limit=limit,
                offset=offset,
                returned=len(clean_items),
                has_more=(offset + len(clean_items)) < total,
            ),
        )
    )


@router.get(
    "/compare",
    response_model=ApiResponse[RunComparisonResponse],
    summary="Compare two or more pipeline runs side by side",
)
def compare_runs(
    run_ids: str = Query(..., description="Comma-separated numeric run IDs (e.g. `19,20`)."),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[RunComparisonResponse]:
    parsed = _parse_run_ids_csv(run_ids)
    data = service.compare_runs(parsed)
    return ApiResponse(data=RunComparisonResponse(**data))


@router.get(
    "/{run_id}",
    response_model=ApiResponse[AnalysisJobItem],
    responses={404: {"model": ApiErrorResponse}},
    summary="Get job status and real frame progress by run ID",
)
@router.get(
    "/{run_id}/progress",
    response_model=ApiResponse[AnalysisJobItem],
    responses={404: {"model": ApiErrorResponse}},
    summary="Get real frame processing progress for a run",
)
def get_job_progress(
    run_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[AnalysisJobItem]:
    job = service.video_repo.get_job_by_run_id(run_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": f"Analysis job for run #{run_id} not found."},
        )
    return ApiResponse(data=AnalysisJobItem(**{k: v for k, v in job.items() if k != "results_raw"}))


@router.post(
    "/{run_id}/cancel",
    response_model=ApiResponse[AnalysisJobItem],
    responses={404: {"model": ApiErrorResponse}},
    summary="Safely cancel a queued or active CV pipeline run",
)
def cancel_job(
    run_id: int = Path(..., ge=1),
    runner: VideoAnalysisJobRunner = Depends(get_job_runner),
) -> ApiResponse[AnalysisJobItem]:
    updated = runner.request_cancellation(run_id)
    if updated is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": f"Analysis job for run #{run_id} not found."},
        )
    return ApiResponse(data=AnalysisJobItem(**{k: v for k, v in updated.items() if k != "results_raw"}))


@router.get(
    "/{run_id}/results",
    response_model=ApiResponse[AnalysisResultsResponse],
    responses={404: {"model": ApiErrorResponse}},
    summary="Retrieve detection, tracking, crossing & color statistics for a run",
)
def get_job_results(
    run_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[AnalysisResultsResponse]:
    results = service.get_analysis_results(run_id)
    if results is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": f"Analysis job for run #{run_id} not found."},
        )
    return ApiResponse(data=AnalysisResultsResponse(**results))


@router.get(
    "/{run_id}/overlays",
    response_model=ApiResponse[dict],
    responses={404: {"model": ApiErrorResponse}},
    summary="Retrieve per-frame detection/SORT/color overlays captured during the run",
)
def get_job_overlays(
    run_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[dict]:
    overlays = service.load_run_overlays(run_id)
    if overlays is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "OVERLAYS_NOT_FOUND", "message": f"No overlays stored for run #{run_id}."},
        )
    return ApiResponse(data=overlays)


@router.get(
    "/{run_id}/annotated-video",
    summary="Stream annotated MP4 generated for a specific pipeline run",
)
@router.head(
    "/{run_id}/annotated-video",
    include_in_schema=False,
)
def stream_annotated_video(
    request: Request,
    run_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
):
    video_path = service.resolve_annotated_video_file(run_id)
    if video_path is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "ANNOTATED_VIDEO_NOT_FOUND",
                "message": f"No annotated MP4 video stored for run #{run_id}.",
            },
        )
    return stream_mp4_with_range(video_path, request)


@router.post(
    "/{run_id}/evaluate",
    response_model=ApiResponse[dict],
    responses={400: {"model": ApiErrorResponse}, 404: {"model": ApiErrorResponse}},
    summary="Evaluate a completed run against registered ground-truth annotations",
)
def evaluate_job(
    payload: EvaluationRequest,
    run_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[dict]:
    try:
        report = service.evaluate_run(run_id, payload)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "EVALUATION_NOT_POSSIBLE", "message": str(exc)},
        ) from exc
    if report is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": f"Analysis job for run #{run_id} not found."},
        )
    return ApiResponse(data=report)


@router.get(
    "/{run_id}/evaluation",
    response_model=ApiResponse[dict],
    responses={404: {"model": ApiErrorResponse}},
    summary="Get latest persisted evaluation report (or unavailable status)",
)
def get_job_evaluation(
    run_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[dict]:
    results = service.get_analysis_results(run_id)
    if results is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": f"Analysis job for run #{run_id} not found."},
        )
    return ApiResponse(data=results["evaluation"])


@router.get(
    "/{run_id}/export",
    responses={404: {"model": ApiErrorResponse}},
    summary="Export sanitized run summary JSON or crossing events CSV",
)
def export_job_report(
    run_id: int = Path(..., ge=1),
    format: Literal["json", "csv"] = Query(default="json"),
    service: VideoLabService = Depends(get_video_lab_service),
) -> Response:
    try:
        content, media_type, filename = service.export_run_report(run_id, export_format=format)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": str(exc)},
        ) from exc
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )
