"""Video Test Lab endpoints for multi-video library, upload, streaming, launch, & GT annotations."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Path, Request, UploadFile

LOGGER = logging.getLogger("vehicle_analytics.videos_api")

try:
    from backend.api.v1.dependencies import get_job_runner, get_video_lab_service
    from backend.schemas.analytics import ApiErrorResponse, ApiResponse
    from backend.schemas.video_lab import (
        AnalysisJobItem,
        AnalysisLaunchRequest,
        GroundTruthAnnotationCreate,
        GroundTruthAnnotationItem,
        VideoListResponse,
        VideoSourceItem,
    )
    from backend.services.evaluation_service import ANNOTATION_SCHEMA_SPEC
    from backend.services.job_runner import VideoAnalysisJobRunner
    from backend.services.video_lab_service import VideoLabService
    from backend.services.video_library_service import (
        VideoValidationError,
        stream_mp4_with_range,
    )
except ImportError:  # pragma: no cover
    from api.v1.dependencies import get_job_runner, get_video_lab_service
    from schemas.analytics import ApiErrorResponse, ApiResponse
    from schemas.video_lab import (
        AnalysisJobItem,
        AnalysisLaunchRequest,
        GroundTruthAnnotationCreate,
        GroundTruthAnnotationItem,
        VideoListResponse,
        VideoSourceItem,
    )
    from services.evaluation_service import ANNOTATION_SCHEMA_SPEC
    from services.job_runner import VideoAnalysisJobRunner
    from services.video_lab_service import VideoLabService
    from services.video_library_service import VideoValidationError, stream_mp4_with_range

router = APIRouter(prefix="/videos", tags=["Video Test Lab"])


@router.get(
    "",
    response_model=ApiResponse[VideoListResponse],
    summary="List registered test videos and server media limits",
)
def list_videos(
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[VideoListResponse]:
    """Return built-in and uploaded MP4 test videos with verified metadata."""
    return ApiResponse(data=VideoListResponse(**service.get_library_listing()))


@router.get(
    "/annotation-schema",
    response_model=ApiResponse[dict],
    summary="Documented JSON ground-truth annotation specification",
)
def get_annotation_schema() -> ApiResponse[dict]:
    """Return supported ground-truth schema, matching rules, and example payload."""
    return ApiResponse(data=ANNOTATION_SCHEMA_SPEC)


@router.post(
    "/upload",
    response_model=ApiResponse[VideoSourceItem],
    responses={400: {"model": ApiErrorResponse}, 413: {"model": ApiErrorResponse}},
    summary="Upload and validate a finite video file",
)
async def upload_video(
    file: UploadFile = File(..., description="Video file (.mp4, .mov, .mkv, .avi, .webm)."),
    display_name: str | None = Form(default=None),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[VideoSourceItem]:
    """Validate media container/codec/decoding via FFprobe + OpenCV and register safely."""
    try:
        item = await service.video_library.save_uploaded_video(
            file, display_name=display_name
        )
        return ApiResponse(data=VideoSourceItem(**item))
    except VideoValidationError as exc:
        LOGGER.warning(
            "Video upload validation rejected file=%s code=%s status=%s detail=%s",
            getattr(file, "filename", None),
            exc.code,
            exc.status_code,
            str(exc),
        )
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    except OSError as exc:
        LOGGER.exception("Video upload storage error for file=%s: %s", getattr(file, "filename", None), exc)
        raise HTTPException(
            status_code=507 if getattr(exc, "errno", None) == 28 else 500,
            detail={
                "code": "STORAGE_WRITE_FAILED",
                "message": "Server storage failed while saving uploaded video.",
            },
        ) from exc


@router.get(
    "/{video_id}",
    response_model=ApiResponse[VideoSourceItem],
    responses={404: {"model": ApiErrorResponse}},
    summary="Get registered video metadata by ID",
)
def get_video_detail(
    video_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[VideoSourceItem]:
    """Return metadata and run/annotation counts for a registered test video."""
    item = service.video_library.get_video(video_id)
    if item is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "VIDEO_NOT_FOUND", "message": f"Video #{video_id} not found."},
        )
    return ApiResponse(data=VideoSourceItem(**item))


@router.get(
    "/{video_id}/stream",
    summary="Byte-range stream registered MP4 video for timeline seeking",
)
@router.head(
    "/{video_id}/stream",
    include_in_schema=False,
)
def stream_video(
    request: Request,
    video_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
):
    """Stream registered MP4 bytes with HTTP 206 Range support cleanly without path exposure."""
    item = service.video_library.get_video(video_id)
    if item is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "VIDEO_NOT_FOUND", "message": f"Video #{video_id} not found."},
        )
    video_path = service.video_library.resolve_safe_video_file(item)
    return stream_mp4_with_range(video_path, request)


@router.post(
    "/{video_id}/analyze",
    status_code=202,
    response_model=ApiResponse[AnalysisJobItem],
    responses={400: {"model": ApiErrorResponse}, 404: {"model": ApiErrorResponse}},
    summary="Queue full CV pipeline analysis on a selected test video",
)
def start_video_analysis(
    payload: AnalysisLaunchRequest,
    video_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
    runner: VideoAnalysisJobRunner = Depends(get_job_runner),
) -> ApiResponse[AnalysisJobItem]:
    """Enqueue YOLO26s + SORT + LineCounter + YOLO11n-seg + MobileNetV3 analysis."""
    item = service.video_library.get_video(video_id)
    if item is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "VIDEO_NOT_FOUND", "message": f"Video #{video_id} not found."},
        )
    try:
        job = runner.enqueue_analysis(video_item=item, req=payload)
        return ApiResponse(data=AnalysisJobItem(**{k: v for k, v in job.items() if k != "results_raw"}))
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "INVALID_ANALYSIS_CONFIG", "message": str(exc)},
        ) from exc


@router.get(
    "/{video_id}/annotations",
    response_model=ApiResponse[list[GroundTruthAnnotationItem]],
    summary="List registered ground-truth annotation sets for a video",
)
def list_video_annotations(
    video_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[list[GroundTruthAnnotationItem]]:
    item = service.video_library.get_video(video_id)
    if item is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "VIDEO_NOT_FOUND", "message": f"Video #{video_id} not found."},
        )
    rows = service.video_repo.list_annotations_for_video(video_id)
    return ApiResponse(data=[GroundTruthAnnotationItem(**r) for r in rows])


@router.post(
    "/{video_id}/annotations",
    response_model=ApiResponse[GroundTruthAnnotationItem],
    responses={404: {"model": ApiErrorResponse}, 422: {"model": ApiErrorResponse}},
    summary="Register JSON ground-truth annotations for model accuracy evaluation",
)
def create_video_annotation(
    payload: GroundTruthAnnotationCreate,
    video_id: int = Path(..., ge=1),
    service: VideoLabService = Depends(get_video_lab_service),
) -> ApiResponse[GroundTruthAnnotationItem]:
    item = service.video_library.get_video(video_id)
    if item is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "VIDEO_NOT_FOUND", "message": f"Video #{video_id} not found."},
        )
    created = service.register_ground_truth(video_id, payload)
    return ApiResponse(data=GroundTruthAnnotationItem(**created))
