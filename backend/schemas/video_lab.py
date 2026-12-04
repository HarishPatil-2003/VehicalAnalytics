"""Pydantic schemas for Video Test Lab: library, upload, jobs, overlays, evaluation & compare."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

try:
    from backend.schemas.analytics import PaginationMeta, PipelineRunItem
except ImportError:  # pragma: no cover
    from schemas.analytics import PaginationMeta, PipelineRunItem


JobLifecycleStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class VideoSourceItem(BaseModel):
    """Sanitized video source metadata (never exposes server host filesystem paths)."""

    id: int
    video_uuid: UUID
    display_name: str
    original_filename: str
    stored_filename: str
    storage_scope: Literal["builtin", "uploaded"]
    container_format: str
    video_codec: str
    width: int
    height: int
    resolution: str
    duration_seconds: float
    fps: float
    total_frames: int
    file_size_bytes: int
    sha256: str
    is_eligible: bool
    ineligibility_reason: str | None = None
    uploaded_at: datetime
    stream_url: str
    has_ground_truth: bool = False
    annotation_count: int = 0
    runs_count: int = 0
    latest_run_id: int | None = None
    latest_run_status: str | None = None


class VideoListResponse(BaseModel):
    """Payload returned by `GET /api/v1/videos`."""

    items: list[VideoSourceItem]
    max_upload_size_mb: int
    allowed_extensions: list[str]
    allowed_codecs: list[str]
    available_openvino_devices: list[str]


class AnalysisLaunchRequest(BaseModel):
    """Validated pipeline configuration submitted when analyzing a registered video."""

    model_config = ConfigDict(extra="forbid")

    device: str | None = Field(default=None, min_length=1, max_length=32)
    confidence_threshold: float = Field(default=0.25, gt=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, gt=0.0, le=1.0)
    sort_max_age: int = Field(default=15, ge=0, le=120)
    sort_min_hits: int = Field(default=3, ge=1, le=30)
    sort_iou_threshold: float = Field(default=0.30, gt=0.0, le=1.0)
    crossing_hysteresis: float = Field(default=8.0, ge=0.0, le=200.0)
    line_id: str = Field(default="line-1", min_length=1, max_length=64)
    line_start_x: float | None = Field(default=None, ge=0.0)
    line_start_y: float | None = Field(default=None, ge=0.0)
    line_end_x: float | None = Field(default=None, ge=0.0)
    line_end_y: float | None = Field(default=None, ge=0.0)
    camera_id: str | None = Field(default=None, min_length=1, max_length=64)
    save_annotated_video: bool = True

    @field_validator("device", "line_id", "camera_id", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            trimmed = value.strip()
            return trimmed or None
        return value

    @model_validator(mode="after")
    def _validate_line_coordinates(self) -> AnalysisLaunchRequest:
        coords = (self.line_start_x, self.line_start_y, self.line_end_x, self.line_end_y)
        provided = [c is not None for c in coords]
        if any(provided) and not all(provided):
            raise ValueError(
                "All four line coordinates (line_start_x, line_start_y, line_end_x, line_end_y) "
                "must be supplied together."
            )
        if all(provided):
            if (self.line_start_x, self.line_start_y) == (self.line_end_x, self.line_end_y):
                raise ValueError("Counting line start and end points must be distinct.")
        return self


class AnalysisJobItem(BaseModel):
    """Persistent execution progress and lifecycle state for a Video Test Lab run."""

    id: int
    job_uuid: UUID
    video_id: int
    video_name: str | None = None
    run_id: int | None = None
    run_uuid: str | None = None
    status: JobLifecycleStatus
    total_frames: int
    processed_frames: int
    current_frame: int
    completed_percentage: float
    processing_fps: float
    elapsed_seconds: float
    eta_seconds: float | None = None
    crossing_events_generated: int
    cancel_requested: bool
    effective_config: dict[str, Any]
    has_overlay_telemetry: bool = False
    has_annotated_video: bool = False
    annotated_video_url: str | None = None
    last_error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    ended_at: datetime | None = None


class AnalysisJobsResponse(BaseModel):
    """Paginated list of Video Test Lab analysis jobs."""

    items: list[AnalysisJobItem]
    pagination: PaginationMeta


class AnalysisResultsResponse(BaseModel):
    """Completed analysis statistics and metadata for a Video Test Lab run."""

    job: AnalysisJobItem
    run: PipelineRunItem | None = None
    video: VideoSourceItem | None = None
    detection_stats: dict[str, Any]
    tracking_stats: dict[str, Any]
    crossing_stats: dict[str, Any]
    color_stats: dict[str, Any]
    evaluation: dict[str, Any]


class GroundTruthObjectAnnotation(BaseModel):
    """Single labelled ground-truth object bounding box on a video frame."""

    track_id: int | None = None
    class_name: str = Field(..., min_length=1, max_length=32)
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    color: str | None = Field(default=None, max_length=32)

    @model_validator(mode="after")
    def _validate_bbox(self) -> GroundTruthObjectAnnotation:
        x1, y1, x2, y2 = self.bbox
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"bbox must satisfy x2 > x1 and y2 > y1, got {self.bbox}")
        return self


class GroundTruthFrameAnnotation(BaseModel):
    """Ground-truth object annotations for one frame index."""

    frame_index: int = Field(..., ge=0)
    objects: list[GroundTruthObjectAnnotation] = Field(default_factory=list)


class GroundTruthCrossingAnnotation(BaseModel):
    """Ground-truth virtual line-crossing event on a video."""

    track_id: int | None = None
    class_name: str | None = Field(default=None, max_length=32)
    direction: Literal["A_TO_B", "B_TO_A"]
    frame_index: int = Field(..., ge=0)
    line_id: str | None = Field(default=None, max_length=64)


class GroundTruthAnnotationCreate(BaseModel):
    """Validated JSON ground-truth annotation payload submitted for a video."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="Ground Truth Set", min_length=1, max_length=160)
    schema_version: str = Field(default="1.0", min_length=1, max_length=32)
    frames: list[GroundTruthFrameAnnotation] = Field(default_factory=list)
    crossings: list[GroundTruthCrossingAnnotation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_non_empty_annotations(self) -> GroundTruthAnnotationCreate:
        has_objs = any(len(frame.objects) > 0 for frame in self.frames)
        if not has_objs and not self.crossings:
            raise ValueError(
                "Ground-truth annotation must contain at least one frame object or crossing event."
            )
        return self


class GroundTruthAnnotationItem(BaseModel):
    """Registered ground-truth annotation metadata summary."""

    id: int
    annotation_uuid: UUID
    video_id: int
    name: str
    schema_version: str
    has_detections: bool
    has_tracks: bool
    has_colors: bool
    has_crossings: bool
    annotated_frames: int
    annotated_objects: int
    annotated_crossings: int
    created_at: datetime


class EvaluationRequest(BaseModel):
    """Optional parameters for accuracy evaluation against ground truth."""

    model_config = ConfigDict(extra="forbid")

    annotation_id: int | None = Field(default=None, ge=1)
    iou_threshold: float = Field(default=0.5, ge=0.1, le=0.95)
    crossing_frame_tolerance: int = Field(default=10, ge=0, le=120)


class RunComparisonEntry(BaseModel):
    """Normalized run metrics returned in multi-run comparison."""

    run_id: int
    run_uuid: str
    video_id: int | None = None
    video_name: str
    status: str
    model_name: str
    segmentation_model: str | None = None
    color_model: str | None = None
    device: str
    confidence_threshold: float | None = None
    iou_threshold: float | None = None
    processing_fps: float
    total_frames: int
    elapsed_seconds: float
    total_detections: int
    frames_with_detections: int
    confirmed_tracks: int
    total_crossings: int
    a_to_b_count: int
    b_to_a_count: int
    vehicle_class_distribution: dict[str, int]
    color_distribution: dict[str, int]
    unknown_color_count: int
    evaluation: dict[str, Any] | None = None
    started_at: datetime
    ended_at: datetime | None = None


class RunComparisonResponse(BaseModel):
    """Side-by-side comparison payload across two or more runs."""

    runs: list[RunComparisonEntry]
    comparable_count: int
