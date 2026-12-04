"""Pydantic schemas and strict validation models for Phase 7 REST API endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Generic, TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

T = TypeVar("T")


def utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def ensure_utc_datetime(value: datetime | None) -> datetime | None:
    """Normalize optional naive or offset datetimes into UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class TimelineInterval(str, Enum):
    """Supported PostgreSQL `date_trunc` timeline granularities."""

    MINUTE = "minute"
    HOUR = "hour"
    DAY = "day"


class DirectionType(str, Enum):
    """Supported bidirectional crossing directions."""

    A_TO_B = "A_TO_B"
    B_TO_A = "B_TO_A"


class ApiResponse(BaseModel, Generic[T]):
    """Uniform success envelope returned across all `/api/v1` endpoints."""

    success: bool = True
    data: T
    timestamp: datetime = Field(default_factory=utc_now)


class ApiErrorDetail(BaseModel):
    """Structured error detail object without credentials or stack traces."""

    code: str
    message: str
    details: Any | None = None
    timestamp: datetime = Field(default_factory=utc_now)


class ApiErrorResponse(BaseModel):
    """Uniform error envelope returned on validation, 404, 503, and 500 responses."""

    success: bool = False
    error: ApiErrorDetail


class AnalyticsFilterQuery(BaseModel):
    """Validated analytics query parameters shared across summary & breakdown endpoints."""

    model_config = ConfigDict(extra="forbid")

    start_time: datetime | None = Field(
        default=None, description="Inclusive UTC start timestamp filter (ISO-8601)."
    )
    end_time: datetime | None = Field(
        default=None, description="Inclusive UTC end timestamp filter (ISO-8601)."
    )
    camera_id: str | None = Field(default=None, min_length=1, max_length=64)
    line_id: str | None = Field(default=None, min_length=1, max_length=64)
    vehicle_class: str | None = Field(default=None, min_length=1, max_length=32)
    vehicle_color: str | None = Field(default=None, min_length=1, max_length=32)
    direction: DirectionType | None = Field(default=None)
    run_id: int | None = Field(default=None, ge=1)

    @field_validator("camera_id", "line_id", "vehicle_class", "vehicle_color", mode="before")
    @classmethod
    def _strip_optional_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            trimmed = value.strip()
            return trimmed or None
        return value

    @field_validator("start_time", "end_time")
    @classmethod
    def _normalize_utc(cls, value: datetime | None) -> datetime | None:
        return ensure_utc_datetime(value)

    @model_validator(mode="after")
    def _validate_time_range(self) -> AnalyticsFilterQuery:
        if self.start_time is not None and self.end_time is not None:
            if self.start_time > self.end_time:
                raise ValueError("start_time must be earlier than or equal to end_time.")
        return self

    def serialized_filters(self) -> dict[str, Any]:
        """Return clean JSON-serializable filter summary."""
        return {
            "start_time": self.start_time,
            "end_time": self.end_time,
            "camera_id": self.camera_id,
            "line_id": self.line_id,
            "vehicle_class": self.vehicle_class,
            "vehicle_color": self.vehicle_color,
            "direction": self.direction.value if self.direction is not None else None,
            "run_id": self.run_id,
        }


class TimelineQuery(AnalyticsFilterQuery):
    """Query parameters for `/api/v1/analytics/timeline`."""

    interval: TimelineInterval = Field(
        default=TimelineInterval.HOUR,
        description="Time aggregation bucket granularity (`minute`, `hour`, or `day`).",
    )


class RecentEventsQuery(AnalyticsFilterQuery):
    """Paginated query parameters for `/api/v1/events/recent`."""

    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class StreamComponentStatus(BaseModel):
    """Distinct operational status for a single streaming subsystem component."""

    status: str  # "online" | "ready" | "idle" | "offline" | "disabled" | "unknown"
    detail: str | None = None


class StreamHealthData(BaseModel):
    """Detailed non-secret streaming health separated across all backend subsystems."""

    mediamtx: dict[str, Any]
    rtsp_ingestion: dict[str, Any]
    webrtc_signaling: dict[str, Any] | None = None
    browser_playback: dict[str, Any]
    pipeline_processing: dict[str, Any]


class StreamPlaybackStatus(BaseModel):
    """Actual MediaMTX stream capability flags read from `video-ingestion/mediamtx.yml`."""

    rtsp_enabled: bool = False
    rtsp_url: str
    hls_enabled: bool = False
    webrtc_enabled: bool = False
    browser_playable: bool = False
    protocol: str | None = None
    webrtc_address: str | None = None
    webrtc_whep_url: str | None = None
    hls_url: str | None = None
    stream_active: bool = False
    mediamtx_reachable: bool = False
    config_path: str | None = None
    reason: str | None = None


class HealthStatusData(BaseModel):
    """Application liveness metadata returned by `GET /api/v1/health`."""

    status: str
    service: str
    version: str
    environment: str
    phase: str
    camera_id: str
    openvino_device: str
    database_configured: bool
    rtsp_url: str | None = None
    stream_playback: StreamPlaybackStatus | None = None


class DatabaseHealthData(BaseModel):
    """Database connectivity & latency probe returned by `GET /api/v1/health/database`."""

    status: str
    configured: bool
    connected: bool
    latency_ms: float | None = None
    database_name: str | None = None
    username: str | None = None
    server_version: str | None = None
    pool_stats: dict[str, Any] | None = None


class VehicleClassBreakdownItem(BaseModel):
    """Count and percentage share for a single vehicle class."""

    vehicle_class: str
    count: int
    percentage: float


class VehicleClassBreakdownResponse(BaseModel):
    """Payload returned by `GET /api/v1/analytics/vehicle-classes`."""

    total_crossings: int
    items: list[VehicleClassBreakdownItem]
    filters: dict[str, Any]


class VehicleColorBreakdownItem(BaseModel):
    """Count and percentage share for a vehicle body color (including `Unknown`)."""

    vehicle_color: str
    count: int
    percentage: float


class VehicleColorBreakdownResponse(BaseModel):
    """Payload returned by `GET /api/v1/analytics/vehicle-colors`."""

    total_crossings: int
    unknown_count: int
    items: list[VehicleColorBreakdownItem]
    filters: dict[str, Any]


class DirectionBreakdownItem(BaseModel):
    """Count and percentage share for a line-crossing direction (`A_TO_B` or `B_TO_A`)."""

    direction: DirectionType
    count: int
    percentage: float


class DirectionBreakdownResponse(BaseModel):
    """Payload returned by `GET /api/v1/analytics/directions`."""

    total_crossings: int
    a_to_b_count: int
    b_to_a_count: int
    items: list[DirectionBreakdownItem]
    filters: dict[str, Any]


class SummaryMetrics(BaseModel):
    """Top-level aggregate metrics matching database truth."""

    total_crossings: int
    distinct_run_tracks: int
    a_to_b_count: int
    b_to_a_count: int
    unique_cameras: int
    total_runs: int
    earliest_event_at: datetime | None = None
    latest_event_at: datetime | None = None


class SummaryResponse(BaseModel):
    """Payload returned by `GET /api/v1/analytics/summary`."""

    summary: SummaryMetrics
    by_vehicle_class: list[VehicleClassBreakdownItem]
    by_vehicle_color: list[VehicleColorBreakdownItem]
    by_direction: list[DirectionBreakdownItem]
    filters: dict[str, Any]


class TimelineBucketItem(BaseModel):
    """UTC time-bucketed crossing count record."""

    bucket_start: datetime
    total_crossings: int
    a_to_b_count: int
    b_to_a_count: int


class TimelineResponse(BaseModel):
    """Payload returned by `GET /api/v1/analytics/timeline`."""

    interval: TimelineInterval
    total_crossings: int
    buckets: list[TimelineBucketItem]
    filters: dict[str, Any]


class VehicleCrossingEventItem(BaseModel):
    """Detailed persisted vehicle crossing event representation."""

    id: int
    event_uuid: UUID
    run_id: int
    run_uuid: str | None = None
    camera_id: str
    local_event_id: int
    track_id: int
    line_id: str
    vehicle_class: str
    detection_confidence: float
    vehicle_color: str
    color_confidence: float
    color_sample_count: int
    direction: DirectionType
    crossing_x: float
    crossing_y: float
    frame_index: int | None = None
    event_timestamp: datetime
    created_at: datetime
    updated_at: datetime


class PaginationMeta(BaseModel):
    """Pagination metadata returned with list endpoints."""

    total: int
    limit: int
    offset: int
    returned: int
    has_more: bool


class RecentEventsResponse(BaseModel):
    """Payload returned by `GET /api/v1/events/recent`."""

    items: list[VehicleCrossingEventItem]
    pagination: PaginationMeta
    filters: dict[str, Any]


class PipelineRunItem(BaseModel):
    """Persisted CV pipeline execution session row from `pipeline_runs`."""

    id: int
    run_uuid: str
    camera_id: str
    video_id: int | None = None
    source_type: str
    source_uri: str
    model_name: str
    segmentation_model: str | None = None
    color_model: str | None = None
    device: str
    tracker_name: str = "SORT"
    line_id: str
    line_start_x: float
    line_start_y: float
    line_end_x: float
    line_end_y: float
    confidence_threshold: float | None = None
    iou_threshold: float | None = None
    sort_max_age: int | None = None
    sort_min_hits: int | None = None
    sort_iou_threshold: float | None = None
    crossing_hysteresis: float | None = None
    status: str
    total_frames: int
    processed_frames: int = 0
    expected_total_frames: int | None = None
    confirmed_tracks: int
    total_crossings: int
    processing_fps: float = 0.0
    elapsed_seconds: float = 0.0
    annotated_video_filename: str | None = None
    error_message: str | None = None
    started_at: datetime
    ended_at: datetime | None = None


class PipelineRunsResponse(BaseModel):
    """Payload returned by `GET /api/v1/runs`."""

    items: list[PipelineRunItem]
    pagination: PaginationMeta
    filters: dict[str, Any]
