"""SQLAlchemy ORM definitions matching `database/schema.sql`."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

try:
    from backend.database import Base
except ImportError:  # Allow running directly from inside backend/
    from database import Base

# Use Integer on SQLite test dialect so autoincrement works cleanly alongside Postgres BIGINT.
_BIGINT_PK = BigInteger().with_variant(Integer, "sqlite")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class VideoSource(Base):
    """Registered curated or uploaded MP4 video source with probed stream metadata."""

    __tablename__ = "video_sources"
    __table_args__ = (
        CheckConstraint(
            "storage_scope IN ('builtin', 'uploaded')", name="ck_video_sources_scope"
        ),
        Index("idx_video_sources_uploaded_at", "uploaded_at"),
    )

    id: Mapped[int] = mapped_column(_BIGINT_PK, primary_key=True, autoincrement=True)
    video_uuid: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), nullable=False, unique=True, default=lambda: str(uuid.uuid4())
    )
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    storage_scope: Mapped[str] = mapped_column(String(24), nullable=False, default="uploaded")
    container_format: Mapped[str] = mapped_column(String(64), nullable=False, default="mp4")
    video_codec: Mapped[str] = mapped_column(String(32), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    fps: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    is_eligible: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    ineligibility_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )


class PipelineRun(Base):
    """Represents one MP4 or live RTSP pipeline execution session."""

    __tablename__ = "pipeline_runs"
    __table_args__ = (
        CheckConstraint("source_type IN ('mp4', 'rtsp')", name="ck_pipeline_runs_source_type"),
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_pipeline_runs_status",
        ),
        Index("idx_pipeline_runs_started_at", "started_at"),
        Index("idx_pipeline_runs_camera_started_at", "camera_id", "started_at"),
        Index("idx_pipeline_runs_video_id", "video_id", "started_at"),
    )

    id: Mapped[int] = mapped_column(_BIGINT_PK, primary_key=True, autoincrement=True)
    run_uuid: Mapped[str] = mapped_column(String(36), nullable=False, unique=True)
    camera_id: Mapped[str] = mapped_column(String(64), nullable=False, default="camera-001")
    video_id: Mapped[int | None] = mapped_column(
        _BIGINT_PK, ForeignKey("video_sources.id", ondelete="SET NULL"), nullable=True
    )
    source_type: Mapped[str] = mapped_column(String(16), nullable=False)
    source_uri: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    segmentation_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    color_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    device: Mapped[str] = mapped_column(String(16), nullable=False, default="CPU")
    line_id: Mapped[str] = mapped_column(String(64), nullable=False)
    line_start_x: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    line_start_y: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    line_end_x: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    line_end_y: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    confidence_threshold: Mapped[float | None] = mapped_column(Float(precision=53), nullable=True)
    iou_threshold: Mapped[float | None] = mapped_column(Float(precision=53), nullable=True)
    sort_max_age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sort_min_hits: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sort_iou_threshold: Mapped[float | None] = mapped_column(Float(precision=53), nullable=True)
    crossing_hysteresis: Mapped[float | None] = mapped_column(Float(precision=53), nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="running")
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    expected_total_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    confirmed_tracks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_crossings: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processing_fps: Mapped[float] = mapped_column(Float(precision=53), nullable=False, default=0.0)
    elapsed_seconds: Mapped[float] = mapped_column(Float(precision=53), nullable=False, default=0.0)
    annotated_video_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    crossing_events: Mapped[list[VehicleCrossingEvent]] = relationship(
        back_populates="pipeline_run", cascade="all, delete-orphan"
    )


class VehicleCrossingEvent(Base):
    """Persisted unique vehicle line-crossing event with SORT track ID & color metadata."""

    __tablename__ = "vehicle_crossing_events"
    __table_args__ = (
        UniqueConstraint("event_uuid", name="uq_crossing_event_uuid"),
        UniqueConstraint("run_id", "line_id", "track_id", name="uq_crossing_run_line_track"),
        CheckConstraint("direction IN ('A_TO_B', 'B_TO_A')", name="ck_crossing_direction"),
        Index("idx_crossing_events_timestamp", "event_timestamp"),
        Index("idx_crossing_events_camera_timestamp", "camera_id", "event_timestamp"),
        Index("idx_crossing_events_class_color", "vehicle_class", "vehicle_color"),
        Index("idx_crossing_events_direction", "direction"),
        Index("idx_crossing_events_run_track", "run_id", "track_id"),
    )

    id: Mapped[int] = mapped_column(_BIGINT_PK, primary_key=True, autoincrement=True)
    event_uuid: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), nullable=False, default=lambda: str(uuid.uuid4())
    )
    run_id: Mapped[int] = mapped_column(
        _BIGINT_PK, ForeignKey("pipeline_runs.id", ondelete="CASCADE"), nullable=False
    )
    camera_id: Mapped[str] = mapped_column(String(64), nullable=False, default="camera-001")
    local_event_id: Mapped[int] = mapped_column(Integer, nullable=False)
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    line_id: Mapped[str] = mapped_column(String(64), nullable=False)
    vehicle_class: Mapped[str] = mapped_column(String(32), nullable=False)
    detection_confidence: Mapped[float] = mapped_column(
        Float(precision=53), nullable=False, default=0.0
    )
    vehicle_color: Mapped[str] = mapped_column(String(32), nullable=False, default="Unknown")
    color_confidence: Mapped[float] = mapped_column(
        Float(precision=53), nullable=False, default=0.0
    )
    color_sample_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    direction: Mapped[str] = mapped_column(String(16), nullable=False)
    crossing_x: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    crossing_y: Mapped[float] = mapped_column(Float(precision=53), nullable=False)
    frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    event_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
        server_default=func.now(),
    )

    pipeline_run: Mapped[PipelineRun] = relationship(back_populates="crossing_events")


class AnalysisJob(Base):
    """Persistent execution progress, queue state, and result summary for Video Test Lab runs."""

    __tablename__ = "analysis_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_analysis_jobs_status",
        ),
        Index("idx_analysis_jobs_video_created", "video_id", "created_at"),
        Index("idx_analysis_jobs_run_id", "run_id"),
    )

    id: Mapped[int] = mapped_column(_BIGINT_PK, primary_key=True, autoincrement=True)
    job_uuid: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), nullable=False, unique=True, default=lambda: str(uuid.uuid4())
    )
    video_id: Mapped[int] = mapped_column(
        _BIGINT_PK, ForeignKey("video_sources.id", ondelete="CASCADE"), nullable=False
    )
    run_id: Mapped[int | None] = mapped_column(
        _BIGINT_PK, ForeignKey("pipeline_runs.id", ondelete="SET NULL"), nullable=True
    )
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    current_frame: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    progress_percent: Mapped[float] = mapped_column(Float(precision=53), nullable=False, default=0.0)
    processing_fps: Mapped[float] = mapped_column(Float(precision=53), nullable=False, default=0.0)
    elapsed_seconds: Mapped[float] = mapped_column(Float(precision=53), nullable=False, default=0.0)
    eta_seconds: Mapped[float | None] = mapped_column(Float(precision=53), nullable=True)
    crossing_events_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    results_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    overlay_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    annotated_video_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
        server_default=func.now(),
    )


class GroundTruthAnnotation(Base):
    """Registered JSON ground-truth annotations linked to a VideoSource."""

    __tablename__ = "ground_truth_annotations"
    __table_args__ = (Index("idx_gt_annotations_video_created", "video_id", "created_at"),)

    id: Mapped[int] = mapped_column(_BIGINT_PK, primary_key=True, autoincrement=True)
    annotation_uuid: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), nullable=False, unique=True, default=lambda: str(uuid.uuid4())
    )
    video_id: Mapped[int] = mapped_column(
        _BIGINT_PK, ForeignKey("video_sources.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0")
    has_detections: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_tracks: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_colors: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_crossings: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    annotations_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )


class EvaluationReport(Base):
    """Persisted accuracy evaluation results against a registered GroundTruthAnnotation."""

    __tablename__ = "evaluation_reports"
    __table_args__ = (Index("idx_evaluation_reports_run_eval", "run_id", "evaluated_at"),)

    id: Mapped[int] = mapped_column(_BIGINT_PK, primary_key=True, autoincrement=True)
    report_uuid: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), nullable=False, unique=True, default=lambda: str(uuid.uuid4())
    )
    run_id: Mapped[int] = mapped_column(
        _BIGINT_PK, ForeignKey("pipeline_runs.id", ondelete="CASCADE"), nullable=False
    )
    video_id: Mapped[int] = mapped_column(
        _BIGINT_PK, ForeignKey("video_sources.id", ondelete="CASCADE"), nullable=False
    )
    annotation_id: Mapped[int] = mapped_column(
        _BIGINT_PK,
        ForeignKey("ground_truth_annotations.id", ondelete="CASCADE"),
        nullable=False,
    )
    iou_threshold: Mapped[float] = mapped_column(Float(precision=53), nullable=False, default=0.5)
    crossing_frame_tolerance: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    evaluated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )
