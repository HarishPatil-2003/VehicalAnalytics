"""PostgreSQL persistence repository and async bounded-queue pipeline writer."""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import psycopg
from psycopg_pool import ConnectionPool
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

try:
    from backend.config import get_settings, normalize_psycopg_conninfo, redact_secrets
    from backend.database import (
        DatabaseUnavailableError,
        create_db_engine,
        create_psycopg_pool,
        get_db_connection,
        get_shared_pool,
        init_database_schema,
    )
    from backend.models.analytics import PipelineRun, VehicleCrossingEvent
except ImportError:  # Allow running directly from inside backend/
    from config import get_settings, normalize_psycopg_conninfo, redact_secrets
    from database import (
        DatabaseUnavailableError,
        create_db_engine,
        create_psycopg_pool,
        get_db_connection,
        get_shared_pool,
        init_database_schema,
    )
    from models.analytics import PipelineRun, VehicleCrossingEvent

LOGGER = logging.getLogger("vehicle_analytics.db_persistence")


class DatabasePersistenceError(RuntimeError):
    """Raised when required PostgreSQL persistence cannot initialize or write."""


@dataclass(frozen=True)
class PipelineRunCreate:
    """Metadata describing one pipeline run session."""

    source_type: str
    source_uri: str
    model_name: str
    device: str
    line_id: str
    line_start: tuple[float, float]
    line_end: tuple[float, float]
    camera_id: str = "camera-001"
    segmentation_model: str | None = None
    color_model: str | None = None
    run_uuid: str | None = None
    video_id: int | None = None
    confidence_threshold: float | None = None
    iou_threshold: float | None = None
    sort_max_age: int | None = None
    sort_min_hits: int | None = None
    sort_iou_threshold: float | None = None
    crossing_hysteresis: float | None = None
    expected_total_frames: int | None = None
    status: str = "running"


@dataclass(frozen=True)
class CrossingEventRecord:
    """Normalized vehicle crossing payload ready for database storage."""

    local_event_id: int
    track_id: int
    line_id: str
    vehicle_class: str
    detection_confidence: float
    vehicle_color: str
    color_confidence: float
    color_sample_count: int
    direction: str
    crossing_x: float
    crossing_y: float
    frame_index: int | None
    event_timestamp: datetime
    camera_id: str = "camera-001"
    event_uuid: str = field(default_factory=lambda: str(uuid.uuid4()))


def parse_event_timestamp(raw_timestamp: str | datetime) -> datetime:
    """Parse ISO-8601 timestamp strings into timezone-aware UTC `datetime`."""
    if isinstance(raw_timestamp, datetime):
        return (
            raw_timestamp.astimezone(timezone.utc)
            if raw_timestamp.tzinfo is not None
            else raw_timestamp.replace(tzinfo=timezone.utc)
        )
    text = raw_timestamp.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _row_to_event_model(row: dict[str, Any]) -> VehicleCrossingEvent:
    """Hydrate a detached `VehicleCrossingEvent` instance from a PostgreSQL dict row."""
    return VehicleCrossingEvent(
        id=int(row["id"]),
        event_uuid=str(row["event_uuid"]),
        run_id=int(row["run_id"]),
        camera_id=str(row["camera_id"]),
        local_event_id=int(row["local_event_id"]),
        track_id=int(row["track_id"]),
        line_id=str(row["line_id"]),
        vehicle_class=str(row["vehicle_class"]),
        detection_confidence=float(row["detection_confidence"]),
        vehicle_color=str(row["vehicle_color"]),
        color_confidence=float(row["color_confidence"]),
        color_sample_count=int(row["color_sample_count"]),
        direction=str(row["direction"]),
        crossing_x=float(row["crossing_x"]),
        crossing_y=float(row["crossing_y"]),
        frame_index=int(row["frame_index"]) if row["frame_index"] is not None else None,
        event_timestamp=row["event_timestamp"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class CrossingRepository:
    """Transactional repository backed by shared `psycopg_pool` (or SQLAlchemy for SQLite tests)."""

    def __init__(
        self,
        session_factory: sessionmaker[Session] | None = None,
        *,
        pool: ConnectionPool | None = None,
    ) -> None:
        if pool is None and session_factory is None:
            raise ValueError("CrossingRepository requires either a ConnectionPool or session_factory.")
        self.pool = pool
        self.session_factory = session_factory

    def create_run(self, payload: PipelineRunCreate) -> int:
        """Create and commit a `pipeline_runs` row, returning its surrogate `id`."""
        run_uuid = payload.run_uuid or str(uuid.uuid4())
        camera_id = (payload.camera_id or "camera-001").strip() or "camera-001"
        target_status = payload.status or "running"
        if self.pool is not None:
            with get_db_connection(pool=self.pool) as conn:
                with conn.transaction():
                    if payload.run_uuid:
                        existing_row = conn.execute(
                            """
                            UPDATE pipeline_runs
                            SET status = %s,
                                started_at = CASE
                                    WHEN %s = 'running' THEN NOW()
                                    ELSE started_at
                                END
                            WHERE run_uuid = %s
                            RETURNING id
                            """,
                            (target_status, target_status, run_uuid),
                        ).fetchone()
                        if existing_row is not None:
                            return int(existing_row["id"])
                    row = conn.execute(
                        """
                        INSERT INTO pipeline_runs (
                            run_uuid, camera_id, video_id, source_type, source_uri, model_name,
                            segmentation_model, color_model, device, line_id,
                            line_start_x, line_start_y, line_end_x, line_end_y,
                            confidence_threshold, iou_threshold, sort_max_age, sort_min_hits,
                            sort_iou_threshold, crossing_hysteresis, expected_total_frames,
                            status
                        )
                        VALUES (
                            %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s,
                            %s
                        )
                        ON CONFLICT (run_uuid) DO UPDATE
                            SET status = EXCLUDED.status,
                                started_at = CASE
                                    WHEN EXCLUDED.status = 'running' THEN NOW()
                                    ELSE pipeline_runs.started_at
                                END
                        RETURNING id
                        """,
                        (
                            run_uuid,
                            camera_id,
                            payload.video_id,
                            payload.source_type,
                            payload.source_uri,
                            payload.model_name,
                            payload.segmentation_model,
                            payload.color_model,
                            payload.device,
                            payload.line_id,
                            float(payload.line_start[0]),
                            float(payload.line_start[1]),
                            float(payload.line_end[0]),
                            float(payload.line_end[1]),
                            payload.confidence_threshold,
                            payload.iou_threshold,
                            payload.sort_max_age,
                            payload.sort_min_hits,
                            payload.sort_iou_threshold,
                            payload.crossing_hysteresis,
                            payload.expected_total_frames,
                            target_status,
                        ),
                    ).fetchone()
                    assert row is not None
                    return int(row["id"])

        assert self.session_factory is not None
        with self.session_factory.begin() as session:
            existing = session.execute(
                select(PipelineRun).where(PipelineRun.run_uuid == run_uuid)
            ).scalar_one_or_none()
            if existing is not None:
                existing.status = target_status
                if target_status == "running":
                    existing.started_at = datetime.now(timezone.utc)
                session.flush()
                return int(existing.id)
            orm_row = PipelineRun(
                run_uuid=run_uuid,
                camera_id=camera_id,
                video_id=payload.video_id,
                source_type=payload.source_type,
                source_uri=payload.source_uri,
                model_name=payload.model_name,
                segmentation_model=payload.segmentation_model,
                color_model=payload.color_model,
                device=payload.device,
                line_id=payload.line_id,
                line_start_x=float(payload.line_start[0]),
                line_start_y=float(payload.line_start[1]),
                line_end_x=float(payload.line_end[0]),
                line_end_y=float(payload.line_end[1]),
                confidence_threshold=payload.confidence_threshold,
                iou_threshold=payload.iou_threshold,
                sort_max_age=payload.sort_max_age,
                sort_min_hits=payload.sort_min_hits,
                sort_iou_threshold=payload.sort_iou_threshold,
                crossing_hysteresis=payload.crossing_hysteresis,
                expected_total_frames=payload.expected_total_frames,
                status=target_status,
            )
            session.add(orm_row)
            session.flush()
            return int(orm_row.id)

    def complete_run(
        self,
        run_id: int,
        status: str,
        total_frames: int,
        confirmed_tracks: int,
        total_crossings: int,
        *,
        processing_fps: float = 0.0,
        elapsed_seconds: float = 0.0,
        annotated_video_filename: str | None = None,
        error_message: str | None = None,
    ) -> None:
        """Finalize run status and aggregate counts cleanly."""
        if self.pool is not None:
            with get_db_connection(pool=self.pool) as conn:
                with conn.transaction():
                    conn.execute(
                        """
                        UPDATE pipeline_runs
                        SET status = %s,
                            total_frames = %s,
                            processed_frames = %s,
                            confirmed_tracks = %s,
                            total_crossings = %s,
                            processing_fps = %s,
                            elapsed_seconds = %s,
                            annotated_video_filename = COALESCE(%s, annotated_video_filename),
                            error_message = COALESCE(%s, error_message),
                            ended_at = NOW()
                        WHERE id = %s
                        """,
                        (
                            status,
                            int(total_frames),
                            int(total_frames),
                            int(confirmed_tracks),
                            int(total_crossings),
                            float(processing_fps),
                            float(elapsed_seconds),
                            annotated_video_filename,
                            error_message,
                            int(run_id),
                        ),
                    )
            return

        assert self.session_factory is not None
        with self.session_factory.begin() as session:
            run_row = session.get(PipelineRun, int(run_id))
            if run_row is None:
                return
            run_row.status = status
            run_row.total_frames = int(total_frames)
            run_row.processed_frames = int(total_frames)
            run_row.confirmed_tracks = int(confirmed_tracks)
            run_row.total_crossings = int(total_crossings)
            run_row.processing_fps = float(processing_fps)
            run_row.elapsed_seconds = float(elapsed_seconds)
            if annotated_video_filename is not None:
                run_row.annotated_video_filename = annotated_video_filename
            if error_message is not None:
                run_row.error_message = error_message
            run_row.ended_at = datetime.now(timezone.utc)

    def upsert_crossing_event(
        self,
        run_id: int,
        record: CrossingEventRecord,
    ) -> int:
        """Insert or atomically update a unique `(run_id, line_id, track_id)` crossing row."""
        now_utc = datetime.now(timezone.utc)
        camera_id = (record.camera_id or "camera-001").strip() or "camera-001"
        event_ts = parse_event_timestamp(record.event_timestamp)

        if self.pool is not None:
            with get_db_connection(pool=self.pool) as conn:
                with conn.transaction():
                    row = conn.execute(
                        """
                        INSERT INTO vehicle_crossing_events (
                            event_uuid, run_id, camera_id, local_event_id, track_id,
                            line_id, vehicle_class, detection_confidence, vehicle_color,
                            color_confidence, color_sample_count, direction,
                            crossing_x, crossing_y, frame_index, event_timestamp,
                            created_at, updated_at
                        )
                        VALUES (
                            %s::uuid, %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s
                        )
                        ON CONFLICT ON CONSTRAINT uq_crossing_run_line_track DO UPDATE
                            SET vehicle_color = EXCLUDED.vehicle_color,
                                color_confidence = EXCLUDED.color_confidence,
                                color_sample_count = EXCLUDED.color_sample_count,
                                detection_confidence = EXCLUDED.detection_confidence,
                                updated_at = EXCLUDED.updated_at
                        RETURNING id
                        """,
                        (
                            str(record.event_uuid),
                            int(run_id),
                            camera_id,
                            int(record.local_event_id),
                            int(record.track_id),
                            record.line_id,
                            record.vehicle_class,
                            float(record.detection_confidence),
                            record.vehicle_color,
                            float(record.color_confidence),
                            int(record.color_sample_count),
                            record.direction,
                            float(record.crossing_x),
                            float(record.crossing_y),
                            record.frame_index,
                            event_ts,
                            now_utc,
                            now_utc,
                        ),
                    ).fetchone()
                    assert row is not None
                    return int(row["id"])

        assert self.session_factory is not None
        with self.session_factory.begin() as session:
            existing = session.execute(
                select(VehicleCrossingEvent).where(
                    VehicleCrossingEvent.run_id == int(run_id),
                    VehicleCrossingEvent.line_id == record.line_id,
                    VehicleCrossingEvent.track_id == int(record.track_id),
                )
            ).scalar_one_or_none()

            if existing is not None:
                existing.vehicle_color = record.vehicle_color
                existing.color_confidence = float(record.color_confidence)
                existing.color_sample_count = int(record.color_sample_count)
                existing.detection_confidence = float(record.detection_confidence)
                existing.updated_at = now_utc
                session.flush()
                return int(existing.id)

            orm_row = VehicleCrossingEvent(
                event_uuid=str(record.event_uuid),
                run_id=int(run_id),
                camera_id=camera_id,
                local_event_id=int(record.local_event_id),
                track_id=int(record.track_id),
                line_id=record.line_id,
                vehicle_class=record.vehicle_class,
                detection_confidence=float(record.detection_confidence),
                vehicle_color=record.vehicle_color,
                color_confidence=float(record.color_confidence),
                color_sample_count=int(record.color_sample_count),
                direction=record.direction,
                crossing_x=float(record.crossing_x),
                crossing_y=float(record.crossing_y),
                frame_index=record.frame_index,
                event_timestamp=event_ts,
                created_at=now_utc,
                updated_at=now_utc,
            )
            session.add(orm_row)
            session.flush()
            return int(orm_row.id)

    def list_crossing_events(
        self,
        run_id: int | None = None,
        limit: int = 100,
    ) -> list[VehicleCrossingEvent]:
        """Return crossing events ordered chronologically (newest first)."""
        if self.pool is not None:
            with get_db_connection(pool=self.pool) as conn:
                if run_id is not None:
                    rows = conn.execute(
                        """
                        SELECT * FROM vehicle_crossing_events
                        WHERE run_id = %s
                        ORDER BY event_timestamp DESC, id DESC
                        LIMIT %s
                        """,
                        (int(run_id), int(limit)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM vehicle_crossing_events
                        ORDER BY event_timestamp DESC, id DESC
                        LIMIT %s
                        """,
                        (int(limit),),
                    ).fetchall()
                return [_row_to_event_model(r) for r in rows]

        assert self.session_factory is not None
        with self.session_factory() as session:
            stmt = select(VehicleCrossingEvent).order_by(
                VehicleCrossingEvent.event_timestamp.desc(),
                VehicleCrossingEvent.id.desc(),
            )
            if run_id is not None:
                stmt = stmt.where(VehicleCrossingEvent.run_id == int(run_id))
            stmt = stmt.limit(int(limit))
            orm_rows = list(session.execute(stmt).scalars().all())
            session.expunge_all()
            return orm_rows

    def get_analytics_summary(self, run_id: int | None = None) -> dict[str, Any]:
        """Compute aggregate counts by direction, vehicle class, and color from DB rows."""
        if self.pool is not None:
            with get_db_connection(pool=self.pool) as conn:
                where_sql = "WHERE run_id = %s" if run_id is not None else ""
                params: tuple[Any, ...] = (int(run_id),) if run_id is not None else ()

                dir_rows = conn.execute(
                    f"""
                    SELECT direction, COUNT(*) AS cnt
                    FROM vehicle_crossing_events
                    {where_sql}
                    GROUP BY direction
                    """,
                    params,
                ).fetchall()
                cls_rows = conn.execute(
                    f"""
                    SELECT vehicle_class, COUNT(*) AS cnt
                    FROM vehicle_crossing_events
                    {where_sql}
                    GROUP BY vehicle_class
                    """,
                    params,
                ).fetchall()
                col_rows = conn.execute(
                    f"""
                    SELECT COALESCE(NULLIF(BTRIM(vehicle_color), ''), 'Unknown') AS vehicle_color,
                           COUNT(*) AS cnt
                    FROM vehicle_crossing_events
                    {where_sql}
                    GROUP BY COALESCE(NULLIF(BTRIM(vehicle_color), ''), 'Unknown')
                    """,
                    params,
                ).fetchall()

            by_dir = {str(r["direction"]): int(r["cnt"]) for r in dir_rows}
            by_class = {str(r["vehicle_class"]): int(r["cnt"]) for r in cls_rows}
            by_color = {str(r["vehicle_color"]): int(r["cnt"]) for r in col_rows}
            return {
                "total_crossings": sum(by_dir.values()),
                "a_to_b_count": by_dir.get("A_TO_B", 0),
                "b_to_a_count": by_dir.get("B_TO_A", 0),
                "by_vehicle_class": by_class,
                "by_vehicle_color": by_color,
            }

        assert self.session_factory is not None
        with self.session_factory() as session:
            filters = [VehicleCrossingEvent.run_id == int(run_id)] if run_id is not None else []
            dir_rows = session.execute(
                select(VehicleCrossingEvent.direction, func.count(VehicleCrossingEvent.id))
                .where(*filters)
                .group_by(VehicleCrossingEvent.direction)
            ).all()
            by_dir = {str(d): int(c) for d, c in dir_rows}

            cls_rows = session.execute(
                select(VehicleCrossingEvent.vehicle_class, func.count(VehicleCrossingEvent.id))
                .where(*filters)
                .group_by(VehicleCrossingEvent.vehicle_class)
            ).all()
            by_class = {str(k): int(v) for k, v in cls_rows}

            col_rows = session.execute(
                select(VehicleCrossingEvent.vehicle_color, func.count(VehicleCrossingEvent.id))
                .where(*filters)
                .group_by(VehicleCrossingEvent.vehicle_color)
            ).all()
            by_color = {str(k or "Unknown"): int(v) for k, v in col_rows}

            return {
                "total_crossings": sum(by_dir.values()),
                "a_to_b_count": by_dir.get("A_TO_B", 0),
                "b_to_a_count": by_dir.get("B_TO_A", 0),
                "by_vehicle_class": by_class,
                "by_vehicle_color": by_color,
            }


class CrossingPersistenceManager:
    """Resilient pipeline persistence coordinator using shared pool + bounded async queue."""

    def __init__(
        self,
        database_url: str | None = None,
        enabled: bool = True,
        require_db: bool = False,
        max_retries: int = 3,
        connect_timeout: int = 5,
        pool: ConnectionPool | None = None,
        async_writes: bool = True,
        queue_maxsize: int = 256,
        run_uuid: str | None = None,
    ) -> None:
        self.database_url = database_url.strip() if database_url is not None else None
        self.enabled = bool(enabled)
        self.require_db = bool(require_db)
        self.max_retries = max(1, int(max_retries))
        self.connect_timeout = max(1, int(connect_timeout))
        self.async_writes = bool(async_writes)
        self.queue_maxsize = max(16, int(queue_maxsize))

        self._injected_pool = pool
        self.pool: ConnectionPool | None = None
        self._owns_pool: bool = False
        self.engine: Engine | None = None
        self.session_factory: sessionmaker[Session] | None = None
        self.repo: CrossingRepository | None = None

        self.run_uuid: str = run_uuid or str(uuid.uuid4())
        self.run_id: int | None = None
        self._run_payload: PipelineRunCreate | None = None

        self._lock = threading.RLock()
        self._pending_records: dict[tuple[str, int], CrossingEventRecord] = {}
        self._persisted_keys: set[tuple[str, int]] = set()
        self._known_records: dict[tuple[str, int], CrossingEventRecord] = {}
        self._write_queue: queue.Queue[tuple[str, int] | None] | None = None
        self._worker_thread: threading.Thread | None = None
        self._worker_error: DatabasePersistenceError | None = None
        self._stop_requested: bool = False
        self.dropped_queue_notifications: int = 0
        self.failed_write_attempts: int = 0
        self.is_active: bool = False

    def _is_sqlite_mode(self) -> bool:
        return bool(self.database_url and self.database_url.lower().startswith("sqlite"))

    def _can_attempt_connection(self) -> bool:
        if not self.enabled:
            return False
        if self._injected_pool is not None:
            return True
        if self._is_sqlite_mode():
            return True
        if self.database_url is not None:
            if not self.database_url:
                return False
            return bool(normalize_psycopg_conninfo(database_url=self.database_url))
        return get_settings().is_database_configured

    def _connect_and_init(self) -> bool:
        if not self._can_attempt_connection():
            return False
        try:
            if self._is_sqlite_mode():
                if self.engine is None:
                    self.engine = create_db_engine(
                        self.database_url, connect_timeout=self.connect_timeout
                    )
                    if self.engine is None:
                        return False
                    self.session_factory = sessionmaker(
                        autocommit=False, autoflush=False, bind=self.engine, future=True
                    )
                    self.repo = CrossingRepository(session_factory=self.session_factory)
                init_database_schema(engine=self.engine)
                return True

            if self._injected_pool is not None:
                self.pool = self._injected_pool
                self._owns_pool = False
                self.repo = CrossingRepository(pool=self.pool)
                return True

            settings = get_settings()
            if self.database_url is None or (
                normalize_psycopg_conninfo(database_url=self.database_url)
                == settings.resolve_psycopg_conninfo()
            ):
                shared = get_shared_pool()
                if shared is None:
                    return False
                self.pool = shared
                self._owns_pool = False
            else:
                if self.pool is None or self.pool.closed:
                    conninfo = normalize_psycopg_conninfo(
                        database_url=self.database_url,
                        connect_timeout=self.connect_timeout,
                    )
                    self.pool = create_psycopg_pool(
                        conninfo,
                        min_size=settings.db_min_connections,
                        max_size=settings.db_max_connections,
                        connect_timeout=self.connect_timeout,
                        statement_timeout_ms=settings.db_statement_timeout_ms,
                        name="vehicle-analytics-pipeline-pool",
                    )
                    self._owns_pool = True

            self.repo = CrossingRepository(pool=self.pool)
            return True
        except Exception as exc:
            self._teardown_connection()
            safe_err = redact_secrets(str(exc))
            if self.require_db:
                raise DatabasePersistenceError(
                    f"Failed to connect or initialize PostgreSQL database: {safe_err}"
                ) from exc
            LOGGER.warning("Database unavailable during initialization (%s); buffering locally.", safe_err)
            return False

    def _teardown_connection(self) -> None:
        if self._owns_pool and self.pool is not None:
            try:
                self.pool.close(timeout=2.0)
            except Exception:
                pass
        self.pool = None
        self._owns_pool = False
        if self.engine is not None:
            try:
                self.engine.dispose()
            except Exception:
                pass
        self.engine = None
        self.session_factory = None
        self.repo = None

    def _ensure_run_created(self) -> bool:
        if self.run_id is not None and self.repo is not None:
            return True
        if self._run_payload is None:
            return False
        for attempt in range(1, self.max_retries + 1):
            if not self._connect_and_init() or self.repo is None:
                if attempt < self.max_retries:
                    time.sleep(0.1 * attempt)
                continue
            try:
                self.run_id = self.repo.create_run(self._run_payload)
                return True
            except (SQLAlchemyError, psycopg.Error, DatabaseUnavailableError) as exc:
                with self._lock:
                    self.failed_write_attempts += 1
                LOGGER.warning(
                    "Database run creation attempt %d/%d failed: %s",
                    attempt,
                    self.max_retries,
                    redact_secrets(str(exc)),
                )
                self._teardown_connection()
                if attempt < self.max_retries:
                    time.sleep(0.1 * attempt)
        if self.require_db:
            raise DatabasePersistenceError("Unable to create pipeline run record in PostgreSQL.")
        return False

    def _start_worker(self) -> None:
        if not self.async_writes or self._worker_thread is not None:
            return
        self._stop_requested = False
        self._worker_error = None
        self._write_queue = queue.Queue(maxsize=self.queue_maxsize)
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name=f"crossing-db-writer-{self.run_uuid[:8]}",
            daemon=True,
        )
        self._worker_thread.start()

    def _stop_worker(self) -> None:
        worker = self._worker_thread
        wq = self._write_queue
        if worker is None or wq is None:
            return
        self._stop_requested = True
        try:
            wq.put(None, timeout=1.0)
        except queue.Full:  # pragma: no cover
            pass
        worker.join(timeout=max(5.0, float(self.connect_timeout) * 2.0))
        self._worker_thread = None
        self._write_queue = None

    def _worker_loop(self) -> None:
        assert self._write_queue is not None
        while True:
            try:
                item = self._write_queue.get(timeout=0.25)
            except queue.Empty:
                if self._stop_requested:
                    break
                continue
            try:
                if item is None:
                    break
                with self._lock:
                    record = self._pending_records.get(item)
                if record is not None:
                    self._write_with_retry(record)
            except DatabasePersistenceError as exc:
                self._worker_error = exc
            finally:
                self._write_queue.task_done()

    def start_run(self, payload: PipelineRunCreate) -> str | None:
        """Begin tracking a pipeline run in PostgreSQL if persistence is enabled."""
        if not self._can_attempt_connection():
            if self.require_db:
                raise DatabasePersistenceError(
                    "Database persistence is required, but PostgreSQL credentials/URL are not configured."
                )
            self.is_active = False
            return None

        self.is_active = True
        self._run_payload = PipelineRunCreate(
            source_type=payload.source_type,
            source_uri=payload.source_uri,
            model_name=payload.model_name,
            device=payload.device,
            line_id=payload.line_id,
            line_start=payload.line_start,
            line_end=payload.line_end,
            camera_id=payload.camera_id,
            segmentation_model=payload.segmentation_model,
            color_model=payload.color_model,
            run_uuid=self.run_uuid,
            video_id=payload.video_id,
            confidence_threshold=payload.confidence_threshold,
            iou_threshold=payload.iou_threshold,
            sort_max_age=payload.sort_max_age,
            sort_min_hits=payload.sort_min_hits,
            sort_iou_threshold=payload.sort_iou_threshold,
            crossing_hysteresis=payload.crossing_hysteresis,
            expected_total_frames=payload.expected_total_frames,
            status=payload.status,
        )
        if self._ensure_run_created():
            LOGGER.info(
                "PostgreSQL persistence active | run_id=%s run_uuid=%s camera_id=%s source=%s",
                self.run_id,
                self.run_uuid,
                payload.camera_id,
                payload.source_type,
            )
        self._start_worker()
        return self.run_uuid

    def _write_with_retry(self, record: CrossingEventRecord) -> bool:
        if not self._ensure_run_created() or self.repo is None or self.run_id is None:
            return False
        key = (record.line_id, int(record.track_id))
        for attempt in range(1, self.max_retries + 1):
            try:
                assert self.repo is not None and self.run_id is not None
                self.repo.upsert_crossing_event(self.run_id, record)
                with self._lock:
                    self._persisted_keys.add(key)
                    latest = self._pending_records.get(key)
                    if latest is None or (
                        latest.color_sample_count == record.color_sample_count
                        and latest.vehicle_color == record.vehicle_color
                    ):
                        self._pending_records.pop(key, None)
                return True
            except (SQLAlchemyError, psycopg.Error, DatabaseUnavailableError) as exc:
                with self._lock:
                    self.failed_write_attempts += 1
                LOGGER.warning(
                    "DB crossing write attempt %d/%d failed for track_id=%d: %s",
                    attempt,
                    self.max_retries,
                    record.track_id,
                    redact_secrets(str(exc)),
                )
                self._teardown_connection()
                if attempt < self.max_retries:
                    time.sleep(0.1 * attempt)
                    if not self._connect_and_init():
                        break
        if self.require_db:
            raise DatabasePersistenceError(
                f"Failed to persist crossing event for track_id={record.track_id}."
            )
        return False

    def _enqueue_or_write(self, key: tuple[str, int], record: CrossingEventRecord) -> bool:
        if self.async_writes and self._write_queue is not None and not self._stop_requested:
            try:
                self._write_queue.put_nowait(key)
                return True
            except queue.Full:
                with self._lock:
                    self.dropped_queue_notifications += 1
                LOGGER.warning(
                    "DB persistence queue full (maxsize=%d); track_id=%d retained in buffer.",
                    self.queue_maxsize,
                    record.track_id,
                )
                return False
        self.flush_pending()
        with self._lock:
            return key in self._persisted_keys

    def flush_pending(self) -> int:
        """Attempt to flush any buffered crossing events synchronously after transient failure."""
        if not self.is_active:
            return 0
        with self._lock:
            keys = list(self._pending_records.keys())
        flushed = 0
        for key in keys:
            with self._lock:
                rec = self._pending_records.get(key)
            if rec is None:
                continue
            if self._write_with_retry(rec):
                flushed += 1
            else:
                break
        return flushed

    def record_crossing(self, record: CrossingEventRecord) -> bool:
        """Queue a newly generated crossing event without blocking the video processing loop."""
        if not self.is_active:
            return False
        key = (record.line_id, int(record.track_id))
        with self._lock:
            self._known_records[key] = record
            self._pending_records[key] = record
        return self._enqueue_or_write(key, record)

    def update_crossed_track_color(
        self,
        line_id: str,
        track_id: int,
        vehicle_color: str,
        color_confidence: float,
        color_sample_count: int,
        detection_confidence: float,
    ) -> bool:
        """Refine color metadata on an already-recorded track without duplicating rows."""
        if not self.is_active:
            return False
        key = (line_id, int(track_id))
        with self._lock:
            prev = self._known_records.get(key)
            if prev is None:
                return False
            if (
                color_sample_count <= prev.color_sample_count
                and vehicle_color == prev.vehicle_color
            ):
                return False

            updated = CrossingEventRecord(
                local_event_id=prev.local_event_id,
                track_id=prev.track_id,
                line_id=prev.line_id,
                vehicle_class=prev.vehicle_class,
                detection_confidence=float(detection_confidence),
                vehicle_color=vehicle_color,
                color_confidence=float(color_confidence),
                color_sample_count=int(color_sample_count),
                direction=prev.direction,
                crossing_x=prev.crossing_x,
                crossing_y=prev.crossing_y,
                frame_index=prev.frame_index,
                event_timestamp=prev.event_timestamp,
                camera_id=prev.camera_id,
                event_uuid=prev.event_uuid,
            )
            self._known_records[key] = updated
            self._pending_records[key] = updated
        return self._enqueue_or_write(key, updated)

    def finish_run(
        self,
        status: str,
        total_frames: int,
        confirmed_tracks: int,
        total_crossings: int,
        *,
        processing_fps: float = 0.0,
        elapsed_seconds: float = 0.0,
        annotated_video_filename: str | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        """Drain queued events, flush buffered rows, finalize run metadata, and release resources."""
        if not self.is_active:
            return {
                "db_enabled": False,
                "db_run_uuid": None,
                "db_run_id": None,
                "db_persisted_events": 0,
                "db_pending_events": 0,
                "db_failed_write_attempts": 0,
                "db_dropped_queue_notifications": 0,
            }
        try:
            self._stop_worker()
            if self._worker_error is not None and self.require_db:
                raise self._worker_error
            self.flush_pending()
            if self.repo is not None and self.run_id is not None:
                try:
                    self.repo.complete_run(
                        run_id=self.run_id,
                        status=status,
                        total_frames=total_frames,
                        confirmed_tracks=confirmed_tracks,
                        total_crossings=total_crossings,
                        processing_fps=processing_fps,
                        elapsed_seconds=elapsed_seconds,
                        annotated_video_filename=annotated_video_filename,
                        error_message=error_message,
                    )
                except (SQLAlchemyError, psycopg.Error, DatabaseUnavailableError) as exc:
                    with self._lock:
                        self.failed_write_attempts += 1
                    LOGGER.warning(
                        "Failed to finalize pipeline_runs row id=%s: %s",
                        self.run_id,
                        redact_secrets(str(exc)),
                    )
            with self._lock:
                return {
                    "db_enabled": True,
                    "db_run_uuid": self.run_uuid,
                    "db_run_id": self.run_id,
                    "db_persisted_events": len(self._persisted_keys),
                    "db_pending_events": len(self._pending_records),
                    "db_failed_write_attempts": self.failed_write_attempts,
                    "db_dropped_queue_notifications": self.dropped_queue_notifications,
                }
        finally:
            self._teardown_connection()
