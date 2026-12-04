"""Unit and live PostgreSQL integration tests for Phase 6 crossing persistence."""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import psycopg
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CV_DIR = PROJECT_ROOT / "computer-vision"
for p in (str(PROJECT_ROOT), str(CV_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.config import Settings, clear_settings_cache, redact_secrets  # noqa: E402
from backend.database import (  # noqa: E402
    check_database_connection,
    close_shared_pool,
    get_db_connection,
    get_shared_pool,
    init_shared_pool,
)
from backend.services.crossing_persistence import (  # noqa: E402
    CrossingEventRecord,
    CrossingPersistenceManager,
    CrossingRepository,
    DatabasePersistenceError,
    PipelineRunCreate,
)
from config import DetectionConfig, load_detection_config  # noqa: E402


def _make_sample_run(camera_id: str = "camera-test-01", run_uuid: str | None = None) -> PipelineRunCreate:
    return PipelineRunCreate(
        source_type="mp4",
        source_uri="videos/traffic.mp4",
        model_name="yolo26s",
        segmentation_model="carparts_yolo11n_seg",
        color_model="vehicle_color_classifier",
        device="CPU",
        line_id="line-1",
        line_start=(0.0, 216.0),
        line_end=(768.0, 216.0),
        camera_id=camera_id,
        run_uuid=run_uuid or str(uuid.uuid4()),
    )


def _make_sample_event(
    *,
    local_event_id: int = 1,
    track_id: int = 10,
    line_id: str = "line-1",
    vehicle_class: str = "Car",
    vehicle_color: str = "White",
    color_confidence: float = 0.85,
    color_sample_count: int = 3,
    direction: str = "A_TO_B",
    camera_id: str = "camera-test-01",
    event_timestamp: datetime | None = None,
    event_uuid: str | None = None,
) -> CrossingEventRecord:
    return CrossingEventRecord(
        local_event_id=local_event_id,
        track_id=track_id,
        line_id=line_id,
        vehicle_class=vehicle_class,
        detection_confidence=0.91,
        vehicle_color=vehicle_color,
        color_confidence=color_confidence,
        color_sample_count=color_sample_count,
        direction=direction,
        crossing_x=320.5,
        crossing_y=216.0,
        frame_index=100 + local_event_id,
        event_timestamp=event_timestamp or datetime.now(timezone.utc),
        camera_id=camera_id,
        event_uuid=event_uuid or str(uuid.uuid4()),
    )


# ---------------------------------------------------------------------------
# Unit tests (no live PostgreSQL server required)
# ---------------------------------------------------------------------------


def test_settings_validation_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify env config validation, connection string redaction, and safe summary."""
    secret_pw = "SuperSecret!Pass123"
    assert "***" in redact_secrets(f"postgresql://vehicle_admin:{secret_pw}@127.0.0.1:5432/db")
    assert secret_pw not in redact_secrets(f"user=vehicle_admin password={secret_pw} host=127.0.0.1")

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="Wildcard"):
        Settings()

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("CORS_ORIGINS", "http://127.0.0.1:5173")
    monkeypatch.setenv("DB_MIN_CONNECTIONS", "4")
    monkeypatch.setenv("DB_MAX_CONNECTIONS", "2")
    with pytest.raises(ValueError, match="DB_MAX_CONNECTIONS"):
        Settings()

    monkeypatch.setenv("DB_MIN_CONNECTIONS", "1")
    monkeypatch.setenv("DB_MAX_CONNECTIONS", "5")
    monkeypatch.setenv("DB_PASSWORD", secret_pw)
    monkeypatch.setenv("DATABASE_URL", "")
    settings = Settings()
    summary = settings.safe_summary()
    assert summary["database_configured"] is True
    assert secret_pw not in repr(settings)
    assert secret_pw not in str(summary)
    assert "host=127.0.0.1" in settings.resolve_psycopg_conninfo()
    clear_settings_cache()


def test_sqlite_repository_upsert_idempotency_and_summary(tmp_path: Path) -> None:
    """Verify idempotent upsert on `(run_id, line_id, track_id)`, Unknown color & summary."""
    db_file = tmp_path / "unit_crossings.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    manager = CrossingPersistenceManager(
        database_url=db_url,
        enabled=True,
        require_db=True,
        async_writes=False,
    )
    run_uuid = manager.start_run(_make_sample_run())
    assert run_uuid is not None
    assert manager.run_id is not None

    stable_uuid = str(uuid.uuid4())
    manager.record_crossing(
        _make_sample_event(
            local_event_id=1,
            track_id=7,
            vehicle_class="Car",
            vehicle_color="Unknown",
            color_confidence=0.0,
            color_sample_count=0,
            direction="A_TO_B",
            event_uuid=stable_uuid,
        )
    )
    # Refine color once later samples arrive for the same crossed track
    updated = manager.update_crossed_track_color(
        line_id="line-1",
        track_id=7,
        vehicle_color="Blue",
        color_confidence=0.88,
        color_sample_count=4,
        detection_confidence=0.93,
    )
    assert updated is True

    # Add second event that genuinely remains Unknown
    manager.record_crossing(
        _make_sample_event(
            local_event_id=2,
            track_id=9,
            vehicle_class="Truck",
            vehicle_color="Unknown",
            color_confidence=0.0,
            color_sample_count=0,
            direction="B_TO_A",
        )
    )
    telemetry = manager.finish_run(
        status="completed", total_frames=200, confirmed_tracks=2, total_crossings=2
    )
    assert telemetry["db_persisted_events"] == 2
    assert telemetry["db_pending_events"] == 0

    engine = create_engine(db_url, future=True)
    try:
        from sqlalchemy.orm import sessionmaker

        repo = CrossingRepository(sessionmaker(bind=engine, future=True))
        events = repo.list_crossing_events(run_id=manager.run_id)
        assert len(events) == 2
        by_track = {e.track_id: e for e in events}
        assert by_track[7].vehicle_color == "Blue"
        assert str(by_track[7].event_uuid) == stable_uuid
        assert by_track[9].vehicle_color == "Unknown"

        summary = repo.get_analytics_summary(run_id=manager.run_id)
        assert summary["total_crossings"] == 2
        assert summary["a_to_b_count"] == 1
        assert summary["b_to_a_count"] == 1
        assert summary["by_vehicle_class"] == {"Car": 1, "Truck": 1}
        assert summary["by_vehicle_color"] == {"Blue": 1, "Unknown": 1}
    finally:
        engine.dispose()


def test_async_queue_retry_rollback_and_flush_on_shutdown(tmp_path: Path) -> None:
    """Verify async bounded queue buffers failed DB writes cleanly and flushes after recovery."""
    db_file = tmp_path / "async_retry.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    manager = CrossingPersistenceManager(
        database_url=db_url,
        enabled=True,
        require_db=False,
        max_retries=2,
        async_writes=True,
        queue_maxsize=32,
    )
    manager.start_run(_make_sample_run())
    assert manager.repo is not None

    original_upsert = CrossingRepository.upsert_crossing_event
    attempts = {"count": 0}

    def flaky_upsert(self_repo: CrossingRepository, run_id: int, record: CrossingEventRecord) -> int:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise OperationalError("SELECT 1", {}, Exception("simulated transient connection drop"))
        return original_upsert(self_repo, run_id, record)

    with patch.object(
        CrossingRepository, "upsert_crossing_event", autospec=True, side_effect=flaky_upsert
    ):
        manager.record_crossing(_make_sample_event(local_event_id=1, track_id=42))
        telemetry = manager.finish_run(
            status="completed", total_frames=50, confirmed_tracks=1, total_crossings=1
        )

    assert attempts["count"] >= 3
    assert telemetry["db_failed_write_attempts"] >= 1
    assert telemetry["db_persisted_events"] == 1
    assert telemetry["db_pending_events"] == 0


def test_require_db_fails_fast_when_unconfigured() -> None:
    """Verify `require_db=True` raises `DatabasePersistenceError` when unconfigured."""
    manager = CrossingPersistenceManager(database_url="", enabled=True, require_db=True)
    with pytest.raises(DatabasePersistenceError):
        manager.start_run(_make_sample_run())


# ---------------------------------------------------------------------------
# Live PostgreSQL 19.0 Integration Tests (@pytest.mark.db_integration)
# ---------------------------------------------------------------------------


@pytest.mark.db_integration
def test_live_postgres_connectivity_and_shared_pool() -> None:
    """Verify live authenticated PostgreSQL 19.0 connection and singleton ConnectionPool."""
    pool_a = init_shared_pool()
    assert pool_a is not None
    pool_b = get_shared_pool()
    assert pool_b is pool_a

    health = check_database_connection()
    assert health["configured"] is True
    assert health["connected"] is True
    assert health["database_name"] == "vehicle_analytics"
    assert health["username"] == "vehicle_admin"
    assert "PostgreSQL 19" in str(health["server_version"])
    assert health["latency_ms"] is not None
    assert health["pool_stats"] is not None
    assert health["pool_stats"]["closed"] is False

    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT current_database() AS db, current_user AS usr, version() AS ver"
        ).fetchone()
    assert row is not None
    assert row["db"] == "vehicle_analytics"
    assert row["usr"] == "vehicle_admin"
    assert "PostgreSQL 19" in row["ver"]


@pytest.mark.db_integration
def test_live_postgres_schema_constraints_and_indexes() -> None:
    """Verify PostgreSQL tables, UUID uniqueness, camera_id column, FKs, and indexes."""
    init_shared_pool()
    with get_db_connection() as conn:
        cols = conn.execute(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name IN ('pipeline_runs', 'vehicle_crossing_events')
            """
        ).fetchall()
        col_set = {(r["table_name"], r["column_name"]) for r in cols}
        assert ("pipeline_runs", "camera_id") in col_set
        assert ("vehicle_crossing_events", "event_uuid") in col_set
        assert ("vehicle_crossing_events", "camera_id") in col_set
        assert ("vehicle_crossing_events", "vehicle_color") in col_set
        assert ("vehicle_crossing_events", "direction") in col_set

        cons = conn.execute(
            """
            SELECT table_name, constraint_name
            FROM information_schema.table_constraints
            WHERE table_schema = 'public'
              AND table_name = 'vehicle_crossing_events'
            """
        ).fetchall()
        con_names = {r["constraint_name"] for r in cons}
        assert "uq_crossing_event_uuid" in con_names
        assert "uq_crossing_run_line_track" in con_names

        idxs = conn.execute(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE schemaname = 'public'
              AND tablename = 'vehicle_crossing_events'
            """
        ).fetchall()
        idx_names = {r["indexname"] for r in idxs}
        assert "idx_crossing_events_timestamp" in idx_names
        assert "idx_crossing_events_camera_timestamp" in idx_names


@pytest.mark.db_integration
def test_live_postgres_crud_rollback_and_async_worker() -> None:
    """Verify real PostgreSQL async queue persistence, duplicate UUID protection, and rollback."""
    pool = init_shared_pool()
    assert pool is not None
    cam_id = f"cam-pgtest-{uuid.uuid4().hex[:8]}"
    manager = CrossingPersistenceManager(
        pool=pool,
        enabled=True,
        require_db=True,
        async_writes=True,
    )
    run_id: int | None = None
    try:
        manager.start_run(_make_sample_run(camera_id=cam_id))
        run_id = manager.run_id
        assert run_id is not None

        t0 = datetime.now(timezone.utc) - timedelta(seconds=20)
        shared_uuid = str(uuid.uuid4())
        manager.record_crossing(
            _make_sample_event(
                local_event_id=1,
                track_id=101,
                camera_id=cam_id,
                vehicle_class="Car",
                vehicle_color="Unknown",
                color_confidence=0.0,
                color_sample_count=0,
                direction="A_TO_B",
                event_timestamp=t0,
                event_uuid=shared_uuid,
            )
        )
        manager.update_crossed_track_color(
            line_id="line-1",
            track_id=101,
            vehicle_color="Silver",
            color_confidence=0.84,
            color_sample_count=5,
            detection_confidence=0.92,
        )
        manager.record_crossing(
            _make_sample_event(
                local_event_id=2,
                track_id=102,
                camera_id=cam_id,
                vehicle_class="Bus",
                vehicle_color="Unknown",
                color_confidence=0.0,
                color_sample_count=0,
                direction="B_TO_A",
                event_timestamp=t0 + timedelta(seconds=5),
            )
        )
        telemetry = manager.finish_run(
            status="completed", total_frames=120, confirmed_tracks=2, total_crossings=2
        )
        assert telemetry["db_persisted_events"] == 2
        assert telemetry["db_pending_events"] == 0

        # Verify duplicate event_uuid violates unique constraint cleanly and rolls back transaction
        with get_db_connection(pool=pool) as conn:
            with pytest.raises(psycopg.errors.UniqueViolation):
                with conn.transaction():
                    conn.execute(
                        """
                        INSERT INTO vehicle_crossing_events (
                            event_uuid, run_id, camera_id, local_event_id, track_id, line_id,
                            vehicle_class, detection_confidence, vehicle_color, color_confidence,
                            color_sample_count, direction, crossing_x, crossing_y, frame_index,
                            event_timestamp
                        )
                        VALUES (%s::uuid, %s, %s, 99, 999, 'line-1', 'Car', 0.9, 'Red', 0.9, 1, 'A_TO_B', 10.0, 20.0, 1, NOW())
                        """,
                        (shared_uuid, run_id, cam_id),
                    )
            # Confirm rollback left count cleanly at 2
            cnt = conn.execute(
                "SELECT COUNT(*) AS cnt FROM vehicle_crossing_events WHERE run_id = %s",
                (run_id,),
            ).fetchone()
            assert int((cnt or {})["cnt"]) == 2
    finally:
        if run_id is not None:
            with get_db_connection(pool=pool) as conn:
                with conn.transaction():
                    conn.execute("DELETE FROM pipeline_runs WHERE id = %s", (run_id,))


@pytest.mark.db_integration
def test_live_postgres_pipeline_local_video_persistence() -> None:
    """Run actual OpenVINO+SORT+Color pipeline on local traffic.mp4 and verify Postgres rows."""
    video_path = PROJECT_ROOT / "videos" / "traffic.mp4"
    if not video_path.is_file():
        pytest.skip("videos/traffic.mp4 not present")

    from pipeline import DetectionPipeline  # noqa: E402

    test_camera = f"cam-e2e-{uuid.uuid4().hex[:8]}"
    config: DetectionConfig = load_detection_config(
        show_display=False,
        enable_db_persistence=True,
        camera_id=test_camera,
    )
    pool = init_shared_pool()
    assert pool is not None

    pipeline = DetectionPipeline(
        config,
        enable_tracking=True,
        enable_color=True,
        enable_db=True,
        require_db=True,
    )
    run_id: int | None = None
    try:
        summary = pipeline.run(source=video_path, save_output=False)
        run_id = summary.db_run_id
        assert summary.db_enabled is True
        assert run_id is not None
        assert summary.total_crossings > 0
        assert summary.db_persisted_events == summary.total_crossings
        assert summary.db_pending_events == 0

        with get_db_connection(pool=pool) as conn:
            run_row = conn.execute(
                "SELECT * FROM pipeline_runs WHERE id = %s", (run_id,)
            ).fetchone()
            assert run_row is not None
            assert run_row["status"] == "completed"
            assert run_row["camera_id"] == test_camera
            assert int(run_row["total_crossings"]) == summary.total_crossings

            event_rows = conn.execute(
                "SELECT * FROM vehicle_crossing_events WHERE run_id = %s ORDER BY id ASC",
                (run_id,),
            ).fetchall()
            assert len(event_rows) == summary.total_crossings
            assert all(str(r["camera_id"]) == test_camera for r in event_rows)
            assert len({str(r["event_uuid"]) for r in event_rows}) == summary.total_crossings
    finally:
        if run_id is not None:
            with get_db_connection(pool=pool) as conn:
                with conn.transaction():
                    conn.execute("DELETE FROM pipeline_runs WHERE id = %s", (run_id,))
        close_shared_pool()
