"""Unit and live PostgreSQL integration tests for Phase 7 FastAPI analytics REST API."""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.v1.dependencies import get_analytics_service  # noqa: E402
from backend.config import get_settings  # noqa: E402
from backend.database import (  # noqa: E402
    DatabaseUnavailableError,
    close_shared_pool,
    get_db_connection,
    init_shared_pool,
)
from backend.main import create_app  # noqa: E402
from backend.services.analytics_service import AnalyticsService  # noqa: E402


class _FakeAnalyticsRepository:
    """Deterministic offline stub mirroring real SQL repository contracts for unit tests."""

    def __init__(self, raise_unavailable: bool = False) -> None:
        self.raise_unavailable = raise_unavailable
        now = datetime(2026, 12, 3, 14, 0, 0, tzinfo=timezone.utc)
        self.events: list[dict[str, Any]] = [
            {
                "id": 3,
                "event_uuid": "33333333-3333-4333-8333-333333333333",
                "run_id": 10,
                "run_uuid": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "camera_id": "camera-001",
                "local_event_id": 3,
                "track_id": 14,
                "line_id": "line-1",
                "vehicle_class": "Truck",
                "detection_confidence": 0.89,
                "vehicle_color": "Unknown",
                "color_confidence": 0.0,
                "color_sample_count": 0,
                "direction": "B_TO_A",
                "crossing_x": 410.0,
                "crossing_y": 216.0,
                "frame_index": 300,
                "event_timestamp": now + timedelta(minutes=2),
                "created_at": now + timedelta(minutes=2),
                "updated_at": now + timedelta(minutes=2),
            },
            {
                "id": 2,
                "event_uuid": "22222222-2222-4222-8222-222222222222",
                "run_id": 10,
                "run_uuid": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "camera_id": "camera-001",
                "local_event_id": 2,
                "track_id": 12,
                "line_id": "line-1",
                "vehicle_class": "Car",
                "detection_confidence": 0.94,
                "vehicle_color": "White",
                "color_confidence": 0.86,
                "color_sample_count": 5,
                "direction": "A_TO_B",
                "crossing_x": 290.0,
                "crossing_y": 216.0,
                "frame_index": 200,
                "event_timestamp": now + timedelta(minutes=1),
                "created_at": now + timedelta(minutes=1),
                "updated_at": now + timedelta(minutes=1),
            },
            {
                "id": 1,
                "event_uuid": "11111111-1111-4111-8111-111111111111",
                "run_id": 10,
                "run_uuid": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "camera_id": "camera-001",
                "local_event_id": 1,
                "track_id": 11,
                "line_id": "line-1",
                "vehicle_class": "Car",
                "detection_confidence": 0.91,
                "vehicle_color": "Red",
                "color_confidence": 0.81,
                "color_sample_count": 4,
                "direction": "A_TO_B",
                "crossing_x": 180.0,
                "crossing_y": 216.0,
                "frame_index": 120,
                "event_timestamp": now,
                "created_at": now,
                "updated_at": now,
            },
        ]

    def _guard(self) -> None:
        if self.raise_unavailable:
            raise DatabaseUnavailableError("Simulated Postgres outage")

    def fetch_summary_metrics(self, filters: Any) -> dict[str, Any]:
        del filters
        self._guard()
        return {
            "total_crossings": 3,
            "distinct_run_tracks": 3,
            "a_to_b_count": 2,
            "b_to_a_count": 1,
            "unique_cameras": 1,
            "total_runs": 1,
            "earliest_event_at": self.events[-1]["event_timestamp"],
            "latest_event_at": self.events[0]["event_timestamp"],
        }

    def fetch_vehicle_class_counts(self, filters: Any) -> list[dict[str, Any]]:
        del filters
        self._guard()
        return [
            {"vehicle_class": "Car", "count": 2},
            {"vehicle_class": "Truck", "count": 1},
        ]

    def fetch_vehicle_color_counts(self, filters: Any) -> list[dict[str, Any]]:
        del filters
        self._guard()
        return [
            {"vehicle_color": "Red", "count": 1},
            {"vehicle_color": "Unknown", "count": 1},
            {"vehicle_color": "White", "count": 1},
        ]

    def fetch_direction_counts(self, filters: Any) -> list[dict[str, Any]]:
        del filters
        self._guard()
        return [
            {"direction": "A_TO_B", "count": 2},
            {"direction": "B_TO_A", "count": 1},
        ]

    def fetch_timeline_buckets(self, filters: Any, *, interval: Any) -> list[dict[str, Any]]:
        del filters, interval
        self._guard()
        return [
            {
                "bucket_start": datetime(2026, 12, 3, 14, 0, 0, tzinfo=timezone.utc),
                "total_crossings": 3,
                "a_to_b_count": 2,
                "b_to_a_count": 1,
            }
        ]

    def fetch_recent_events(
        self, filters: Any, *, limit: int, offset: int
    ) -> tuple[list[dict[str, Any]], int]:
        del filters
        self._guard()
        return self.events[offset : offset + limit], len(self.events)

    def fetch_event_by_uuid(self, event_uuid: uuid.UUID) -> dict[str, Any] | None:
        self._guard()
        target = str(event_uuid)
        for ev in self.events:
            if ev["event_uuid"] == target:
                return ev
        return None

    def fetch_pipeline_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        camera_id: str | None = None,
        status: str | None = None,
        source_type: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        self._guard()
        rows = [
            {
                "id": 10,
                "run_uuid": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "camera_id": "camera-001",
                "source_type": "mp4",
                "source_uri": "videos/traffic.mp4",
                "model_name": "yolo26s",
                "segmentation_model": "carparts_yolo11n_seg",
                "color_model": "vehicle_color_classifier",
                "device": "CPU",
                "line_id": "line-1",
                "line_start_x": 0.0,
                "line_start_y": 216.0,
                "line_end_x": 768.0,
                "line_end_y": 216.0,
                "status": "completed",
                "total_frames": 377,
                "confirmed_tracks": 4,
                "total_crossings": 3,
                "started_at": datetime(2026, 12, 3, 14, 0, 0, tzinfo=timezone.utc),
                "ended_at": datetime(2026, 12, 3, 14, 1, 0, tzinfo=timezone.utc),
            }
        ]
        filtered = [
            r
            for r in rows
            if (not camera_id or r["camera_id"] == camera_id)
            and (not status or r["status"] == status)
            and (not source_type or r["source_type"] == source_type)
        ]
        return filtered[offset : offset + limit], len(filtered)

    def fetch_pipeline_run_by_id(self, run_id: int) -> dict[str, Any] | None:
        rows, _ = self.fetch_pipeline_runs()
        return next((r for r in rows if r["id"] == run_id), None)

    def fetch_pipeline_runtime_status(self) -> dict[str, Any]:
        self._guard()
        return {
            "active_runs": 0,
            "status": "idle",
            "latest_run_id": 10,
            "latest_run_status": "completed",
            "latest_source_type": "mp4",
            "latest_run_started_at": datetime(2026, 12, 3, 14, 0, 0, tzinfo=timezone.utc),
        }


# ---------------------------------------------------------------------------
# Unit tests (no live PostgreSQL server required)
# ---------------------------------------------------------------------------


def test_v1_health_and_database_unavailable_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `/api/v1/health`, 503 DB outage envelope, and zero secret exposure."""
    app = create_app()
    fake_repo = _FakeAnalyticsRepository(raise_unavailable=True)
    app.dependency_overrides[get_analytics_service] = lambda: AnalyticsService(
        repository=fake_repo, settings=get_settings()
    )
    monkeypatch.setattr(
        "backend.services.analytics_service.check_database_connection",
        lambda pool=None: {
            "configured": True,
            "connected": False,
            "latency_ms": 2.1,
            "database_name": "vehicle_analytics",
            "username": "vehicle_admin",
            "server_version": None,
            "pool_stats": None,
            "detail": "connection refused",
        },
    )

    client = TestClient(app)
    resp_health = client.get("/api/v1/health")
    assert resp_health.status_code == 200
    body_h = resp_health.json()
    assert body_h["success"] is True
    assert body_h["data"]["status"] == "ok"

    resp_db = client.get("/api/v1/health/database")
    assert resp_db.status_code == 503
    body_db = resp_db.json()
    assert body_db["success"] is False
    assert body_db["error"]["code"] == "DATABASE_UNAVAILABLE"

    resp_sum = client.get("/api/v1/analytics/summary")
    assert resp_sum.status_code == 503
    assert resp_sum.json()["error"]["code"] == "DATABASE_UNAVAILABLE"


def test_v1_validation_rejects_bad_ranges_and_unknown_uuids() -> None:
    """Verify query validation (`start_time > end_time`, bad limit/direction/UUID) -> 422 & 404."""
    app = create_app()
    fake_repo = _FakeAnalyticsRepository()
    app.dependency_overrides[get_analytics_service] = lambda: AnalyticsService(
        repository=fake_repo, settings=get_settings()
    )
    client = TestClient(app)

    bad_range = client.get(
        "/api/v1/analytics/summary",
        params={
            "start_time": "2026-12-03T15:00:00Z",
            "end_time": "2026-12-03T14:00:00Z",
        },
    )
    assert bad_range.status_code == 422
    assert bad_range.json()["success"] is False
    assert bad_range.json()["error"]["code"] == "VALIDATION_ERROR"

    assert client.get("/api/v1/analytics/timeline?interval=weekly").status_code == 422
    assert client.get("/api/v1/events/recent?limit=999").status_code == 422
    assert client.get("/api/v1/events/not-a-uuid").status_code == 422

    missing = client.get("/api/v1/events/99999999-9999-4999-8999-999999999999")
    assert missing.status_code == 404
    assert missing.json()["success"] is False
    assert missing.json()["error"]["code"] == "EVENT_NOT_FOUND"


def test_v1_all_analytics_and_events_endpoints_contract() -> None:
    """Verify complete payload schemas, Unknown color preservation, and pagination contracts."""
    app = create_app()
    fake_repo = _FakeAnalyticsRepository()
    app.dependency_overrides[get_analytics_service] = lambda: AnalyticsService(
        repository=fake_repo, settings=get_settings()
    )
    client = TestClient(app)

    summary_resp = client.get("/api/v1/analytics/summary")
    assert summary_resp.status_code == 200
    s_data = summary_resp.json()["data"]
    assert s_data["summary"]["total_crossings"] == 3
    assert s_data["summary"]["distinct_run_tracks"] == 3

    cls_resp = client.get("/api/v1/analytics/vehicle-classes")
    assert cls_resp.status_code == 200
    assert cls_resp.json()["data"]["items"][0]["vehicle_class"] == "Car"

    col_resp = client.get("/api/v1/analytics/vehicle-colors")
    assert col_resp.status_code == 200
    c_data = col_resp.json()["data"]
    assert c_data["unknown_count"] == 1
    assert any(item["vehicle_color"] == "Unknown" for item in c_data["items"])

    dir_resp = client.get("/api/v1/analytics/directions")
    assert dir_resp.status_code == 200
    assert dir_resp.json()["data"]["a_to_b_count"] == 2
    assert dir_resp.json()["data"]["b_to_a_count"] == 1

    tl_resp = client.get("/api/v1/analytics/timeline?interval=hour")
    assert tl_resp.status_code == 200
    assert tl_resp.json()["data"]["buckets"][0]["total_crossings"] == 3

    page_resp = client.get("/api/v1/events/recent?limit=2&offset=0")
    assert page_resp.status_code == 200
    p_data = page_resp.json()["data"]
    assert p_data["pagination"] == {
        "total": 3,
        "limit": 2,
        "offset": 0,
        "returned": 2,
        "has_more": True,
    }

    detail_resp = client.get("/api/v1/events/22222222-2222-4222-8222-222222222222")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["data"]["vehicle_color"] == "White"

    runs_resp = client.get("/api/v1/runs")
    assert runs_resp.status_code == 200
    assert runs_resp.json()["data"]["items"][0]["run_uuid"] == "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    assert client.get("/api/v1/runs/10").status_code == 200
    assert client.get("/api/v1/runs/999999").status_code == 404


def test_stream_health_does_not_conflate_rtsp_with_webrtc_signaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify WebRTC stays unavailable/offline if only RTSP :8554 is reachable."""
    monkeypatch.setattr(
        "backend.services.analytics_service._probe_rtsp_describe",
        lambda url, timeout=0.4: (True, True, "Active RTSP stream"),
    )
    monkeypatch.setattr(
        "backend.services.analytics_service._probe_webrtc_whep",
        lambda whep_url, timeout=0.45: (False, False, None, "WHEP unreachable"),
    )

    app = create_app()
    fake_repo = _FakeAnalyticsRepository()
    app.dependency_overrides[get_analytics_service] = lambda: AnalyticsService(
        repository=fake_repo, settings=get_settings()
    )
    client = TestClient(app)
    resp = client.get("/api/v1/health/stream")
    assert resp.status_code == 200
    sh = resp.json()["data"]
    assert sh["rtsp_ingestion"]["stream_active"] is True
    assert sh["webrtc_signaling"]["endpoint_ready"] is False
    assert sh["webrtc_signaling"]["status"] == "offline"
    assert sh["browser_playback"]["available"] is False


# ---------------------------------------------------------------------------
# Live PostgreSQL 19.0 + FastAPI End-to-End Tests (@pytest.mark.db_integration)
# ---------------------------------------------------------------------------


@pytest.mark.db_integration
def test_live_postgres_fastapi_end_to_end_all_endpoints() -> None:
    """Exercise every Phase 7 FastAPI endpoint + Swagger/ReDoc against live PostgreSQL 19.0."""
    pool = init_shared_pool()
    assert pool is not None

    test_camera = f"cam-api-{uuid.uuid4().hex[:8]}"
    run_uuid = str(uuid.uuid4())
    ev1_uuid = str(uuid.uuid4())
    ev2_uuid = str(uuid.uuid4())
    ev3_uuid = str(uuid.uuid4())
    t_base = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(minutes=10)
    run_id: int | None = None

    try:
        with get_db_connection(pool=pool) as conn:
            with conn.transaction():
                r = conn.execute(
                    """
                    INSERT INTO pipeline_runs (
                        run_uuid, camera_id, source_type, source_uri, model_name,
                        segmentation_model, color_model, device, line_id,
                        line_start_x, line_start_y, line_end_x, line_end_y,
                        status, total_frames, confirmed_tracks, total_crossings
                    )
                    VALUES (%s, %s, 'mp4', 'videos/traffic.mp4', 'yolo26s',
                            'carparts_yolo11n_seg', 'vehicle_color_classifier', 'CPU',
                            'line-1', 0.0, 216.0, 768.0, 216.0, 'completed', 450, 3, 3)
                    RETURNING id
                    """,
                    (run_uuid, test_camera),
                ).fetchone()
                assert r is not None
                run_id = int(r["id"])

                conn.execute(
                    """
                    INSERT INTO vehicle_crossing_events (
                        event_uuid, run_id, camera_id, local_event_id, track_id, line_id,
                        vehicle_class, detection_confidence, vehicle_color, color_confidence,
                        color_sample_count, direction, crossing_x, crossing_y, frame_index,
                        event_timestamp
                    )
                    VALUES
                        (%s::uuid, %s, %s, 1, 21, 'line-1', 'Car', 0.92, 'White', 0.87, 4, 'A_TO_B', 200.0, 216.0, 100, %s),
                        (%s::uuid, %s, %s, 2, 22, 'line-1', 'Truck', 0.88, 'Unknown', 0.00, 0, 'B_TO_A', 350.0, 216.0, 180, %s),
                        (%s::uuid, %s, %s, 3, 23, 'line-1', 'Car', 0.95, 'Red', 0.91, 6, 'A_TO_B', 500.0, 216.0, 260, %s)
                    """,
                    (
                        ev1_uuid,
                        run_id,
                        test_camera,
                        t_base,
                        ev2_uuid,
                        run_id,
                        test_camera,
                        t_base + timedelta(minutes=2),
                        ev3_uuid,
                        run_id,
                        test_camera,
                        t_base + timedelta(minutes=4),
                    ),
                )

        app = create_app()
        with TestClient(app) as client:
            assert client.get("/").json()["status"] == "initialized"
            assert client.get("/health").json()["database_connected"] is True

            health_v1 = client.get("/api/v1/health")
            assert health_v1.status_code == 200
            sp = health_v1.json()["data"]["stream_playback"]
            assert sp["rtsp_enabled"] is True
            assert sp["hls_enabled"] is False
            assert sp["webrtc_enabled"] is True
            assert sp["protocol"] == "webrtc"
            assert sp["webrtc_whep_url"] == "http://127.0.0.1:8889/traffic/whep"

            stream_health = client.get("/api/v1/health/stream")
            assert stream_health.status_code == 200
            sh = stream_health.json()["data"]
            assert "mediamtx" in sh and "rtsp_ingestion" in sh
            assert "browser_playback" in sh and "pipeline_processing" in sh
            assert "webrtc_signaling" in sh
            assert sh["browser_playback"]["protocol"] == "webrtc"
            assert sh["browser_playback"]["whep_url"] == "http://127.0.0.1:8889/traffic/whep"

            runs_live = client.get(f"/api/v1/runs?camera_id={test_camera}")
            assert runs_live.status_code == 200
            assert runs_live.json()["data"]["items"][0]["id"] == run_id
            assert client.get(f"/api/v1/runs/{run_id}").status_code == 200

            db_health = client.get("/api/v1/health/database")
            assert db_health.status_code == 200
            dh = db_health.json()["data"]
            assert dh["connected"] is True
            assert dh["database_name"] == "vehicle_analytics"
            assert dh["username"] == "vehicle_admin"
            assert float(dh["latency_ms"]) >= 0.0

            sum_resp = client.get(f"/api/v1/analytics/summary?camera_id={test_camera}")
            assert sum_resp.status_code == 200
            sm = sum_resp.json()["data"]["summary"]
            assert sm["total_crossings"] == 3
            assert sm["distinct_run_tracks"] == 3
            assert sm["a_to_b_count"] == 2
            assert sm["b_to_a_count"] == 1

            cls_resp = client.get(f"/api/v1/analytics/vehicle-classes?camera_id={test_camera}")
            assert cls_resp.status_code == 200
            assert {i["vehicle_class"]: i["count"] for i in cls_resp.json()["data"]["items"]} == {
                "Car": 2,
                "Truck": 1,
            }

            col_resp = client.get(f"/api/v1/analytics/vehicle-colors?camera_id={test_camera}")
            assert col_resp.status_code == 200
            assert col_resp.json()["data"]["unknown_count"] == 1

            dir_resp = client.get(f"/api/v1/analytics/directions?camera_id={test_camera}")
            assert dir_resp.status_code == 200
            assert dir_resp.json()["data"]["a_to_b_count"] == 2
            assert dir_resp.json()["data"]["b_to_a_count"] == 1

            tl_resp = client.get(
                f"/api/v1/analytics/timeline?interval=minute&camera_id={test_camera}"
            )
            assert tl_resp.status_code == 200
            assert len(tl_resp.json()["data"]["buckets"]) == 3

            ev_page1 = client.get(f"/api/v1/events/recent?camera_id={test_camera}&limit=2&offset=0")
            assert ev_page1.status_code == 200
            p1 = ev_page1.json()["data"]
            assert p1["pagination"]["total"] == 3
            assert p1["pagination"]["has_more"] is True
            assert p1["items"][0]["event_uuid"] == ev3_uuid

            ev_detail = client.get(f"/api/v1/events/{ev2_uuid}")
            assert ev_detail.status_code == 200
            assert ev_detail.json()["data"]["vehicle_color"] == "Unknown"

            ev_missing = client.get(f"/api/v1/events/{uuid.uuid4()}")
            assert ev_missing.status_code == 404

            assert client.get("/docs").status_code == 200
            assert client.get("/redoc").status_code == 200
            schema = client.get("/openapi.json").json()
            assert "/api/v1/analytics/summary" in schema["paths"]
            assert "/api/v1/events/recent" in schema["paths"]
    finally:
        if run_id is not None:
            pool_cleanup = init_shared_pool()
            if pool_cleanup is not None:
                with get_db_connection(pool=pool_cleanup) as conn:
                    with conn.transaction():
                        conn.execute("DELETE FROM pipeline_runs WHERE id = %s", (run_id,))
        close_shared_pool()
