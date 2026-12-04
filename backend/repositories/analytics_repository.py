"""Parameterized PostgreSQL query repository for Phase 7 REST API analytics."""

from __future__ import annotations

from datetime import timezone
from typing import Any
from uuid import UUID

from psycopg_pool import ConnectionPool

try:
    from backend.database import get_db_connection
    from backend.schemas.analytics import AnalyticsFilterQuery, TimelineInterval
except ImportError:  # Allow running directly from inside backend/
    from database import get_db_connection
    from schemas.analytics import AnalyticsFilterQuery, TimelineInterval

_COLOR_EXPR = "COALESCE(NULLIF(BTRIM(e.vehicle_color), ''), 'Unknown')"

_ALLOWED_INTERVAL_SQL: dict[TimelineInterval, str] = {
    TimelineInterval.MINUTE: "minute",
    TimelineInterval.HOUR: "hour",
    TimelineInterval.DAY: "day",
}


def _to_utc(dt: Any) -> Any:
    if dt is None:
        return None
    if hasattr(dt, "tzinfo"):
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    return dt


def build_event_where_clause(
    filters: AnalyticsFilterQuery,
    *,
    alias: str = "e",
) -> tuple[str, list[Any]]:
    """Build parameterized SQL WHERE clause and parameter list safely."""
    clauses: list[str] = []
    params: list[Any] = []

    if filters.start_time is not None:
        clauses.append(f"{alias}.event_timestamp >= %s")
        params.append(filters.start_time)
    if filters.end_time is not None:
        clauses.append(f"{alias}.event_timestamp <= %s")
        params.append(filters.end_time)
    if filters.camera_id is not None:
        clauses.append(f"{alias}.camera_id = %s")
        params.append(filters.camera_id)
    if filters.line_id is not None:
        clauses.append(f"{alias}.line_id = %s")
        params.append(filters.line_id)
    if filters.vehicle_class is not None:
        clauses.append(f"LOWER({alias}.vehicle_class) = LOWER(%s)")
        params.append(filters.vehicle_class)
    if filters.vehicle_color is not None:
        clauses.append(f"LOWER(COALESCE(NULLIF(BTRIM({alias}.vehicle_color), ''), 'Unknown')) = LOWER(%s)")
        params.append(filters.vehicle_color)
    if filters.direction is not None:
        clauses.append(f"{alias}.direction = %s")
        params.append(filters.direction.value)
    if filters.run_id is not None:
        clauses.append(f"{alias}.run_id = %s")
        params.append(int(filters.run_id))

    if not clauses:
        return "", params
    return "WHERE " + " AND ".join(clauses), params


def _normalize_event_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "event_uuid": str(row["event_uuid"]),
        "run_id": int(row["run_id"]),
        "run_uuid": str(row["run_uuid"]) if row.get("run_uuid") is not None else None,
        "camera_id": str(row["camera_id"]),
        "local_event_id": int(row["local_event_id"]),
        "track_id": int(row["track_id"]),
        "line_id": str(row["line_id"]),
        "vehicle_class": str(row["vehicle_class"]),
        "detection_confidence": float(row["detection_confidence"]),
        "vehicle_color": str(row["vehicle_color"] or "Unknown"),
        "color_confidence": float(row["color_confidence"]),
        "color_sample_count": int(row["color_sample_count"]),
        "direction": str(row["direction"]),
        "crossing_x": float(row["crossing_x"]),
        "crossing_y": float(row["crossing_y"]),
        "frame_index": int(row["frame_index"]) if row.get("frame_index") is not None else None,
        "event_timestamp": _to_utc(row["event_timestamp"]),
        "created_at": _to_utc(row["created_at"]),
        "updated_at": _to_utc(row["updated_at"]),
    }


class AnalyticsRepository:
    """Read-only analytical query repository sharing the global PostgreSQL ConnectionPool."""

    def __init__(self, pool: ConnectionPool | None = None) -> None:
        self.pool = pool

    def fetch_summary_metrics(self, filters: AnalyticsFilterQuery) -> dict[str, Any]:
        """Compute total crossings, scoped unique `(run_id, track_id)`, directions & bounds."""
        where_sql, params = build_event_where_clause(filters, alias="e")
        sql = f"""
            SELECT
                COUNT(*)::BIGINT AS total_crossings,
                COUNT(DISTINCT (e.run_id, e.track_id))::BIGINT AS distinct_run_tracks,
                COALESCE(SUM(CASE WHEN e.direction = 'A_TO_B' THEN 1 ELSE 0 END), 0)::BIGINT AS a_to_b_count,
                COALESCE(SUM(CASE WHEN e.direction = 'B_TO_A' THEN 1 ELSE 0 END), 0)::BIGINT AS b_to_a_count,
                COUNT(DISTINCT e.camera_id)::BIGINT AS unique_cameras,
                MIN(e.event_timestamp) AS earliest_event_at,
                MAX(e.event_timestamp) AS latest_event_at
            FROM vehicle_crossing_events e
            {where_sql}
        """

        runs_clauses: list[str] = []
        runs_params: list[Any] = []
        if filters.camera_id is not None:
            runs_clauses.append("r.camera_id = %s")
            runs_params.append(filters.camera_id)
        if filters.run_id is not None:
            runs_clauses.append("r.id = %s")
            runs_params.append(int(filters.run_id))
        if filters.line_id is not None:
            runs_clauses.append("r.line_id = %s")
            runs_params.append(filters.line_id)
        runs_where = ("WHERE " + " AND ".join(runs_clauses)) if runs_clauses else ""

        with get_db_connection(pool=self.pool) as conn:
            row = dict(conn.execute(sql, tuple(params)).fetchone() or {})
            runs_row = dict(
                conn.execute(
                    f"SELECT COUNT(*)::BIGINT AS total_runs FROM pipeline_runs r {runs_where}",
                    tuple(runs_params),
                ).fetchone()
                or {}
            )

        return {
            "total_crossings": int(row.get("total_crossings", 0)),
            "distinct_run_tracks": int(row.get("distinct_run_tracks", 0)),
            "a_to_b_count": int(row.get("a_to_b_count", 0)),
            "b_to_a_count": int(row.get("b_to_a_count", 0)),
            "unique_cameras": int(row.get("unique_cameras", 0)),
            "total_runs": int(runs_row.get("total_runs", 0)),
            "earliest_event_at": _to_utc(row.get("earliest_event_at")),
            "latest_event_at": _to_utc(row.get("latest_event_at")),
        }

    def fetch_vehicle_class_counts(self, filters: AnalyticsFilterQuery) -> list[dict[str, Any]]:
        """Group crossing events by `vehicle_class` ordered by frequency."""
        where_sql, params = build_event_where_clause(filters, alias="e")
        sql = f"""
            SELECT e.vehicle_class, COUNT(*)::BIGINT AS count
            FROM vehicle_crossing_events e
            {where_sql}
            GROUP BY e.vehicle_class
            ORDER BY count DESC, e.vehicle_class ASC
        """
        with get_db_connection(pool=self.pool) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [{"vehicle_class": str(r["vehicle_class"]), "count": int(r["count"])} for r in rows]

    def fetch_vehicle_color_counts(self, filters: AnalyticsFilterQuery) -> list[dict[str, Any]]:
        """Group crossing events by normalized `vehicle_color` preserving `'Unknown'`."""
        where_sql, params = build_event_where_clause(filters, alias="e")
        sql = f"""
            SELECT {_COLOR_EXPR} AS vehicle_color, COUNT(*)::BIGINT AS count
            FROM vehicle_crossing_events e
            {where_sql}
            GROUP BY {_COLOR_EXPR}
            ORDER BY count DESC, vehicle_color ASC
        """
        with get_db_connection(pool=self.pool) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [{"vehicle_color": str(r["vehicle_color"]), "count": int(r["count"])} for r in rows]

    def fetch_direction_counts(self, filters: AnalyticsFilterQuery) -> list[dict[str, Any]]:
        """Group crossing events by direction (`A_TO_B` / `B_TO_A`)."""
        where_sql, params = build_event_where_clause(filters, alias="e")
        sql = f"""
            SELECT e.direction, COUNT(*)::BIGINT AS count
            FROM vehicle_crossing_events e
            {where_sql}
            GROUP BY e.direction
            ORDER BY e.direction ASC
        """
        with get_db_connection(pool=self.pool) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [{"direction": str(r["direction"]), "count": int(r["count"])} for r in rows]

    def fetch_timeline_buckets(
        self,
        filters: AnalyticsFilterQuery,
        *,
        interval: TimelineInterval,
    ) -> list[dict[str, Any]]:
        """Aggregate crossing events into UTC chronological `date_trunc` buckets."""
        trunc_unit = _ALLOWED_INTERVAL_SQL[interval]
        where_sql, params = build_event_where_clause(filters, alias="e")
        sql = f"""
            SELECT
                (DATE_TRUNC(%s, e.event_timestamp AT TIME ZONE 'UTC') AT TIME ZONE 'UTC') AS bucket_start,
                COUNT(*)::BIGINT AS total_crossings,
                COALESCE(SUM(CASE WHEN e.direction = 'A_TO_B' THEN 1 ELSE 0 END), 0)::BIGINT AS a_to_b_count,
                COALESCE(SUM(CASE WHEN e.direction = 'B_TO_A' THEN 1 ELSE 0 END), 0)::BIGINT AS b_to_a_count
            FROM vehicle_crossing_events e
            {where_sql}
            GROUP BY 1
            ORDER BY 1 ASC
        """
        with get_db_connection(pool=self.pool) as conn:
            rows = conn.execute(sql, tuple([trunc_unit] + params)).fetchall()
        return [
            {
                "bucket_start": _to_utc(r["bucket_start"]),
                "total_crossings": int(r["total_crossings"]),
                "a_to_b_count": int(r["a_to_b_count"]),
                "b_to_a_count": int(r["b_to_a_count"]),
            }
            for r in rows
        ]

    def fetch_recent_events(
        self,
        filters: AnalyticsFilterQuery,
        *,
        limit: int,
        offset: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated events ordered chronologically (`event_timestamp DESC, id DESC`)."""
        where_sql, params = build_event_where_clause(filters, alias="e")
        count_sql = f"SELECT COUNT(*)::BIGINT AS total FROM vehicle_crossing_events e {where_sql}"
        list_sql = f"""
            SELECT
                e.id,
                e.event_uuid,
                e.run_id,
                r.run_uuid,
                e.camera_id,
                e.local_event_id,
                e.track_id,
                e.line_id,
                e.vehicle_class,
                e.detection_confidence,
                {_COLOR_EXPR} AS vehicle_color,
                e.color_confidence,
                e.color_sample_count,
                e.direction,
                e.crossing_x,
                e.crossing_y,
                e.frame_index,
                e.event_timestamp,
                e.created_at,
                e.updated_at
            FROM vehicle_crossing_events e
            LEFT JOIN pipeline_runs r ON r.id = e.run_id
            {where_sql}
            ORDER BY e.event_timestamp DESC, e.id DESC
            LIMIT %s OFFSET %s
        """
        with get_db_connection(pool=self.pool) as conn:
            total_row = conn.execute(count_sql, tuple(params)).fetchone()
            total = int((total_row or {}).get("total", 0))
            rows = conn.execute(list_sql, tuple(params + [int(limit), int(offset)])).fetchall()
        return [_normalize_event_row(dict(r)) for r in rows], total

    def fetch_event_by_uuid(self, event_uuid: UUID) -> dict[str, Any] | None:
        """Fetch a single persisted crossing event by its public UUID."""
        sql = f"""
            SELECT
                e.id,
                e.event_uuid,
                e.run_id,
                r.run_uuid,
                e.camera_id,
                e.local_event_id,
                e.track_id,
                e.line_id,
                e.vehicle_class,
                e.detection_confidence,
                {_COLOR_EXPR} AS vehicle_color,
                e.color_confidence,
                e.color_sample_count,
                e.direction,
                e.crossing_x,
                e.crossing_y,
                e.frame_index,
                e.event_timestamp,
                e.created_at,
                e.updated_at
            FROM vehicle_crossing_events e
            LEFT JOIN pipeline_runs r ON r.id = e.run_id
            WHERE e.event_uuid = %s::uuid
        """
        with get_db_connection(pool=self.pool) as conn:
            row = conn.execute(sql, (str(event_uuid),)).fetchone()
        return _normalize_event_row(dict(row)) if row is not None else None

    def fetch_pipeline_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        camera_id: str | None = None,
        status: str | None = None,
        source_type: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated `pipeline_runs` rows ordered newest-first (`started_at DESC, id DESC`)."""
        clauses: list[str] = []
        params: list[Any] = []
        if camera_id:
            clauses.append("r.camera_id = %s")
            params.append(camera_id.strip())
        if status:
            clauses.append("r.status = %s")
            params.append(status.strip().lower())
        if source_type:
            clauses.append("r.source_type = %s")
            params.append(source_type.strip().lower())
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

        count_sql = f"SELECT COUNT(*)::BIGINT AS total FROM pipeline_runs r {where_sql}"
        list_sql = f"""
            SELECT
                r.id, r.run_uuid, r.camera_id, r.video_id, r.source_type, r.source_uri,
                r.model_name, r.segmentation_model, r.color_model, r.device,
                r.line_id, r.line_start_x, r.line_start_y, r.line_end_x, r.line_end_y,
                r.confidence_threshold, r.iou_threshold, r.sort_max_age, r.sort_min_hits,
                r.sort_iou_threshold, r.crossing_hysteresis,
                r.status, r.total_frames, r.processed_frames, r.expected_total_frames,
                r.confirmed_tracks, r.total_crossings, r.processing_fps, r.elapsed_seconds,
                r.annotated_video_filename, r.error_message,
                r.started_at, r.ended_at
            FROM pipeline_runs r
            {where_sql}
            ORDER BY r.started_at DESC, r.id DESC
            LIMIT %s OFFSET %s
        """
        with get_db_connection(pool=self.pool) as conn:
            total_row = conn.execute(count_sql, tuple(params)).fetchone()
            total = int((total_row or {}).get("total", 0))
            rows = conn.execute(list_sql, tuple(params + [int(limit), int(offset)])).fetchall()

        normalized = []
        for row in rows:
            d = dict(row)
            d["started_at"] = _to_utc(d["started_at"])
            d["ended_at"] = _to_utc(d.get("ended_at"))
            normalized.append(d)
        return normalized, total

    def fetch_pipeline_run_by_id(self, run_id: int) -> dict[str, Any] | None:
        """Fetch a single `pipeline_runs` row by surrogate numeric `id`."""
        sql = """
            SELECT
                r.id, r.run_uuid, r.camera_id, r.video_id, r.source_type, r.source_uri,
                r.model_name, r.segmentation_model, r.color_model, r.device,
                r.line_id, r.line_start_x, r.line_start_y, r.line_end_x, r.line_end_y,
                r.confidence_threshold, r.iou_threshold, r.sort_max_age, r.sort_min_hits,
                r.sort_iou_threshold, r.crossing_hysteresis,
                r.status, r.total_frames, r.processed_frames, r.expected_total_frames,
                r.confirmed_tracks, r.total_crossings, r.processing_fps, r.elapsed_seconds,
                r.annotated_video_filename, r.error_message,
                r.started_at, r.ended_at
            FROM pipeline_runs r
            WHERE r.id = %s
        """
        with get_db_connection(pool=self.pool) as conn:
            row = conn.execute(sql, (int(run_id),)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["started_at"] = _to_utc(d["started_at"])
        d["ended_at"] = _to_utc(d.get("ended_at"))
        return d

    def fetch_pipeline_runtime_status(self) -> dict[str, Any]:
        """Inspect active & latest pipeline run states cleanly without mutating state."""
        sql = """
            SELECT
                COUNT(*) FILTER (WHERE status = 'running')::BIGINT AS active_runs,
                (SELECT id FROM pipeline_runs ORDER BY started_at DESC, id DESC LIMIT 1) AS latest_run_id,
                (SELECT status FROM pipeline_runs ORDER BY started_at DESC, id DESC LIMIT 1) AS latest_run_status,
                (SELECT source_type FROM pipeline_runs ORDER BY started_at DESC, id DESC LIMIT 1) AS latest_source_type,
                (SELECT started_at FROM pipeline_runs ORDER BY started_at DESC, id DESC LIMIT 1) AS latest_run_started_at
            FROM pipeline_runs
        """
        with get_db_connection(pool=self.pool) as conn:
            row = dict(conn.execute(sql).fetchone() or {})
        active_runs = int(row.get("active_runs") or 0)
        latest_status = row.get("latest_run_status")
        return {
            "active_runs": active_runs,
            "status": "running" if active_runs > 0 else ("idle" if latest_status else "idle"),
            "latest_run_id": int(row["latest_run_id"]) if row.get("latest_run_id") is not None else None,
            "latest_run_status": str(latest_status) if latest_status else None,
            "latest_source_type": str(row["latest_source_type"]) if row.get("latest_source_type") else None,
            "latest_run_started_at": _to_utc(row.get("latest_run_started_at")),
        }
