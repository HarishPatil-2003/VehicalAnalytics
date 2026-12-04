"""PostgreSQL repository for Video Test Lab sources, jobs, annotations, and evaluations."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from psycopg_pool import ConnectionPool

try:
    from backend.database import get_db_connection
    from backend.services.crossing_persistence import PipelineRunCreate
except ImportError:  # pragma: no cover
    from database import get_db_connection
    from services.crossing_persistence import PipelineRunCreate


def _to_utc(dt: Any) -> Any:
    if dt is None:
        return None
    if hasattr(dt, "tzinfo"):
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    return dt


def _normalize_video_row(row: dict[str, Any]) -> dict[str, Any]:
    vid = int(row["id"])
    w = int(row["width"])
    h = int(row["height"])
    ann_count = int(row.get("annotation_count") or 0)
    return {
        "id": vid,
        "video_uuid": str(row["video_uuid"]),
        "display_name": str(row["display_name"]),
        "original_filename": str(row["original_filename"]),
        "stored_filename": str(row["stored_filename"]),
        "storage_scope": str(row["storage_scope"]),
        "container_format": str(row["container_format"]),
        "video_codec": str(row["video_codec"]),
        "width": w,
        "height": h,
        "resolution": f"{w}x{h}",
        "duration_seconds": float(row["duration_seconds"]),
        "fps": float(row["fps"]),
        "total_frames": int(row["total_frames"]),
        "file_size_bytes": int(row["file_size_bytes"]),
        "sha256": str(row["sha256"]),
        "is_eligible": bool(row["is_eligible"]),
        "ineligibility_reason": row.get("ineligibility_reason"),
        "uploaded_at": _to_utc(row["uploaded_at"]),
        "stream_url": f"/api/v1/videos/{vid}/stream",
        "has_ground_truth": ann_count > 0,
        "annotation_count": ann_count,
        "runs_count": int(row.get("runs_count") or 0),
        "latest_run_id": int(row["latest_run_id"]) if row.get("latest_run_id") is not None else None,
        "latest_run_status": str(row["latest_run_status"]) if row.get("latest_run_status") else None,
    }


def _normalize_job_row(row: dict[str, Any]) -> dict[str, Any]:
    run_id = int(row["run_id"]) if row.get("run_id") is not None else None
    annotated_name = row.get("annotated_video_filename")
    overlay_name = row.get("overlay_filename")
    config_raw = row.get("config_json") or "{}"
    try:
        effective_config = json.loads(config_raw) if isinstance(config_raw, str) else dict(config_raw)
    except json.JSONDecodeError:
        effective_config = {}

    return {
        "id": int(row["id"]),
        "job_uuid": str(row["job_uuid"]),
        "video_id": int(row["video_id"]),
        "video_name": row.get("video_name"),
        "run_id": run_id,
        "run_uuid": str(row["run_uuid"]) if row.get("run_uuid") else None,
        "status": str(row["status"]),
        "total_frames": int(row["total_frames"]),
        "processed_frames": int(row["processed_frames"]),
        "current_frame": int(row["current_frame"]),
        "completed_percentage": round(float(row["progress_percent"]), 2),
        "processing_fps": round(float(row["processing_fps"]), 2),
        "elapsed_seconds": round(float(row["elapsed_seconds"]), 2),
        "eta_seconds": (
            round(float(row["eta_seconds"]), 2) if row.get("eta_seconds") is not None else None
        ),
        "crossing_events_generated": int(row["crossing_events_count"]),
        "cancel_requested": bool(row["cancel_requested"]),
        "effective_config": effective_config,
        "results_raw": row.get("results_json"),
        "overlay_filename": overlay_name,
        "annotated_video_filename": annotated_name,
        "has_overlay_telemetry": bool(overlay_name),
        "has_annotated_video": bool(annotated_name and run_id is not None),
        "annotated_video_url": (
            f"/api/v1/jobs/{run_id}/annotated-video" if annotated_name and run_id is not None else None
        ),
        "last_error": row.get("error_message"),
        "created_at": _to_utc(row["created_at"]),
        "started_at": _to_utc(row.get("started_at")),
        "ended_at": _to_utc(row.get("ended_at")),
    }


class VideoLabRepository:
    """PostgreSQL data access layer for Video Test Lab."""

    def __init__(self, pool: ConnectionPool | None = None) -> None:
        self.pool = pool

    # ------------------------------------------------------------------
    # Video Sources
    # ------------------------------------------------------------------

    def upsert_builtin_video(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Idempotently register or update a curated built-in test video by stored_filename."""
        sql = """
            INSERT INTO video_sources (
                video_uuid, display_name, original_filename, stored_filename, storage_scope,
                container_format, video_codec, width, height, duration_seconds, fps,
                total_frames, file_size_bytes, sha256, is_eligible, ineligibility_reason
            )
            VALUES (
                %s::uuid, %s, %s, %s, 'builtin',
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s
            )
            ON CONFLICT (stored_filename) DO UPDATE
                SET width = EXCLUDED.width,
                    height = EXCLUDED.height,
                    duration_seconds = EXCLUDED.duration_seconds,
                    fps = EXCLUDED.fps,
                    total_frames = EXCLUDED.total_frames,
                    file_size_bytes = EXCLUDED.file_size_bytes,
                    sha256 = EXCLUDED.sha256,
                    is_eligible = EXCLUDED.is_eligible,
                    ineligibility_reason = EXCLUDED.ineligibility_reason
            RETURNING id
        """
        with get_db_connection(pool=self.pool) as conn:
            with conn.transaction():
                row = conn.execute(
                    sql,
                    (
                        str(payload.get("video_uuid") or uuid.uuid4()),
                        payload["display_name"],
                        payload["original_filename"],
                        payload["stored_filename"],
                        payload["container_format"],
                        payload["video_codec"],
                        int(payload["width"]),
                        int(payload["height"]),
                        float(payload["duration_seconds"]),
                        float(payload["fps"]),
                        int(payload["total_frames"]),
                        int(payload["file_size_bytes"]),
                        payload["sha256"],
                        bool(payload.get("is_eligible", True)),
                        payload.get("ineligibility_reason"),
                    ),
                ).fetchone()
                assert row is not None
                vid = int(row["id"])
        item = self.get_video_by_id(vid)
        assert item is not None
        return item

    def create_video(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Insert a newly uploaded and validated video source record."""
        sql = """
            INSERT INTO video_sources (
                video_uuid, display_name, original_filename, stored_filename, storage_scope,
                container_format, video_codec, width, height, duration_seconds, fps,
                total_frames, file_size_bytes, sha256, is_eligible, ineligibility_reason
            )
            VALUES (
                %s::uuid, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s
            )
            RETURNING id
        """
        with get_db_connection(pool=self.pool) as conn:
            with conn.transaction():
                row = conn.execute(
                    sql,
                    (
                        str(payload["video_uuid"]),
                        payload["display_name"],
                        payload["original_filename"],
                        payload["stored_filename"],
                        payload.get("storage_scope", "uploaded"),
                        payload["container_format"],
                        payload["video_codec"],
                        int(payload["width"]),
                        int(payload["height"]),
                        float(payload["duration_seconds"]),
                        float(payload["fps"]),
                        int(payload["total_frames"]),
                        int(payload["file_size_bytes"]),
                        payload["sha256"],
                        bool(payload.get("is_eligible", True)),
                        payload.get("ineligibility_reason"),
                    ),
                ).fetchone()
                assert row is not None
                vid = int(row["id"])
        item = self.get_video_by_id(vid)
        assert item is not None
        return item

    def list_videos(self) -> list[dict[str, Any]]:
        """List registered videos newest-first alongside run & annotation counts."""
        sql = """
            SELECT
                v.*,
                (SELECT COUNT(*)::BIGINT FROM ground_truth_annotations g WHERE g.video_id = v.id) AS annotation_count,
                (SELECT COUNT(*)::BIGINT FROM pipeline_runs r WHERE r.video_id = v.id) AS runs_count,
                (SELECT r.id FROM pipeline_runs r WHERE r.video_id = v.id ORDER BY r.started_at DESC, r.id DESC LIMIT 1) AS latest_run_id,
                (SELECT r.status FROM pipeline_runs r WHERE r.video_id = v.id ORDER BY r.started_at DESC, r.id DESC LIMIT 1) AS latest_run_status
            FROM video_sources v
            ORDER BY
                CASE WHEN v.storage_scope = 'builtin' THEN 0 ELSE 1 END ASC,
                v.uploaded_at DESC,
                v.id DESC
        """
        with get_db_connection(pool=self.pool) as conn:
            rows = conn.execute(sql).fetchall()
        return [_normalize_video_row(dict(r)) for r in rows]

    def get_video_by_id(self, video_id: int) -> dict[str, Any] | None:
        """Retrieve a single video source by numeric ID."""
        sql = """
            SELECT
                v.*,
                (SELECT COUNT(*)::BIGINT FROM ground_truth_annotations g WHERE g.video_id = v.id) AS annotation_count,
                (SELECT COUNT(*)::BIGINT FROM pipeline_runs r WHERE r.video_id = v.id) AS runs_count,
                (SELECT r.id FROM pipeline_runs r WHERE r.video_id = v.id ORDER BY r.started_at DESC, r.id DESC LIMIT 1) AS latest_run_id,
                (SELECT r.status FROM pipeline_runs r WHERE r.video_id = v.id ORDER BY r.started_at DESC, r.id DESC LIMIT 1) AS latest_run_status
            FROM video_sources v
            WHERE v.id = %s
        """
        with get_db_connection(pool=self.pool) as conn:
            row = conn.execute(sql, (int(video_id),)).fetchone()
        return _normalize_video_row(dict(row)) if row is not None else None

    # ------------------------------------------------------------------
    # Jobs & Pipeline Run Lifecycle
    # ------------------------------------------------------------------

    def create_queued_job_and_run(
        self,
        *,
        video_id: int,
        job_uuid: str,
        run_payload: PipelineRunCreate,
        total_frames: int,
        effective_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Atomically create a queued `pipeline_runs` row and linked `analysis_jobs` row."""
        run_uuid = run_payload.run_uuid or str(uuid.uuid4())
        with get_db_connection(pool=self.pool) as conn:
            with conn.transaction():
                run_row = conn.execute(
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
                        'queued'
                    )
                    RETURNING id
                    """,
                    (
                        run_uuid,
                        run_payload.camera_id,
                        int(video_id),
                        run_payload.source_type,
                        run_payload.source_uri,
                        run_payload.model_name,
                        run_payload.segmentation_model,
                        run_payload.color_model,
                        run_payload.device,
                        run_payload.line_id,
                        float(run_payload.line_start[0]),
                        float(run_payload.line_start[1]),
                        float(run_payload.line_end[0]),
                        float(run_payload.line_end[1]),
                        run_payload.confidence_threshold,
                        run_payload.iou_threshold,
                        run_payload.sort_max_age,
                        run_payload.sort_min_hits,
                        run_payload.sort_iou_threshold,
                        run_payload.crossing_hysteresis,
                        int(total_frames),
                    ),
                ).fetchone()
                assert run_row is not None
                run_id = int(run_row["id"])

                conn.execute(
                    """
                    INSERT INTO analysis_jobs (
                        job_uuid, video_id, run_id, status, total_frames,
                        processed_frames, current_frame, progress_percent,
                        processing_fps, elapsed_seconds, eta_seconds,
                        crossing_events_count, cancel_requested, config_json
                    )
                    VALUES (
                        %s::uuid, %s, %s, 'queued', %s,
                        0, 0, 0.0,
                        0.0, 0.0, NULL,
                        0, FALSE, %s
                    )
                    """,
                    (
                        job_uuid,
                        int(video_id),
                        run_id,
                        int(total_frames),
                        json.dumps(effective_config),
                    ),
                )

        job = self.get_job_by_run_id(run_id)
        assert job is not None
        return job

    def mark_stale_active_jobs_failed(self) -> int:
        """Clean up queued/running Video Test Lab jobs orphaned by backend restart."""
        reason = "Interrupted by backend restart before job finished."
        with get_db_connection(pool=self.pool) as conn:
            with conn.transaction():
                res = conn.execute(
                    """
                    UPDATE analysis_jobs
                    SET status = 'failed',
                        error_message = COALESCE(error_message, %s),
                        ended_at = NOW(),
                        updated_at = NOW()
                    WHERE status IN ('queued', 'running')
                    """,
                    (reason,),
                )
                conn.execute(
                    """
                    UPDATE pipeline_runs
                    SET status = 'failed',
                        error_message = COALESCE(error_message, %s),
                        ended_at = NOW()
                    WHERE video_id IS NOT NULL AND status IN ('queued', 'running')
                    """,
                    (reason,),
                )
                return int(res.rowcount or 0)

    def get_job_by_run_id(self, run_id: int) -> dict[str, Any] | None:
        """Fetch an `analysis_jobs` row joined with video name and run UUID."""
        sql = """
            SELECT
                j.*,
                v.display_name AS video_name,
                r.run_uuid
            FROM analysis_jobs j
            LEFT JOIN video_sources v ON v.id = j.video_id
            LEFT JOIN pipeline_runs r ON r.id = j.run_id
            WHERE j.run_id = %s
        """
        with get_db_connection(pool=self.pool) as conn:
            row = conn.execute(sql, (int(run_id),)).fetchone()
        return _normalize_job_row(dict(row)) if row is not None else None

    def list_jobs(
        self,
        *,
        video_id: int | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List analysis jobs newest-first with optional video/status filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if video_id is not None:
            clauses.append("j.video_id = %s")
            params.append(int(video_id))
        if status is not None:
            clauses.append("j.status = %s")
            params.append(status.strip().lower())
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

        count_sql = f"SELECT COUNT(*)::BIGINT AS total FROM analysis_jobs j {where_sql}"
        list_sql = f"""
            SELECT
                j.*,
                v.display_name AS video_name,
                r.run_uuid
            FROM analysis_jobs j
            LEFT JOIN video_sources v ON v.id = j.video_id
            LEFT JOIN pipeline_runs r ON r.id = j.run_id
            {where_sql}
            ORDER BY j.created_at DESC, j.id DESC
            LIMIT %s OFFSET %s
        """
        with get_db_connection(pool=self.pool) as conn:
            total_row = conn.execute(count_sql, tuple(params)).fetchone()
            total = int((total_row or {}).get("total", 0))
            rows = conn.execute(list_sql, tuple(params + [int(limit), int(offset)])).fetchall()
        return [_normalize_job_row(dict(r)) for r in rows], total

    def mark_job_running(self, run_id: int, total_frames: int | None = None) -> None:
        """Transition a queued job to running state when execution starts."""
        with get_db_connection(pool=self.pool) as conn:
            with conn.transaction():
                conn.execute(
                    """
                    UPDATE analysis_jobs
                    SET status = 'running',
                        total_frames = COALESCE(%s, total_frames),
                        started_at = NOW(),
                        updated_at = NOW()
                    WHERE run_id = %s
                    """,
                    (total_frames, int(run_id)),
                )
                conn.execute(
                    """
                    UPDATE pipeline_runs
                    SET status = 'running',
                        expected_total_frames = COALESCE(%s, expected_total_frames),
                        started_at = NOW()
                    WHERE id = %s
                    """,
                    (total_frames, int(run_id)),
                )

    def update_job_progress(
        self,
        *,
        run_id: int,
        total_frames: int,
        processed_frames: int,
        current_frame: int,
        progress_percent: float,
        processing_fps: float,
        elapsed_seconds: float,
        eta_seconds: float | None,
        crossing_events_count: int,
    ) -> None:
        """Persist periodic frame progress without fabricating unavailable estimates."""
        with get_db_connection(pool=self.pool) as conn:
            with conn.transaction():
                conn.execute(
                    """
                    UPDATE analysis_jobs
                    SET total_frames = %s,
                        processed_frames = %s,
                        current_frame = %s,
                        progress_percent = %s,
                        processing_fps = %s,
                        elapsed_seconds = %s,
                        eta_seconds = %s,
                        crossing_events_count = %s,
                        updated_at = NOW()
                    WHERE run_id = %s AND status = 'running'
                    """,
                    (
                        int(total_frames),
                        int(processed_frames),
                        int(current_frame),
                        float(progress_percent),
                        float(processing_fps),
                        float(elapsed_seconds),
                        float(eta_seconds) if eta_seconds is not None else None,
                        int(crossing_events_count),
                        int(run_id),
                    ),
                )
                conn.execute(
                    """
                    UPDATE pipeline_runs
                    SET processed_frames = %s,
                        processing_fps = %s,
                        elapsed_seconds = %s,
                        total_crossings = %s
                    WHERE id = %s AND status = 'running'
                    """,
                    (
                        int(processed_frames),
                        float(processing_fps),
                        float(elapsed_seconds),
                        int(crossing_events_count),
                        int(run_id),
                    ),
                )

    def finalize_job(
        self,
        *,
        run_id: int,
        status: str,
        total_frames: int,
        processed_frames: int,
        processing_fps: float,
        elapsed_seconds: float,
        crossing_events_count: int,
        results_payload: dict[str, Any] | None = None,
        overlay_filename: str | None = None,
        annotated_video_filename: str | None = None,
        error_message: str | None = None,
    ) -> None:
        """Persist terminal job outcome (`completed`, `failed`, or `cancelled`) and metrics."""
        progress_pct = (
            100.0
            if status == "completed"
            else (
                round(min(100.0, processed_frames * 100.0 / total_frames), 2)
                if total_frames > 0
                else 0.0
            )
        )
        results_str = json.dumps(results_payload) if results_payload is not None else None
        with get_db_connection(pool=self.pool) as conn:
            with conn.transaction():
                conn.execute(
                    """
                    UPDATE analysis_jobs
                    SET status = %s,
                        total_frames = %s,
                        processed_frames = %s,
                        current_frame = %s,
                        progress_percent = %s,
                        processing_fps = %s,
                        elapsed_seconds = %s,
                        eta_seconds = 0.0,
                        crossing_events_count = %s,
                        results_json = COALESCE(%s, results_json),
                        overlay_filename = COALESCE(%s, overlay_filename),
                        annotated_video_filename = COALESCE(%s, annotated_video_filename),
                        error_message = COALESCE(%s, error_message),
                        ended_at = NOW(),
                        updated_at = NOW()
                    WHERE run_id = %s
                    """,
                    (
                        status,
                        int(total_frames),
                        int(processed_frames),
                        max(0, int(processed_frames) - 1) if processed_frames > 0 else 0,
                        progress_pct,
                        float(processing_fps),
                        float(elapsed_seconds),
                        int(crossing_events_count),
                        results_str,
                        overlay_filename,
                        annotated_video_filename,
                        error_message,
                        int(run_id),
                    ),
                )

    def request_cancel_job(self, run_id: int) -> dict[str, Any] | None:
        """Set `cancel_requested=TRUE` on queued or running job; mark queued job cancelled."""
        with get_db_connection(pool=self.pool) as conn:
            with conn.transaction():
                row = conn.execute(
                    "SELECT status FROM analysis_jobs WHERE run_id = %s",
                    (int(run_id),),
                ).fetchone()
                if row is None:
                    return None
                cur_status = str(row["status"])
                if cur_status == "queued":
                    conn.execute(
                        """
                        UPDATE analysis_jobs
                        SET status = 'cancelled',
                            cancel_requested = TRUE,
                            error_message = 'Cancelled before processing started.',
                            ended_at = NOW(),
                            updated_at = NOW()
                        WHERE run_id = %s
                        """,
                        (int(run_id),),
                    )
                    conn.execute(
                        """
                        UPDATE pipeline_runs
                        SET status = 'cancelled',
                            error_message = 'Cancelled before processing started.',
                            ended_at = NOW()
                        WHERE id = %s
                        """,
                        (int(run_id),),
                    )
                elif cur_status == "running":
                    conn.execute(
                        """
                        UPDATE analysis_jobs
                        SET cancel_requested = TRUE,
                            updated_at = NOW()
                        WHERE run_id = %s
                        """,
                        (int(run_id),),
                    )
        return self.get_job_by_run_id(run_id)

    # ------------------------------------------------------------------
    # Ground Truth & Evaluation Reports
    # ------------------------------------------------------------------

    def create_annotation(
        self,
        *,
        video_id: int,
        name: str,
        schema_version: str,
        has_detections: bool,
        has_tracks: bool,
        has_colors: bool,
        has_crossings: bool,
        annotations_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Store validated JSON ground-truth annotations linked to a VideoSource."""
        ann_uuid = str(uuid.uuid4())
        sql = """
            INSERT INTO ground_truth_annotations (
                annotation_uuid, video_id, name, schema_version,
                has_detections, has_tracks, has_colors, has_crossings,
                annotations_json
            )
            VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, annotation_uuid, video_id, name, schema_version,
                      has_detections, has_tracks, has_colors, has_crossings,
                      annotations_json, created_at
        """
        with get_db_connection(pool=self.pool) as conn:
            with conn.transaction():
                row = conn.execute(
                    sql,
                    (
                        ann_uuid,
                        int(video_id),
                        name,
                        schema_version,
                        bool(has_detections),
                        bool(has_tracks),
                        bool(has_colors),
                        bool(has_crossings),
                        json.dumps(annotations_payload),
                    ),
                ).fetchone()
                assert row is not None
                d = dict(row)
        return self._format_annotation_row(d, include_payload=False)

    def _format_annotation_row(
        self, row: dict[str, Any], *, include_payload: bool = False
    ) -> dict[str, Any]:
        raw = row.get("annotations_json") or "{}"
        parsed = json.loads(raw) if isinstance(raw, str) else dict(raw)
        frames = parsed.get("frames") or []
        crossings = parsed.get("crossings") or []
        out: dict[str, Any] = {
            "id": int(row["id"]),
            "annotation_uuid": str(row["annotation_uuid"]),
            "video_id": int(row["video_id"]),
            "name": str(row["name"]),
            "schema_version": str(row["schema_version"]),
            "has_detections": bool(row["has_detections"]),
            "has_tracks": bool(row["has_tracks"]),
            "has_colors": bool(row["has_colors"]),
            "has_crossings": bool(row["has_crossings"]),
            "annotated_frames": len(frames),
            "annotated_objects": sum(len(f.get("objects") or []) for f in frames),
            "annotated_crossings": len(crossings),
            "created_at": _to_utc(row["created_at"]),
        }
        if include_payload:
            out["annotations"] = parsed
        return out

    def list_annotations_for_video(self, video_id: int) -> list[dict[str, Any]]:
        """List registered ground-truth annotation summaries for a video."""
        sql = """
            SELECT id, annotation_uuid, video_id, name, schema_version,
                   has_detections, has_tracks, has_colors, has_crossings,
                   annotations_json, created_at
            FROM ground_truth_annotations
            WHERE video_id = %s
            ORDER BY created_at DESC, id DESC
        """
        with get_db_connection(pool=self.pool) as conn:
            rows = conn.execute(sql, (int(video_id),)).fetchall()
        return [self._format_annotation_row(dict(r), include_payload=False) for r in rows]

    def get_annotation_by_id(
        self, annotation_id: int, *, include_payload: bool = True
    ) -> dict[str, Any] | None:
        """Retrieve a specific ground-truth annotation record."""
        sql = """
            SELECT id, annotation_uuid, video_id, name, schema_version,
                   has_detections, has_tracks, has_colors, has_crossings,
                   annotations_json, created_at
            FROM ground_truth_annotations
            WHERE id = %s
        """
        with get_db_connection(pool=self.pool) as conn:
            row = conn.execute(sql, (int(annotation_id),)).fetchone()
        if row is None:
            return None
        return self._format_annotation_row(dict(row), include_payload=include_payload)

    def get_latest_annotation_for_video(
        self, video_id: int, *, include_payload: bool = True
    ) -> dict[str, Any] | None:
        """Retrieve the newest ground-truth annotation set registered for a video."""
        sql = """
            SELECT id, annotation_uuid, video_id, name, schema_version,
                   has_detections, has_tracks, has_colors, has_crossings,
                   annotations_json, created_at
            FROM ground_truth_annotations
            WHERE video_id = %s
            ORDER BY created_at DESC, id DESC
            LIMIT 1
        """
        with get_db_connection(pool=self.pool) as conn:
            row = conn.execute(sql, (int(video_id),)).fetchone()
        if row is None:
            return None
        return self._format_annotation_row(dict(row), include_payload=include_payload)

    def save_evaluation_report(
        self,
        *,
        run_id: int,
        video_id: int,
        annotation_id: int,
        iou_threshold: float,
        crossing_frame_tolerance: int,
        metrics_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist an accuracy evaluation report row."""
        report_uuid = str(uuid.uuid4())
        sql = """
            INSERT INTO evaluation_reports (
                report_uuid, run_id, video_id, annotation_id,
                iou_threshold, crossing_frame_tolerance, metrics_json
            )
            VALUES (%s::uuid, %s, %s, %s, %s, %s, %s)
            RETURNING id, report_uuid, run_id, video_id, annotation_id,
                      iou_threshold, crossing_frame_tolerance, metrics_json, evaluated_at
        """
        with get_db_connection(pool=self.pool) as conn:
            with conn.transaction():
                row = conn.execute(
                    sql,
                    (
                        report_uuid,
                        int(run_id),
                        int(video_id),
                        int(annotation_id),
                        float(iou_threshold),
                        int(crossing_frame_tolerance),
                        json.dumps(metrics_payload),
                    ),
                ).fetchone()
                assert row is not None
                d = dict(row)
        out = json.loads(d["metrics_json"])
        out["report_id"] = int(d["id"])
        out["report_uuid"] = str(d["report_uuid"])
        out["evaluated_at"] = _to_utc(d["evaluated_at"])
        return out

    def get_latest_evaluation_for_run(self, run_id: int) -> dict[str, Any] | None:
        """Fetch newest evaluation report saved for `run_id`, if any."""
        sql = """
            SELECT id, report_uuid, run_id, video_id, annotation_id,
                   iou_threshold, crossing_frame_tolerance, metrics_json, evaluated_at
            FROM evaluation_reports
            WHERE run_id = %s
            ORDER BY evaluated_at DESC, id DESC
            LIMIT 1
        """
        with get_db_connection(pool=self.pool) as conn:
            row = conn.execute(sql, (int(run_id),)).fetchone()
        if row is None:
            return None
        d = dict(row)
        out = json.loads(d["metrics_json"])
        out["report_id"] = int(d["id"])
        out["report_uuid"] = str(d["report_uuid"])
        out["evaluated_at"] = _to_utc(d["evaluated_at"])
        return out
