"""High-level orchestration for Video Test Lab results, overlays, evaluation, compare & export."""

from __future__ import annotations

import csv
import gzip
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from psycopg_pool import ConnectionPool

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CV_DIR = PROJECT_ROOT / "computer-vision"
if str(CV_DIR) not in sys.path:
    sys.path.insert(0, str(CV_DIR))

from detection.detector import discover_openvino_devices  # noqa: E402

try:
    from backend.config import Settings, get_settings
    from backend.repositories.analytics_repository import AnalyticsRepository
    from backend.repositories.video_lab_repository import VideoLabRepository
    from backend.schemas.analytics import AnalyticsFilterQuery
    from backend.schemas.video_lab import (
        EvaluationRequest,
        GroundTruthAnnotationCreate,
    )
    from backend.services.evaluation_service import (
        UNAVAILABLE_ACCURACY_REASON,
        evaluate_run_against_ground_truth,
    )
    from backend.services.video_library_service import (
        ALLOWED_EXTENSIONS,
        ALLOWED_VIDEO_CODECS,
        VideoLibraryService,
    )
except ImportError:  # pragma: no cover
    from config import Settings, get_settings
    from repositories.analytics_repository import AnalyticsRepository
    from repositories.video_lab_repository import VideoLabRepository
    from schemas.analytics import AnalyticsFilterQuery
    from schemas.video_lab import EvaluationRequest, GroundTruthAnnotationCreate
    from services.evaluation_service import (
        UNAVAILABLE_ACCURACY_REASON,
        evaluate_run_against_ground_truth,
    )
    from services.video_library_service import (
        ALLOWED_EXTENSIONS,
        ALLOWED_VIDEO_CODECS,
        VideoLibraryService,
    )


def _sanitize_run_dict(run_row: dict[str, Any] | None) -> dict[str, Any] | None:
    if run_row is None:
        return None
    clean = dict(run_row)
    raw_src = str(clean.get("source_uri") or "")
    if raw_src and not raw_src.startswith(("rtsp://", "video://")):
        clean["source_uri"] = Path(raw_src).name or "local_video.mp4"
    clean["tracker_name"] = "SORT"
    return clean


class VideoLabService:
    """Service layer connecting video library, analysis jobs, overlays, evaluation & export."""

    def __init__(
        self,
        *,
        pool: ConnectionPool | None = None,
        settings: Settings | None = None,
        video_repo: VideoLabRepository | None = None,
        analytics_repo: AnalyticsRepository | None = None,
        video_library: VideoLibraryService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.pool = pool
        self.video_repo = video_repo or VideoLabRepository(pool=pool)
        self.analytics_repo = analytics_repo or AnalyticsRepository(pool=pool)
        self.video_library = video_library or VideoLibraryService(
            repository=self.video_repo, settings=self.settings
        )

    def get_library_listing(self) -> dict[str, Any]:
        items = self.video_library.list_videos()
        return {
            "items": items,
            "max_upload_size_mb": self.settings.max_upload_size_mb,
            "allowed_extensions": list(ALLOWED_EXTENSIONS),
            "allowed_codecs": list(ALLOWED_VIDEO_CODECS),
            "available_openvino_devices": discover_openvino_devices(),
        }

    def register_ground_truth(
        self, video_id: int, payload: GroundTruthAnnotationCreate
    ) -> dict[str, Any]:
        frames_dumped = [
            {
                "frame_index": int(fr.frame_index),
                "objects": [
                    {
                        "track_id": obj.track_id,
                        "class_name": obj.class_name.strip().title(),
                        "bbox": [float(v) for v in obj.bbox],
                        "color": obj.color.strip().title() if obj.color else None,
                    }
                    for obj in fr.objects
                ],
            }
            for fr in payload.frames
        ]
        crossings_dumped = [
            {
                "track_id": c.track_id,
                "class_name": c.class_name.strip().title() if c.class_name else None,
                "direction": c.direction,
                "frame_index": int(c.frame_index),
                "line_id": c.line_id.strip() if c.line_id else None,
            }
            for c in payload.crossings
        ]
        has_detections = any(len(fr["objects"]) > 0 for fr in frames_dumped)
        has_tracks = any(
            obj.get("track_id") is not None for fr in frames_dumped for obj in fr["objects"]
        )
        has_colors = any(
            bool(obj.get("color")) for fr in frames_dumped for obj in fr["objects"]
        )
        has_crossings = len(crossings_dumped) > 0
        return self.video_repo.create_annotation(
            video_id=video_id,
            name=payload.name.strip(),
            schema_version=payload.schema_version.strip(),
            has_detections=has_detections,
            has_tracks=has_tracks,
            has_colors=has_colors,
            has_crossings=has_crossings,
            annotations_payload={
                "name": payload.name.strip(),
                "schema_version": payload.schema_version.strip(),
                "frames": frames_dumped,
                "crossings": crossings_dumped,
            },
        )

    def load_run_overlays(self, run_id: int) -> dict[str, Any] | None:
        job = self.video_repo.get_job_by_run_id(run_id)
        if job is None or not job.get("overlay_filename"):
            return None
        _, _, out_dir = self.video_library.ensure_storage_dirs()
        overlay_dir = (out_dir / "overlays").resolve()
        safe_name = Path(str(job["overlay_filename"])).name
        candidate = (overlay_dir / safe_name).resolve()
        if candidate.parent != overlay_dir or not candidate.is_file():
            return None
        with gzip.open(candidate, "rt", encoding="utf-8") as gz_f:
            return json.load(gz_f)

    def resolve_annotated_video_file(self, run_id: int) -> Path | None:
        job = self.video_repo.get_job_by_run_id(run_id)
        if job is None or not job.get("annotated_video_filename"):
            return None
        _, _, out_dir = self.video_library.ensure_storage_dirs()
        base_out = out_dir.resolve()
        safe_name = Path(str(job["annotated_video_filename"])).name
        candidate = (base_out / safe_name).resolve()
        if candidate.parent != base_out or not candidate.is_file():
            return None
        return candidate

    def _collect_run_events(self, run_id: int) -> list[dict[str, Any]]:
        flt = AnalyticsFilterQuery(run_id=int(run_id))
        events, _ = self.analytics_repo.fetch_recent_events(flt, limit=500, offset=0)
        # Order chronologically for results & evaluation displays
        return list(reversed(events))

    def get_analysis_results(self, run_id: int) -> dict[str, Any] | None:
        job = self.video_repo.get_job_by_run_id(run_id)
        if job is None:
            return None
        run_row = _sanitize_run_dict(self.analytics_repo.fetch_pipeline_run_by_id(run_id))
        video_row = self.video_repo.get_video_by_id(int(job["video_id"]))
        events = self._collect_run_events(run_id)

        raw_results = job.get("results_raw")
        parsed_results = json.loads(raw_results) if isinstance(raw_results, str) and raw_results else {}

        # Derive color statistics both from crossing events & per-track aggregator summary
        color_counts: Counter[str] = Counter()
        color_conf_sum = 0.0
        color_conf_n = 0
        per_track_colors = (parsed_results.get("color_stats") or {}).get("per_track_colors") or {}
        if per_track_colors:
            for meta in per_track_colors.values():
                lbl = str(meta.get("aggregated_color") or "Unknown")
                color_counts[lbl] += 1
                conf = float(meta.get("aggregated_confidence") or 0.0)
                if lbl != "Unknown" and conf > 0.0:
                    color_conf_sum += conf
                    color_conf_n += 1
        for ev in events:
            if not per_track_colors:
                color_counts[str(ev.get("vehicle_color") or "Unknown")] += 1
                if str(ev.get("vehicle_color") or "Unknown") != "Unknown":
                    color_conf_sum += float(ev.get("color_confidence") or 0.0)
                    color_conf_n += 1

        det_stats = dict(parsed_results.get("detection_stats") or {})
        det_stats.setdefault("total_frames_processed", job["processed_frames"])
        det_stats.setdefault("frames_with_detections", 0)
        det_stats.setdefault("total_detections", 0)
        det_stats.setdefault(
            "unique_confirmed_tracks",
            int(run_row["confirmed_tracks"]) if run_row is not None else 0,
        )
        det_stats.setdefault("class_counts", {})

        trk_stats = dict(parsed_results.get("tracking_stats") or {})
        trk_stats.setdefault(
            "confirmed_tracks",
            int(run_row["confirmed_tracks"]) if run_row is not None else 0,
        )
        trk_stats.setdefault("tracks", [])
        trk_stats.setdefault("track_ids", [])

        crossing_stats = dict(parsed_results.get("crossing_stats") or {})
        crossing_stats["total_crossings"] = len(events) or int(crossing_stats.get("total_crossings") or 0)
        crossing_stats["a_to_b_count"] = sum(1 for e in events if e.get("direction") == "A_TO_B")
        crossing_stats["b_to_a_count"] = sum(1 for e in events if e.get("direction") == "B_TO_A")
        crossing_stats["events"] = events
        by_line: dict[str, dict[str, int]] = {}
        for ev in events:
            lid = str(ev.get("line_id") or "line-1")
            bucket = by_line.setdefault(lid, {"total": 0, "a_to_b": 0, "b_to_a": 0})
            bucket["total"] += 1
            if ev.get("direction") == "A_TO_B":
                bucket["a_to_b"] += 1
            else:
                bucket["b_to_a"] += 1
        crossing_stats["by_line"] = by_line

        color_dist = [
            {"color": color, "count": count}
            for color, count in sorted(color_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        color_stats = dict(parsed_results.get("color_stats") or {})
        color_stats["distribution"] = color_dist
        color_stats["unknown_track_count"] = int(color_counts.get("Unknown", 0))
        color_stats["avg_color_confidence"] = (
            round(color_conf_sum / color_conf_n, 4) if color_conf_n > 0 else None
        )

        # Latest persisted evaluation report OR honest unavailable status
        latest_eval = self.video_repo.get_latest_evaluation_for_run(run_id)
        if latest_eval is None:
            latest_ann = self.video_repo.get_latest_annotation_for_video(
                int(job["video_id"]), include_payload=False
            )
            evaluation = {
                "evaluated": False,
                "status": "pending_evaluation" if latest_ann is not None else "unavailable",
                "reason": (
                    "Ground-truth annotations are available; run evaluation to compute accuracy metrics."
                    if latest_ann is not None
                    else UNAVAILABLE_ACCURACY_REASON
                ),
                "has_ground_truth": latest_ann is not None,
                "annotation": latest_ann,
                "detection": None,
                "tracking": None,
                "color": None,
                "crossing": None,
            }
        else:
            evaluation = latest_eval

        clean_job = {k: v for k, v in job.items() if k != "results_raw"}
        return {
            "job": clean_job,
            "run": run_row,
            "video": video_row,
            "detection_stats": det_stats,
            "tracking_stats": trk_stats,
            "crossing_stats": crossing_stats,
            "color_stats": color_stats,
            "evaluation": evaluation,
        }

    def evaluate_run(self, run_id: int, req: EvaluationRequest) -> dict[str, Any] | None:
        job = self.video_repo.get_job_by_run_id(run_id)
        if job is None:
            return None
        if job["status"] != "completed":
            raise ValueError(
                f"Cannot evaluate run #{run_id} while status is '{job['status']}'. Wait until completion."
            )

        ann_record: dict[str, Any] | None
        if req.annotation_id is not None:
            ann_record = self.video_repo.get_annotation_by_id(
                int(req.annotation_id), include_payload=True
            )
            if ann_record is None or int(ann_record["video_id"]) != int(job["video_id"]):
                raise ValueError(
                    f"Ground-truth annotation #{req.annotation_id} does not belong to video #{job['video_id']}."
                )
        else:
            ann_record = self.video_repo.get_latest_annotation_for_video(
                int(job["video_id"]), include_payload=True
            )

        overlay_payload = self.load_run_overlays(run_id)
        events = self._collect_run_events(run_id)
        report = evaluate_run_against_ground_truth(
            run_id=run_id,
            annotation_record=ann_record,
            overlay_payload=overlay_payload,
            crossing_events=events,
            iou_threshold=req.iou_threshold,
            crossing_frame_tolerance=req.crossing_frame_tolerance,
        )
        if report.get("evaluated") and ann_record is not None:
            return self.video_repo.save_evaluation_report(
                run_id=run_id,
                video_id=int(job["video_id"]),
                annotation_id=int(ann_record["id"]),
                iou_threshold=req.iou_threshold,
                crossing_frame_tolerance=req.crossing_frame_tolerance,
                metrics_payload=report,
            )
        return report

    def compare_runs(self, run_ids: list[int]) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        seen: set[int] = set()
        for rid in run_ids:
            if rid in seen:
                continue
            seen.add(rid)
            run_row = _sanitize_run_dict(self.analytics_repo.fetch_pipeline_run_by_id(rid))
            if run_row is None:
                continue
            job = self.video_repo.get_job_by_run_id(rid)
            video_name = (
                str(job["video_name"])
                if job is not None and job.get("video_name")
                else Path(str(run_row["source_uri"])).name
            )
            flt = AnalyticsFilterQuery(run_id=int(rid))
            summary = self.analytics_repo.fetch_summary_metrics(flt)
            cls_rows = self.analytics_repo.fetch_vehicle_class_counts(flt)
            col_rows = self.analytics_repo.fetch_vehicle_color_counts(flt)

            parsed_results = (
                json.loads(job["results_raw"])
                if job is not None and isinstance(job.get("results_raw"), str) and job.get("results_raw")
                else {}
            )
            det_stats = parsed_results.get("detection_stats") or {}
            cls_dist = det_stats.get("class_counts") or {
                r["vehicle_class"]: int(r["count"]) for r in cls_rows
            }
            col_dist = {r["vehicle_color"]: int(r["count"]) for r in col_rows}
            eval_report = self.video_repo.get_latest_evaluation_for_run(rid)

            entries.append(
                {
                    "run_id": int(run_row["id"]),
                    "run_uuid": str(run_row["run_uuid"]),
                    "video_id": run_row.get("video_id"),
                    "video_name": video_name,
                    "status": str(run_row["status"]),
                    "model_name": str(run_row["model_name"]),
                    "segmentation_model": run_row.get("segmentation_model"),
                    "color_model": run_row.get("color_model"),
                    "device": str(run_row["device"]),
                    "confidence_threshold": run_row.get("confidence_threshold"),
                    "iou_threshold": run_row.get("iou_threshold"),
                    "processing_fps": round(
                        float(det_stats.get("avg_processing_fps") or run_row.get("processing_fps") or 0.0),
                        2,
                    ),
                    "total_frames": int(run_row["total_frames"]),
                    "elapsed_seconds": round(float(run_row.get("elapsed_seconds") or 0.0), 2),
                    "total_detections": int(det_stats.get("total_detections") or 0),
                    "frames_with_detections": int(det_stats.get("frames_with_detections") or 0),
                    "confirmed_tracks": int(run_row["confirmed_tracks"]),
                    "total_crossings": int(summary.get("total_crossings") or run_row["total_crossings"]),
                    "a_to_b_count": int(summary.get("a_to_b_count") or 0),
                    "b_to_a_count": int(summary.get("b_to_a_count") or 0),
                    "vehicle_class_distribution": {str(k): int(v) for k, v in cls_dist.items()},
                    "color_distribution": {str(k): int(v) for k, v in col_dist.items()},
                    "unknown_color_count": int(col_dist.get("Unknown", 0)),
                    "evaluation": eval_report,
                    "started_at": run_row["started_at"],
                    "ended_at": run_row.get("ended_at"),
                }
            )
        return {"runs": entries, "comparable_count": len(entries)}

    def export_run_report(self, run_id: int, export_format: str = "json") -> tuple[str, str, str]:
        """Build a clean sanitized JSON or CSV download payload for a completed/finished run."""
        results = self.get_analysis_results(run_id)
        if results is None:
            raise ValueError(f"Run #{run_id} does not exist.")

        fmt = export_format.strip().lower()
        if fmt == "csv":
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(
                [
                    "event_uuid",
                    "run_id",
                    "camera_id",
                    "line_id",
                    "track_id",
                    "vehicle_class",
                    "detection_confidence",
                    "vehicle_color",
                    "color_confidence",
                    "color_sample_count",
                    "direction",
                    "frame_index",
                    "crossing_x",
                    "crossing_y",
                    "event_timestamp",
                ]
            )
            for ev in results["crossing_stats"]["events"]:
                ts = ev.get("event_timestamp")
                ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts or "")
                writer.writerow(
                    [
                        ev["event_uuid"],
                        ev["run_id"],
                        ev["camera_id"],
                        ev["line_id"],
                        ev["track_id"],
                        ev["vehicle_class"],
                        ev["detection_confidence"],
                        ev["vehicle_color"],
                        ev["color_confidence"],
                        ev["color_sample_count"],
                        ev["direction"],
                        ev.get("frame_index"),
                        ev["crossing_x"],
                        ev["crossing_y"],
                        ts_str,
                    ]
                )
            return buf.getvalue(), "text/csv; charset=utf-8", f"vehicle_analytics_run_{run_id}_crossings.csv"

        payload = json.dumps(results, indent=2, default=str)
        return (
            payload,
            "application/json; charset=utf-8",
            f"vehicle_analytics_run_{run_id}_report.json",
        )
