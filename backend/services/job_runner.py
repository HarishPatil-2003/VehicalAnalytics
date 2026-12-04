"""Single-flight background CV job runner with progress tracking & graceful cancellation."""

from __future__ import annotations

import gzip
import json
import logging
import queue
import shutil
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CV_DIR = PROJECT_ROOT / "computer-vision"
INGESTION_DIR = PROJECT_ROOT / "video-ingestion"
for p in (str(PROJECT_ROOT), str(CV_DIR), str(INGESTION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import load_detection_config  # noqa: E402
from detection.detector import discover_openvino_devices  # noqa: E402
from ffmpeg_stream import find_ffmpeg_executable  # noqa: E402
from pipeline import DetectionPipeline, PipelineProgressUpdate, PipelineSummary  # noqa: E402

try:
    from backend.config import Settings, get_settings, redact_secrets
    from backend.repositories.video_lab_repository import VideoLabRepository
    from backend.schemas.video_lab import AnalysisLaunchRequest
    from backend.services.crossing_persistence import (
        CrossingPersistenceManager,
        PipelineRunCreate,
    )
    from backend.services.video_library_service import VideoLibraryService
except ImportError:  # pragma: no cover
    from config import Settings, get_settings, redact_secrets
    from repositories.video_lab_repository import VideoLabRepository
    from schemas.video_lab import AnalysisLaunchRequest
    from services.crossing_persistence import CrossingPersistenceManager, PipelineRunCreate
    from services.video_library_service import VideoLibraryService

LOGGER = logging.getLogger("vehicle_analytics.job_runner")


@dataclass(frozen=True)
class _QueuedTask:
    run_id: int
    run_uuid: str
    video_id: int
    video_path: Path
    video_width: int
    video_height: int
    video_fps: float
    total_frames: int
    config_dict: dict[str, Any]
    save_annotated_video: bool


def _transcode_for_browser_mp4(raw_path: Path, final_path: Path) -> bool:
    """Convert OpenCV annotated output to browser-playable H.264 MP4 cleanly if FFmpeg exists."""
    try:
        ffmpeg_exe = find_ffmpeg_executable()
    except Exception as exc:
        LOGGER.warning("FFmpeg unavailable for browser H.264 transcode (%s)", exc)
        return False
    if not raw_path.is_file():
        return False

    temp_web = final_path.with_name(f".web_{final_path.name}")
    cmd = [
        str(ffmpeg_exe),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(raw_path),
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp_web),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0 and temp_web.is_file() and temp_web.stat().st_size > 0:
        shutil.move(str(temp_web), str(final_path))
        return True
    LOGGER.warning(
        "FFmpeg H.264 transcode failed (rc=%s) for %s: %s",
        proc.returncode,
        raw_path.name,
        (proc.stderr or "").strip(),
    )
    if temp_web.exists():
        try:
            temp_web.unlink()
        except OSError:
            pass
    return False
    return False


class VideoAnalysisJobRunner:
    """Bounded FIFO CV worker executing existing DetectionPipeline instances sequentially."""

    def __init__(
        self,
        repository: VideoLabRepository,
        video_library: VideoLibraryService,
        *,
        pool: Any = None,
        settings: Settings | None = None,
        pipeline_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.repository = repository
        self.video_library = video_library
        self.pool = pool
        self.settings = settings or get_settings()
        self.pipeline_factory = pipeline_factory
        self._task_queue: queue.Queue[_QueuedTask | None] = queue.Queue()
        self._cancel_events: dict[int, threading.Event] = {}
        self._lock = threading.Lock()
        self._worker_thread: threading.Thread | None = None
        self._stop_requested = False

    def ensure_worker_started(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_requested = False
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="video-lab-cv-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def stop_worker(self, timeout: float = 5.0) -> None:
        with self._lock:
            worker = self._worker_thread
            if worker is None:
                return
            self._stop_requested = True
            for ev in self._cancel_events.values():
                ev.set()
            try:
                self._task_queue.put_nowait(None)
            except Exception:
                pass
        worker.join(timeout=timeout)
        with self._lock:
            self._worker_thread = None

    def validate_and_resolve_config(
        self,
        *,
        video_item: dict[str, Any],
        req: AnalysisLaunchRequest,
    ) -> dict[str, Any]:
        """Validate requested OpenVINO & SORT settings cleanly against video dimensions."""
        available_devices = discover_openvino_devices()
        chosen_device = (req.device or self.settings.openvino_device or "CPU").strip().upper()
        if chosen_device not in available_devices:
            raise ValueError(
                f"Requested OpenVINO device '{chosen_device}' is not available. "
                f"Available devices: {available_devices}"
            )

        width = int(video_item["width"])
        height = int(video_item["height"])
        if req.line_start_x is not None:
            sx = int(round(req.line_start_x))
            sy = int(round(req.line_start_y or 0.0))
            ex = int(round(req.line_end_x or width))
            ey = int(round(req.line_end_y or 0.0))
        else:
            sx, sy = 0, max(1, height // 2)
            ex, ey = max(1, width), max(1, height // 2)

        if sx > width or ex > width or sy > height or ey > height:
            raise ValueError(
                f"Counting line ({sx},{sy})->({ex},{ey}) exceeds video resolution {width}x{height}."
            )
        if (sx, sy) == (ex, ey):
            raise ValueError("Counting line start and end coordinates must be distinct.")

        return {
            "device": chosen_device,
            "available_devices": available_devices,
            "confidence_threshold": float(req.confidence_threshold),
            "iou_threshold": float(req.iou_threshold),
            "sort_max_age": int(req.sort_max_age),
            "sort_min_hits": int(req.sort_min_hits),
            "sort_iou_threshold": float(req.sort_iou_threshold),
            "crossing_hysteresis": float(req.crossing_hysteresis),
            "line_id": req.line_id,
            "line_start": [sx, sy],
            "line_end": [ex, ey],
            "camera_id": req.camera_id or f"lab-video-{video_item['id']}",
            "save_annotated_video": bool(req.save_annotated_video),
            "model_name": "yolo26s",
            "segmentation_model": "carparts_yolo11n_seg",
            "color_model": "vehicle_color_classifier",
            "tracker_name": "SORT",
        }

    def enqueue_analysis(
        self,
        *,
        video_item: dict[str, Any],
        req: AnalysisLaunchRequest,
    ) -> dict[str, Any]:
        """Register a queued DB run + job and dispatch it to the bounded single worker."""
        if not video_item.get("is_eligible"):
            raise ValueError(
                str(video_item.get("ineligibility_reason") or "Selected video is ineligible for processing.")
            )
        video_path = self.video_library.resolve_safe_video_file(video_item)
        effective_cfg = self.validate_and_resolve_config(video_item=video_item, req=req)

        run_uuid = str(uuid.uuid4())
        job_uuid = str(uuid.uuid4())
        total_frames = int(video_item["total_frames"])

        run_create = PipelineRunCreate(
            source_type="mp4",
            source_uri=f"video://{video_item['video_uuid']}/{video_item['stored_filename']}",
            model_name=effective_cfg["model_name"],
            segmentation_model=effective_cfg["segmentation_model"],
            color_model=effective_cfg["color_model"],
            device=effective_cfg["device"],
            line_id=effective_cfg["line_id"],
            line_start=(float(effective_cfg["line_start"][0]), float(effective_cfg["line_start"][1])),
            line_end=(float(effective_cfg["line_end"][0]), float(effective_cfg["line_end"][1])),
            camera_id=effective_cfg["camera_id"],
            run_uuid=run_uuid,
            video_id=int(video_item["id"]),
            confidence_threshold=effective_cfg["confidence_threshold"],
            iou_threshold=effective_cfg["iou_threshold"],
            sort_max_age=effective_cfg["sort_max_age"],
            sort_min_hits=effective_cfg["sort_min_hits"],
            sort_iou_threshold=effective_cfg["sort_iou_threshold"],
            crossing_hysteresis=effective_cfg["crossing_hysteresis"],
            expected_total_frames=total_frames,
            status="queued",
        )

        job = self.repository.create_queued_job_and_run(
            video_id=int(video_item["id"]),
            job_uuid=job_uuid,
            run_payload=run_create,
            total_frames=total_frames,
            effective_config=effective_cfg,
        )
        run_id = int(job["run_id"])
        with self._lock:
            self._cancel_events[run_id] = threading.Event()

        self.ensure_worker_started()
        self._task_queue.put(
            _QueuedTask(
                run_id=run_id,
                run_uuid=run_uuid,
                video_id=int(video_item["id"]),
                video_path=video_path,
                video_width=int(video_item["width"]),
                video_height=int(video_item["height"]),
                video_fps=float(video_item["fps"]),
                total_frames=total_frames,
                config_dict=effective_cfg,
                save_annotated_video=bool(req.save_annotated_video),
            )
        )
        return job

    def request_cancellation(self, run_id: int) -> dict[str, Any] | None:
        """Request safe cancellation for a queued or actively running analysis job."""
        with self._lock:
            ev = self._cancel_events.get(int(run_id))
            if ev is not None:
                ev.set()
        return self.repository.request_cancel_job(int(run_id))

    def _worker_loop(self) -> None:
        while not self._stop_requested:
            try:
                task = self._task_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if task is None:
                    break
                self._execute_task(task)
            except Exception as exc:  # pragma: no cover - safeguard worker loop
                LOGGER.exception("Unhandled error in CV job worker: %s", redact_secrets(str(exc)))
            finally:
                self._task_queue.task_done()

    def _execute_task(self, task: _QueuedTask) -> None:
        run_id = task.run_id
        with self._lock:
            cancel_event = self._cancel_events.setdefault(run_id, threading.Event())

        current_job = self.repository.get_job_by_run_id(run_id)
        if current_job is None or current_job["status"] == "cancelled" or cancel_event.is_set():
            if current_job is not None and current_job["status"] == "queued":
                self.repository.request_cancel_job(run_id)
            with self._lock:
                self._cancel_events.pop(run_id, None)
            return

        _, _, out_dir = self.video_library.ensure_storage_dirs()
        overlay_filename: str | None = None
        annotated_filename: str | None = None
        raw_annotated_path = (out_dir / f".raw_run_{run_id}_annotated.mp4").resolve()
        final_annotated_path = (out_dir / f"run_{run_id}_annotated.mp4").resolve()

        self.repository.mark_job_running(run_id, total_frames=task.total_frames)
        cfg_d = task.config_dict

        try:
            cv_config = load_detection_config(
                device=cfg_d["device"],
                confidence_threshold=cfg_d["confidence_threshold"],
                iou_threshold=cfg_d["iou_threshold"],
                sort_max_age=cfg_d["sort_max_age"],
                sort_min_hits=cfg_d["sort_min_hits"],
                sort_iou_threshold=cfg_d["sort_iou_threshold"],
                counting_line_id=cfg_d["line_id"],
                counting_line_start=(int(cfg_d["line_start"][0]), int(cfg_d["line_start"][1])),
                counting_line_end=(int(cfg_d["line_end"][0]), int(cfg_d["line_end"][1])),
                crossing_hysteresis=cfg_d["crossing_hysteresis"],
                color_output_video_path=(raw_annotated_path if task.save_annotated_video else None),
                show_display=False,
                enable_db_persistence=True,
                camera_id=cfg_d["camera_id"],
            )

            db_manager = CrossingPersistenceManager(
                pool=self.pool,
                enabled=True,
                require_db=False,
                max_retries=cv_config.db_retry_attempts,
                connect_timeout=cv_config.db_connect_timeout,
                run_uuid=task.run_uuid,
            )

            if self.pipeline_factory is not None:
                pipeline = self.pipeline_factory(cv_config, db_manager=db_manager)
            else:
                pipeline = DetectionPipeline(
                    cv_config,
                    enable_tracking=True,
                    enable_color=True,
                    enable_db=True,
                    require_db=False,
                    db_manager=db_manager,
                )

            def _on_progress(upd: PipelineProgressUpdate) -> None:
                denom = upd.total_frames or task.total_frames
                pct = min(100.0, (upd.processed_frames * 100.0 / denom)) if denom and denom > 0 else 0.0
                eta: float | None = None
                if (
                    denom
                    and denom > 0
                    and upd.processed_frames >= 12
                    and upd.processing_fps >= 0.1
                ):
                    eta = max(0.0, (denom - upd.processed_frames) / upd.processing_fps)
                try:
                    self.repository.update_job_progress(
                        run_id=run_id,
                        total_frames=int(denom),
                        processed_frames=int(upd.processed_frames),
                        current_frame=int(upd.current_frame),
                        progress_percent=round(pct, 2),
                        processing_fps=float(upd.processing_fps),
                        elapsed_seconds=float(upd.elapsed_seconds),
                        eta_seconds=round(eta, 2) if eta is not None else None,
                        crossing_events_count=int(upd.crossing_events_generated),
                    )
                except Exception as exc:  # pragma: no cover
                    LOGGER.warning("Progress DB update failed for run_id=%d: %s", run_id, exc)

            summary: PipelineSummary = pipeline.run(
                source=task.video_path,
                save_output=bool(task.save_annotated_video),
                output_path=(raw_annotated_path if task.save_annotated_video else None),
                progress_callback=_on_progress,
                cancel_event=cancel_event,
                expected_total_frames=task.total_frames,
                capture_frame_telemetry=True,
                video_id=task.video_id,
            )

            if task.save_annotated_video and raw_annotated_path.is_file():
                if _transcode_for_browser_mp4(raw_annotated_path, final_annotated_path):
                    annotated_filename = final_annotated_path.name
                    try:
                        raw_annotated_path.unlink()
                    except OSError:
                        pass
                else:
                    shutil.move(str(raw_annotated_path), str(final_annotated_path))
                    annotated_filename = final_annotated_path.name

            overlay_filename = f"run_{run_id}_overlays.json.gz"
            overlay_path = (out_dir / "overlays" / overlay_filename).resolve()
            overlay_payload = {
                "run_id": run_id,
                "video_id": task.video_id,
                "resolution": [task.video_width, task.video_height],
                "fps": task.video_fps,
                "line": {
                    "line_id": cfg_d["line_id"],
                    "start": cfg_d["line_start"],
                    "end": cfg_d["line_end"],
                },
                "crossings": [
                    {
                        "event_id": ev.event_id,
                        "track_id": ev.track_id,
                        "vehicle_class": ev.vehicle_class,
                        "direction": ev.direction,
                        "frame_index": ev.frame_index,
                        "crossing_position": [
                            round(float(ev.crossing_position[0]), 1),
                            round(float(ev.crossing_position[1]), 1),
                        ],
                    }
                    for ev in summary.crossing_events
                ],
                "frames": summary.frame_telemetry,
            }
            with gzip.open(overlay_path, "wt", encoding="utf-8") as gz_f:
                json.dump(overlay_payload, gz_f)

            results_payload = {
                "effective_config": cfg_d,
                "detection_stats": {
                    "total_frames_processed": summary.total_frames_processed,
                    "frames_with_detections": summary.frames_with_detections,
                    "total_detections": summary.total_detections,
                    "unique_confirmed_tracks": summary.confirmed_tracks,
                    "class_counts": summary.class_counts,
                    "avg_inference_ms": round(summary.avg_inference_ms, 2),
                    "avg_tracking_ms": round(summary.avg_tracking_ms, 2),
                    "avg_color_ms": round(summary.avg_color_ms, 2),
                    "avg_processing_fps": round(summary.avg_processing_fps, 2),
                },
                "tracking_stats": {
                    "confirmed_tracks": summary.confirmed_tracks,
                    "active_tracks_peak": summary.active_tracks_peak,
                    "track_ids": [int(t["track_id"]) for t in summary.track_summaries],
                    "tracks": summary.track_summaries,
                },
                "crossing_stats": {
                    "total_crossings": summary.total_crossings,
                    "a_to_b_count": summary.a_to_b_count,
                    "b_to_a_count": summary.b_to_a_count,
                    "by_line": {
                        cfg_d["line_id"]: {
                            "total": summary.total_crossings,
                            "a_to_b": summary.a_to_b_count,
                            "b_to_a": summary.b_to_a_count,
                        }
                    },
                },
                "color_stats": {
                    "valid_color_observations": summary.valid_color_observations,
                    "unknown_color_observations": summary.unknown_color_observations,
                    "per_track_colors": {
                        str(tid): meta for tid, meta in summary.track_colors.items()
                    },
                },
            }

            terminal_status = "cancelled" if summary.status == "cancelled" else "completed"
            self.repository.finalize_job(
                run_id=run_id,
                status=terminal_status,
                total_frames=task.total_frames,
                processed_frames=summary.total_frames_processed,
                processing_fps=round(summary.avg_processing_fps, 2),
                elapsed_seconds=round(summary.elapsed_seconds, 2),
                crossing_events_count=summary.total_crossings,
                results_payload=results_payload,
                overlay_filename=overlay_filename,
                annotated_video_filename=annotated_filename,
                error_message="Cancelled by user request." if terminal_status == "cancelled" else None,
            )
        except Exception as exc:
            safe_err = redact_secrets(str(exc))
            LOGGER.exception("Video analysis failed for run_id=%d: %s", run_id, safe_err)
            if raw_annotated_path.exists():
                try:
                    raw_annotated_path.unlink()
                except OSError:
                    pass
            self.repository.finalize_job(
                run_id=run_id,
                status="failed",
                total_frames=task.total_frames,
                processed_frames=0,
                processing_fps=0.0,
                elapsed_seconds=0.0,
                crossing_events_count=0,
                error_message=safe_err,
            )
        finally:
            with self._lock:
                self._cancel_events.pop(run_id, None)
