"""Vehicle detection, SORT tracking, and line-crossing counting pipeline.

Supports local MP4 files and live RTSP streams while reusing Phase 2 RTSP
ingestion configuration and Phase 3 YOLO26s/OpenVINO detection.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

CV_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CV_DIR.parent
INGESTION_DIR = PROJECT_ROOT / "video-ingestion"

for p in (str(PROJECT_ROOT), str(CV_DIR), str(INGESTION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.database import close_shared_pool  # noqa: E402
from backend.services.crossing_persistence import (  # noqa: E402
    CrossingEventRecord,
    CrossingPersistenceManager,
    DatabasePersistenceError,
    PipelineRunCreate,
    parse_event_timestamp,
)
from classification.body_segmenter import OpenVINOBodyPartSegmenter, SegmentationError  # noqa: E402
from classification.color_aggregator import (  # noqa: E402
    TrackColorAggregator,
    VehicleColorPrediction,
)
from classification.color_classifier import (  # noqa: E402
    ColorClassifierError,
    OpenVINOVehicleColorClassifier,
    VehicleColorPipeline,
)
from classification.debug_artifacts import save_debug_sample  # noqa: E402
from config import DetectionConfig, load_detection_config  # noqa: E402
from counting.line_counter import CrossingEvent, LineCounter  # noqa: E402
from detection.detector import (  # noqa: E402
    DetectorError,
    OpenVINOVehicleDetector,
    discover_openvino_devices,
)
from rtsp_receiver import (  # noqa: E402
    configure_opencv_rtsp_env,
    is_tcp_endpoint_reachable,
)
from tracking.sort_tracker import SORTTracker  # noqa: E402
from visualization.draw_detections import (  # noqa: E402
    create_video_writer,
    draw_detections,
    draw_tracked_and_counted,
)

LOGGER = logging.getLogger("vehicle_analytics.cv_pipeline")


class PipelineError(RuntimeError):
    """Raised when the detection, tracking, or counting pipeline fails."""


@dataclass(frozen=True)
class PipelineProgressUpdate:
    """Real-time progress snapshot emitted during a finite or streaming pipeline run."""

    processed_frames: int
    current_frame: int
    total_frames: int | None
    processing_fps: float
    elapsed_seconds: float
    crossing_events_generated: int


@dataclass
class PipelineSummary:
    """Measured execution telemetry for a completed pipeline run."""

    model_name: str
    device: str
    source: str
    input_resolution: str
    source_fps: float
    total_frames_processed: int
    frames_with_detections: int
    class_counts: dict[str, int] = field(
        default_factory=lambda: {"Car": 0, "Motorcycle": 0, "Bus": 0, "Truck": 0}
    )
    avg_inference_ms: float = 0.0
    avg_tracking_ms: float = 0.0
    avg_processing_ms: float = 0.0
    avg_processing_fps: float = 0.0
    confirmed_tracks: int = 0
    active_tracks_peak: int = 0
    total_crossings: int = 0
    a_to_b_count: int = 0
    b_to_a_count: int = 0
    crossing_events: list[CrossingEvent] = field(default_factory=list)
    avg_color_ms: float = 0.0
    valid_color_observations: int = 0
    unknown_color_observations: int = 0
    track_colors: dict[int, dict[str, object]] = field(default_factory=dict)
    debug_artifacts_dir: str | None = None
    db_enabled: bool = False
    db_run_uuid: str | None = None
    db_run_id: int | None = None
    db_persisted_events: int = 0
    db_pending_events: int = 0
    db_failed_write_attempts: int = 0
    output_video_path: str | None = None
    output_codec: str | None = None
    status: str = "completed"
    elapsed_seconds: float = 0.0
    total_detections: int = 0
    track_summaries: list[dict[str, object]] = field(default_factory=list)
    frame_telemetry: list[dict[str, object]] = field(default_factory=list)


def is_rtsp_source(source: str) -> bool:
    """Return True if the provided source string is an RTSP URI."""
    return source.strip().lower().startswith("rtsp://")


class DetectionPipeline:
    """Runs OpenVINO detection, SORT tracking, line counting, and segmented color classification."""

    def __init__(
        self,
        config: DetectionConfig,
        max_reconnect_attempts: int = 5,
        reconnect_delay_seconds: float = 2.0,
        consecutive_failure_limit: int = 15,
        enable_tracking: bool = True,
        enable_color: bool = True,
        save_debug_samples: int = 0,
        debug_artifacts_dir: Path | None = None,
        enable_db: bool = True,
        require_db: bool = False,
        db_manager: CrossingPersistenceManager | None = None,
    ) -> None:
        self.config = config
        self.max_reconnect_attempts = max_reconnect_attempts
        self.reconnect_delay_seconds = reconnect_delay_seconds
        self.consecutive_failure_limit = consecutive_failure_limit
        self.enable_tracking = enable_tracking
        self.enable_color = bool(enable_color and enable_tracking)
        self.enable_db = bool(enable_db and enable_tracking and config.enable_db_persistence)
        self.require_db = bool(require_db)
        self._external_db_manager = db_manager
        self.save_debug_samples = max(0, int(save_debug_samples))
        self.debug_artifacts_dir = (
            debug_artifacts_dir if debug_artifacts_dir is not None else config.debug_artifacts_dir
        )
        self.detector = OpenVINOVehicleDetector(config)
        if self.enable_color:
            self.segmenter: OpenVINOBodyPartSegmenter | None = OpenVINOBodyPartSegmenter(
                model_xml=config.segmentation_model_xml,
                device=config.device,
                confidence_threshold=config.seg_confidence_threshold,
                iou_threshold=config.seg_iou_threshold,
                mask_threshold=config.seg_mask_threshold,
                min_body_pixels=config.seg_min_body_pixels,
                min_body_area_ratio=config.seg_min_body_area_ratio,
            )
            self.color_classifier: OpenVINOVehicleColorClassifier | None = (
                OpenVINOVehicleColorClassifier(
                    model_xml=config.color_model_xml,
                    device=config.device,
                    min_confidence=config.color_confidence_threshold,
                )
            )
        else:
            self.segmenter = None
            self.color_classifier = None

    def _open_local_capture(self, video_path: Path) -> cv2.VideoCapture:
        if not video_path.is_file():
            raise PipelineError(f"Input video file not found: {video_path}")
        if video_path.stat().st_size == 0:
            raise PipelineError(f"Input video file is empty (0 bytes): {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise PipelineError(f"OpenCV failed to open local video file: {video_path}")
        return cap

    def _open_rtsp_capture(self, rtsp_url: str) -> cv2.VideoCapture:
        configure_opencv_rtsp_env("tcp")
        delay = self.reconnect_delay_seconds
        last_error = ""

        for attempt in range(1, self.max_reconnect_attempts + 1):
            if not is_tcp_endpoint_reachable(rtsp_url, timeout=1.5):
                last_error = f"RTSP endpoint unreachable (connection refused/timeout): {rtsp_url}"
            else:
                cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
                if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000.0)
                if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000.0)
                if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if cap.isOpened():
                    return cap
                cap.release()
                last_error = f"OpenCV CAP_FFMPEG failed to open stream at {rtsp_url}"

            LOGGER.warning(
                "RTSP connection attempt %d/%d failed: %s",
                attempt,
                self.max_reconnect_attempts,
                last_error,
            )
            if attempt < self.max_reconnect_attempts:
                time.sleep(delay)
                delay = min(delay * 1.5, 15.0)

        raise PipelineError(
            f"Unable to connect to RTSP stream {rtsp_url} after "
            f"{self.max_reconnect_attempts} attempts. {last_error}"
        )

    def _resolve_output_path(self, explicit_output: Path | None) -> Path:
        if explicit_output is not None:
            return explicit_output
        if self.enable_tracking and self.enable_color:
            return self.config.color_output_video_path
        if self.enable_tracking:
            return self.config.tracked_output_video_path
        return self.config.output_video_path

    def run(
        self,
        source: str | Path,
        save_output: bool = False,
        max_frames: int | None = None,
        output_path: Path | None = None,
        *,
        progress_callback: Callable[[PipelineProgressUpdate], None] | None = None,
        cancel_event: threading.Event | None = None,
        expected_total_frames: int | None = None,
        capture_frame_telemetry: bool = False,
        video_id: int | None = None,
    ) -> PipelineSummary:
        """Process frames from local MP4 or live RTSP stream and collect metrics."""
        source_str = str(source).strip()
        rtsp_mode = is_rtsp_source(source_str)
        local_path: Path | None = None

        if not rtsp_mode:
            candidate = Path(source_str)
            local_path = (
                candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
            )
            source_str = str(local_path)

        tracker = (
            SORTTracker(
                max_age=self.config.sort_max_age,
                min_hits=self.config.sort_min_hits,
                iou_threshold=self.config.sort_iou_threshold,
                trajectory_history_length=self.config.trajectory_history_length,
            )
            if self.enable_tracking
            else None
        )
        counter = (
            LineCounter(
                line_id=self.config.counting_line_id,
                line_start=self.config.counting_line_start,
                line_end=self.config.counting_line_end,
                hysteresis=self.config.crossing_hysteresis,
            )
            if self.enable_tracking
            else None
        )

        color_pipeline = (
            VehicleColorPipeline(
                segmenter=self.segmenter,
                classifier=self.color_classifier,
                aggregator=TrackColorAggregator(
                    min_confidence=self.config.color_confidence_threshold,
                    ema_alpha=self.config.color_ema_alpha,
                ),
                crop_pad_fraction=self.config.color_crop_pad_fraction,
            )
            if (self.enable_color and self.segmenter is not None and self.color_classifier is not None)
            else None
        )

        cap: cv2.VideoCapture | None = None
        writer: cv2.VideoWriter | None = None
        output_codec: str | None = None
        saved_path_str: str | None = None
        target_output_path = self._resolve_output_path(output_path)

        class_counts = {"Car": 0, "Motorcycle": 0, "Bus": 0, "Truck": 0}
        total_frames = 0
        frames_with_detections = 0
        total_inference_ms = 0.0
        total_tracking_ms = 0.0
        total_color_ms = 0.0
        total_processing_ms = 0.0
        valid_color_obs = 0
        unknown_color_obs = 0
        saved_debug_valid_tracks: set[int] = set()
        saved_debug_invalid_count = 0
        saved_debug_total = 0
        active_tracks_peak = 0
        consecutive_failures = 0
        reconnect_cycles = 0
        frame_width = 0
        frame_height = 0
        source_fps = 0.0
        crossed_tracks: set[int] = set()
        track_lifecycle: dict[int, dict[str, object]] = {}
        frame_telemetry: list[dict[str, object]] = []
        run_status = "completed"
        run_error_message: str | None = None
        run_wall_start = time.perf_counter()
        last_progress_emit = 0.0
        db_telemetry: dict[str, object] = {
            "db_enabled": False,
            "db_run_uuid": None,
            "db_run_id": None,
            "db_persisted_events": 0,
            "db_pending_events": 0,
            "db_failed_write_attempts": 0,
        }

        db_target_url: str | None = (
            self.config.database_url
            if self.config.database_url
            else (self.config.resolve_psycopg_conninfo() if self.config.is_db_configured else "")
        )
        db_manager = (
            self._external_db_manager
            if self._external_db_manager is not None
            else CrossingPersistenceManager(
                database_url=db_target_url,
                enabled=self.enable_db,
                require_db=self.require_db,
                max_retries=self.config.db_retry_attempts,
                connect_timeout=self.config.db_connect_timeout,
            )
        )

        try:
            db_manager.start_run(
                PipelineRunCreate(
                    source_type="rtsp" if rtsp_mode else "mp4",
                    source_uri=source_str,
                    model_name=self.config.model_name,
                    segmentation_model=(
                        self.config.segmentation_model_xml.stem if self.enable_color else None
                    ),
                    color_model=(
                        self.config.color_model_xml.stem if self.enable_color else None
                    ),
                    device=self.detector.device,
                    line_id=self.config.counting_line_id,
                    line_start=(
                        float(self.config.counting_line_start[0]),
                        float(self.config.counting_line_start[1]),
                    ),
                    line_end=(
                        float(self.config.counting_line_end[0]),
                        float(self.config.counting_line_end[1]),
                    ),
                    camera_id=self.config.camera_id,
                    video_id=video_id,
                    confidence_threshold=self.config.confidence_threshold,
                    iou_threshold=self.config.iou_threshold,
                    sort_max_age=self.config.sort_max_age,
                    sort_min_hits=self.config.sort_min_hits,
                    sort_iou_threshold=self.config.sort_iou_threshold,
                    crossing_hysteresis=self.config.crossing_hysteresis,
                    expected_total_frames=expected_total_frames,
                )
            )
            cap = (
                self._open_rtsp_capture(source_str)
                if rtsp_mode
                else self._open_local_capture(local_path)  # type: ignore[arg-type]
            )
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if source_fps <= 0.0 or source_fps > 240.0:
                source_fps = 12.5
            finite_total_frames: int | None = expected_total_frames
            if not rtsp_mode and finite_total_frames is None:
                cap_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if cap_count > 0:
                    finite_total_frames = cap_count
            if max_frames is not None and finite_total_frames is not None:
                finite_total_frames = min(finite_total_frames, int(max_frames))

            fps_window_start = time.perf_counter()
            fps_window_frames = 0
            smoothed_fps = 0.0

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    LOGGER.info("Cancellation requested; stopping pipeline cleanly after %d frames.", total_frames)
                    run_status = "cancelled"
                    run_error_message = "Cancelled by user request."
                    break
                if max_frames is not None and total_frames >= max_frames:
                    LOGGER.info("Reached max_frames=%d; stopping pipeline.", max_frames)
                    break

                t_frame_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    if not rtsp_mode:
                        if total_frames == 0:
                            raise PipelineError(
                                f"Unable to decode any frames from local video: {source_str}"
                            )
                        break

                    consecutive_failures += 1
                    if consecutive_failures < self.consecutive_failure_limit:
                        time.sleep(0.1)
                        continue

                    reconnect_cycles += 1
                    if reconnect_cycles > self.max_reconnect_attempts:
                        raise PipelineError(
                            "RTSP stream interrupted repeatedly and exceeded reconnection limit."
                        )
                    LOGGER.warning(
                        "RTSP frame stream interrupted. Reconnecting (cycle %d/%d)...",
                        reconnect_cycles,
                        self.max_reconnect_attempts,
                    )
                    cap.release()
                    cap = self._open_rtsp_capture(source_str)
                    consecutive_failures = 0
                    continue

                consecutive_failures = 0
                reconnect_cycles = 0

                result = self.detector.detect(frame)
                frame_width = result.frame_width
                frame_height = result.frame_height
                total_frames += 1
                fps_window_frames += 1
                total_inference_ms += result.inference_time_ms

                if result.detections:
                    frames_with_detections += 1
                    for det in result.detections:
                        if det.class_name in class_counts:
                            class_counts[det.class_name] += 1

                tracks = []
                tracking_ms = 0.0
                color_ms = 0.0
                frame_track_colors: dict[int, VehicleColorPrediction] | None = (
                    {} if color_pipeline is not None else None
                )
                frame_track_segmentations: dict[int, tuple[tuple[int, int, int, int], np.ndarray]] | None = (
                    {} if color_pipeline is not None else None
                )
                if tracker is not None and counter is not None:
                    t_trk_start = time.perf_counter()
                    tracks = tracker.update(result.detections)
                    new_events = counter.update(tracks, frame_index=total_frames - 1)
                    tracking_ms = (time.perf_counter() - t_trk_start) * 1000.0
                    total_tracking_ms += tracking_ms
                    active_tracks_peak = max(active_tracks_peak, len(tracks))
                    for event in new_events:
                        LOGGER.info(
                            "Crossing Event #%d | track_id=%d class=%s direction=%s pos=%s frame=%s",
                            event.event_id,
                            event.track_id,
                            event.vehicle_class,
                            event.direction,
                            event.crossing_position,
                            event.frame_index,
                        )

                    if color_pipeline is not None and frame_track_colors is not None:
                        t_col_start = time.perf_counter()
                        frame_idx = total_frames - 1
                        for track in tracks:
                            if track.time_since_update == 0:
                                analysis = color_pipeline.analyze_vehicle(
                                    frame, track.bbox, track_id=track.track_id
                                )
                                pred = analysis.prediction
                                if analysis.inference.color != "Unknown":
                                    valid_color_obs += 1
                                else:
                                    unknown_color_obs += 1
                                frame_track_colors[track.track_id] = pred
                                if (
                                    frame_track_segmentations is not None
                                    and analysis.segmentation.painted_body_mask is not None
                                    and np.any(analysis.segmentation.painted_body_mask)
                                ):
                                    frame_track_segmentations[track.track_id] = (
                                        analysis.crop_bbox_xyxy,
                                        analysis.segmentation.painted_body_mask,
                                    )
                                if (
                                    db_manager.is_active
                                    and track.track_id in crossed_tracks
                                    and pred.aggregated_color != "Unknown"
                                ):
                                    db_manager.update_crossed_track_color(
                                        line_id=self.config.counting_line_id,
                                        track_id=track.track_id,
                                        vehicle_color=pred.aggregated_color,
                                        color_confidence=pred.aggregated_confidence,
                                        color_sample_count=pred.valid_sample_count,
                                        detection_confidence=track.confidence,
                                    )

                                if self.save_debug_samples > 0 and saved_debug_total < self.save_debug_samples:
                                    want_valid = (
                                        analysis.segmentation.quality.is_valid
                                        and track.track_id not in saved_debug_valid_tracks
                                        and analysis.segmentation.quality.body_pixel_count >= 1000
                                    )
                                    want_invalid = (
                                        not analysis.segmentation.quality.is_valid
                                        and saved_debug_invalid_count < max(1, self.save_debug_samples // 4)
                                        and (
                                            saved_debug_total < self.save_debug_samples - 1
                                            or saved_debug_invalid_count == 0
                                        )
                                    )
                                    if want_valid or want_invalid:
                                        tag = "valid" if analysis.segmentation.quality.is_valid else "invalid"
                                        sample_name = f"sample_{saved_debug_total + 1:02d}_f{frame_idx:03d}_tid{track.track_id}_{tag}"
                                        save_debug_sample(
                                            output_dir=self.debug_artifacts_dir,
                                            sample_name=sample_name,
                                            crop_bgr=analysis.crop_bgr,
                                            segmentation=analysis.segmentation,
                                            payload=analysis.payload,
                                            prediction=pred,
                                            frame_index=frame_idx,
                                            vehicle_class=track.class_name,
                                            detection_confidence=track.confidence,
                                            bbox_xyxy=track.bbox,
                                            classifier_called=analysis.inference.classifier_called,
                                        )
                                        saved_debug_total += 1
                                        if analysis.segmentation.quality.is_valid:
                                            saved_debug_valid_tracks.add(track.track_id)
                                        else:
                                            saved_debug_invalid_count += 1
                            elif track.time_since_update <= 1:
                                existing_pred = color_pipeline.aggregator.get_track_prediction(track.track_id)
                                if existing_pred is not None:
                                    frame_track_colors[track.track_id] = existing_pred
                        color_ms = (time.perf_counter() - t_col_start) * 1000.0
                        total_color_ms += color_ms

                    if new_events and db_manager.is_active:
                        tracks_by_id = {t.track_id: t for t in tracks}
                        for event in new_events:
                            color_pred = (
                                frame_track_colors.get(event.track_id)
                                if frame_track_colors is not None
                                else None
                            )
                            if color_pred is None and color_pipeline is not None:
                                color_pred = color_pipeline.aggregator.get_track_prediction(
                                    event.track_id
                                )
                            matched_track = tracks_by_id.get(event.track_id)
                            record = CrossingEventRecord(
                                local_event_id=event.event_id,
                                track_id=event.track_id,
                                line_id=event.line_id,
                                vehicle_class=event.vehicle_class,
                                detection_confidence=(
                                    float(matched_track.confidence)
                                    if matched_track is not None
                                    else 0.0
                                ),
                                vehicle_color=(
                                    color_pred.aggregated_color
                                    if color_pred is not None
                                    else "Unknown"
                                ),
                                color_confidence=(
                                    float(color_pred.aggregated_confidence)
                                    if color_pred is not None
                                    else 0.0
                                ),
                                color_sample_count=(
                                    int(color_pred.valid_sample_count)
                                    if color_pred is not None
                                    else 0
                                ),
                                direction=event.direction,
                                crossing_x=float(event.crossing_position[0]),
                                crossing_y=float(event.crossing_position[1]),
                                frame_index=event.frame_index,
                                event_timestamp=parse_event_timestamp(event.timestamp),
                                camera_id=self.config.camera_id,
                                event_uuid=str(
                                    uuid.uuid5(
                                        uuid.NAMESPACE_URL,
                                        f"vehicle-analytics:{db_manager.run_uuid}:{self.config.camera_id}:{event.line_id}:{event.track_id}",
                                    )
                                ),
                            )
                            db_manager.record_crossing(record)
                            crossed_tracks.add(event.track_id)

                    frame_idx_now = total_frames - 1
                    for track in tracks:
                        if not track.is_confirmed and track.hits < 1:
                            continue
                        lc = track_lifecycle.get(track.track_id)
                        if lc is None:
                            lc = {
                                "track_id": int(track.track_id),
                                "vehicle_class": track.class_name,
                                "first_frame": frame_idx_now,
                                "last_frame": frame_idx_now,
                                "hits": int(track.hits),
                                "is_confirmed": bool(track.is_confirmed),
                                "trajectory": [[round(float(track.center[0]), 1), round(float(track.center[1]), 1)]],
                                "crossing_direction": None,
                            }
                            track_lifecycle[track.track_id] = lc
                        else:
                            lc["last_frame"] = frame_idx_now
                            lc["hits"] = max(int(lc["hits"]), int(track.hits))
                            lc["is_confirmed"] = bool(lc["is_confirmed"] or track.is_confirmed)
                            if track.time_since_update == 0:
                                traj_pts = lc["trajectory"]
                                if isinstance(traj_pts, list):
                                    pt = [round(float(track.center[0]), 1), round(float(track.center[1]), 1)]
                                    if not traj_pts or traj_pts[-1] != pt:
                                        traj_pts.append(pt)
                    for event in new_events:
                        if event.track_id in track_lifecycle:
                            track_lifecycle[event.track_id]["crossing_direction"] = event.direction

                if capture_frame_telemetry:
                    frame_idx_now = total_frames - 1
                    telemetry_dets = [
                        {
                            "class_name": det.class_name,
                            "confidence": round(float(det.confidence), 4),
                            "bbox": [
                                round(float(det.x1), 1),
                                round(float(det.y1), 1),
                                round(float(det.x2), 1),
                                round(float(det.y2), 1),
                            ],
                        }
                        for det in result.detections
                    ]
                    telemetry_tracks = []
                    for trk in tracks:
                        if trk.time_since_update > 1:
                            continue
                        cpred = frame_track_colors.get(trk.track_id) if frame_track_colors is not None else None
                        mask_polygons: list[list[list[float]]] = []
                        if frame_track_segmentations is not None and trk.track_id in frame_track_segmentations:
                            crop_box, raw_mask = frame_track_segmentations[trk.track_id]
                            if raw_mask is not None and raw_mask.size > 0 and np.any(raw_mask):
                                contours, _ = cv2.findContours(
                                    raw_mask.astype(np.uint8),
                                    cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE,
                                )
                                cx_off, cy_off = int(crop_box[0]), int(crop_box[1])
                                for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
                                    if cv2.contourArea(cnt) < 20.0:
                                        continue
                                    approx = cv2.approxPolyDP(cnt, 2.5, True)
                                    pts = approx.reshape(-1, 2)
                                    if len(pts) >= 3:
                                        mask_polygons.append(
                                            [[round(float(px + cx_off), 1), round(float(py + cy_off), 1)] for px, py in pts[:36]]
                                        )
                        telemetry_tracks.append(
                            {
                                "track_id": int(trk.track_id),
                                "class_name": trk.class_name,
                                "confidence": round(float(trk.confidence), 4),
                                "is_confirmed": bool(trk.is_confirmed),
                                "bbox": [
                                    round(float(trk.bbox[0]), 1),
                                    round(float(trk.bbox[1]), 1),
                                    round(float(trk.bbox[2]), 1),
                                    round(float(trk.bbox[3]), 1),
                                ],
                                "center": [
                                    round(float(trk.center[0]), 1),
                                    round(float(trk.center[1]), 1),
                                ],
                                "trajectory": [
                                    [round(float(px), 1), round(float(py), 1)]
                                    for px, py in trk.trajectory[-20:]
                                ],
                                "color": cpred.aggregated_color if cpred is not None else "Unknown",
                                "color_confidence": (
                                    round(float(cpred.aggregated_confidence), 4)
                                    if cpred is not None
                                    else 0.0
                                ),
                                "mask_polygons": mask_polygons,
                            }
                        )
                    frame_telemetry.append(
                        {
                            "frame_index": frame_idx_now,
                            "detections": telemetry_dets,
                            "tracks": telemetry_tracks,
                        }
                    )

                now = time.perf_counter()
                window_elapsed = now - fps_window_start
                if window_elapsed >= 1.0:
                    smoothed_fps = fps_window_frames / window_elapsed
                    fps_window_frames = 0
                    fps_window_start = now

                if progress_callback is not None and (
                    total_frames <= 1
                    or (now - last_progress_emit) >= 0.3
                    or (finite_total_frames is not None and total_frames >= finite_total_frames)
                ):
                    elapsed_now = now - run_wall_start
                    cum_fps = (total_frames / elapsed_now) if elapsed_now > 0.05 else 0.0
                    progress_callback(
                        PipelineProgressUpdate(
                            processed_frames=total_frames,
                            current_frame=max(0, total_frames - 1),
                            total_frames=finite_total_frames,
                            processing_fps=round(smoothed_fps if smoothed_fps > 0 else cum_fps, 2),
                            elapsed_seconds=round(elapsed_now, 2),
                            crossing_events_generated=counter.total_count if counter is not None else 0,
                        )
                    )
                    last_progress_emit = now

                need_annotated = save_output or self.config.show_display
                if need_annotated:
                    if tracker is not None and counter is not None:
                        annotated = draw_tracked_and_counted(
                            frame,
                            tracks=tracks,
                            line_start=self.config.counting_line_start,
                            line_end=self.config.counting_line_end,
                            line_id=self.config.counting_line_id,
                            total_crossings=counter.total_count,
                            a_to_b_count=counter.a_to_b_count,
                            b_to_a_count=counter.b_to_a_count,
                            recent_events=counter.events,
                            track_colors=frame_track_colors,
                            processing_fps=smoothed_fps,
                            inference_ms=result.inference_time_ms,
                            tracking_ms=tracking_ms,
                            color_ms=color_ms,
                            device=result.device,
                            track_segmentations=frame_track_segmentations,
                            frame_index=total_frames - 1,
                        )
                    else:
                        annotated = draw_detections(
                            frame,
                            result.detections,
                            processing_fps=smoothed_fps,
                            inference_ms=result.inference_time_ms,
                            device=result.device,
                        )
                else:
                    annotated = frame

                if save_output and writer is None:
                    writer, output_codec = create_video_writer(
                        target_output_path,
                        fps=source_fps,
                        frame_size=(frame_width, frame_height),
                        source_path=local_path,
                    )
                    saved_path_str = str(target_output_path)
                    LOGGER.info(
                        "Writing annotated video to %s (codec=%s, fps=%.2f)",
                        saved_path_str,
                        output_codec,
                        source_fps,
                    )

                if writer is not None:
                    writer.write(annotated)

                frame_proc_ms = (time.perf_counter() - t_frame_start) * 1000.0
                total_processing_ms += frame_proc_ms

                if self.config.show_display:
                    cv2.imshow(self.config.window_name, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        LOGGER.info("Exit key pressed; stopping pipeline.")
                        break
        except KeyboardInterrupt:
            LOGGER.info("Interrupted by user (Ctrl+C); shutting down pipeline.")
            run_status = "cancelled"
            run_error_message = "Interrupted by operator."
        except Exception as exc:
            run_status = "failed"
            run_error_message = str(exc)
            raise
        finally:
            elapsed_wall = max(0.0, time.perf_counter() - run_wall_start)
            avg_fps_final = (total_frames / elapsed_wall) if elapsed_wall > 0.0 and total_frames > 0 else 0.0
            db_telemetry = db_manager.finish_run(
                status=run_status,
                total_frames=total_frames,
                confirmed_tracks=tracker.confirmed_track_count if tracker is not None else 0,
                total_crossings=counter.total_count if counter is not None else 0,
                processing_fps=round(avg_fps_final, 2),
                elapsed_seconds=round(elapsed_wall, 2),
                annotated_video_filename=(Path(saved_path_str).name if saved_path_str else None),
                error_message=run_error_message,
            )
            if writer is not None:
                writer.release()
            if cap is not None:
                cap.release()
            if self.config.show_display:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass

        avg_inf = total_inference_ms / total_frames if total_frames > 0 else 0.0
        avg_trk = total_tracking_ms / total_frames if total_frames > 0 else 0.0
        avg_col = total_color_ms / total_frames if total_frames > 0 else 0.0
        avg_proc = total_processing_ms / total_frames if total_frames > 0 else 0.0
        avg_fps = 1000.0 / avg_proc if avg_proc > 0.0 else 0.0
        track_color_summaries = (
            color_pipeline.aggregator.all_track_summaries() if color_pipeline is not None else {}
        )
        confirmed_track_summaries: list[dict[str, object]] = []
        for tid in sorted(track_lifecycle.keys()):
            item = dict(track_lifecycle[tid])
            if not item.get("is_confirmed"):
                continue
            first_f = int(item.get("first_frame") or 0)
            last_f = int(item.get("last_frame") or first_f)
            dur_f = max(1, last_f - first_f + 1)
            c_meta = track_color_summaries.get(tid, {})
            item["duration_frames"] = dur_f
            item["duration_seconds"] = round(dur_f / source_fps, 2) if source_fps > 0 else 0.0
            item["final_color"] = c_meta.get("aggregated_color", "Unknown")
            item["color_confidence"] = float(c_meta.get("aggregated_confidence", 0.0))
            item["valid_color_samples"] = int(c_meta.get("valid_sample_count", 0))
            confirmed_track_summaries.append(item)

        return PipelineSummary(
            model_name=self.config.model_name,
            device=self.detector.device,
            source=source_str,
            input_resolution=f"{frame_width}x{frame_height}" if frame_width else "0x0",
            source_fps=source_fps,
            total_frames_processed=total_frames,
            frames_with_detections=frames_with_detections,
            class_counts=class_counts,
            avg_inference_ms=avg_inf,
            avg_tracking_ms=avg_trk,
            avg_processing_ms=avg_proc,
            avg_processing_fps=avg_fps,
            confirmed_tracks=tracker.confirmed_track_count if tracker is not None else 0,
            active_tracks_peak=active_tracks_peak,
            total_crossings=counter.total_count if counter is not None else 0,
            a_to_b_count=counter.a_to_b_count if counter is not None else 0,
            b_to_a_count=counter.b_to_a_count if counter is not None else 0,
            crossing_events=counter.events if counter is not None else [],
            avg_color_ms=avg_col,
            valid_color_observations=valid_color_obs,
            unknown_color_observations=unknown_color_obs,
            track_colors=track_color_summaries,
            debug_artifacts_dir=(str(self.debug_artifacts_dir) if saved_debug_total > 0 else None),
            db_enabled=bool(db_telemetry.get("db_enabled", False)),
            db_run_uuid=db_telemetry.get("db_run_uuid"),  # type: ignore[arg-type]
            db_run_id=db_telemetry.get("db_run_id"),  # type: ignore[arg-type]
            db_persisted_events=int(db_telemetry.get("db_persisted_events", 0)),  # type: ignore[arg-type]
            db_pending_events=int(db_telemetry.get("db_pending_events", 0)),  # type: ignore[arg-type]
            db_failed_write_attempts=int(db_telemetry.get("db_failed_write_attempts", 0)),  # type: ignore[arg-type]
            output_video_path=saved_path_str,
            output_codec=output_codec,
            status=run_status,
            elapsed_seconds=round(elapsed_wall, 2),
            total_detections=sum(class_counts.values()),
            track_summaries=confirmed_track_summaries,
            frame_telemetry=frame_telemetry,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for local MP4 or live RTSP detection and tracking."""
    parser = argparse.ArgumentParser(
        description="Vehicle detection, SORT tracking, and line-counting pipeline."
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Path to local MP4 video or RTSP URL (default: VIDEO_INPUT from .env)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to OpenVINO IR .xml or directory (default: models/detection/openvino/)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="OpenVINO device (CPU default; GPU/NPU only when verified available)",
    )
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold (0..1]")
    parser.add_argument("--iou", type=float, default=None, help="NMS IoU threshold (0..1]")
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save annotated output video to TRACKED_OUTPUT_VIDEO_PATH",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Custom output video path (implies --save)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening an OpenCV GUI window",
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="Disable SORT tracking and line counting (Phase 3 detection-only mode)",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable Phase 5 body-part segmentation and color classification",
    )
    parser.add_argument(
        "--debug-samples",
        type=int,
        default=0,
        help="Save up to N Phase 5 visual segmentation/classification debug bundles",
    )
    parser.add_argument(
        "--debug-dir",
        default=None,
        help="Output directory for Phase 5 debug artifacts",
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="Optional PostgreSQL URL overriding DB_* / DATABASE_URL from .env",
    )
    parser.add_argument(
        "--camera-id",
        default=None,
        help="Camera identifier persisted with crossing events (default: CAMERA_ID from .env)",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Disable PostgreSQL crossing event persistence for this run",
    )
    parser.add_argument(
        "--require-db",
        action="store_true",
        help="Fail fast if PostgreSQL DATABASE_URL is missing or unreachable",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after processing N frames",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for OpenVINO detection, SORT tracking, counting, and color classification."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    try:
        enable_tracking = not args.no_tracking
        enable_color = bool(enable_tracking and not args.no_color)
        explicit_out = Path(args.output) if args.output is not None else None
        if explicit_out is not None and not explicit_out.is_absolute():
            explicit_out = (PROJECT_ROOT / explicit_out).resolve()
        debug_dir = Path(args.debug_dir) if args.debug_dir is not None else None
        if debug_dir is not None and not debug_dir.is_absolute():
            debug_dir = (PROJECT_ROOT / debug_dir).resolve()

        config = load_detection_config(
            model_path=args.model,
            device=args.device,
            confidence_threshold=args.conf,
            iou_threshold=args.iou,
            output_video_path=explicit_out if not enable_tracking else None,
            tracked_output_video_path=explicit_out if (enable_tracking and not enable_color) else None,
            color_output_video_path=explicit_out if enable_color else None,
            show_display=not args.no_display,
            database_url=args.db_url,
            enable_db_persistence=not args.no_db,
            camera_id=args.camera_id,
        )
        source = args.source if args.source is not None else str(config.default_video_input)
        save_output = bool(args.save or args.output is not None)

        LOGGER.info("Available OpenVINO devices: %s", discover_openvino_devices())
        pipeline = DetectionPipeline(
            config,
            enable_tracking=enable_tracking,
            enable_color=enable_color,
            save_debug_samples=args.debug_samples,
            debug_artifacts_dir=debug_dir,
            enable_db=not args.no_db,
            require_db=args.require_db,
        )
        summary = pipeline.run(
            source=source,
            save_output=save_output,
            max_frames=args.max_frames,
            output_path=explicit_out,
        )
        LOGGER.info(
            "Pipeline Summary | model=%s device=%s res=%s frames=%d detected_frames=%d "
            "frame_detections=%s confirmed_tracks=%d crossings=%d (A_TO_B=%d, B_TO_A=%d) "
            "avg_infer=%.1fms avg_sort=%.2fms avg_color=%.1fms avg_fps=%.2f "
            "db_enabled=%s db_run_id=%s db_persisted=%d db_pending=%d "
            "track_colors=%s output=%s",
            summary.model_name,
            summary.device,
            summary.input_resolution,
            summary.total_frames_processed,
            summary.frames_with_detections,
            summary.class_counts,
            summary.confirmed_tracks,
            summary.total_crossings,
            summary.a_to_b_count,
            summary.b_to_a_count,
            summary.avg_inference_ms,
            summary.avg_tracking_ms,
            summary.avg_color_ms,
            summary.avg_processing_fps,
            summary.db_enabled,
            summary.db_run_id,
            summary.db_persisted_events,
            summary.db_pending_events,
            summary.track_colors,
            summary.output_video_path,
        )
        return 0
    except (
        DetectorError,
        SegmentationError,
        ColorClassifierError,
        DatabasePersistenceError,
        PipelineError,
        ValueError,
    ) as exc:
        LOGGER.error("%s", exc)
        return 1
    finally:
        close_shared_pool()


if __name__ == "__main__":
    sys.exit(main())
