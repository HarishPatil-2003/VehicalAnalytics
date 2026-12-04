"""Unit & live PostgreSQL/OpenVINO integration tests for Video Test Lab module."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INGESTION_DIR = PROJECT_ROOT / "video-ingestion"
for p in (str(PROJECT_ROOT), str(INGESTION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.api.v1.dependencies import get_job_runner, get_video_lab_service  # noqa: E402
from backend.config import Settings, get_settings  # noqa: E402
from backend.database import close_shared_pool, get_db_connection, init_shared_pool  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.repositories.analytics_repository import AnalyticsRepository  # noqa: E402
from backend.repositories.video_lab_repository import VideoLabRepository  # noqa: E402
from backend.schemas.video_lab import AnalysisLaunchRequest, GroundTruthAnnotationCreate  # noqa: E402
from backend.services.evaluation_service import (  # noqa: E402
    UNAVAILABLE_ACCURACY_REASON,
    evaluate_run_against_ground_truth,
)
from backend.services.job_runner import VideoAnalysisJobRunner  # noqa: E402
from backend.services.video_lab_service import VideoLabService  # noqa: E402
from backend.services.video_library_service import (  # noqa: E402
    VideoLibraryService,
    inspect_video_file,
)
from ffmpeg_stream import find_ffmpeg_executable  # noqa: E402


def _make_synthetic_h264_mp4(
    target_path: Path,
    *,
    width: int = 320,
    height: int = 240,
    fps: float = 12.0,
    num_frames: int = 24,
) -> Path:
    """Create a real playable H.264 MP4 test clip via FFmpeg (no mocks)."""
    ffmpeg = find_ffmpeg_executable()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    raw_avi = target_path.with_suffix(".tmp.avi")
    writer = cv2.VideoWriter(
        str(raw_avi),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )
    assert writer.isOpened(), "Failed to create temporary synthetic AVI"
    try:
        for f_idx in range(num_frames):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            cv2.line(frame, (0, height // 2), (width, height // 2), (180, 180, 180), 2)
            y_pos = int(20 + (f_idx * (height - 80)) / max(1, num_frames - 1))
            cv2.rectangle(frame, (80, y_pos), (180, y_pos + 44), (240, 240, 240), -1)
            writer.write(frame)
    finally:
        writer.release()

    cmd = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(raw_avi),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if raw_avi.exists():
        raw_avi.unlink()
    assert proc.returncode == 0, f"FFmpeg transcode failed: {proc.stderr}"
    return target_path


class _InMemoryVideoLabRepository:
    """Deterministic in-memory repository clone supporting unit tests cleanly."""

    def __init__(self) -> None:
        self.videos: dict[int, dict[str, Any]] = {}
        self.jobs: dict[int, dict[str, Any]] = {}
        self.runs: dict[int, dict[str, Any]] = {}
        self.annotations: dict[int, dict[str, Any]] = {}
        self.evaluations: dict[int, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self._vid_seq = 1
        self._run_seq = 100
        self._ann_seq = 1

    def upsert_builtin_video(self, payload: dict[str, Any]) -> dict[str, Any]:
        for existing in self.videos.values():
            if existing["stored_filename"] == payload["stored_filename"]:
                existing.update(payload)
                return dict(existing)
        payload = dict(payload, storage_scope="builtin")
        return self.create_video(payload)

    def create_video(self, payload: dict[str, Any]) -> dict[str, Any]:
        vid = self._vid_seq
        self._vid_seq += 1
        rec = {
            "id": vid,
            "video_uuid": str(payload.get("video_uuid") or uuid.uuid4()),
            "display_name": payload["display_name"],
            "original_filename": payload["original_filename"],
            "stored_filename": payload["stored_filename"],
            "storage_scope": payload.get("storage_scope", "uploaded"),
            "container_format": payload["container_format"],
            "video_codec": payload["video_codec"],
            "width": int(payload["width"]),
            "height": int(payload["height"]),
            "resolution": f"{int(payload['width'])}x{int(payload['height'])}",
            "duration_seconds": float(payload["duration_seconds"]),
            "fps": float(payload["fps"]),
            "total_frames": int(payload["total_frames"]),
            "file_size_bytes": int(payload["file_size_bytes"]),
            "sha256": payload["sha256"],
            "is_eligible": bool(payload.get("is_eligible", True)),
            "ineligibility_reason": payload.get("ineligibility_reason"),
            "uploaded_at": datetime.now(timezone.utc),
            "stream_url": f"/api/v1/videos/{vid}/stream",
            "has_ground_truth": False,
            "annotation_count": 0,
            "runs_count": 0,
            "latest_run_id": None,
            "latest_run_status": None,
        }
        self.videos[vid] = rec
        return dict(rec)

    def list_videos(self) -> list[dict[str, Any]]:
        out = []
        for vid, v in self.videos.items():
            copy = dict(v)
            anns = [a for a in self.annotations.values() if a["video_id"] == vid]
            runs = [r for r in self.runs.values() if r.get("video_id") == vid]
            copy["annotation_count"] = len(anns)
            copy["has_ground_truth"] = len(anns) > 0
            copy["runs_count"] = len(runs)
            out.append(copy)
        return out

    def get_video_by_id(self, video_id: int) -> dict[str, Any] | None:
        return next((v for v in self.list_videos() if v["id"] == video_id), None)

    def create_queued_job_and_run(
        self,
        *,
        video_id: int,
        job_uuid: str,
        run_payload: Any,
        total_frames: int,
        effective_config: dict[str, Any],
    ) -> dict[str, Any]:
        run_id = self._run_seq
        self._run_seq += 1
        now = datetime.now(timezone.utc)
        self.runs[run_id] = {
            "id": run_id,
            "run_uuid": run_payload.run_uuid,
            "camera_id": run_payload.camera_id,
            "video_id": video_id,
            "source_type": "mp4",
            "source_uri": run_payload.source_uri,
            "model_name": run_payload.model_name,
            "segmentation_model": run_payload.segmentation_model,
            "color_model": run_payload.color_model,
            "device": run_payload.device,
            "line_id": run_payload.line_id,
            "line_start_x": float(run_payload.line_start[0]),
            "line_start_y": float(run_payload.line_start[1]),
            "line_end_x": float(run_payload.line_end[0]),
            "line_end_y": float(run_payload.line_end[1]),
            "confidence_threshold": run_payload.confidence_threshold,
            "iou_threshold": run_payload.iou_threshold,
            "status": "queued",
            "total_frames": 0,
            "processed_frames": 0,
            "expected_total_frames": total_frames,
            "confirmed_tracks": 0,
            "total_crossings": 0,
            "processing_fps": 0.0,
            "elapsed_seconds": 0.0,
            "started_at": now,
            "ended_at": None,
        }
        self.jobs[run_id] = {
            "id": run_id,
            "job_uuid": job_uuid,
            "video_id": video_id,
            "video_name": self.videos[video_id]["display_name"],
            "run_id": run_id,
            "run_uuid": run_payload.run_uuid,
            "status": "queued",
            "total_frames": total_frames,
            "processed_frames": 0,
            "current_frame": 0,
            "completed_percentage": 0.0,
            "processing_fps": 0.0,
            "elapsed_seconds": 0.0,
            "eta_seconds": None,
            "crossing_events_generated": 0,
            "cancel_requested": False,
            "effective_config": effective_config,
            "results_raw": None,
            "overlay_filename": None,
            "annotated_video_filename": None,
            "has_overlay_telemetry": False,
            "has_annotated_video": False,
            "annotated_video_url": None,
            "last_error": None,
            "created_at": now,
            "started_at": None,
            "ended_at": None,
        }
        return dict(self.jobs[run_id])

    def get_job_by_run_id(self, run_id: int) -> dict[str, Any] | None:
        return dict(self.jobs[run_id]) if run_id in self.jobs else None

    def list_jobs(self, **kwargs: Any) -> tuple[list[dict[str, Any]], int]:
        del kwargs
        vals = [dict(v) for v in self.jobs.values()]
        return vals, len(vals)

    def mark_job_running(self, run_id: int, total_frames: int | None = None) -> None:
        if run_id in self.jobs:
            self.jobs[run_id]["status"] = "running"
            self.jobs[run_id]["started_at"] = datetime.now(timezone.utc)
        if run_id in self.runs:
            self.runs[run_id]["status"] = "running"

    def update_job_progress(self, *, run_id: int, **kwargs: Any) -> None:
        if run_id in self.jobs and self.jobs[run_id]["status"] == "running":
            self.jobs[run_id].update(kwargs)
            self.jobs[run_id]["completed_percentage"] = kwargs.get("progress_percent", 0.0)
            self.jobs[run_id]["crossing_events_generated"] = kwargs.get("crossing_events_count", 0)

    def finalize_job(self, *, run_id: int, status: str, **kwargs: Any) -> None:
        if run_id in self.jobs:
            j = self.jobs[run_id]
            j["status"] = status
            j["processed_frames"] = kwargs.get("processed_frames", 0)
            j["total_frames"] = kwargs.get("total_frames", j["total_frames"])
            j["completed_percentage"] = 100.0 if status == "completed" else 0.0
            j["processing_fps"] = kwargs.get("processing_fps", 0.0)
            j["elapsed_seconds"] = kwargs.get("elapsed_seconds", 0.0)
            j["crossing_events_generated"] = kwargs.get("crossing_events_count", 0)
            j["results_raw"] = json.dumps(kwargs["results_payload"]) if kwargs.get("results_payload") else None
            j["overlay_filename"] = kwargs.get("overlay_filename")
            j["has_overlay_telemetry"] = bool(kwargs.get("overlay_filename"))
            j["annotated_video_filename"] = kwargs.get("annotated_video_filename")
            j["has_annotated_video"] = bool(kwargs.get("annotated_video_filename"))
            j["last_error"] = kwargs.get("error_message")
            j["ended_at"] = datetime.now(timezone.utc)
        if run_id in self.runs:
            r = self.runs[run_id]
            r["status"] = status
            r["total_frames"] = kwargs.get("processed_frames", 0)
            r["processing_fps"] = kwargs.get("processing_fps", 0.0)
            r["elapsed_seconds"] = kwargs.get("elapsed_seconds", 0.0)
            r["ended_at"] = datetime.now(timezone.utc)

    def request_cancel_job(self, run_id: int) -> dict[str, Any] | None:
        if run_id not in self.jobs:
            return None
        self.jobs[run_id]["cancel_requested"] = True
        if self.jobs[run_id]["status"] == "queued":
            self.jobs[run_id]["status"] = "cancelled"
        return dict(self.jobs[run_id])

    def create_annotation(self, **kwargs: Any) -> dict[str, Any]:
        aid = self._ann_seq
        self._ann_seq += 1
        rec = {
            "id": aid,
            "annotation_uuid": str(uuid.uuid4()),
            "video_id": kwargs["video_id"],
            "name": kwargs["name"],
            "schema_version": kwargs["schema_version"],
            "has_detections": kwargs["has_detections"],
            "has_tracks": kwargs["has_tracks"],
            "has_colors": kwargs["has_colors"],
            "has_crossings": kwargs["has_crossings"],
            "annotated_frames": len(kwargs["annotations_payload"].get("frames") or []),
            "annotated_objects": sum(
                len(fr.get("objects") or []) for fr in kwargs["annotations_payload"].get("frames") or []
            ),
            "annotated_crossings": len(kwargs["annotations_payload"].get("crossings") or []),
            "created_at": datetime.now(timezone.utc),
            "annotations": kwargs["annotations_payload"],
        }
        self.annotations[aid] = rec
        out = dict(rec)
        out.pop("annotations")
        return out

    def list_annotations_for_video(self, video_id: int) -> list[dict[str, Any]]:
        out = []
        for a in self.annotations.values():
            if a["video_id"] == video_id:
                c = dict(a)
                c.pop("annotations", None)
                out.append(c)
        return out

    def get_annotation_by_id(self, annotation_id: int, *, include_payload: bool = True) -> dict[str, Any] | None:
        a = self.annotations.get(annotation_id)
        if a is None:
            return None
        c = dict(a)
        if not include_payload:
            c.pop("annotations", None)
        return c

    def get_latest_annotation_for_video(
        self, video_id: int, *, include_payload: bool = True
    ) -> dict[str, Any] | None:
        matches = [a for a in self.annotations.values() if a["video_id"] == video_id]
        if not matches:
            return None
        c = dict(matches[-1])
        if not include_payload:
            c.pop("annotations", None)
        return c

    def save_evaluation_report(self, *, run_id: int, metrics_payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        del kwargs
        out = dict(metrics_payload)
        out["report_id"] = run_id
        out["report_uuid"] = str(uuid.uuid4())
        out["evaluated_at"] = datetime.now(timezone.utc)
        self.evaluations[run_id] = out
        return out

    def get_latest_evaluation_for_run(self, run_id: int) -> dict[str, Any] | None:
        return self.evaluations.get(run_id)


# ---------------------------------------------------------------------------
# Unit Tests (Fast, Controlled Temp Storage, Real FFmpeg/OpenCV Validation)
# ---------------------------------------------------------------------------


def test_video_upload_validation_no_overwrite_and_range_streaming(tmp_path: Path) -> None:
    """Verify valid MP4 upload + metadata probe + non-overwrite + Range 206 + reject invalid/corrupt."""
    storage_dir = tmp_path / "uploads"
    builtin_dir = tmp_path / "builtin"
    out_dir = tmp_path / "outputs"
    builtin_dir.mkdir(parents=True)

    sample_mp4 = _make_synthetic_h264_mp4(tmp_path / "clip.mp4", width=320, height=240, fps=12.0, num_frames=24)
    meta = inspect_video_file(sample_mp4)
    assert meta.video_codec == "h264"
    assert meta.width == 320 and meta.height == 240
    assert meta.total_frames == 24
    assert abs(meta.fps - 12.0) < 0.2
    assert meta.duration_seconds > 1.5

    settings = Settings(
        db_password="",
        video_storage_dir=str(storage_dir),
        builtin_videos_dir=str(builtin_dir),
        annotated_outputs_dir=str(out_dir),
        max_upload_size_mb=1,
    )
    repo = _InMemoryVideoLabRepository()
    lib = VideoLibraryService(repository=repo, settings=settings)
    analytics_stub = AnalyticsRepository.__new__(AnalyticsRepository)
    lab_service = VideoLabService(
        settings=settings, video_repo=repo, analytics_repo=analytics_stub, video_library=lib
    )

    app = create_app()
    app.dependency_overrides[get_video_lab_service] = lambda: lab_service
    client = TestClient(app)

    # 1. Valid upload twice with identical filename -> must NOT overwrite!
    payload_bytes = sample_mp4.read_bytes()
    r1 = client.post(
        "/api/v1/videos/upload",
        files={"file": ("street_clip.mp4", payload_bytes, "video/mp4")},
        data={"display_name": "Clip One"},
    )
    assert r1.status_code == 200, r1.text
    v1 = r1.json()["data"]
    assert v1["width"] == 320 and v1["height"] == 240 and v1["video_codec"] == "h264"
    assert "C:" not in json.dumps(v1) and str(tmp_path) not in json.dumps(v1)

    r2 = client.post(
        "/api/v1/videos/upload",
        files={"file": ("street_clip.mp4", payload_bytes, "video/mp4")},
        data={"display_name": "Clip Two"},
    )
    assert r2.status_code == 200
    v2 = r2.json()["data"]
    assert v2["id"] != v1["id"]
    assert v2["stored_filename"] != v1["stored_filename"]
    assert (storage_dir / v1["stored_filename"]).is_file()
    assert (storage_dir / v2["stored_filename"]).is_file()

    # 1b. Non-H.264 / non-MP4 valid decodable video (.avi MJPEG) is safely normalized to H.264 MP4
    raw_avi = tmp_path / "mjpeg_clip.avi"
    w_avi = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (161, 121))
    assert w_avi.isOpened()
    for _ in range(10):
        w_avi.write(np.full((121, 161, 3), 80, dtype=np.uint8))
    w_avi.release()
    r_avi = client.post(
        "/api/v1/videos/upload",
        files={"file": ("dashcam_clip.avi", raw_avi.read_bytes(), "video/x-msvideo")},
        data={"display_name": "Normalized Dashcam AVI"},
    )
    assert r_avi.status_code == 200, r_avi.text
    v_avi = r_avi.json()["data"]
    assert v_avi["container_format"] == "mp4"
    assert v_avi["video_codec"] == "h264"
    assert v_avi["width"] % 2 == 0 and v_avi["height"] % 2 == 0
    assert (storage_dir / v_avi["stored_filename"]).is_file()

    # 2. HTTP 206 Byte-Range streaming support for seek bar
    range_res = client.get(v1["stream_url"], headers={"Range": "bytes=0-1023"})
    assert range_res.status_code == 206
    assert range_res.headers["accept-ranges"] == "bytes"
    assert range_res.headers["content-range"].startswith("bytes 0-1023/")
    assert len(range_res.content) == 1024

    # 3. Reject unsupported extension, corrupted header, empty upload, and oversize upload
    bad_ext = client.post("/api/v1/videos/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad_ext.status_code == 400
    assert bad_ext.json()["error"]["code"] == "UNSUPPORTED_EXTENSION"

    corrupt_mp4 = client.post(
        "/api/v1/videos/upload",
        files={"file": ("corrupt.mp4", b"not-an-mp4-header-at-all", "video/mp4")},
    )
    assert corrupt_mp4.status_code == 400
    assert not list((storage_dir / ".tmp").glob("*.part"))

    empty_mp4 = client.post("/api/v1/videos/upload", files={"file": ("empty.mp4", b"", "video/mp4")})
    assert empty_mp4.status_code == 400

    oversize = client.post(
        "/api/v1/videos/upload",
        files={"file": ("huge.mp4", b"0" * (1024 * 1024 + 50), "video/mp4")},
    )
    assert oversize.status_code == 413
    assert oversize.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert not list((storage_dir / ".tmp").glob("*.part"))


def test_accuracy_evaluation_engine_with_and_without_ground_truth() -> None:
    """Verify honest unavailable response without GT and exact Det/Track/Color/Crossing metrics with GT."""
    unavail = evaluate_run_against_ground_truth(
        run_id=10,
        annotation_record=None,
        overlay_payload=None,
        crossing_events=[],
    )
    assert unavail["evaluated"] is False
    assert unavail["status"] == "unavailable"
    assert unavail["reason"] == UNAVAILABLE_ACCURACY_REASON

    gt_record = {
        "id": 1,
        "annotation_uuid": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "name": "Fixture GT",
        "schema_version": "1.0",
        "annotated_frames": 3,
        "annotated_objects": 4,
        "annotated_crossings": 2,
        "annotations": {
            "frames": [
                {
                    "frame_index": 0,
                    "objects": [
                        {"track_id": 10, "class_name": "Car", "bbox": [10, 10, 110, 110], "color": "White"},
                        {"track_id": 20, "class_name": "Truck", "bbox": [200, 10, 320, 140], "color": "Red"},
                    ],
                },
                {
                    "frame_index": 1,
                    "objects": [
                        {"track_id": 10, "class_name": "Car", "bbox": [12, 12, 112, 112], "color": "White"},
                    ],
                },
                {
                    "frame_index": 2,
                    "objects": [
                        {"track_id": 10, "class_name": "Car", "bbox": [14, 14, 114, 114], "color": "White"},
                    ],
                },
            ],
            "crossings": [
                {"track_id": 10, "class_name": "Car", "direction": "A_TO_B", "frame_index": 2, "line_id": "line-1"},
                {"track_id": 20, "class_name": "Truck", "direction": "B_TO_A", "frame_index": 5, "line_id": "line-1"},
            ],
        },
    }
    overlay_payload = {
        "frames": [
            {
                "frame_index": 0,
                "detections": [
                    {"class_name": "Car", "confidence": 0.92, "bbox": [10, 10, 110, 110]},
                    {"class_name": "Truck", "confidence": 0.85, "bbox": [200, 10, 320, 140]},
                ],
                "tracks": [
                    {"track_id": 1, "class_name": "Car", "is_confirmed": True, "bbox": [10, 10, 110, 110], "color": "White"},
                    {"track_id": 2, "class_name": "Truck", "is_confirmed": True, "bbox": [200, 10, 320, 140], "color": "Unknown"},
                ],
            },
            {
                "frame_index": 1,
                "detections": [{"class_name": "Car", "confidence": 0.90, "bbox": [12, 12, 112, 112]}],
                "tracks": [{"track_id": 99, "class_name": "Car", "is_confirmed": True, "bbox": [12, 12, 112, 112], "color": "White"}],
            },
            {
                "frame_index": 2,
                "detections": [{"class_name": "Car", "confidence": 0.89, "bbox": [14, 14, 114, 114]}],
                "tracks": [{"track_id": 1, "class_name": "Car", "is_confirmed": True, "bbox": [14, 14, 114, 114], "color": "White"}],
            },
        ]
    }
    pred_crossings = [
        {"track_id": 1, "vehicle_class": "Car", "direction": "A_TO_B", "frame_index": 3, "line_id": "line-1"},
        {"track_id": 2, "vehicle_class": "Truck", "direction": "A_TO_B", "frame_index": 6, "line_id": "line-1"},
    ]

    report = evaluate_run_against_ground_truth(
        run_id=10,
        annotation_record=gt_record,
        overlay_payload=overlay_payload,
        crossing_events=pred_crossings,
        iou_threshold=0.5,
        crossing_frame_tolerance=5,
    )
    assert report["evaluated"] is True
    assert report["detection"]["precision"] == 1.0
    assert report["detection"]["recall"] == 1.0
    assert report["detection"]["map_50"] == 1.0
    assert report["tracking"]["id_switches"] == 2
    assert report["tracking"]["mota"] == 0.5
    assert report["tracking"]["idf1"] == 0.75
    assert report["color"]["accuracy"] == 0.75
    assert report["color"]["unknown_prediction_rate"] == 0.25
    assert report["crossing"]["tp"] == 2
    assert report["crossing"]["precision"] == 1.0
    assert report["crossing"]["recall"] == 1.0
    assert report["crossing"]["direction_accuracy"] == 0.5


def test_job_runner_failure_handling_when_source_removed(tmp_path: Path) -> None:
    """Verify VideoAnalysisJobRunner transitions cleanly to failed status without crashing server."""
    storage_dir = tmp_path / "uploads"
    builtin_dir = tmp_path / "builtin"
    out_dir = tmp_path / "outputs"
    sample = _make_synthetic_h264_mp4(tmp_path / "temp_vid.mp4")

    settings = Settings(
        db_password="",
        video_storage_dir=str(storage_dir),
        builtin_videos_dir=str(builtin_dir),
        annotated_outputs_dir=str(out_dir),
    )
    repo = _InMemoryVideoLabRepository()
    lib = VideoLibraryService(repository=repo, settings=settings)
    lib.ensure_storage_dirs()
    dest = storage_dir / "missing_later.mp4"
    shutil.copy2(sample, dest)
    vid = repo.create_video(
        {
            "display_name": "Temp Test",
            "original_filename": "temp.mp4",
            "stored_filename": "missing_later.mp4",
            "container_format": "mp4",
            "video_codec": "h264",
            "width": 320,
            "height": 240,
            "duration_seconds": 2.0,
            "fps": 12.0,
            "total_frames": 24,
            "file_size_bytes": dest.stat().st_size,
            "sha256": "abc",
        }
    )

    class _FailingPipeline:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def run(self, **kwargs: Any) -> Any:
            del kwargs
            raise RuntimeError("Simulated OpenVINO runtime failure")

    runner = VideoAnalysisJobRunner(
        repository=repo,
        video_library=lib,
        settings=settings,
        pipeline_factory=_FailingPipeline,
    )
    try:
        job = runner.enqueue_analysis(
            video_item=vid,
            req=AnalysisLaunchRequest(device="CPU", save_annotated_video=False),
        )
        run_id = job["run_id"]
        deadline = time.time() + 10.0
        cur = job
        while time.time() < deadline:
            cur = repo.get_job_by_run_id(run_id)  # type: ignore[assignment]
            if cur and cur["status"] in {"failed", "completed", "cancelled"}:
                break
            time.sleep(0.05)
        assert cur is not None
        assert cur["status"] == "failed"
        assert "Simulated OpenVINO runtime failure" in (cur["last_error"] or "")
    finally:
        runner.stop_worker()


# ---------------------------------------------------------------------------
# Live PostgreSQL + Real OpenVINO Multi-Video, Cancel, Export & Compare Tests
# ---------------------------------------------------------------------------


@pytest.mark.db_integration
def test_live_postgres_video_test_lab_end_to_end_multi_video_cancel_compare_eval(
    tmp_path: Path,
) -> None:
    """Exercise full FastAPI Video Test Lab stack against live PostgreSQL 19.0 & real OpenVINO."""
    settings = get_settings()
    if not settings.is_database_configured:
        pytest.skip("PostgreSQL not configured in .env")

    try:
        pool = init_shared_pool()
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable: {exc}")
    if pool is None:
        pytest.skip("PostgreSQL pool unavailable")

    app = create_app()
    created_video_ids: list[int] = []
    created_run_ids: list[int] = []
    created_stored_paths: list[Path] = []
    created_output_files: list[Path] = []

    try:
        with TestClient(app) as client:
            # 1. List videos & confirm built-in traffic.mp4 is registered cleanly
            lib_resp = client.get("/api/v1/videos")
            assert lib_resp.status_code == 200
            lib_data = lib_resp.json()["data"]
            traffic_vid = next(
                (v for v in lib_data["items"] if v["stored_filename"] == "traffic.mp4"), None
            )
            assert traffic_vid is not None
            assert traffic_vid["total_frames"] == 377

            # 2. Upload a genuine second H.264 MP4 test video
            second_clip = _make_synthetic_h264_mp4(
                tmp_path / "lab_second_clip.mp4",
                width=320,
                height=240,
                fps=12.0,
                num_frames=24,
            )
            up_resp = client.post(
                "/api/v1/videos/upload",
                files={"file": ("lab_second_clip.mp4", second_clip.read_bytes(), "video/mp4")},
                data={"display_name": "Synthetic Second Test Clip"},
            )
            assert up_resp.status_code == 200, up_resp.text
            uploaded_vid = up_resp.json()["data"]
            created_video_ids.append(int(uploaded_vid["id"]))
            created_stored_paths.append(
                settings.video_storage_path / uploaded_vid["stored_filename"]
            )
            assert uploaded_vid["resolution"] == "320x240"
            assert uploaded_vid["total_frames"] == 24

            # 3. Start full CV pipeline run #1 on built-in traffic.mp4 (save_annotated_video=True)
            an1 = client.post(
                f"/api/v1/videos/{traffic_vid['id']}/analyze",
                json={
                    "device": "CPU",
                    "confidence_threshold": 0.25,
                    "iou_threshold": 0.45,
                    "line_id": "lab-line-1",
                    "line_start_x": 0,
                    "line_start_y": 216,
                    "line_end_x": 768,
                    "line_end_y": 216,
                    "camera_id": "test-lab-cam-1",
                    "save_annotated_video": True,
                },
            )
            assert an1.status_code == 202, an1.text
            run1_id = int(an1.json()["data"]["run_id"])
            created_run_ids.append(run1_id)

            deadline = time.time() + 180.0
            prog1 = None
            while time.time() < deadline:
                p_res = client.get(f"/api/v1/jobs/{run1_id}/progress")
                assert p_res.status_code == 200
                prog1 = p_res.json()["data"]
                if prog1["status"] in {"completed", "failed", "cancelled"}:
                    break
                time.sleep(0.5)
            assert prog1 is not None and prog1["status"] == "completed", prog1
            assert prog1["processed_frames"] == 377
            assert prog1["completed_percentage"] == 100.0
            assert prog1["crossing_events_generated"] >= 1
            assert prog1["has_overlay_telemetry"] is True
            assert prog1["has_annotated_video"] is True

            # Verify annotated video Range stream & overlay payload
            ann_range = client.get(
                f"/api/v1/jobs/{run1_id}/annotated-video",
                headers={"Range": "bytes=0-511"},
            )
            assert ann_range.status_code == 206
            ov_res = client.get(f"/api/v1/jobs/{run1_id}/overlays")
            assert ov_res.status_code == 200
            assert len(ov_res.json()["data"]["frames"]) == 377

            created_output_files.append(
                settings.annotated_outputs_path / f"run_{run1_id}_annotated.mp4"
            )
            created_output_files.append(
                settings.annotated_outputs_path / "overlays" / f"run_{run1_id}_overlays.json.gz"
            )

            # Verify results, strict unavailable accuracy when GT absent, & sanitized CSV/JSON exports
            res1 = client.get(f"/api/v1/jobs/{run1_id}/results").json()["data"]
            assert res1["detection_stats"]["total_frames_processed"] == 377
            assert res1["tracking_stats"]["confirmed_tracks"] >= 1
            assert res1["crossing_stats"]["total_crossings"] >= 1
            assert res1["evaluation"]["evaluated"] is False
            assert res1["evaluation"]["reason"] == UNAVAILABLE_ACCURACY_REASON

            ev_unavail = client.post(f"/api/v1/jobs/{run1_id}/evaluate", json={}).json()["data"]
            assert ev_unavail["evaluated"] is False
            assert ev_unavail["reason"] == UNAVAILABLE_ACCURACY_REASON

            json_exp = client.get(f"/api/v1/jobs/{run1_id}/export?format=json")
            assert json_exp.status_code == 200
            assert str(PROJECT_ROOT) not in json_exp.text
            csv_exp = client.get(f"/api/v1/jobs/{run1_id}/export?format=csv")
            assert csv_exp.status_code == 200
            assert "event_uuid,run_id,camera_id" in csv_exp.text

            # 4. Run full CV pipeline run #2 on uploaded second clip (isolated video + run)
            an2 = client.post(
                f"/api/v1/videos/{uploaded_vid['id']}/analyze",
                json={"device": "CPU", "save_annotated_video": False, "camera_id": "test-lab-cam-2"},
            )
            assert an2.status_code == 202
            run2_id = int(an2.json()["data"]["run_id"])
            created_run_ids.append(run2_id)

            deadline2 = time.time() + 90.0
            prog2 = None
            while time.time() < deadline2:
                prog2 = client.get(f"/api/v1/jobs/{run2_id}/progress").json()["data"]
                if prog2["status"] in {"completed", "failed", "cancelled"}:
                    break
                time.sleep(0.3)
            assert prog2 is not None and prog2["status"] == "completed"
            assert prog2["processed_frames"] == 24
            created_output_files.append(
                settings.annotated_outputs_path / "overlays" / f"run_{run2_id}_overlays.json.gz"
            )

            # Register GT fixture for second clip and evaluate run2 cleanly
            gt_resp = client.post(
                f"/api/v1/videos/{uploaded_vid['id']}/annotations",
                json={
                    "name": "Synthetic Clip Fixture GT",
                    "schema_version": "1.0",
                    "frames": [
                        {
                            "frame_index": 0,
                            "objects": [
                                {"track_id": 1, "class_name": "Car", "bbox": [80, 20, 180, 64], "color": "White"}
                            ],
                        }
                    ],
                },
            )
            assert gt_resp.status_code == 200
            ev2 = client.post(f"/api/v1/jobs/{run2_id}/evaluate", json={"iou_threshold": 0.5})
            assert ev2.status_code == 200
            assert ev2.json()["data"]["evaluated"] is True
            assert ev2.json()["data"]["detection"] is not None

            # 5. Compare Run #1 vs Run #2 cleanly
            cmp_res = client.get(f"/api/v1/runs/compare?run_ids={run1_id},{run2_id}")
            assert cmp_res.status_code == 200
            cmp_data = cmp_res.json()["data"]
            assert cmp_data["comparable_count"] == 2
            assert cmp_data["runs"][0]["video_id"] != cmp_data["runs"][1]["video_id"]

            # 6. Verify safe cancellation on a queued/active run #3 on traffic.mp4
            an3 = client.post(
                f"/api/v1/videos/{traffic_vid['id']}/analyze",
                json={"device": "CPU", "save_annotated_video": False, "camera_id": "test-lab-cancel"},
            )
            assert an3.status_code == 202
            run3_id = int(an3.json()["data"]["run_id"])
            created_run_ids.append(run3_id)
            cancel_res = client.post(f"/api/v1/jobs/{run3_id}/cancel")
            assert cancel_res.status_code == 200
            deadline3 = time.time() + 30.0
            prog3 = None
            while time.time() < deadline3:
                prog3 = client.get(f"/api/v1/jobs/{run3_id}/progress").json()["data"]
                if prog3["status"] in {"cancelled", "completed", "failed"}:
                    break
                time.sleep(0.25)
            assert prog3 is not None and prog3["status"] == "cancelled", prog3
            created_output_files.append(
                settings.annotated_outputs_path / "overlays" / f"run_{run3_id}_overlays.json.gz"
            )
    finally:
        # Clean test rows & files from PostgreSQL & disk cleanly
        cleanup_pool = init_shared_pool()
        if cleanup_pool is not None:
            with get_db_connection(pool=cleanup_pool) as conn:
                with conn.transaction():
                    for rid in created_run_ids:
                        conn.execute("DELETE FROM evaluation_reports WHERE run_id = %s", (rid,))
                        conn.execute("DELETE FROM analysis_jobs WHERE run_id = %s", (rid,))
                        conn.execute("DELETE FROM vehicle_crossing_events WHERE run_id = %s", (rid,))
                        conn.execute("DELETE FROM pipeline_runs WHERE id = %s", (rid,))
                    for vid in created_video_ids:
                        conn.execute("DELETE FROM ground_truth_annotations WHERE video_id = %s", (vid,))
                        conn.execute("DELETE FROM video_sources WHERE id = %s", (vid,))
        for p in created_stored_paths + created_output_files:
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        close_shared_pool()
