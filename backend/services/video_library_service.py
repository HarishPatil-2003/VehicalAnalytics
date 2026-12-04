"""Video library service: upload validation, FFprobe inspection, safe storage & Range streaming."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from fastapi import HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INGESTION_DIR = PROJECT_ROOT / "video-ingestion"
if str(INGESTION_DIR) not in sys.path:
    sys.path.insert(0, str(INGESTION_DIR))

from ffmpeg_stream import find_ffmpeg_executable, find_ffprobe_executable  # noqa: E402

try:
    from backend.config import Settings, get_settings
    from backend.repositories.video_lab_repository import VideoLabRepository
except ImportError:  # pragma: no cover
    from config import Settings, get_settings
    from repositories.video_lab_repository import VideoLabRepository

LOGGER = logging.getLogger("vehicle_analytics.video_library")

ALLOWED_EXTENSIONS: tuple[str, ...] = (".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm")
ALLOWED_VIDEO_CODECS: tuple[str, ...] = ("h264",)
_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_MP4_CONTAINER_TOKENS = ("mp4", "mov", "m4a", "3gp", "mj2")
_VIDEO_CONTAINER_TOKENS = _MP4_CONTAINER_TOKENS + ("matroska", "webm", "avi")


class VideoValidationError(ValueError):
    """Raised when an uploaded or registered video fails format/codec/decode validation."""

    def __init__(self, message: str, *, code: str = "INVALID_VIDEO", status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class ProbedVideoMetadata:
    """Verified video metadata extracted via FFprobe and OpenCV decoding."""

    container_format: str
    video_codec: str
    width: int
    height: int
    duration_seconds: float
    fps: float
    total_frames: int
    file_size_bytes: int
    pix_fmt: str = "yuv420p"


def _parse_rate_fraction(raw: Any) -> float:
    text = str(raw or "").strip()
    if not text or text in {"0/0", "0"}:
        return 0.0
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            return num / den if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _sanitize_slug(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = _SAFE_SLUG_RE.sub("_", stem).strip("_").lower()
    return (cleaned or "video")[:48]


def _resolve_ffprobe_path() -> Path | None:
    try:
        ffmpeg_path = find_ffmpeg_executable()
    except Exception:
        ffmpeg_path = None
    return find_ffprobe_executable(ffmpeg_path)


def inspect_video_file(
    file_path: Path,
    *,
    allow_transcodable_codecs: bool = False,
) -> ProbedVideoMetadata:
    """Inspect a local video file with FFprobe + OpenCV decode check (never trusts filename alone)."""
    if not file_path.is_file():
        raise VideoValidationError("Video file not found on storage.", code="VIDEO_NOT_FOUND", status_code=404)

    file_size = int(file_path.stat().st_size)
    if file_size <= 0:
        raise VideoValidationError("Uploaded video file is empty (0 bytes).", code="EMPTY_VIDEO")

    ffprobe_path = _resolve_ffprobe_path()
    container_format = "mp4"
    video_codec = ""
    pix_fmt = "yuv420p"
    width = 0
    height = 0
    duration_seconds = 0.0
    fps = 0.0
    total_frames = 0

    if ffprobe_path is not None:
        cmd = [
            str(ffprobe_path),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(file_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            detail = (proc.stderr or "").strip() or "Unreadable media container."
            raise VideoValidationError(
                f"Corrupted or unsupported media file: {detail}",
                code="CORRUPTED_VIDEO",
            )
        try:
            probe = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise VideoValidationError("Failed to parse media container metadata.", code="CORRUPTED_VIDEO") from exc

        fmt = probe.get("format") or {}
        fmt_name = str(fmt.get("format_name") or "").lower()
        allowed_tokens = _VIDEO_CONTAINER_TOKENS if allow_transcodable_codecs else _MP4_CONTAINER_TOKENS
        if not any(token in fmt_name for token in allowed_tokens):
            raise VideoValidationError(
                f"Unsupported container format '{fmt_name or 'unknown'}'. Expected MP4 or standard video container.",
                code="UNSUPPORTED_FORMAT",
            )
        container_format = "mp4" if any(t in fmt_name for t in _MP4_CONTAINER_TOKENS) else (fmt_name.split(",")[0] or "mp4")

        streams = probe.get("streams") or []
        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if video_stream is None:
            raise VideoValidationError("File contains no video stream.", code="NO_VIDEO_STREAM")

        video_codec = str(video_stream.get("codec_name") or "").strip().lower()
        pix_fmt = str(video_stream.get("pix_fmt") or "").strip().lower()
        if not video_codec:
            raise VideoValidationError("Uploaded video stream has an unknown codec.", code="UNSUPPORTED_CODEC")
        if not allow_transcodable_codecs and video_codec not in ALLOWED_VIDEO_CODECS:
            raise VideoValidationError(
                f"Unsupported video codec '{video_codec or 'unknown'}'. Only H.264 MP4 videos are supported.",
                code="UNSUPPORTED_CODEC",
            )

        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)
        fps = _parse_rate_fraction(video_stream.get("avg_frame_rate")) or _parse_rate_fraction(
            video_stream.get("r_frame_rate")
        )
        try:
            duration_seconds = float(video_stream.get("duration") or fmt.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration_seconds = 0.0
        try:
            total_frames = int(video_stream.get("nb_frames") or 0)
        except (TypeError, ValueError):
            total_frames = 0

    # Real OpenCV decoding check (guarantees decodable frames even if FFprobe absent or headers corrupt)
    cap = cv2.VideoCapture(str(file_path))
    try:
        if not cap.isOpened():
            raise VideoValidationError(
                "Video stream failed OpenCV decoder initialization.", code="DECODE_FAILED"
            )
        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise VideoValidationError(
                "Corrupted video: failed to decode first video frame.", code="CORRUPTED_VIDEO"
            )
        fh, fw = first_frame.shape[:2]
        if width <= 0:
            width = int(fw)
        if height <= 0:
            height = int(fh)
        cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 and 0.0 < cap_fps <= 240.0:
            fps = cap_fps
        cap_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0 and cap_frames > 0:
            total_frames = cap_frames
        if total_frames <= 0:
            # Count remaining frames directly when container nb_frames metadata is omitted.
            counted = 1
            while counted < 100000:
                more, _ = cap.read()
                if not more:
                    break
                counted += 1
            total_frames = counted
        if duration_seconds <= 0.0 and fps > 0.0 and total_frames > 0:
            duration_seconds = total_frames / fps
        if not video_codec:
            video_codec = "h264"
    finally:
        cap.release()

    if width <= 0 or height <= 0 or duration_seconds <= 0.0 or fps <= 0.0 or total_frames <= 0:
        raise VideoValidationError(
            "Video has invalid stream properties (dimensions, FPS, frame count, or duration <= 0).",
            code="INVALID_METADATA",
        )

    return ProbedVideoMetadata(
        container_format=container_format,
        video_codec=video_codec,
        width=int(width),
        height=int(height),
        duration_seconds=round(float(duration_seconds), 3),
        fps=round(float(fps), 3),
        total_frames=int(total_frames),
        file_size_bytes=file_size,
        pix_fmt=pix_fmt or "yuv420p",
    )


def _transcode_upload_to_h264_mp4(source_path: Path, target_mp4: Path) -> None:
    """Normalize valid non-H.264/non-MP4 uploads into browser-playable H.264 MP4."""
    try:
        ffmpeg_exe = find_ffmpeg_executable()
    except Exception as exc:
        raise VideoValidationError(
            "Uploaded video requires FFmpeg transcoding to H.264 MP4, but FFmpeg is unavailable.",
            code="UNSUPPORTED_CODEC",
        ) from exc

    cmd = [
        str(ffmpeg_exe),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(target_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not target_mp4.is_file() or target_mp4.stat().st_size <= 0:
        detail = (proc.stderr or "").strip() or "FFmpeg transcode exited with error."
        if target_mp4.exists():
            try:
                target_mp4.unlink()
            except OSError:
                pass
        raise VideoValidationError(
            f"Unable to convert uploaded video to browser-compatible H.264 MP4: {detail}",
            code="CORRUPTED_VIDEO",
        )


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class VideoLibraryService:
    """Manages built-in and uploaded videos safely without leaking host paths."""

    def __init__(
        self,
        repository: VideoLabRepository,
        settings: Settings | None = None,
    ) -> None:
        self.repository = repository
        self.settings = settings or get_settings()

    def ensure_storage_dirs(self) -> tuple[Path, Path, Path]:
        upload_dir = self.settings.video_storage_path
        builtin_dir = self.settings.builtin_videos_path
        out_dir = self.settings.annotated_outputs_path
        upload_dir.mkdir(parents=True, exist_ok=True)
        (upload_dir / ".tmp").mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
        return upload_dir, builtin_dir, out_dir

    def sync_builtin_videos(self) -> None:
        """Idempotently inspect and register curated `.mp4` files inside `BUILTIN_VIDEOS_DIR`."""
        _, builtin_dir, _ = self.ensure_storage_dirs()
        if not builtin_dir.is_dir():
            return

        for mp4_path in sorted(builtin_dir.glob("*.mp4")):
            if not mp4_path.is_file():
                continue
            try:
                meta = inspect_video_file(mp4_path)
                sha = _compute_file_sha256(mp4_path)
                display_name = mp4_path.stem.replace("_", " ").replace("-", " ").title()
                if mp4_path.name == "traffic.mp4":
                    display_name = "Default Traffic Sample (traffic.mp4)"
                self.repository.upsert_builtin_video(
                    {
                        "display_name": display_name,
                        "original_filename": mp4_path.name,
                        "stored_filename": mp4_path.name,
                        "container_format": meta.container_format,
                        "video_codec": meta.video_codec,
                        "width": meta.width,
                        "height": meta.height,
                        "duration_seconds": meta.duration_seconds,
                        "fps": meta.fps,
                        "total_frames": meta.total_frames,
                        "file_size_bytes": meta.file_size_bytes,
                        "sha256": sha,
                        "is_eligible": True,
                        "ineligibility_reason": None,
                    }
                )
            except Exception as exc:
                LOGGER.warning("Skipping ineligible built-in video %s: %s", mp4_path.name, exc)

    def resolve_safe_video_file(self, video_item: dict[str, Any]) -> Path:
        """Resolve server-side video file path cleanly with strict directory traversal checks."""
        upload_dir, builtin_dir, _ = self.ensure_storage_dirs()
        scope = str(video_item.get("storage_scope") or "uploaded")
        stored_name = Path(str(video_item.get("stored_filename") or "")).name
        if not stored_name:
            raise HTTPException(
                status_code=404,
                detail={"code": "VIDEO_NOT_FOUND", "message": "Stored video file missing."},
            )
        base_dir = (builtin_dir if scope == "builtin" else upload_dir).resolve()
        candidate = (base_dir / stored_name).resolve()
        if candidate.parent != base_dir or not candidate.is_file():
            raise HTTPException(
                status_code=404,
                detail={"code": "VIDEO_FILE_MISSING", "message": "Registered video file unavailable."},
            )
        return candidate

    def list_videos(self) -> list[dict[str, Any]]:
        """Sync curated videos and return all registered videos sorted newest-first."""
        self.sync_builtin_videos()
        items = self.repository.list_videos()
        upload_dir, builtin_dir, _ = self.ensure_storage_dirs()
        for item in items:
            base_dir = (builtin_dir if item["storage_scope"] == "builtin" else upload_dir).resolve()
            candidate = (base_dir / Path(item["stored_filename"]).name).resolve()
            if not candidate.is_file():
                item["is_eligible"] = False
                item["ineligibility_reason"] = "Source file is missing from server storage."
        return items

    def get_video(self, video_id: int) -> dict[str, Any] | None:
        self.sync_builtin_videos()
        item = self.repository.get_video_by_id(video_id)
        if item is None:
            return None
        upload_dir, builtin_dir, _ = self.ensure_storage_dirs()
        base_dir = (builtin_dir if item["storage_scope"] == "builtin" else upload_dir).resolve()
        candidate = (base_dir / Path(item["stored_filename"]).name).resolve()
        if not candidate.is_file():
            item["is_eligible"] = False
            item["ineligibility_reason"] = "Source file is missing from server storage."
        return item

    async def save_uploaded_video(
        self,
        upload: UploadFile,
        *,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        """Stream, validate, inspect, and persist an uploaded MP4 safely without overwrites."""
        upload_dir, _, _ = self.ensure_storage_dirs()
        raw_name = Path(upload.filename or "").name.strip()
        if not raw_name:
            raise VideoValidationError("Uploaded file must include a filename.", code="MISSING_FILENAME")

        ext = Path(raw_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise VideoValidationError(
                f"Unsupported file extension '{ext or 'none'}'. Only {', '.join(ALLOWED_EXTENSIONS)} files are allowed.",
                code="UNSUPPORTED_EXTENSION",
            )

        video_uuid = uuid.uuid4()
        safe_stored = f"{video_uuid.hex[:12]}_{_sanitize_slug(raw_name)}.mp4"
        tmp_path = (upload_dir / ".tmp" / f"{video_uuid.hex}{ext}").resolve()
        normalized_tmp_path = (upload_dir / ".tmp" / f"{video_uuid.hex}_normalized.mp4").resolve()
        final_path = (upload_dir / safe_stored).resolve()
        if final_path.parent != upload_dir.resolve():
            raise VideoValidationError("Invalid upload filename path.", code="INVALID_FILENAME")

        max_bytes = self.settings.max_upload_size_bytes
        total_written = 0
        sha_hasher = hashlib.sha256()

        try:
            with tmp_path.open("wb") as out_f:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_bytes:
                        raise VideoValidationError(
                            f"Uploaded file exceeds maximum allowed size of {self.settings.max_upload_size_mb} MB.",
                            code="FILE_TOO_LARGE",
                            status_code=413,
                        )
                    sha_hasher.update(chunk)
                    out_f.write(chunk)

            if total_written == 0:
                raise VideoValidationError("Uploaded file is empty (0 bytes).", code="EMPTY_VIDEO")

            meta = inspect_video_file(tmp_path, allow_transcodable_codecs=True)
            needs_h264_norm = (
                ext != ".mp4"
                or meta.container_format != "mp4"
                or meta.video_codec != "h264"
                or meta.pix_fmt not in ("yuv420p", "yuvj420p", "")
                or (meta.width % 2 != 0)
                or (meta.height % 2 != 0)
            )
            if needs_h264_norm:
                _transcode_upload_to_h264_mp4(tmp_path, normalized_tmp_path)
                meta = inspect_video_file(normalized_tmp_path)
                final_sha = _compute_file_sha256(normalized_tmp_path)
                shutil.move(str(normalized_tmp_path), str(final_path))
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            else:
                final_sha = sha_hasher.hexdigest()
                shutil.move(str(tmp_path), str(final_path))

            chosen_display = (display_name or "").strip() or Path(raw_name).stem

            return self.repository.create_video(
                {
                    "video_uuid": str(video_uuid),
                    "display_name": chosen_display[:160],
                    "original_filename": raw_name[:255],
                    "stored_filename": safe_stored,
                    "storage_scope": "uploaded",
                    "container_format": meta.container_format,
                    "video_codec": meta.video_codec,
                    "width": meta.width,
                    "height": meta.height,
                    "duration_seconds": meta.duration_seconds,
                    "fps": meta.fps,
                    "total_frames": meta.total_frames,
                    "file_size_bytes": meta.file_size_bytes,
                    "sha256": final_sha,
                    "is_eligible": True,
                    "ineligibility_reason": None,
                }
            )
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if normalized_tmp_path.exists():
                try:
                    normalized_tmp_path.unlink()
                except OSError:
                    pass
            if final_path.exists():
                try:
                    final_path.unlink()
                except OSError:
                    pass
            raise
        finally:
            await upload.close()


def stream_mp4_with_range(file_path: Path, request: Request) -> StreamingResponse:
    """Serve an MP4 file with full HTTP 206 byte-range support for seekable video players."""
    file_size = int(file_path.stat().st_size)
    range_header = request.headers.get("range")
    chunk_size = 256 * 1024

    def iter_file(start: int, end: int):
        with file_path.open("rb") as fh:
            fh.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                data = fh.read(min(chunk_size, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    if not range_header:
        return StreamingResponse(
            iter_file(0, max(0, file_size - 1)),
            status_code=200,
            media_type="video/mp4",
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
                "Cache-Control": "no-store",
            },
        )

    match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not match:
        raise HTTPException(
            status_code=416,
            detail={"code": "INVALID_RANGE", "message": "Malformed HTTP Range header."},
        )

    start_s, end_s = match.group(1), match.group(2)
    if start_s == "" and end_s == "":
        raise HTTPException(
            status_code=416,
            detail={"code": "INVALID_RANGE", "message": "Empty HTTP Range header."},
        )

    if start_s:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1
    else:
        suffix_len = int(end_s)
        start = max(0, file_size - suffix_len)
        end = file_size - 1

    if start >= file_size or end < start:
        raise HTTPException(
            status_code=416,
            detail={"code": "RANGE_NOT_SATISFIABLE", "message": "Requested byte range out of bounds."},
        )

    end = min(end, file_size - 1)
    content_length = end - start + 1
    return StreamingResponse(
        iter_file(start, end),
        status_code=206,
        media_type="video/mp4",
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
            "Cache-Control": "no-store",
        },
    )
