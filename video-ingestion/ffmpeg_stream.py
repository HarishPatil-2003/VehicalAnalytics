"""FFmpeg RTSP publisher for Vehicle Analytics (Phase 2).

Streams a local MP4 video file to the configured MediaMTX RTSP endpoint using
software H.264 encoding (`libx264`, `ultrafast` preset) over RTSP/TCP.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from rtsp_receiver import (  # noqa: E402
    PROJECT_ROOT,
    is_tcp_endpoint_reachable,
    load_project_env,
    resolve_rtsp_url,
)

LOGGER = logging.getLogger("vehicle_analytics.ffmpeg_stream")


class FFmpegPublisherError(RuntimeError):
    """Raised when FFmpeg validation or RTSP publishing fails."""


def _discover_winget_ffmpeg() -> Path | None:
    """Locate WinGet-installed FFmpeg binary when PATH does not inherit user shims."""
    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if not local_app_data:
        local_app_data = str(Path.home() / "AppData" / "Local")
    winget_root = Path(local_app_data) / "Microsoft" / "WinGet"
    link_candidate = winget_root / "Links" / "ffmpeg.exe"
    if link_candidate.is_file():
        return link_candidate
    packages_dir = winget_root / "Packages"
    if packages_dir.is_dir():
        for match in sorted(packages_dir.glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe")):
            if match.is_file():
                return match
    return None


def find_ffmpeg_executable(explicit_path: str | None = None) -> Path:
    """Locate the `ffmpeg` executable from argument, env var, PATH, or WinGet."""
    load_project_env()
    candidate = explicit_path or os.getenv("FFMPEG_PATH", "").strip()
    if candidate:
        candidate_path = Path(candidate).expanduser()
        if candidate_path.is_file():
            return candidate_path
        resolved = shutil.which(candidate)
        if resolved:
            return Path(resolved)
        raise FFmpegPublisherError(
            f"Configured FFmpeg executable not found: {candidate}. "
            "Verify FFMPEG_PATH or install FFmpeg on PATH."
        )

    found = shutil.which("ffmpeg")
    if found:
        return Path(found)

    winget_found = _discover_winget_ffmpeg()
    if winget_found is not None:
        return winget_found

    raise FFmpegPublisherError(
        "FFmpeg executable not found on PATH. Install FFmpeg (e.g. `winget install "
        "-e --id Gyan.FFmpeg.Shared`) or set FFMPEG_PATH in .env."
    )


def find_ffprobe_executable(ffmpeg_path: Path | None = None) -> Path | None:
    """Locate `ffprobe` next to `ffmpeg`, on PATH, or in WinGet."""
    if ffmpeg_path is not None:
        sibling = ffmpeg_path.with_name(
            "ffprobe.exe" if ffmpeg_path.suffix.lower() == ".exe" else "ffprobe"
        )
        if sibling.is_file():
            return sibling
    found = shutil.which("ffprobe")
    if found:
        return Path(found)
    if ffmpeg_path is None:
        try:
            detected_ffmpeg = find_ffmpeg_executable()
            sibling = detected_ffmpeg.with_name(
                "ffprobe.exe" if detected_ffmpeg.suffix.lower() == ".exe" else "ffprobe"
            )
            if sibling.is_file():
                return sibling
        except Exception:
            pass
    return None


def resolve_video_input(explicit_path: str | None = None) -> Path:
    """Resolve and validate the input MP4 path."""
    load_project_env()
    raw = (explicit_path or os.getenv("VIDEO_INPUT", "videos/traffic.mp4")).strip()
    path = Path(raw)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()

    if not path.exists():
        raise FFmpegPublisherError(
            f"Input video file not found: {path}. Place an MP4 video at this path "
            "or pass --input <path-to-video.mp4>."
        )
    if not path.is_file():
        raise FFmpegPublisherError(f"Input video path is not a file: {path}")
    if path.stat().st_size == 0:
        raise FFmpegPublisherError(f"Input video file is empty (0 bytes): {path}")
    return path


def validate_video_stream(video_path: Path, ffmpeg_path: Path | None = None) -> str | None:
    """Check via ffprobe that the input file contains a readable video stream."""
    ffprobe_path = find_ffprobe_executable(ffmpeg_path)
    if ffprobe_path is None:
        return None

    cmd = [
        str(ffprobe_path),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not result.stdout.strip():
        detail = result.stderr.strip() or "No decodable video stream found."
        raise FFmpegPublisherError(
            f"Unsupported or unreadable video file ({video_path}): {detail}"
        )
    return result.stdout.strip()


@dataclass
class PublisherConfig:
    """Configuration for publishing an MP4 file over RTSP via FFmpeg."""

    input_path: Path
    rtsp_url: str
    ffmpeg_executable: Path
    preset: str = "ultrafast"
    loop: bool = True
    transport: str = "tcp"
    video_codec: str = "libx264"
    pixel_format: str = "yuv420p"
    tune: str = "zerolatency"
    gop_size: int = 25


def build_ffmpeg_command(config: PublisherConfig) -> list[str]:
    """Construct a safe subprocess argument list for FFmpeg RTSP publishing."""
    cmd = [
        str(config.ffmpeg_executable),
        "-hide_banner",
        "-loglevel",
        "warning",
        "-re",
    ]
    if config.loop:
        cmd.extend(["-stream_loop", "-1"])

    cmd.extend(
        [
            "-i",
            str(config.input_path),
            "-an",
            "-c:v",
            config.video_codec,
            "-preset",
            config.preset,
            "-tune",
            config.tune,
            "-g",
            str(config.gop_size),
            "-keyint_min",
            str(config.gop_size),
            "-pix_fmt",
            config.pixel_format,
            "-f",
            "rtsp",
            "-rtsp_transport",
            config.transport,
            config.rtsp_url,
        ]
    )
    return cmd


class FFmpegPublisher:
    """Manages an owned FFmpeg RTSP publishing subprocess."""

    def __init__(self, config: PublisherConfig) -> None:
        self.config = config
        self.process: subprocess.Popen[str] | None = None
        self._stderr_lines: list[str] = []
        self._reader_thread: threading.Thread | None = None

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stderr is not None
        for raw_line in proc.stderr:
            line = raw_line.rstrip()
            if line:
                self._stderr_lines.append(line)
                if len(self._stderr_lines) > 50:
                    self._stderr_lines.pop(0)
                LOGGER.info("[ffmpeg] %s", line)

    def start(self, check_endpoint: bool = True) -> subprocess.Popen[str]:
        """Validate prerequisites and launch the FFmpeg subprocess."""
        if self.process is not None and self.process.poll() is None:
            raise FFmpegPublisherError("FFmpeg publisher is already running.")

        if check_endpoint and not is_tcp_endpoint_reachable(self.config.rtsp_url):
            raise FFmpegPublisherError(
                f"RTSP server is not reachable at {self.config.rtsp_url}. "
                "Start MediaMTX before starting FFmpeg publishing."
            )

        stream_info = validate_video_stream(self.config.input_path, self.config.ffmpeg_executable)
        if stream_info:
            LOGGER.info("Validated input video stream: %s (%s)", self.config.input_path, stream_info)

        cmd = build_ffmpeg_command(self.config)
        LOGGER.info("Starting FFmpeg RTSP publisher -> %s", self.config.rtsp_url)
        LOGGER.debug("FFmpeg command: %s", cmd)

        self._stderr_lines.clear()
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=creationflags,
        )
        self._reader_thread = threading.Thread(
            target=self._drain_stderr, args=(self.process,), daemon=True
        )
        self._reader_thread.start()
        return self.process

    def is_running(self) -> bool:
        """Return True if the FFmpeg subprocess is currently alive."""
        return self.process is not None and self.process.poll() is None

    def recent_errors(self) -> str:
        """Return recent stderr lines captured from FFmpeg."""
        return "\n".join(self._stderr_lines[-10:])

    def stop(self, timeout: float = 5.0) -> int | None:
        """Gracefully stop the owned FFmpeg subprocess without affecting other processes."""
        proc = self.process
        if proc is None:
            return None

        try:
            if proc.poll() is None:
                LOGGER.info("Stopping FFmpeg publisher (PID %d)...", proc.pid)
                if proc.stdin is not None:
                    try:
                        proc.stdin.write("q\n")
                        proc.stdin.flush()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
            return proc.returncode
        finally:
            if self._reader_thread is not None and self._reader_thread.is_alive():
                self._reader_thread.join(timeout=1.0)
            self.process = None

    def run_blocking(self) -> int:
        """Run FFmpeg publishing until it terminates or is interrupted via Ctrl+C."""
        proc = self.start(check_endpoint=True)
        try:
            while True:
                code = proc.poll()
                if code is not None:
                    if code != 0:
                        detail = self.recent_errors()
                        raise FFmpegPublisherError(
                            f"FFmpeg exited unexpectedly with code {code}. Details:\n{detail}"
                        )
                    LOGGER.info("FFmpeg finished cleanly (exit code 0).")
                    return 0
                time.sleep(0.25)
        except KeyboardInterrupt:
            LOGGER.info("Received Ctrl+C; stopping FFmpeg publisher...")
            self.stop()
            return 0


def create_publisher_from_env(
    input_path: str | None = None,
    rtsp_url: str | None = None,
    preset: str | None = None,
    loop: bool = True,
    ffmpeg_path: str | None = None,
) -> FFmpegPublisher:
    """Create a configured FFmpegPublisher from explicit arguments or `.env`."""
    load_project_env()
    resolved_ffmpeg = find_ffmpeg_executable(ffmpeg_path)
    resolved_input = resolve_video_input(input_path)
    resolved_url = resolve_rtsp_url(rtsp_url)
    resolved_preset = (preset or os.getenv("FFMPEG_PRESET", "ultrafast")).strip() or "ultrafast"

    config = PublisherConfig(
        input_path=resolved_input,
        rtsp_url=resolved_url,
        ffmpeg_executable=resolved_ffmpeg,
        preset=resolved_preset,
        loop=loop,
    )
    return FFmpegPublisher(config)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone FFmpeg RTSP publishing."""
    parser = argparse.ArgumentParser(description="Publish an MP4 file to MediaMTX via FFmpeg.")
    parser.add_argument("--input", default=None, help="Path to input MP4 file")
    parser.add_argument("--rtsp-url", default=None, help="Target RTSP URL")
    parser.add_argument("--preset", default=None, help="libx264 encoding preset (default: ultrafast)")
    parser.add_argument("--no-loop", action="store_true", help="Stream input video once without looping")
    parser.add_argument("--ffmpeg-path", default=None, help="Explicit path to ffmpeg executable")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for FFmpeg RTSP publishing."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    try:
        publisher = create_publisher_from_env(
            input_path=args.input,
            rtsp_url=args.rtsp_url,
            preset=args.preset,
            loop=not args.no_loop,
            ffmpeg_path=args.ffmpeg_path,
        )
        return publisher.run_blocking()
    except FFmpegPublisherError as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
