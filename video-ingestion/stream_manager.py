"""Stream Manager coordinating MediaMTX, FFmpeg publishing, and RTSP health checks.

Owns and manages only the MediaMTX and FFmpeg subprocesses spawned by this
instance, ensuring graceful cleanup and never terminating unrelated processes.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from ffmpeg_stream import (  # noqa: E402
    FFmpegPublisher,
    FFmpegPublisherError,
    PublisherConfig,
    find_ffmpeg_executable,
    resolve_video_input,
)
from rtsp_receiver import (  # noqa: E402
    PROJECT_ROOT,
    ReceiverConfig,
    RTSPReceiver,
    RTSPReceiverError,
    is_tcp_endpoint_reachable,
    load_project_env,
    resolve_rtsp_url,
)

LOGGER = logging.getLogger("vehicle_analytics.stream_manager")


class StreamManagerError(RuntimeError):
    """Raised when MediaMTX, FFmpeg, or RTSP stream monitoring fails."""


def find_mediamtx_executable(explicit_path: str | None = None) -> Path:
    """Locate `mediamtx` from explicit path, env var, PATH, or WinGet packages."""
    load_project_env()
    candidate = explicit_path or os.getenv("MEDIAMTX_PATH", "").strip()
    if candidate:
        path = Path(candidate).expanduser()
        if path.is_file():
            return path
        resolved = shutil.which(candidate)
        if resolved:
            return Path(resolved)
        raise StreamManagerError(
            f"Configured MediaMTX executable not found: {candidate}. "
            "Verify MEDIAMTX_PATH or install MediaMTX."
        )

    found = shutil.which("mediamtx")
    if found:
        return Path(found)

    winget_packages = Path(os.getenv("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget_packages.is_dir():
        for match in winget_packages.glob("bluenviron.mediamtx*/mediamtx.exe"):
            if match.is_file():
                return match

    raise StreamManagerError(
        "MediaMTX executable not found. Install via `winget install -e --id "
        "bluenviron.mediamtx` or download from https://github.com/bluenviron/mediamtx/releases."
    )


def resolve_mediamtx_config(explicit_path: str | None = None) -> Path:
    """Resolve and validate the MediaMTX YAML configuration file path."""
    load_project_env()
    raw = (explicit_path or os.getenv("MEDIAMTX_CONFIG", "video-ingestion/mediamtx.yml")).strip()
    path = Path(raw)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    if not path.is_file():
        raise StreamManagerError(f"MediaMTX configuration file not found: {path}")
    return path


@dataclass
class StreamManagerConfig:
    """Runtime settings for coordinated MediaMTX + FFmpeg ingestion."""

    mediamtx_executable: Path
    mediamtx_config: Path
    ffmpeg_executable: Path
    input_path: Path
    rtsp_url: str
    preset: str = "ultrafast"
    loop: bool = True
    startup_timeout_seconds: float = 10.0


def _inspect_mediamtx_webrtc(config_path: Path) -> tuple[bool, int]:
    """Read WebRTC enablement and HTTP port cleanly from `mediamtx.yml`."""
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError:
        return False, 8889
    m_enabled = re.search(r"^\s*webrtc\s*:\s*(true|false)\b", text, re.MULTILINE | re.IGNORECASE)
    webrtc_enabled = bool(m_enabled and m_enabled.group(1).lower() == "true")
    m_addr = re.search(r"^\s*webrtcAddress\s*:\s*([^\s#]+)", text, re.MULTILINE)
    port = 8889
    if m_addr and ":" in m_addr.group(1):
        try:
            port = int(m_addr.group(1).strip().strip('"').strip("'").rsplit(":", 1)[1])
        except ValueError:
            port = 8889
    return webrtc_enabled, port


def _is_host_port_reachable(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _probe_rtsp_describe_active(rtsp_url: str, timeout: float = 0.8) -> tuple[bool, str | None]:
    """Verify MediaMTX path accepts `DESCRIBE` with `200 OK` (active publisher)."""
    parsed = urlparse(rtsp_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8554
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            req = f"DESCRIBE {rtsp_url} RTSP/1.0\r\nCSeq: 1\r\nAccept: application/sdp\r\n\r\n"
            sock.sendall(req.encode("ascii"))
            raw = sock.recv(1024).decode("ascii", errors="ignore")
            status_line = raw.splitlines()[0] if raw else ""
            if "200 OK" in status_line:
                return True, status_line
            return False, status_line or "no RTSP response"
    except OSError as exc:
        return False, str(exc)


def _probe_whep_options(whep_url: str, timeout: float = 1.0) -> tuple[bool, int | None, str]:
    """Verify MediaMTX WHEP HTTP endpoint responds cleanly to CORS OPTIONS."""
    req = urllib.request.Request(
        whep_url,
        method="OPTIONS",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", None)
            allow = str(resp.headers.get("Access-Control-Allow-Methods", ""))
            ok = status in (200, 204) and ("POST" in allow.upper() or allow == "")
            return ok, status, f"HTTP {status} (Allow: {allow})"
    except urllib.error.HTTPError as exc:
        return False, exc.code, f"HTTP {exc.code}"
    except OSError as exc:
        return False, None, str(exc)


class StreamManager:
    """Manages MediaMTX server, FFmpeg publisher, and RTSP stream verification."""

    def __init__(self, config: StreamManagerConfig) -> None:
        self.config = config
        self.mediamtx_process: subprocess.Popen[str] | None = None
        self.publisher: FFmpegPublisher | None = None
        self._mediamtx_logs: list[str] = []
        self._mediamtx_thread: threading.Thread | None = None

    def _drain_mediamtx_logs(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            if line:
                self._mediamtx_logs.append(line)
                if len(self._mediamtx_logs) > 80:
                    self._mediamtx_logs.pop(0)
                LOGGER.info("[mediamtx] %s", line)

    def start_mediamtx(self) -> subprocess.Popen[str]:
        """Start MediaMTX after ensuring RTSP and WebRTC ports are free and wait for readiness."""
        if self.mediamtx_process is not None and self.mediamtx_process.poll() is None:
            raise StreamManagerError("MediaMTX is already managed and running in this instance.")

        parsed = urlparse(self.config.rtsp_url)
        host = parsed.hostname or "127.0.0.1"
        rtsp_port = parsed.port or 8554
        webrtc_enabled, webrtc_port = _inspect_mediamtx_webrtc(self.config.mediamtx_config)

        if is_tcp_endpoint_reachable(self.config.rtsp_url, timeout=0.5):
            raise StreamManagerError(
                f"RTSP port {rtsp_port} is already occupied on {host}. "
                "Stop the existing service or change RTSP_PORT before starting StreamManager."
            )

        if webrtc_enabled and rtsp_port == 8554 and _is_host_port_reachable(host, webrtc_port, timeout=0.5):
            raise StreamManagerError(
                f"WebRTC port {webrtc_port} is already occupied on {host}. "
                "Stop the existing service or change webrtcAddress before starting StreamManager."
            )

        cmd = [str(self.config.mediamtx_executable), str(self.config.mediamtx_config)]
        LOGGER.info("Starting MediaMTX with config %s", self.config.mediamtx_config)
        self._mediamtx_logs.clear()

        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        self.mediamtx_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            creationflags=creationflags,
        )
        self._mediamtx_thread = threading.Thread(
            target=self._drain_mediamtx_logs, args=(self.mediamtx_process,), daemon=True
        )
        self._mediamtx_thread.start()

        deadline = time.monotonic() + self.config.startup_timeout_seconds
        while time.monotonic() < deadline:
            if self.mediamtx_process.poll() is not None:
                logs = "\n".join(self._mediamtx_logs[-10:])
                raise StreamManagerError(
                    f"MediaMTX exited prematurely with code {self.mediamtx_process.returncode}.\n{logs}"
                )
            rtsp_ready = is_tcp_endpoint_reachable(self.config.rtsp_url, timeout=0.4)
            webrtc_ready = (not webrtc_enabled) or _is_host_port_reachable(host, webrtc_port, timeout=0.4)
            if rtsp_ready and webrtc_ready:
                LOGGER.info(
                    "MediaMTX listening cleanly (RTSP: %s, WebRTC: %s).",
                    self.config.rtsp_url,
                    f"http://{host}:{webrtc_port}" if webrtc_enabled else "disabled",
                )
                return self.mediamtx_process
            time.sleep(0.2)

        self.stop()
        raise StreamManagerError(
            f"MediaMTX did not become ready on RTSP ({self.config.rtsp_url}) / WebRTC (:{webrtc_port}) within "
            f"{self.config.startup_timeout_seconds}s."
        )

    def wait_for_rtsp_path_active(self, timeout_seconds: float = 8.0) -> None:
        """Wait boundedly until FFmpeg has published an active stream to the MediaMTX path."""
        deadline = time.monotonic() + timeout_seconds
        last_status: str | None = None
        while time.monotonic() < deadline:
            self.check_processes_healthy()
            active, detail = _probe_rtsp_describe_active(self.config.rtsp_url)
            if active:
                LOGGER.info("RTSP path active (%s): %s", self.config.rtsp_url, detail)
                return
            last_status = detail
            time.sleep(0.25)

        raise StreamManagerError(
            f"FFmpeg did not activate RTSP path {self.config.rtsp_url} within {timeout_seconds}s "
            f"(last DESCRIBE status: {last_status})."
        )

    def verify_webrtc_ready(self, timeout_seconds: float = 6.0) -> str | None:
        """Confirm MediaMTX WebRTC WHEP HTTP signaling responds on the published stream path."""
        webrtc_enabled, webrtc_port = _inspect_mediamtx_webrtc(self.config.mediamtx_config)
        if not webrtc_enabled:
            return None

        parsed = urlparse(self.config.rtsp_url)
        host = parsed.hostname or "127.0.0.1"
        stream_path = parsed.path.lstrip("/") or "traffic"
        whep_url = f"http://{host}:{webrtc_port}/{stream_path}/whep"

        deadline = time.monotonic() + timeout_seconds
        last_detail = ""
        while time.monotonic() < deadline:
            self.check_processes_healthy()
            ok, _status, detail = _probe_whep_options(whep_url)
            if ok:
                LOGGER.info("Verified MediaMTX WebRTC WHEP signaling endpoint %s (%s).", whep_url, detail)
                return whep_url
            last_detail = detail
            time.sleep(0.25)

        raise StreamManagerError(
            f"MediaMTX WebRTC WHEP endpoint {whep_url} failed readiness verification ({last_detail})."
        )

    def start_publisher(self) -> FFmpegPublisher:
        """Start FFmpeg publishing while guarding against duplicate publisher spawns."""
        if self.publisher is not None and self.publisher.is_running():
            raise StreamManagerError(
                "Duplicate FFmpeg publisher blocked: a publisher is already running."
            )

        if self.mediamtx_process is None or self.mediamtx_process.poll() is not None:
            raise StreamManagerError("Cannot start FFmpeg publisher: MediaMTX is not running.")

        pub_config = PublisherConfig(
            input_path=self.config.input_path,
            rtsp_url=self.config.rtsp_url,
            ffmpeg_executable=self.config.ffmpeg_executable,
            preset=self.config.preset,
            loop=self.config.loop,
        )
        publisher = FFmpegPublisher(pub_config)
        try:
            publisher.start(check_endpoint=True)
        except FFmpegPublisherError as exc:
            self.stop()
            raise StreamManagerError(f"Failed to start FFmpeg publisher: {exc}") from exc

        self.publisher = publisher
        self.wait_for_rtsp_path_active()
        return publisher

    def verify_stream_ready(
        self, timeout_seconds: float = 12.0, min_frames: int = 3
    ) -> tuple[int, int]:
        """Connect with OpenCV and verify frames arrive continuously from the RTSP stream.

        Returns `(width, height)` of the verified stream.
        """
        deadline = time.monotonic() + timeout_seconds
        last_error: Exception | None = None
        dimensions: list[tuple[int, int]] = []

        while time.monotonic() < deadline:
            self.check_processes_healthy()
            receiver = RTSPReceiver(
                ReceiverConfig(
                    rtsp_url=self.config.rtsp_url,
                    headless=True,
                    max_reconnect_attempts=1,
                    reconnect_delay_seconds=0.5,
                    max_frames=min_frames,
                    consecutive_failure_limit=5,
                )
            )
            try:
                count = receiver.run(
                    on_frame=lambda _idx, w, h, _fps: dimensions.append((w, h))
                )
                if count >= min_frames and dimensions:
                    width, height = dimensions[-1]
                    LOGGER.info(
                        "Verified RTSP stream %s (%dx%d, %d frames read).",
                        self.config.rtsp_url,
                        width,
                        height,
                        count,
                    )
                    return width, height
            except RTSPReceiverError as exc:
                last_error = exc
            time.sleep(0.5)

        raise StreamManagerError(
            f"RTSP stream {self.config.rtsp_url} did not deliver {min_frames} frames within "
            f"{timeout_seconds}s. Last error: {last_error}"
        )

    def check_processes_healthy(self) -> None:
        """Raise StreamManagerError if MediaMTX or FFmpeg unexpectedly terminated."""
        if self.mediamtx_process is not None:
            mtx_code = self.mediamtx_process.poll()
            if mtx_code is not None:
                logs = "\n".join(self._mediamtx_logs[-10:])
                raise StreamManagerError(
                    f"MediaMTX stopped unexpectedly (exit code {mtx_code}).\n{logs}"
                )

        if self.publisher is not None and not self.publisher.is_running():
            assert self.publisher.process is not None
            ff_code = self.publisher.process.returncode
            detail = self.publisher.recent_errors()
            raise StreamManagerError(
                f"FFmpeg publisher stopped unexpectedly (exit code {ff_code}).\n{detail}"
            )

    def start(self, verify: bool = True) -> None:
        """Start MediaMTX, launch FFmpeg publishing, and optionally verify RTSP + WebRTC."""
        try:
            self.start_mediamtx()
            self.start_publisher()
            if verify:
                self.verify_stream_ready()
                self.verify_webrtc_ready()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        """Gracefully terminate only owned FFmpeg and MediaMTX subprocesses."""
        if self.publisher is not None:
            try:
                self.publisher.stop()
            finally:
                self.publisher = None

        proc = self.mediamtx_process
        if proc is not None:
            try:
                if proc.poll() is None:
                    LOGGER.info("Stopping MediaMTX (PID %d)...", proc.pid)
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
            finally:
                if self._mediamtx_thread is not None and self._mediamtx_thread.is_alive():
                    self._mediamtx_thread.join(timeout=1.0)
                self.mediamtx_process = None

    def __enter__(self) -> StreamManager:
        self.start(verify=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def monitor_forever(self, duration_seconds: float | None = None) -> int:
        """Keep MediaMTX and FFmpeg monitored until Ctrl+C, duration, or failure."""
        start_time = time.monotonic()
        try:
            while True:
                self.check_processes_healthy()
                if duration_seconds is not None and (time.monotonic() - start_time) >= duration_seconds:
                    LOGGER.info("Monitor duration %.1fs completed; stopping.", duration_seconds)
                    return 0
                time.sleep(0.5)
        except KeyboardInterrupt:
            LOGGER.info("Ctrl+C received; shutting down StreamManager gracefully...")
            return 0
        finally:
            self.stop()


def create_stream_manager_from_env(
    input_path: str | None = None,
    rtsp_url: str | None = None,
    mediamtx_config: str | None = None,
    mediamtx_path: str | None = None,
    ffmpeg_path: str | None = None,
    preset: str | None = None,
    loop: bool = True,
) -> StreamManager:
    """Build a StreamManager instance from explicit options or `.env` configuration."""
    load_project_env()
    resolved_mtx = find_mediamtx_executable(mediamtx_path)
    resolved_cfg = resolve_mediamtx_config(mediamtx_config)
    resolved_ffmpeg = find_ffmpeg_executable(ffmpeg_path)
    resolved_input = resolve_video_input(input_path)
    resolved_url = resolve_rtsp_url(rtsp_url)
    resolved_preset = (preset or os.getenv("FFMPEG_PRESET", "ultrafast")).strip() or "ultrafast"

    config = StreamManagerConfig(
        mediamtx_executable=resolved_mtx,
        mediamtx_config=resolved_cfg,
        ffmpeg_executable=resolved_ffmpeg,
        input_path=resolved_input,
        rtsp_url=resolved_url,
        preset=resolved_preset,
        loop=loop,
    )
    return StreamManager(config)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for StreamManager."""
    parser = argparse.ArgumentParser(
        description="Start MediaMTX + FFmpeg RTSP stream and monitor endpoint health."
    )
    parser.add_argument("--input", default=None, help="Input MP4 file path")
    parser.add_argument("--rtsp-url", default=None, help="Target RTSP URL")
    parser.add_argument("--mediamtx-config", default=None, help="Path to mediamtx.yml")
    parser.add_argument("--preset", default=None, help="FFmpeg libx264 preset")
    parser.add_argument("--no-loop", action="store_true", help="Stream once without looping")
    parser.add_argument("--skip-verify", action="store_true", help="Skip initial OpenCV frame check")
    parser.add_argument(
        "--duration", type=float, default=None, help="Optional run duration in seconds"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for coordinated RTSP ingestion startup and monitoring."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    try:
        manager = create_stream_manager_from_env(
            input_path=args.input,
            rtsp_url=args.rtsp_url,
            mediamtx_config=args.mediamtx_config,
            preset=args.preset,
            loop=not args.no_loop,
        )
        manager.start(verify=not args.skip_verify)
        return manager.monitor_forever(duration_seconds=args.duration)
    except (StreamManagerError, FFmpegPublisherError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
