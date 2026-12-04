"""OpenCV RTSP video stream receiver for Vehicle Analytics (Phase 2).

Connects to an RTSP stream (typically served by MediaMTX), reads frames via
OpenCV's FFmpeg backend over TCP, displays dimensions and live processing FPS,
and handles connection failures, stream interruptions, and bounded reconnection.
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import cv2
from dotenv import load_dotenv

LOGGER = logging.getLogger("vehicle_analytics.rtsp_receiver")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RTSPReceiverError(RuntimeError):
    """Raised when the RTSP receiver encounters a non-recoverable error."""


def load_project_env() -> Path | None:
    """Load `.env` from the project root if it exists."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
        return env_path
    return None


def resolve_rtsp_url(explicit_url: str | None = None) -> str:
    """Resolve the RTSP URL from explicit argument, `.env`, or defaults."""
    load_project_env()
    if explicit_url and explicit_url.strip():
        return explicit_url.strip()

    env_url = os.getenv("RTSP_URL", "").strip()
    if env_url:
        return env_url

    host = os.getenv("RTSP_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = os.getenv("RTSP_PORT", "8554").strip() or "8554"
    stream_path = os.getenv("RTSP_PATH", "traffic").strip().lstrip("/") or "traffic"
    return f"rtsp://{host}:{port}/{stream_path}"


def is_tcp_endpoint_reachable(rtsp_url: str, timeout: float = 1.5) -> bool:
    """Check whether the RTSP server TCP host and port accept connections."""
    parsed = urlparse(rtsp_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8554
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def configure_opencv_rtsp_env(transport: str = "tcp") -> None:
    """Ensure OpenCV's FFmpeg backend prefers the configured RTSP transport."""
    desired = f"rtsp_transport;{transport}"
    current = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
    if "rtsp_transport" not in current:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"{current}|{desired}" if current else desired
        )


@dataclass
class ReceiverConfig:
    """Configuration parameters for RTSP stream consumption."""

    rtsp_url: str
    transport: str = "tcp"
    window_name: str = "Vehicle Analytics - RTSP Receiver"
    headless: bool = False
    max_reconnect_attempts: int = 5
    reconnect_delay_seconds: float = 2.0
    max_reconnect_delay_seconds: float = 15.0
    consecutive_failure_limit: int = 15
    max_frames: int | None = None
    open_timeout_ms: int = 5000
    read_timeout_ms: int = 5000


class RTSPReceiver:
    """Receives video frames from an RTSP endpoint with controlled reconnection."""

    def __init__(self, config: ReceiverConfig) -> None:
        self.config = config
        self.capture: cv2.VideoCapture | None = None

    def open_capture(self) -> cv2.VideoCapture:
        """Initialize and verify an OpenCV VideoCapture instance for the RTSP URL."""
        configure_opencv_rtsp_env(self.config.transport)
        if not is_tcp_endpoint_reachable(self.config.rtsp_url):
            raise RTSPReceiverError(
                f"RTSP endpoint unreachable (connection refused or timed out): "
                f"{self.config.rtsp_url}. Ensure MediaMTX is running on that host/port."
            )

        cap = cv2.VideoCapture(self.config.rtsp_url, cv2.CAP_FFMPEG)
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, float(self.config.open_timeout_ms))
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, float(self.config.read_timeout_ms))
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            cap.release()
            raise RTSPReceiverError(
                f"OpenCV failed to open RTSP stream at {self.config.rtsp_url}. "
                "Verify an active publisher (such as FFmpeg) is streaming to this path."
            )
        self.capture = cap
        return cap

    def release(self) -> None:
        """Release OpenCV capture resources and destroy any display windows."""
        if self.capture is not None:
            try:
                self.capture.release()
            finally:
                self.capture = None
        if not self.config.headless:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    def _connect_with_retry(self) -> cv2.VideoCapture:
        """Attempt to open the RTSP stream using bounded exponential backoff."""
        delay = self.config.reconnect_delay_seconds
        last_error: Exception | None = None

        for attempt in range(1, self.config.max_reconnect_attempts + 1):
            try:
                LOGGER.info(
                    "Connecting to RTSP stream %s (attempt %d/%d)...",
                    self.config.rtsp_url,
                    attempt,
                    self.config.max_reconnect_attempts,
                )
                cap = self.open_capture()
                LOGGER.info("Connected to RTSP stream %s", self.config.rtsp_url)
                return cap
            except RTSPReceiverError as exc:
                last_error = exc
                LOGGER.warning("Connection attempt %d failed: %s", attempt, exc)
                if attempt >= self.config.max_reconnect_attempts:
                    break
                time.sleep(delay)
                delay = min(delay * 1.5, self.config.max_reconnect_delay_seconds)

        raise RTSPReceiverError(
            f"Unable to connect to {self.config.rtsp_url} after "
            f"{self.config.max_reconnect_attempts} attempts. Last error: {last_error}"
        )

    def run(self, on_frame: Callable[[int, int, int, float], None] | None = None) -> int:
        """Read and optionally display frames until exit key, limit, or fatal failure.

        Returns the total number of successfully decoded frames.
        """
        total_frames = 0
        reconnect_cycles = 0
        consecutive_failures = 0
        fps_window_start = time.perf_counter()
        fps_window_frames = 0
        current_fps = 0.0

        try:
            self.capture = self._connect_with_retry()

            while True:
                if self.config.max_frames is not None and total_frames >= self.config.max_frames:
                    LOGGER.info("Reached configured max_frames=%d; stopping.", self.config.max_frames)
                    break

                assert self.capture is not None
                ok, frame = self.capture.read()
                if not ok or frame is None or frame.size == 0:
                    consecutive_failures += 1
                    LOGGER.warning(
                        "Failed to read frame (%d/%d consecutive failures).",
                        consecutive_failures,
                        self.config.consecutive_failure_limit,
                    )
                    if consecutive_failures < self.config.consecutive_failure_limit:
                        time.sleep(0.1)
                        continue

                    reconnect_cycles += 1
                    if reconnect_cycles > self.config.max_reconnect_attempts:
                        raise RTSPReceiverError(
                            "Stream interrupted repeatedly and exceeded reconnection limit."
                        )

                    LOGGER.warning(
                        "Stream appears interrupted. Reconnecting (cycle %d/%d)...",
                        reconnect_cycles,
                        self.config.max_reconnect_attempts,
                    )
                    self.release()
                    time.sleep(self.config.reconnect_delay_seconds)
                    self.capture = self._connect_with_retry()
                    consecutive_failures = 0
                    continue

                consecutive_failures = 0
                reconnect_cycles = 0
                total_frames += 1
                fps_window_frames += 1

                now = time.perf_counter()
                elapsed = now - fps_window_start
                if elapsed >= 1.0:
                    current_fps = fps_window_frames / elapsed
                    fps_window_frames = 0
                    fps_window_start = now

                height, width = frame.shape[:2]
                if on_frame is not None:
                    on_frame(total_frames, width, height, current_fps)

                if not self.config.headless:
                    overlay_lines = [
                        f"Resolution: {width}x{height}",
                        f"Processing FPS: {current_fps:.1f}",
                        f"Frames: {total_frames} | Q/ESC to quit",
                    ]
                    for idx, text in enumerate(overlay_lines):
                        y_pos = 28 + idx * 26
                        cv2.putText(
                            frame,
                            text,
                            (12, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )
                    cv2.imshow(self.config.window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        LOGGER.info("Exit key pressed; closing RTSP receiver.")
                        break
        except KeyboardInterrupt:
            LOGGER.info("Interrupted by user (Ctrl+C); shutting down RTSP receiver.")
        finally:
            self.release()

        return total_frames


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone RTSP receiver execution."""
    parser = argparse.ArgumentParser(description="Receive an RTSP video stream via OpenCV.")
    parser.add_argument("--rtsp-url", default=None, help="RTSP URL (overrides .env)")
    parser.add_argument("--transport", default="tcp", choices=["tcp", "udp"])
    parser.add_argument("--headless", action="store_true", help="Do not open a GUI window")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    parser.add_argument("--max-reconnects", type=int, default=5)
    parser.add_argument("--reconnect-delay", type=float, default=2.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the OpenCV RTSP receiver."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    rtsp_url = resolve_rtsp_url(args.rtsp_url)
    config = ReceiverConfig(
        rtsp_url=rtsp_url,
        transport=args.transport,
        headless=args.headless,
        max_frames=args.max_frames,
        max_reconnect_attempts=args.max_reconnects,
        reconnect_delay_seconds=args.reconnect_delay,
    )
    receiver = RTSPReceiver(config)
    try:
        frames = receiver.run()
        LOGGER.info("RTSP receiver exited cleanly after %d frames.", frames)
        return 0
    except RTSPReceiverError as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
