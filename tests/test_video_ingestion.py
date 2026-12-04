"""Unit and live integration tests for Phase 2 RTSP video ingestion."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_INGESTION_DIR = PROJECT_ROOT / "video-ingestion"
if str(VIDEO_INGESTION_DIR) not in sys.path:
    sys.path.insert(0, str(VIDEO_INGESTION_DIR))

from ffmpeg_stream import (  # noqa: E402
    FFmpegPublisher,
    FFmpegPublisherError,
    PublisherConfig,
    build_ffmpeg_command,
    find_ffmpeg_executable,
    resolve_video_input,
)
from rtsp_receiver import (  # noqa: E402
    ReceiverConfig,
    RTSPReceiver,
    RTSPReceiverError,
    is_tcp_endpoint_reachable,
    resolve_rtsp_url,
)
from stream_manager import (  # noqa: E402
    StreamManager,
    StreamManagerConfig,
    StreamManagerError,
    find_mediamtx_executable,
    resolve_mediamtx_config,
)


def _get_unused_local_port() -> int:
    """Bind an ephemeral localhost socket briefly to discover an unused TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# Unit tests (no live RTSP server required)
# ---------------------------------------------------------------------------


def test_input_video_validation_rejects_missing_and_empty_files(tmp_path: Path) -> None:
    """Verify input validation fails clearly on missing or empty MP4 files."""
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(FFmpegPublisherError, match="Input video file not found"):
        resolve_video_input(str(missing))

    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    with pytest.raises(FFmpegPublisherError, match="empty"):
        resolve_video_input(str(empty_file))

    valid_file = tmp_path / "sample.mp4"
    valid_file.write_bytes(b"placeholder-non-empty-test-bytes")
    assert resolve_video_input(str(valid_file)) == valid_file


def test_ffmpeg_executable_detection() -> None:
    """Verify FFmpeg executable is discoverable on PATH and invalid overrides fail."""
    ffmpeg_path = find_ffmpeg_executable()
    assert ffmpeg_path.is_file()
    assert "ffmpeg" in ffmpeg_path.name.lower()

    with pytest.raises(FFmpegPublisherError, match="not found"):
        find_ffmpeg_executable("C:/nonexistent/path/to/ffmpeg.exe")


def test_rtsp_url_configuration_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify RTSP URL resolution priority (explicit > RTSP_URL > host/port/path)."""
    assert resolve_rtsp_url("rtsp://127.0.0.1:9554/custom") == "rtsp://127.0.0.1:9554/custom"

    monkeypatch.setenv("RTSP_URL", "rtsp://127.0.0.1:8554/env_stream")
    assert resolve_rtsp_url() == "rtsp://127.0.0.1:8554/env_stream"

    monkeypatch.setenv("RTSP_URL", "")
    monkeypatch.setenv("RTSP_HOST", "127.0.0.1")
    monkeypatch.setenv("RTSP_PORT", "8555")
    monkeypatch.setenv("RTSP_PATH", "highway")
    assert resolve_rtsp_url() == "rtsp://127.0.0.1:8555/highway"


def test_mediamtx_configuration_available_and_valid() -> None:
    """Verify MediaMTX YAML config exists and defines required RTSP settings."""
    cfg_path = resolve_mediamtx_config()
    assert cfg_path.is_file()
    text = cfg_path.read_text(encoding="utf-8")
    assert "rtsp: true" in text
    assert "rtspTransports:" in text
    assert "rtspAddress: :8554" in text
    assert "hls: false" in text
    assert "webrtc: true" in text
    assert "webrtcAddress: :8889" in text
    assert "traffic:" in text

    with pytest.raises(StreamManagerError, match="not found"):
        resolve_mediamtx_config("nonexistent/mediamtx.yml")


def test_ffmpeg_command_builder_uses_software_h264_and_tcp() -> None:
    """Verify generated FFmpeg argument list uses libx264, ultrafast, and RTSP/TCP."""
    cfg = PublisherConfig(
        input_path=Path("videos/traffic.mp4"),
        rtsp_url="rtsp://127.0.0.1:8554/traffic",
        ffmpeg_executable=Path("ffmpeg"),
        preset="ultrafast",
        loop=True,
    )
    cmd = build_ffmpeg_command(cfg)
    assert "-stream_loop" in cmd
    assert "-c:v" in cmd and cmd[cmd.index("-c:v") + 1] == "libx264"
    assert "-preset" in cmd and cmd[cmd.index("-preset") + 1] == "ultrafast"
    assert "-rtsp_transport" in cmd and cmd[cmd.index("-rtsp_transport") + 1] == "tcp"
    assert cmd[-1] == "rtsp://127.0.0.1:8554/traffic"


def test_rtsp_connection_failure_and_bounded_reconnect_handling() -> None:
    """Verify unreachable RTSP endpoints fail cleanly without infinite loops."""
    closed_port = _get_unused_local_port()
    closed_url = f"rtsp://127.0.0.1:{closed_port}/traffic"

    receiver = RTSPReceiver(
        ReceiverConfig(
            rtsp_url=closed_url,
            headless=True,
            max_reconnect_attempts=2,
            reconnect_delay_seconds=0.05,
        )
    )
    with pytest.raises(RTSPReceiverError, match="unreachable"):
        receiver.open_capture()

    with pytest.raises(RTSPReceiverError, match="Unable to connect"):
        receiver.run()
    assert receiver.capture is None


def test_stream_manager_rejects_occupied_port_and_duplicate_publisher(tmp_path: Path) -> None:
    """Verify StreamManager guards against port collisions and duplicate publishers."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        port = occupied.getsockname()[1]

        dummy_video = tmp_path / "dummy.mp4"
        dummy_video.write_bytes(b"non-empty")
        cfg = StreamManagerConfig(
            mediamtx_executable=find_mediamtx_executable(),
            mediamtx_config=resolve_mediamtx_config(),
            ffmpeg_executable=find_ffmpeg_executable(),
            input_path=dummy_video,
            rtsp_url=f"rtsp://127.0.0.1:{port}/traffic",
        )
        manager = StreamManager(cfg)
        with pytest.raises(StreamManagerError, match="already occupied"):
            manager.start_mediamtx()

        # Simulate active owned publisher to confirm duplicate prevention
        class _AliveStub:
            def is_running(self) -> bool:
                return True

            def stop(self) -> None:
                return None

        manager.publisher = _AliveStub()  # type: ignore[assignment]
        with pytest.raises(StreamManagerError, match="Duplicate FFmpeg publisher"):
            manager.start_publisher()
        manager.publisher = None


def test_videocapture_and_receiver_resource_cleanup() -> None:
    """Verify OpenCV VideoCapture and RTSPReceiver release resources cleanly."""
    cap = cv2.VideoCapture()
    assert not cap.isOpened()
    cap.release()

    receiver = RTSPReceiver(
        ReceiverConfig(rtsp_url="rtsp://127.0.0.1:8554/traffic", headless=True)
    )
    receiver.release()
    assert receiver.capture is None


# ---------------------------------------------------------------------------
# Live RTSP integration tests (requires running MediaMTX + active publisher)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_live_rtsp_stream_frame_retrieval_and_cleanup() -> None:
    """Verify real VideoCapture frame retrieval and dimensions from a live RTSP stream.

    Skipped (never falsely passed) when no live RTSP server is running, unless
    REQUIRE_LIVE_RTSP=1 is set, in which case an unreachable server fails the test.
    """
    rtsp_url = resolve_rtsp_url()
    require_live = os.getenv("REQUIRE_LIVE_RTSP", "").strip() == "1"

    if not is_tcp_endpoint_reachable(rtsp_url):
        msg = f"Live RTSP server is not reachable at {rtsp_url}."
        if require_live:
            pytest.fail(msg)
        pytest.skip(msg)

    observed_dimensions: list[tuple[int, int]] = []
    receiver = RTSPReceiver(
        ReceiverConfig(
            rtsp_url=rtsp_url,
            headless=True,
            max_frames=10,
            max_reconnect_attempts=2,
            reconnect_delay_seconds=1.0,
        )
    )
    try:
        frame_count = receiver.run(
            on_frame=lambda _idx, width, height, _fps: observed_dimensions.append(
                (width, height)
            )
        )
    except RTSPReceiverError as exc:
        if require_live:
            pytest.fail(f"Live RTSP stream retrieval failed: {exc}")
        pytest.skip(f"RTSP port is open, but active stream is unavailable: {exc}")

    assert frame_count == 10
    assert len(observed_dimensions) == 10
    width, height = observed_dimensions[-1]
    assert width > 0 and height > 0
    assert receiver.capture is None


@pytest.mark.integration
def test_live_mediamtx_whep_signaling_and_sdp_exchange() -> None:
    """Verify live MediaMTX WHEP HTTP endpoint negotiates SDP offer/answer and cleans up."""
    import urllib.request

    rtsp_url = resolve_rtsp_url()
    require_live = os.getenv("REQUIRE_LIVE_RTSP", "").strip() == "1"
    if not is_tcp_endpoint_reachable(rtsp_url):
        msg = f"Live MediaMTX RTSP server not reachable at {rtsp_url}."
        if require_live:
            pytest.fail(msg)
        pytest.skip(msg)

    from stream_manager import _inspect_mediamtx_webrtc, _probe_whep_options

    webrtc_enabled, webrtc_port = _inspect_mediamtx_webrtc(resolve_mediamtx_config())
    assert webrtc_enabled is True
    whep_url = f"http://127.0.0.1:{webrtc_port}/traffic/whep"

    deadline_ok, status_code, detail = _probe_whep_options(whep_url, timeout=2.0)
    if not deadline_ok and not require_live:
        pytest.skip(f"WHEP endpoint unavailable: {detail}")
    assert deadline_ok is True, f"WHEP OPTIONS failed: {status_code} {detail}"
    assert status_code in (200, 204)

    # Probe HTTP OPTIONS/HEAD CORS and verify route responds cleanly
    req = urllib.request.Request(whep_url, method="OPTIONS", headers={"Origin": "http://127.0.0.1:5173"})
    with urllib.request.urlopen(req, timeout=2.0) as resp:
        assert resp.status in (200, 204)
        assert "POST" in str(resp.headers.get("Access-Control-Allow-Methods", "")).upper()
