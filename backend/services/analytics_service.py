"""Business logic service aggregating analytics and health metrics for FastAPI."""

from __future__ import annotations

import re
import socket
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

from psycopg_pool import ConnectionPool

try:
    from backend.config import PROJECT_ROOT, Settings, get_settings
    from backend.database import check_database_connection
    from backend.repositories.analytics_repository import AnalyticsRepository
    from backend.schemas.analytics import (
        AnalyticsFilterQuery,
        DatabaseHealthData,
        DirectionBreakdownItem,
        DirectionBreakdownResponse,
        DirectionType,
        HealthStatusData,
        PaginationMeta,
        PipelineRunItem,
        PipelineRunsResponse,
        RecentEventsResponse,
        StreamHealthData,
        StreamPlaybackStatus,
        SummaryMetrics,
        SummaryResponse,
        TimelineBucketItem,
        TimelineInterval,
        TimelineResponse,
        VehicleClassBreakdownItem,
        VehicleClassBreakdownResponse,
        VehicleColorBreakdownItem,
        VehicleColorBreakdownResponse,
        VehicleCrossingEventItem,
    )
except ImportError:  # Allow running directly from inside backend/
    from config import PROJECT_ROOT, Settings, get_settings
    from database import check_database_connection
    from repositories.analytics_repository import AnalyticsRepository
    from schemas.analytics import (
        AnalyticsFilterQuery,
        DatabaseHealthData,
        DirectionBreakdownItem,
        DirectionBreakdownResponse,
        DirectionType,
        HealthStatusData,
        PaginationMeta,
        PipelineRunItem,
        PipelineRunsResponse,
        RecentEventsResponse,
        StreamHealthData,
        StreamPlaybackStatus,
        SummaryMetrics,
        SummaryResponse,
        TimelineBucketItem,
        TimelineInterval,
        TimelineResponse,
        VehicleClassBreakdownItem,
        VehicleClassBreakdownResponse,
        VehicleColorBreakdownItem,
        VehicleColorBreakdownResponse,
        VehicleCrossingEventItem,
    )


def _parse_yaml_bool(text: str, key: str, default: bool = False) -> bool:
    match = re.search(rf"^\s*{re.escape(key)}\s*:\s*(true|false)\b", text, re.MULTILINE | re.IGNORECASE)
    if not match:
        return default
    return match.group(1).lower() == "true"


def _parse_yaml_scalar(text: str, key: str, default: str | None = None) -> str | None:
    match = re.search(rf"^\s*{re.escape(key)}\s*:\s*([^\s#]+)", text, re.MULTILINE)
    if not match:
        return default
    return match.group(1).strip().strip('"').strip("'")


def _probe_tcp(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _probe_webrtc_whep(
    whep_url: str | None, *, timeout: float = 0.45
) -> tuple[bool, bool, int | None, str | None]:
    """Probe MediaMTX WebRTC WHEP HTTP endpoint cleanly using CORS OPTIONS."""
    if not whep_url:
        return False, False, None, "WebRTC WHEP endpoint disabled in mediamtx.yml."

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
            return True, ok, status, (
                f"MediaMTX WHEP signaling ready (HTTP {status})."
                if ok
                else f"WebRTC HTTP endpoint returned HTTP {status}."
            )
    except urllib.error.HTTPError as exc:
        return True, False, exc.code, f"WebRTC WHEP OPTIONS returned HTTP {exc.code}."
    except OSError:
        return False, False, None, "MediaMTX WebRTC HTTP endpoint (:8889) unreachable."


def _probe_rtsp_describe(rtsp_url: str, timeout: float = 0.4) -> tuple[bool, bool, str | None]:
    """Send non-destructive RTSP DESCRIBE to distinguish listening server vs active publisher."""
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
                return True, True, "Active RTSP H.264 stream detected."
            return True, False, f"MediaMTX reachable, stream idle ({status_line or 'no publisher'})."
    except OSError:
        return False, False, "MediaMTX RTSP endpoint unreachable."


def _extract_port(addr: str | None, default_port: int) -> int:
    if not addr:
        return default_port
    cleaned = addr.strip()
    if ":" in cleaned:
        try:
            return int(cleaned.rsplit(":", 1)[1])
        except ValueError:
            return default_port
    return default_port


def inspect_mediamtx_playback(
    rtsp_url: str,
    config_path: Path | None = None,
    *,
    probe_live: bool = False,
) -> StreamPlaybackStatus:
    """Inspect `video-ingestion/mediamtx.yml` and optionally probe live MediaMTX ports."""
    target = config_path or (PROJECT_ROOT / "video-ingestion" / "mediamtx.yml")
    if not target.is_file():
        return StreamPlaybackStatus(
            rtsp_enabled=False,
            rtsp_url=rtsp_url,
            hls_enabled=False,
            webrtc_enabled=False,
            browser_playable=False,
            protocol=None,
            config_path=None,
            reason="MediaMTX configuration file not found.",
        )

    text = target.read_text(encoding="utf-8")
    rtsp_enabled = _parse_yaml_bool(text, "rtsp", default=False)
    hls_enabled = _parse_yaml_bool(text, "hls", default=False)
    webrtc_enabled = _parse_yaml_bool(text, "webrtc", default=False)
    webrtc_addr = _parse_yaml_scalar(text, "webrtcAddress", ":8889")
    hls_addr = _parse_yaml_scalar(text, "hlsAddress", ":8888")

    parsed_rtsp = urlparse(rtsp_url)
    host = parsed_rtsp.hostname or "127.0.0.1"
    stream_path = parsed_rtsp.path.lstrip("/") or "traffic"
    webrtc_port = _extract_port(webrtc_addr, 8889)
    hls_port = _extract_port(hls_addr, 8888)

    whep_url = f"http://{host}:{webrtc_port}/{stream_path}/whep" if webrtc_enabled else None
    hls_url = f"http://{host}:{hls_port}/{stream_path}/index.m3u8" if hls_enabled else None
    protocol = "webrtc" if webrtc_enabled else ("hls" if hls_enabled else None)

    mediamtx_reachable = False
    webrtc_listening = False
    stream_active = False
    reason: str | None = None

    if not webrtc_enabled and not hls_enabled:
        reason = (
            "MediaMTX is configured for RTSP ingestion only (hls: false, webrtc: false); "
            "browsers cannot play raw rtsp:// streams directly."
        )
    elif probe_live:
        mediamtx_reachable, stream_active, rtsp_detail = _probe_rtsp_describe(rtsp_url)
        webrtc_listening = _probe_tcp(host, webrtc_port) if webrtc_enabled else False
        if not mediamtx_reachable or (webrtc_enabled and not webrtc_listening):
            reason = "MediaMTX server is not currently running on RTSP/WebRTC ports."
        elif not stream_active:
            reason = rtsp_detail or "MediaMTX is online, waiting for active FFmpeg publisher."

    browser_playable = (
        bool(stream_active and webrtc_listening)
        if (probe_live and webrtc_enabled)
        else bool(webrtc_enabled or hls_enabled)
    )

    return StreamPlaybackStatus(
        rtsp_enabled=rtsp_enabled,
        rtsp_url=rtsp_url,
        hls_enabled=hls_enabled,
        webrtc_enabled=webrtc_enabled,
        browser_playable=browser_playable,
        protocol=protocol,
        webrtc_address=webrtc_addr if webrtc_enabled else None,
        webrtc_whep_url=whep_url,
        hls_url=hls_url,
        stream_active=stream_active,
        mediamtx_reachable=mediamtx_reachable,
        config_path="video-ingestion/mediamtx.yml",
        reason=reason,
    )


def _pct(part: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round((part * 100.0) / float(total), 2)


class AnalyticsService:
    """Service layer coordinating analytics queries, percentages, and health checks."""

    def __init__(
        self,
        repository: AnalyticsRepository | None = None,
        *,
        pool: ConnectionPool | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.pool = pool
        self.repository = repository or AnalyticsRepository(pool=pool)
        self.settings = settings or get_settings()

    def get_app_health(self) -> HealthStatusData:
        """Return lightweight application liveness status without blocking on RTSP probes."""
        stream_status = inspect_mediamtx_playback(self.settings.rtsp_url, probe_live=False)
        return HealthStatusData(
            status="ok",
            service=self.settings.app_name,
            version=self.settings.app_version,
            environment=self.settings.environment,
            phase=self.settings.environment_phase,
            camera_id=self.settings.camera_id,
            openvino_device=self.settings.openvino_device,
            database_configured=self.settings.is_database_configured,
            rtsp_url=self.settings.rtsp_url,
            stream_playback=stream_status,
        )

    def get_stream_health(self) -> StreamHealthData:
        """Probe MediaMTX, RTSP publisher activity, WebRTC WHEP signaling, and CV pipeline state."""
        playback = inspect_mediamtx_playback(self.settings.rtsp_url, probe_live=True)
        parsed = urlparse(self.settings.rtsp_url)
        host = parsed.hostname or "127.0.0.1"
        rtsp_port = parsed.port or 8554
        webrtc_port = _extract_port(playback.webrtc_address, 8889)
        whep_tcp_reachable, whep_ready, whep_status, whep_detail = (
            _probe_webrtc_whep(playback.webrtc_whep_url)
            if playback.webrtc_enabled
            else (False, False, None, "WebRTC disabled in mediamtx.yml.")
        )
        mediamtx_online = bool(playback.mediamtx_reachable or whep_tcp_reachable)

        try:
            pipeline_info = self.repository.fetch_pipeline_runtime_status()
        except Exception as exc:
            pipeline_info = {
                "active_runs": 0,
                "status": "unknown",
                "latest_run_id": None,
                "latest_run_status": None,
                "latest_source_type": None,
                "latest_run_started_at": None,
                "detail": str(exc),
            }

        mediamtx_status = {
            "configured": playback.config_path is not None,
            "reachable": mediamtx_online,
            "status": "online" if mediamtx_online else "offline",
            "host": host,
            "rtsp_port": rtsp_port,
            "webrtc_port": webrtc_port if playback.webrtc_enabled else None,
            "config_path": playback.config_path,
        }
        rtsp_ingestion = {
            "enabled": playback.rtsp_enabled,
            "listening": playback.mediamtx_reachable,
            "stream_active": playback.stream_active,
            "status": (
                "streaming"
                if playback.stream_active
                else ("idle" if playback.mediamtx_reachable else "offline")
            ),
            "url": playback.rtsp_url,
        }
        webrtc_signaling = {
            "enabled": playback.webrtc_enabled,
            "protocol": "webrtc-whep" if playback.webrtc_enabled else None,
            "server_reachable": whep_tcp_reachable,
            "endpoint_ready": whep_ready,
            "available": bool(playback.stream_active and whep_ready),
            "status": (
                "ready"
                if (playback.stream_active and whep_ready)
                else (
                    "disabled"
                    if not playback.webrtc_enabled
                    else ("waiting_for_stream" if whep_ready else "offline")
                )
            ),
            "whep_url": playback.webrtc_whep_url,
            "http_status": whep_status,
            "reason": whep_detail,
        }
        browser_available = bool(
            (playback.stream_active and whep_ready) if playback.webrtc_enabled else playback.browser_playable
        )
        browser_playback = {
            "protocol": playback.protocol,
            "configured": bool(playback.webrtc_enabled or playback.hls_enabled),
            "server_reachable": whep_tcp_reachable,
            "available": browser_available,
            "status": (
                "available"
                if browser_available
                else (
                    "disabled"
                    if not (playback.webrtc_enabled or playback.hls_enabled)
                    else ("waiting_for_stream" if whep_ready else "unavailable")
                )
            ),
            "whep_url": playback.webrtc_whep_url,
            "hls_url": playback.hls_url,
            "reason": (
                None
                if browser_available
                else (
                    "MediaMTX server is not currently running on RTSP/WebRTC ports."
                    if not mediamtx_online
                    else (whep_detail if not whep_ready else playback.reason)
                )
            ),
        }

        return StreamHealthData(
            mediamtx=mediamtx_status,
            rtsp_ingestion=rtsp_ingestion,
            webrtc_signaling=webrtc_signaling,
            browser_playback=browser_playback,
            pipeline_processing=pipeline_info,
        )

    def get_database_health(self) -> tuple[bool, DatabaseHealthData, str | None]:
        """Run a real `SELECT 1` probe and return `(is_healthy, payload, error_detail)`."""
        raw = check_database_connection(pool=self.pool)
        connected = bool(raw.get("connected", False))
        data = DatabaseHealthData(
            status="healthy" if connected else "unhealthy",
            configured=bool(raw.get("configured", False)),
            connected=connected,
            latency_ms=raw.get("latency_ms"),
            database_name=raw.get("database_name"),
            username=raw.get("username"),
            server_version=raw.get("server_version"),
            pool_stats=raw.get("pool_stats"),
        )
        return connected, data, raw.get("detail")

    def get_summary(self, filters: AnalyticsFilterQuery) -> SummaryResponse:
        """Return aggregated crossing totals plus class, color, and direction breakdowns."""
        raw_summary = self.repository.fetch_summary_metrics(filters)
        total = int(raw_summary["total_crossings"])

        raw_classes = self.repository.fetch_vehicle_class_counts(filters)
        raw_colors = self.repository.fetch_vehicle_color_counts(filters)
        raw_dirs = self.repository.fetch_direction_counts(filters)

        by_class = [
            VehicleClassBreakdownItem(
                vehicle_class=r["vehicle_class"],
                count=int(r["count"]),
                percentage=_pct(int(r["count"]), total),
            )
            for r in raw_classes
        ]
        by_color = [
            VehicleColorBreakdownItem(
                vehicle_color=r["vehicle_color"],
                count=int(r["count"]),
                percentage=_pct(int(r["count"]), total),
            )
            for r in raw_colors
        ]
        dir_lookup = {r["direction"]: int(r["count"]) for r in raw_dirs}
        by_direction = [
            DirectionBreakdownItem(
                direction=direction_enum,
                count=dir_lookup.get(direction_enum.value, 0),
                percentage=_pct(dir_lookup.get(direction_enum.value, 0), total),
            )
            for direction_enum in (DirectionType.A_TO_B, DirectionType.B_TO_A)
        ]

        return SummaryResponse(
            summary=SummaryMetrics(**raw_summary),
            by_vehicle_class=by_class,
            by_vehicle_color=by_color,
            by_direction=by_direction,
            filters=filters.serialized_filters(),
        )

    def get_vehicle_classes(
        self, filters: AnalyticsFilterQuery
    ) -> VehicleClassBreakdownResponse:
        """Return crossing counts grouped by vehicle class."""
        rows = self.repository.fetch_vehicle_class_counts(filters)
        total = sum(int(r["count"]) for r in rows)
        items = [
            VehicleClassBreakdownItem(
                vehicle_class=r["vehicle_class"],
                count=int(r["count"]),
                percentage=_pct(int(r["count"]), total),
            )
            for r in rows
        ]
        return VehicleClassBreakdownResponse(
            total_crossings=total,
            items=items,
            filters=filters.serialized_filters(),
        )

    def get_vehicle_colors(
        self, filters: AnalyticsFilterQuery
    ) -> VehicleColorBreakdownResponse:
        """Return crossing counts grouped by vehicle color preserving `Unknown`."""
        rows = self.repository.fetch_vehicle_color_counts(filters)
        total = sum(int(r["count"]) for r in rows)
        unknown_count = sum(
            int(r["count"]) for r in rows if r["vehicle_color"].lower() == "unknown"
        )
        items = [
            VehicleColorBreakdownItem(
                vehicle_color=r["vehicle_color"],
                count=int(r["count"]),
                percentage=_pct(int(r["count"]), total),
            )
            for r in rows
        ]
        return VehicleColorBreakdownResponse(
            total_crossings=total,
            unknown_count=unknown_count,
            items=items,
            filters=filters.serialized_filters(),
        )

    def get_directions(self, filters: AnalyticsFilterQuery) -> DirectionBreakdownResponse:
        """Return bidirectional (`A_TO_B`, `B_TO_A`) crossing distribution."""
        rows = self.repository.fetch_direction_counts(filters)
        lookup = {r["direction"]: int(r["count"]) for r in rows}
        a_to_b = lookup.get(DirectionType.A_TO_B.value, 0)
        b_to_a = lookup.get(DirectionType.B_TO_A.value, 0)
        total = a_to_b + b_to_a
        items = [
            DirectionBreakdownItem(
                direction=direction_enum,
                count=lookup.get(direction_enum.value, 0),
                percentage=_pct(lookup.get(direction_enum.value, 0), total),
            )
            for direction_enum in (DirectionType.A_TO_B, DirectionType.B_TO_A)
        ]
        return DirectionBreakdownResponse(
            total_crossings=total,
            a_to_b_count=a_to_b,
            b_to_a_count=b_to_a,
            items=items,
            filters=filters.serialized_filters(),
        )

    def get_timeline(
        self,
        filters: AnalyticsFilterQuery,
        *,
        interval: TimelineInterval,
    ) -> TimelineResponse:
        """Return UTC chronological crossing buckets for minute/hour/day intervals."""
        rows = self.repository.fetch_timeline_buckets(filters, interval=interval)
        buckets = [TimelineBucketItem(**row) for row in rows]
        total = sum(bucket.total_crossings for bucket in buckets)
        return TimelineResponse(
            interval=interval,
            total_crossings=total,
            buckets=buckets,
            filters=filters.serialized_filters(),
        )

    def get_recent_events(
        self,
        filters: AnalyticsFilterQuery,
        *,
        limit: int,
        offset: int,
    ) -> RecentEventsResponse:
        """Return paginated crossing events ordered chronologically (newest first)."""
        rows, total = self.repository.fetch_recent_events(
            filters, limit=limit, offset=offset
        )
        items = [VehicleCrossingEventItem(**row) for row in rows]
        return RecentEventsResponse(
            items=items,
            pagination=PaginationMeta(
                total=total,
                limit=limit,
                offset=offset,
                returned=len(items),
                has_more=(offset + len(items)) < total,
            ),
            filters=filters.serialized_filters(),
        )

    def get_event_by_uuid(self, event_uuid: UUID) -> VehicleCrossingEventItem | None:
        """Return a single persisted crossing event by UUID, or `None` if missing."""
        row = self.repository.fetch_event_by_uuid(event_uuid)
        if row is None:
            return None
        return VehicleCrossingEventItem(**row)

    def get_pipeline_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        camera_id: str | None = None,
        status: str | None = None,
        source_type: str | None = None,
    ) -> PipelineRunsResponse:
        """Return paginated pipeline execution sessions ordered newest-first."""
        rows, total = self.repository.fetch_pipeline_runs(
            limit=limit,
            offset=offset,
            camera_id=camera_id,
            status=status,
            source_type=source_type,
        )
        items = [PipelineRunItem(**row) for row in rows]
        return PipelineRunsResponse(
            items=items,
            pagination=PaginationMeta(
                total=total,
                limit=limit,
                offset=offset,
                returned=len(items),
                has_more=(offset + len(items)) < total,
            ),
            filters={
                "camera_id": camera_id,
                "status": status,
                "source_type": source_type,
            },
        )

    def get_pipeline_run_by_id(self, run_id: int) -> PipelineRunItem | None:
        """Return a single persisted pipeline run row by surrogate ID."""
        row = self.repository.fetch_pipeline_run_by_id(run_id)
        if row is None:
            return None
        return PipelineRunItem(**row)
