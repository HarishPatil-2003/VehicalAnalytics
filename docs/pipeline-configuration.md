# Pipeline Configuration (Phases 1–7)

## Environment Variables

All runtime parameters are defined in `.env` (copied from `.env.example`, never committed to git):

| Variable | Purpose | Default / Example |
|---|---|---|
| `DB_HOST` | PostgreSQL server host | `127.0.0.1` |
| `DB_PORT` | PostgreSQL TCP port | `5432` |
| `DB_NAME` | Target PostgreSQL database name | `vehicle_analytics` |
| `DB_USER` | PostgreSQL application username | `vehicle_admin` |
| `DB_PASSWORD` | PostgreSQL user password (kept local in `.env`) | Unset in template |
| `DB_MIN_CONNECTIONS` | Minimum connections in shared `psycopg_pool` | `1` |
| `DB_MAX_CONNECTIONS` | Maximum connections in shared `psycopg_pool` | `5` |
| `DB_CONNECT_TIMEOUT` | Connection & pool acquire timeout (seconds) | `5` |
| `DB_STATEMENT_TIMEOUT_MS` | Per-session PostgreSQL query timeout (ms) | `5000` |
| `DB_RETRY_ATTEMPTS` | Transient DB persistence retry count | `3` |
| `ENABLE_DB_PERSISTENCE` | Enable PostgreSQL crossing persistence in CV pipeline | `true` |
| `DATABASE_URL` | Optional full DB URL override (e.g. SQLite unit tests) | Unset in template |
| `CAMERA_ID` | Camera stream identifier persisted per run & crossing | `camera-001` |
| `ENVIRONMENT` | Runtime mode (`development` \| `production`; rejects `*` CORS in prod) | `development` |
| `LOG_LEVEL` | Application logging threshold | `INFO` |
| `API_HOST` | Uvicorn bind address | `127.0.0.1` |
| `API_PORT` | Uvicorn port | `8000` |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins | `http://127.0.0.1:5173,http://localhost:5173` |
| `RTSP_URL` | MediaMTX RTSP stream URL | `rtsp://127.0.0.1:8554/traffic` |
| `OPENVINO_DEVICE` | Target OpenVINO execution device (`CPU` baseline) | `CPU` |
| `MODEL_PATH` | Directory containing detection models | `models/detection/` |

## RTSP Configuration (`video-ingestion/mediamtx.yml`)

- RTSP listener: port `8554` (`tcp`, `udp`).
- Configured stream path: `traffic` (`source: publisher`).
- Unused protocols (`rtmp`, `hls`, `webrtc`, `srt`) are disabled in Phase 1.

## OpenVINO Device Policy

- `OPENVINO_DEVICE` defaults to `CPU`.
- `GPU` or `NPU` execution must only be enabled after `tests/test_openvino.py` confirms the device is genuinely listed by `openvino.Core().available_devices` and passes inference verification in later phases.
