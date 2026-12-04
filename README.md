# Vehicle Analytics

Real-Time Vehicle Detection, Tracking, Classification and Traffic Monitoring System

---

## 1. Project Title

**Vehicle Analytics – Real-Time Vehicle Detection, Tracking, Classification and Traffic Monitoring System**

---

## 2. Project Overview

Vehicle Analytics is a modular computer vision and web analytics application designed to ingest live RTSP video streams, detect vehicles, classify vehicle colors, track individual vehicles across frames, count boundary crossings, persist traffic events in PostgreSQL, and present analytics in a React dashboard.

All eight implementation phases (**Phases 1–8**) are implemented and verified: MediaMTX + FFmpeg RTSP ingestion, YOLO26s OpenVINO detection, SORT tracking, line-crossing counting, YOLO11n body-part segmentation + masked MobileNetV3-Large color classification, PostgreSQL 19.0 async event persistence (`pipeline_runs`, `vehicle_crossing_events`), the FastAPI REST API (`/api/v1/*`), and the React + Vite operational dashboard (`frontend/`).

> **Architecture Compliance Note:** Because this Windows 11 system uses an Intel Core Ultra 7 255U with Intel graphics/NPU and has no NVIDIA GPU, inference runs on **Intel OpenVINO (`CPU` baseline)** and tracking uses assignment-approved **SORT** rather than NVIDIA DeepStream / CUDA / TensorRT / NvDCF.

---

## 3. Problem Statement

Manual traffic monitoring is labor-intensive, error-prone, and lacks structured historical metrics such as directional vehicle counts and color distributions. At the same time, many real-time video analytics pipelines assume dedicated NVIDIA discrete GPUs running CUDA, TensorRT, and DeepStream, which cannot run on standard Intel ultra-mobile business laptops without discrete NVIDIA hardware. This project establishes an Intel OpenVINO-based local architecture tailored for Windows 11 systems with Intel Core Ultra processors and integrated graphics/NPU hardware.

---

## 4. Project Objectives

- Initialize an isolated, reproducible Python and Node.js development environment verified for Intel Core Ultra 7 255U hardware on Windows 11.
- Avoid NVIDIA-only dependencies (CUDA, TensorRT, DeepStream, `onnxruntime-gpu`) in favor of Intel OpenVINO (CPU baseline) and ONNX Runtime CPU execution.
- Establish clean separation of concerns across video ingestion, computer vision, backend API, PostgreSQL persistence, frontend UI, documentation, and tests.
- Provide reproducible environment verification tests (`pytest`) before beginning pipeline implementation.

---

## 5. Proposed Features

| Feature | Implementation Status | Notes |
|---|---|---|
| Isolated Python `.venv` & Dependency Pinning | **Phase 1 Complete & Verified** | Python 3.12.10, CPU PyTorch, OpenVINO, ONNX Runtime, OpenCV, Ultralytics, FastAPI, Psycopg 3 + Pool |
| OpenVINO Device Detection & Smoke Check | **Phase 1 Complete & Verified** | Verified `CPU`, `GPU`, and `NPU` detection (`CPU` baseline enabled) |
| FastAPI REST API Service | **Phase 7 Complete & Verified** | Bootstrap (`/`, `/health`) + `/api/v1/*` analytics, events, runs, and live `SELECT 1` DB health |
| React + Vite Frontend Workspace | **Phase 8 Complete & Verified** | Dark/light themed 8-route control-room dashboard with Recharts & route-split lazy chunks |
| MediaMTX + FFmpeg + GStreamer RTSP Pipeline | **Phase 2 Complete & Live-Verified** | MediaMTX `1.22.0`, FFmpeg `9.0.2`, OpenCV `5.1.0.95`, and GStreamer `1.28.9` verified live on `rtsp://127.0.0.1:8554/traffic` (`768x432`) |
| Vehicle Detection (Ultralytics YOLO26s + OpenVINO) | **Phase 3 Complete & Verified** | `YOLO26s` exported to FP32 OpenVINO IR (`models/detection/openvino/`); local MP4 & live RTSP detection verified on `CPU` |
| Multi-Object Tracking (SORT) | **Phase 4 Complete & Verified** | Kalman + IoU + Hungarian SORT tracker (`computer-vision/tracking/`); class-consistent persistent IDs verified on MP4 & RTSP |
| Vehicle Color Classification | **Phase 5 Complete & Verified** | Genuine `carparts-seg` YOLO11n-seg OpenVINO body-part segmentation + masked `MobileNetV3-Large` OpenVINO classifier + track EMA aggregation (`computer-vision/classification/`) |
| Boundary Line-Crossing Counter | **Phase 4 Complete & Verified** | Hysteresis-guarded virtual line counter (`computer-vision/counting/line_counter.py`) preventing duplicate counts |
| PostgreSQL 19.0 Schema & Async Event Persistence | **Phase 6 Complete & Verified** | Shared `psycopg_pool.ConnectionPool`, `pipeline_runs` & `vehicle_crossing_events` (`event_uuid`, `camera_id`), idempotent upsert + async bounded writer (`database/schema.sql`, `backend/services/crossing_persistence.py`) |
| Backend Analytics REST API (FastAPI) | **Phase 7 Complete & Verified** | Layered `/api/v1/*` analytics, recent/detail events, DB health (`SELECT 1`), UTC timeline aggregation, Swagger `/docs` & `/redoc`, plus `/api/v1/runs` |
| Real-Time React Traffic Dashboard | **Phase 8 Complete & Verified** | React 19 + Vite 8 + Recharts + Axios control-room dashboard (`frontend/`), 8 routed views, dark/light persistent themes, 15s visibility-aware polling, live DB parity |

---

## 6. System Architecture

### OpenVINO Architecture vs. NVIDIA DeepStream

| Aspect | NVIDIA DeepStream Approach (Not Used) | Intel OpenVINO Approach (Used Here) |
|---|---|---|
| Target Hardware | NVIDIA dGPU / Jetson | Intel Core Ultra 7 255U (CPU baseline; iGPU/NPU gated on verification) |
| Inference Runtime | TensorRT + CUDA + `onnxruntime-gpu` | Intel OpenVINO (`CPU` baseline) + ONNX Runtime (`CPUExecutionProvider`) |
| Video Pipeline | DeepStream GStreamer plugins (`nvinfer`, `nvtracker`) | MediaMTX + FFmpeg + GStreamer / OpenCV + Python CV pipeline |
| Host OS Support | Primarily Linux / WSL2 + NVIDIA Driver | Native Windows 11 |

### Active End-to-End Data Flow (Phases 1–8 Implemented)

```text
Video Source -> FFmpeg -> MediaMTX RTSP Server (rtsp://127.0.0.1:8554/traffic)
  -> OpenCV CAP_FFMPEG Capture (GStreamer verified independently)
  -> Ultralytics YOLO26s (Intel OpenVINO CPU)
  -> SORT Tracker (Kalman + IoU + Hungarian) -> LineCounter (A_TO_B / B_TO_A)
  -> YOLO11n Body-Part Segmentation + Masked MobileNetV3-Large Color + TrackColorAggregator
  -> Async Bounded Queue -> Shared psycopg_pool -> PostgreSQL 19.0 (`pipeline_runs`, `vehicle_crossing_events`)
  -> FastAPI REST API (`/api/v1/*`) -> React + Vite Dashboard (Axios + Recharts + 15s Polling)
```

See [docs/architecture.md](docs/architecture.md) for architectural notes.

---

## 7. Technology Stack

### Computer Vision (Installed in `.venv`)

- **Python `3.12.10` (64-bit):** Runtime environment (note: project specification listed Python 3.11; verified Python 3.12.10 is installed on the host and compatible with all selected libraries).
- **Intel OpenVINO (`openvino==2026.5.0`):** Primary local inference engine for Intel CPU (baseline) and verified Intel accelerators.
- **Ultralytics (`ultralytics==8.4.226`):** Model framework supporting YOLO26s export and inference (backed by CPU-only `torch==2.15.0+cpu` and `torchvision==0.29.2+cpu`).
- **OpenCV (`opencv-python==5.1.0.95`):** Frame capture, image preprocessing, body-part masking, and video overlay rendering.
- **ONNX Runtime (`onnxruntime==1.32.0`):** Cross-platform ONNX inference using `CPUExecutionProvider` (no `onnxruntime-gpu`).
- **SORT Tracking (`computer-vision/tracking/`) + SciPy (`scipy==1.18.1`):** Constant-velocity Kalman filter, pairwise IoU matching, and Hungarian assignment (`linear_sum_assignment`) enforcing vehicle class consistency.
- **Line-Crossing Analytics (`computer-vision/counting/line_counter.py`):** Hysteresis-guarded directional counting (`A_TO_B`, `B_TO_A`) with per-track duplicate prevention.

### Video Processing

- **FFmpeg (`9.0.2-full_build-www.gyan.dev`):** Installed on host; publishes MP4 video over RTSP/TCP using `libx264` (`ultrafast`).
- **MediaMTX (`1.22.0`):** Installed via WinGet (`bluenviron.mediamtx`); serves as the standalone RTSP broker configured via `video-ingestion/mediamtx.yml`.
- **GStreamer (`1.28.9` MSVC `x86_64`):** Installed via WinGet (`gstreamerproject.gstreamer`); verified plugins (`rtspsrc`, `rtph264depay`, `h264parse`, `avdec_h264`, `videoconvert`, `autovideosink`, `fakesink`) for independent RTSP stream testing.

### Backend & Database

- **FastAPI (`0.165.0`) & Uvicorn (`0.55.0`):** REST API server serving `/api/v1/*` analytics, crossing events, runs, and health endpoints.
- **Pydantic (`2.14.4`):** Request/response validation and settings models.
- **SQLAlchemy (`2.1.9`), `psycopg[binary]` (`3.3.9`) & `psycopg-pool` (`3.3.3`):** Single shared PostgreSQL v3 connection pool (`psycopg_pool.ConnectionPool`) plus SQLAlchemy ORM support for unit tests.
- **python-dotenv (`1.2.4`), python-multipart (`0.0.34`), websockets (`17.4`):** Environment loading, multipart support, and ASGI transport dependencies.
- **pytest (`9.2.0`) & httpx (`0.29.0`):** Verification tests and FastAPI `TestClient`.
- **PostgreSQL (`19.0`):** Installed locally on host at `C:\Program Files\PostgreSQL\19`.

### Frontend (Installed in `frontend/`)

- **React (`19.3.1`) & React DOM (`19.3.1`):** UI library.
- **Vite (`8.4.1`) & `@vitejs/plugin-react` (`6.3.1`):** Fast frontend dev server and production bundler with route-level & vendor chunk splitting.
- **React Router DOM (`7.18.7`):** Client-side routing across all 8 dashboard views.
- **Axios (`1.22.0`):** Centralized HTTP API client consuming `/api/v1/*`.
- **Recharts (`3.11.3`):** Traffic timeline, class, body-color, and directional charts.
- **Lucide React (`1.86.0`):** UI icon set.

---

## 8. Hardware Requirements

### Verified Development Machine

- **Laptop:** Samsung Galaxy Book 5 AI Metal
- **Processor:** Intel(R) Core(TM) Ultra 7 255U
- **RAM:** 16 GB
- **Integrated Accelerators:** Intel(R) Graphics (iGPU), Intel(R) AI Boost (NPU)
- **Discrete NVIDIA GPU:** None detected (CUDA / TensorRT / DeepStream excluded)
- **Operating System:** Windows 11 (PowerShell `7.6.10`)
- **Disk Note:** Keep at least 5–10 GB free for Python virtual environment packages, Node dependencies, model exports, and video test fixtures.

---

## 9. Software Requirements

| Tool | Required Role | Verified Host Status |
|---|---|---|
| Python 3.11+ (64-bit) | Computer vision & backend runtime | **Installed:** `3.12.10` (`pip 26.2.1` global, `26.3` in `.venv`) |
| Node.js + npm | Frontend build & dev server | **Installed:** Node `v25.1.0`, npm `11.21.3` (non-LTS Current release) |
| Git | Version control | **Installed:** `2.52.0.windows.1` |
| PostgreSQL | Analytics persistence | **Installed:** `19.0` (`C:\Program Files\PostgreSQL\19\bin`, not on PATH, service `postgresql-x64-19` active on `127.0.0.1:5432`) |
| FFmpeg | Video stream publishing | **Installed:** `9.0.2-full_build-www.gyan.dev` (via WinGet) |
| MediaMTX | RTSP server | **Installed:** `v1.22.0` (`bluenviron.mediamtx` via WinGet, on User `PATH`) |
| GStreamer | Video decoding/processing | **Installed:** `1.28.9` MSVC `x86_64` (`C:\Users\haris\AppData\Local\Programs\gstreamer\1.0\msvc_x86_64\bin`, not added to `PATH`) |

---

## 10. Project Folder Structure

Directories and essential Phase 1 configuration/bootstrap files created in `Vehicle-Analytics/`:

```text
Vehicle-Analytics/
├── README.md
├── .gitignore
├── .env.example
├── docker-compose.yml
├── requirements.txt
│
├── docs/
│   ├── architecture.md
│   ├── installation.md
│   ├── interview-preparation.md
│   ├── phase5-segmentation-review.md
│   ├── pipeline-configuration.md
│   ├── technical-decisions.md
│   ├── working-notes.md
│   └── screenshots/
│
├── models/
│   ├── README.md
│   ├── detection/
│   │   └── openvino/        # Exported YOLO26s OpenVINO IR (.xml/.bin gitignored)
│   ├── segmentation/
│   │   └── openvino/        # Exported carparts-seg YOLO11n-seg OpenVINO IR (.xml/.bin gitignored)
│   └── classification/
│       └── openvino/        # Exported masked MobileNetV3-Large OpenVINO IR (.xml/.bin gitignored)
│
├── video-ingestion/
│   ├── mediamtx.yml
│   ├── ffmpeg_stream.py
│   ├── rtsp_receiver.py
│   └── stream_manager.py
│
├── videos/                  # Local MP4 inputs and videos/output/ (gitignored)
│
├── computer-vision/
│   ├── __init__.py
│   ├── config.py
│   ├── pipeline.py
│   ├── classification/
│   │   ├── __init__.py
│   │   ├── body_segmenter.py
│   │   ├── color_aggregator.py
│   │   ├── color_classifier.py
│   │   ├── color_preprocessing.py
│   │   └── debug_artifacts.py
│   ├── counting/
│   │   ├── __init__.py
│   │   └── line_counter.py
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── detector.py
│   │   └── preprocessing.py
│   ├── tracking/
│   │   ├── __init__.py
│   │   ├── association.py
│   │   ├── kalman_filter.py
│   │   └── sort_tracker.py
│   └── visualization/
│       ├── __init__.py
│       └── draw_detections.py
│
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── database.py
│   ├── requirements.txt
│   ├── api/
│   ├── models/
│   └── services/
│
├── database/
├── scripts/
│   ├── train_masked_color_classifier.py
│   └── evaluate_phase5.py
│
├── frontend/
│   ├── package.json
│   ├── package-lock.json
│   ├── index.html
│   ├── vite.config.js
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── components/
│       ├── pages/
│       ├── services/
│       └── styles/
│           └── index.css
│
└── tests/
    ├── README.md
    ├── conftest.py
    ├── test_color_classification.py
    ├── test_detection.py
    ├── test_environment.py
    ├── test_openvino.py
    ├── test_tracking_and_counting.py
    └── test_video_ingestion.py
```

> **Note:** Directory structure above reflects the complete Phases 1–8 full-stack implementation across ingestion, OpenVINO inference, SORT tracking, segmentation/color classification, PostgreSQL persistence, FastAPI REST API, and React + Vite dashboard.

---

## 11. Development Environment Setup

Run all setup commands from `Vehicle-Analytics/`:

```powershell
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
Copy-Item .env.example .env
```

Edit `.env` to add your local PostgreSQL connection string before enabling database features.

---

## 12. Python Installation

Verified global installation on the machine:

```powershell
python --version
# Python 3.12.10 (64-bit)
```

If setting up from scratch on Windows, install 64-bit Python 3.11 or 3.12 from <https://www.python.org/downloads/windows/> or via WinGet (`winget install Python.Python.3.11` or `Python.Python.3.12`). Ensure **Add python.exe to PATH** is checked.

---

## 13. Virtual Environment Setup

Create and activate the isolated `.venv` inside `Vehicle-Analytics/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

---

## 14. Python Dependencies

Install CPU-only PyTorch wheels first so pip does not download ~2.5 GB NVIDIA CUDA PyTorch wheels, then install the pinned dependencies:

```powershell
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt
```

### Purpose of Major Python Dependencies

- `openvino`: Intel inference runtime executing models on `CPU` (and verified `GPU`/`NPU`).
- `ultralytics`: YOLO26s training/export/inference wrapper (note: pulls `nvidia-ml-py` as an upstream metadata dependency, which is a pure-Python telemetry wrapper and not CUDA/TensorRT).
- `torch` / `torchvision` (`+cpu`): CPU-only tensor runtime required by `ultralytics`.
- `onnxruntime`: CPU ONNX inference engine (`CPUExecutionProvider`).
- `opencv-python`: Frame I/O, color-space conversion, and bounding box annotation.
- `fastapi` / `uvicorn` / `websockets` / `python-multipart`: Backend HTTP and WebSocket API layer.
- `pydantic`: Typed settings and schema validation.
- `sqlalchemy` / `psycopg[binary]` / `psycopg-pool`: Shared PostgreSQL connection pool (`psycopg_pool.ConnectionPool`), v3 driver, and SQLAlchemy ORM test support.
- `python-dotenv`: Loads `.env` configuration variables.
- `pytest` / `httpx`: Verification tests and FastAPI `TestClient`.

---

## 15. Node.js and npm Setup

Verified host versions:

```powershell
node --version
# v25.1.0
npm --version
# 11.21.3
```

For fresh machines, Node.js LTS (<https://nodejs.org/>) is recommended. Verified that Vite `8.4.1` and React `19.3.1` run cleanly on the installed Node `v25.1.0`.

---

## 16. React Environment Setup

Install frontend packages and start the Vite development server:

```powershell
cd frontend
npm install
npm run dev
```

Verified dev server URL: `http://127.0.0.1:5173/`

### Purpose of Frontend Dependencies

- `react` & `react-dom`: Component-based UI framework.
- `react-router-dom`: Client-side navigation across all 8 dashboard routes (with `React.lazy` route splitting).
- `axios`: Centralized REST API communication with FastAPI (`/api/v1/*`).
- `recharts`: Traffic volume timeline, vehicle class, body-color, and directional split charts.
- `lucide-react`: Crisp technical icons across navigation, KPI cards, and telemetry status indicators.
- `vite` & `@vitejs/plugin-react`: Development server (`/api` proxy) and production chunk-split bundler.

---

## 17. PostgreSQL Installation and Configuration

### Verified Host Findings

- **Installed Location:** `C:\Program Files\PostgreSQL\19\bin` (server binaries `postgres.exe`, `pg_ctl.exe`; `psql.exe` client is not bundled in this minimal host install).
- **Service Name:** `postgresql-x64-19` (`Start = 2`, Automatic) listening on `127.0.0.1:5432`.
- **Authenticated Verification:** Verified via `psycopg` & [scripts/init_db.py](scripts/init_db.py) against database `vehicle_analytics` as user `vehicle_admin` (`PostgreSQL 19.0 on x86_64-windows`).

### Configuration Steps

1. Ensure database `vehicle_analytics` and user `vehicle_admin` exist on your local PostgreSQL 19.0 instance.
2. Copy `.env.example` to `.env` and populate your local PostgreSQL settings (`DB_PASSWORD` kept strictly local and gitignored):
   ```env
   DB_HOST=127.0.0.1
   DB_PORT=5432
   DB_NAME=vehicle_analytics
   DB_USER=vehicle_admin
   DB_PASSWORD=<your_local_password>
   DB_MIN_CONNECTIONS=1
   DB_MAX_CONNECTIONS=5
   CAMERA_ID=camera-001
   ```
3. Apply the schema idempotently without external `psql` tools:
   ```powershell
   python .\scripts\init_db.py
   ```

---

## 18. MediaMTX Installation

**Status:** **Installed** (`mediamtx v1.22.0` via WinGet package `bluenviron.mediamtx`, stored under `%LOCALAPPDATA%\Microsoft\WinGet\Packages\bluenviron.mediamtx_Microsoft.Winget.Source_8wekyb3d8bbwe`).

### Official Windows Installation & Lifecycle

1. Install via WinGet or download the Windows `amd64` ZIP from <https://github.com/bluenviron/mediamtx/releases>:
   ```powershell
   winget install -e --id bluenviron.mediamtx
   ```
2. Verify version:
   ```powershell
   mediamtx --version
   # v1.22.0
   ```
3. Start MediaMTX manually with the project configuration (compatible with `v1.22.0` schema):
   ```powershell
   cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
   mediamtx .\video-ingestion\mediamtx.yml
   ```
4. Stop MediaMTX gracefully by pressing `Ctrl+C` in its terminal window (or let `video-ingestion\stream_manager.py` manage startup and graceful termination).

---

## 19. FFmpeg Installation

**Status:** **Installed** (`ffmpeg version 9.0.2-full_build-www.gyan.dev` via WinGet package `Gyan.FFmpeg.Shared`).

Verify installation:

```powershell
ffmpeg -version
```

If setting up on another Windows machine, install via WinGet (`winget install -e --id Gyan.FFmpeg.Shared`) or from the official builds referenced on <https://ffmpeg.org/download.html>.

---

## 20. GStreamer Installation

**Status:** **Installed** (`GStreamer 1.28.9` MSVC `x86_64` via WinGet package `gstreamerproject.gstreamer`).

- **Observed Install Path on Host:** `C:\Users\haris\AppData\Local\Programs\gstreamer\1.0\msvc_x86_64\bin`
- **PATH Note:** The WinGet installer did not automatically add GStreamer to `PATH`. Either prepend it in the current PowerShell session or add it permanently to User `PATH`:

```powershell
$env:PATH = "$env:LOCALAPPDATA\Programs\gstreamer\1.0\msvc_x86_64\bin;$env:PATH"
gst-launch-1.0 --version
gst-inspect-1.0 --version
```

### Verified Plugins (`gst-inspect-1.0`)

- Found: `rtspsrc`, `rtph264depay`, `h264parse`, `avdec_h264`, `openh264dec`, `d3d11h264dec`, `videoconvert`, `autovideosink`, `d3d11videosink`, `fakesink`, `appsink`.
- Missing (not required): `mfh264dec` (`avdec_h264` and `d3d11h264dec` are available).

### Official Windows Installation (Reference for New Machines)

1. Install via WinGet (`winget install -e --id gstreamerproject.gstreamer`) or download the official **Windows MSVC 64-bit (`x86_64`) Runtime** installer from <https://gstreamer.freedesktop.org/download/>.
2. Add the installed `...\gstreamer\1.0\msvc_x86_64\bin` directory to Windows `PATH`.

---

## 21. OpenVINO Installation

OpenVINO Runtime is installed via PyPI inside `.venv`:

```powershell
pip install openvino
# Installed version: openvino==2026.5.0
```

No NVIDIA CUDA Toolkit, TensorRT, or DeepStream SDK is installed or required.

---

## 22. OpenVINO Device Verification

Run the included OpenVINO verification script or pytest suite:

```powershell
.\.venv\Scripts\Activate.ps1
python .\tests\test_openvino.py
```

### Observed Output on Development Hardware

```text
Available OpenVINO devices:
- CPU: Intel(R) Core(TM) Ultra 7 255U [verified]
- GPU: Intel(R) Graphics (iGPU) [verified]
- NPU: Intel(R) AI Boost [verified]
```

> **Note:** Although `CPU`, `GPU`, and `NPU` all passed a minimal opset13 tensor-addition compilation test in Phase 1, `OPENVINO_DEVICE` remains configured to `CPU` by default. Full YOLO26s OpenVINO IR export compatibility on `GPU` and `NPU` will be benchmarked and verified separately before enabling accelerator offload.

---

## 23. Environment Variables

Defined in `.env.example` (copy to `.env` for local runs):

- **Crossing Persistence (`DB_HOST`, etc.):**
- `DB_HOST` / `DB_PORT` / `DB_NAME` / `DB_USER` / `DB_PASSWORD` — Discrete PostgreSQL connection settings loaded from `.env` (fallback `DATABASE_URL` optional).
- `DB_MIN_CONNECTIONS` / `DB_MAX_CONNECTIONS` / `DB_STATEMENT_TIMEOUT_MS` — Shared `psycopg_pool` size and query timeout configuration.
- `CAMERA_ID` / `ENVIRONMENT` / `LOG_LEVEL` — Camera identifier, environment mode (`development`|`production`), and log threshold.
- `API_HOST` — Backend bind host (default `127.0.0.1`).
- `API_PORT` — Backend listen port (default `8000`).
- `CORS_ORIGINS` — Comma-separated allowed frontend URLs.
- `RTSP_HOST` — MediaMTX host (default `127.0.0.1`).
- `RTSP_PORT` — MediaMTX RTSP port (default `8554`).
- `RTSP_PATH` — Stream path name (default `traffic`).
- `RTSP_URL` — Full RTSP stream endpoint (default `rtsp://127.0.0.1:8554/traffic`).
- `MEDIAMTX_CONFIG` — Path to MediaMTX configuration (`video-ingestion/mediamtx.yml`).
- `VIDEO_INPUT` — Input MP4 file path (`videos/traffic.mp4`).
- `FFMPEG_PRESET` — Software `libx264` preset (`ultrafast`).
- `OPENVINO_DEVICE` — Inference device (`CPU` initially).
- `OPENVINO_TELEMETRY_OPTOUT` — Set to `1` to prevent OpenVINO telemetry filesystem writes.
- `OPENVINO_MODEL_DIR` / `MODEL_PATH` — Directory containing exported OpenVINO IR (`models/detection/openvino/`).
- `MODEL_WEIGHTS_PATH` — Original `.pt` weights path kept separate on `D:` (`D:/vehicle-analytics-cache/weights/yolo26s.pt`).
- `CONFIDENCE_THRESHOLD` — Detection confidence threshold (default `0.25`).
- `IOU_THRESHOLD` — NMS IoU threshold (default `0.45`).
- `OUTPUT_VIDEO_PATH` — Annotated detection-only video output path (`videos/output/traffic_detected.mp4`).
- `TRACKED_OUTPUT_VIDEO_PATH` — Annotated tracked & counted output path (`videos/output/traffic_tracked_counted.mp4`).
- `SORT_MAX_AGE` — Maximum frames a lost track persists without a matched detection (default `15`).
- `SORT_MIN_HITS` — Minimum matched detections before a track becomes confirmed (default `3`).
- `SORT_IOU_THRESHOLD` — Minimum IoU required by Hungarian matching (default `0.30`).
- `TRAJECTORY_HISTORY_LENGTH` — Number of recent track center points retained for trajectory rendering (default `30`).
- `COUNTING_LINE_ID` — Identifier for the configured virtual counting line (default `line-1`).
- `COUNTING_LINE_START` — Start point `x,y` of the virtual line (default `0,216`).
- `COUNTING_LINE_END` — End point `x,y` of the virtual line (default `768,216`).
- `CROSSING_HYSTERESIS` — Dead-band margin in pixels around the line to suppress jitter (default `8.0`).

---

## 24. Current Development Status

**Phase 5 (Vehicle Body-Part Segmentation & Masked Color Classification) — Complete & Verified:**

- Phases 1–4 verified and preserved (MediaMTX + FFmpeg RTSP, `YOLO26s` OpenVINO detection, `SORT` tracking, and hysteresis-guarded `LineCounter`).
- Implemented genuine body-part segmentation (`OpenVINOBodyPartSegmenter`), mask quality gating (`Unknown` on invalid/empty/insufficient masks), strict painted-body masking (`MaskingContractError` on unmasked inputs), separate OpenVINO `MobileNetV3-Large` color classifier, SORT `track_id` temporal EMA aggregation (`TrackColorAggregator`), and 7-part visual debug artifact generation (`debug_artifacts.py`).
- Ground-truth `carparts-seg` evaluation: Body IoU `0.8349` / F1 `0.9100` (`val`, `401` imgs) and Body IoU `0.8402` / F1 `0.9132` (`test`, `276` imgs). Masked test split (`276` imgs): `83.33%` top-1 accuracy / `0.7867` Macro-F1 (`84.15%` confidence-gated accuracy at `96.01%` coverage, `0 / 25` excluded-pixel invariance failures).
- Verified Mode A (`videos/traffic.mp4`, `377` frames, `4` confirmed tracks, `4` crossings, `avg_infer=139.78 ms`, `avg_color=35.16 ms`, saved `videos/output/traffic_color_annotated.mp4` + `6` debug bundles in `artifacts/phase5_debug/`) and Mode B (`rtsp://127.0.0.1:8554/traffic`, `120` frames, `2` confirmed tracks, `2` crossings).
- Full pytest suite: **39 passed** unit + local model integration tests (`-m "not integration"`) and **4 passed** live RTSP integration tests (`REQUIRE_LIVE_RTSP=1 -m integration`).
- **Phase 6 (PostgreSQL 19.0 Persistence) & Phase 7 (FastAPI REST API) & Phase 8 (React + Vite Dashboard) — Complete & Verified:**
  - Single shared `psycopg_pool.ConnectionPool` (`1..5` connections), idempotent `database/schema.sql` (`pipeline_runs`, `vehicle_crossing_events`), async bounded-queue crossing persistence, `/api/v1/*` analytics & runs API, and 8-page Dark/Light responsive React dashboard.

### Exact Commands to Start Backend & Frontend

**Backend:**
```powershell
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\Activate.ps1
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Frontend:**
```powershell
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics\frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## 25. Completed Implementation Phases

1. **Phase 1 (Completed):** Project initialization, environment inspection, dependency configuration, OpenVINO device check, and bootstrap verification.
2. **Phase 2 (Completed):** Video ingestion pipeline (MediaMTX + FFmpeg publishing + OpenCV/GStreamer RTSP receivers).
3. **Phase 3 (Completed):** Vehicle detection with Ultralytics YOLO26s exported to OpenVINO IR (`CPU` baseline verified; `GPU`/`NPU` smoke-tested).
4. **Phase 4 (Completed):** SORT multi-object tracking and hysteresis-guarded boundary line-crossing vehicle counting.
5. **Phase 5 (Completed):** Genuine vehicle body-part segmentation, strict painted-body masking, OpenVINO color classification, `Unknown` quality validation, track-level temporal aggregation, and visual debug review.
6. **Phase 6 (Completed):** PostgreSQL 19.0 schema (`database/schema.sql`), shared `psycopg_pool`, and asynchronous bounded-queue persistence (`pipeline_runs`, `vehicle_crossing_events`).
7. **Phase 7 (Completed):** FastAPI backend REST API (`/api/v1/health*`, `/api/v1/analytics/*`, `/api/v1/events/*`, `/api/v1/runs*`) with Swagger `/docs` & `/redoc`.
8. **Phase 8 (Completed):** React 19 + Vite 8 control-room dashboard (`frontend/`) with 8 routes, dark/light persisted themes, Recharts analytics, visibility-aware 15s polling, and route/vendor chunk splitting.

---

## 26. Known Hardware Limitations

- **No Discrete NVIDIA GPU:** CUDA, TensorRT, and NVIDIA DeepStream are unsupported on this laptop.
- **CPU Inference Baseline:** Real-time FPS on Intel Core Ultra 7 255U CPU depends on input resolution, frame rate, and OpenVINO IR quantization; no FPS benchmarks are claimed in Phase 1.
- **Integrated GPU / NPU Caution:** While OpenVINO `GPU` and `NPU` enumerated and executed a minimal smoke graph, dynamic shapes or specific YOLO operators can behave differently on iGPU/NPU and must be explicitly tested before production use.
- **System Drive Space (`C:`):** Free space on `C:` dropped to ~`2.90 GB` after installing `.venv`, `node_modules`, MediaMTX, and GStreamer (`1.28.9`); store large MP4 video datasets on `D:` (`112.20 GB` free) where practical.

---

## 27. Troubleshooting

- **`psql` not recognized in PowerShell:** PostgreSQL `19.0` is installed at `C:\Program Files\PostgreSQL\19\bin` but not on `PATH`. Either add that directory to `PATH` or call `& "C:\Program Files\PostgreSQL\19\bin\psql.exe"`.
- **Database health check shows `database_configured: false`:** Copy `.env.example` to `.env` and set `DATABASE_URL`.
- **PowerShell script execution blocked when activating `.venv`:** Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` in PowerShell.
- **Accidental CUDA PyTorch download:** Always install `torch` and `torchvision` with `--index-url https://download.pytorch.org/whl/cpu` before installing `ultralytics`.
- **`gst-launch-1.0` not recognized in PowerShell:** Prepend `$env:LOCALAPPDATA\Programs\gstreamer\1.0\msvc_x86_64\bin` to `PATH` before invoking GStreamer commands.
- **RTSP connection refused / port 8554 already occupied:** Confirm MediaMTX is running (`mediamtx .\video-ingestion\mediamtx.yml`) or stop the conflicting process bound to `:8554`.
- **Input MP4 missing error:** Place an MP4 file at `videos\traffic.mp4` or pass `--input <path>` to `ffmpeg_stream.py` / `stream_manager.py`.
- **OpenVINO telemetry `PermissionError` in restricted shells:** Ensure `OPENVINO_TELEMETRY_OPTOUT=1` is set (automatically set by `computer-vision/config.py`).
- **Missing OpenVINO model `.xml`/`.bin`:** Regenerate the exported FP32 OpenVINO model following [models/README.md](models/README.md).
- **`python -m computer_vision.pipeline` fails (`No module named`):** The project directory uses a hyphen (`computer-vision/`), so execute `python .\computer-vision\pipeline.py` instead.

---

## 28. Future Enhancements

- OpenVINO `GPU` (`Intel Graphics`) and `NPU` (`Intel AI Boost`) benchmarking and FP16/INT8 optimization after CPU baseline stabilization.
- Multi-camera / multi-stream RTSP orchestration via MediaMTX.
- Vehicle type classification (sedan, SUV, truck, bus, motorcycle) and speed/dwell-time analytics.
- Exportable CSV/JSON traffic reports and automated alert rules.

---

## 29. Phase 2: RTSP Video Ingestion Subsystem

### Publisher vs. RTSP Server vs. Receiver

| Role | Component | Responsibility |
|---|---|---|
| **Video Publisher** | `video-ingestion/ffmpeg_stream.py` | Reads a local MP4 file, encodes video to H.264 (`libx264`, `-preset ultrafast`, `-tune zerolatency`, `-pix_fmt yuv420p`), paces frames (`-re`), loops (`-stream_loop -1`), and pushes to RTSP over TCP. |
| **RTSP Server (Broker)** | `mediamtx` (`video-ingestion/mediamtx.yml`) | Listens on `rtsp://127.0.0.1:8554`, exposes stream path `/traffic`, accepts incoming publisher packets, and fans out streams over RTSP TCP/UDP to clients. |
| **Video Receiver (Primary)** | `video-ingestion/rtsp_receiver.py` | Connects via OpenCV `VideoCapture(..., cv2.CAP_FFMPEG)` with `rtsp_transport;tcp`, overlays dimensions and processing FPS, handles disconnects with exponential backoff, and closes on `Q`/`ESC`. |
| **Stream Orchestrator** | `video-ingestion/stream_manager.py` | Launches MediaMTX + FFmpeg as owned subprocesses, prevents port conflicts and duplicate publishers, verifies incoming frames, and shuts down cleanly on Ctrl+C or failure. |

### Exact PowerShell Execution Commands

**Option A — Coordinated Startup via Stream Manager:**
```powershell
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\Activate.ps1
python .\video-ingestion\stream_manager.py --input .\videos\traffic.mp4
```

**Option B — Manual Three-Terminal Workflow:**
```powershell
# Terminal 1: Start MediaMTX RTSP Broker
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
mediamtx .\video-ingestion\mediamtx.yml

# Terminal 2: Publish MP4 via FFmpeg
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\Activate.ps1
python .\video-ingestion\ffmpeg_stream.py --input .\videos\traffic.mp4

# Terminal 3: Receive and Display via OpenCV (press Q or ESC to quit)
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\Activate.ps1
python .\video-ingestion\rtsp_receiver.py
```

**GStreamer Independent Receiver Test (requires active stream on `rtsp://127.0.0.1:8554/traffic`):**
```powershell
$env:PATH = "$env:LOCALAPPDATA\Programs\gstreamer\1.0\msvc_x86_64\bin;$env:PATH"
gst-launch-1.0 rtspsrc location=rtsp://127.0.0.1:8554/traffic protocols=tcp latency=0 ! rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! autovideosink sync=false
```

### Phase 2 Verification Tests

Run unit tests (no active RTSP server required):
```powershell
.\.venv\Scripts\Activate.ps1
pytest -v -s -m "not integration"
```

Run live RTSP integration test (requires MediaMTX + active FFmpeg stream):
```powershell
$env:REQUIRE_LIVE_RTSP = "1"
pytest -v -s -m integration .\tests\test_video_ingestion.py
```

**Observed Results:**
- Unit tests (`pytest -v -s -m "not integration"`): **13 passed** (`5` Phase 1 environment/OpenVINO checks + `8` Phase 2 video ingestion unit tests).
- Live RTSP integration test (`REQUIRE_LIVE_RTSP=1 pytest -v -s -m integration tests/test_video_ingestion.py`): **1 passed** (`19.96s`, decoded `10` live frames at `768x432`).
- OpenCV live continuity check: decoded `40` continuous frames at `768x432`, measured `12.53 fps` (matching `traffic.mp4` source rate `12.5 fps`).
- GStreamer `1.28.9` live RTSP test (`gst-launch-1.0 -e rtspsrc ... ! fakesink num-buffers=30`): exited `0` after receiving `EOS` in `2.348s`.
- Disconnect & reconnection test: stopped `FFmpegPublisher` mid-stream, confirmed `RTSPReceiver` detected consecutive read failures (`1/8`..`8/8`), entered bounded reconnect cycle `1/5`, reconnected on attempt `2/5` after restarting FFmpeg, and decoded `60` total frames cleanly before `StreamManager.stop()` terminated owned processes.

### Sample Video Attribution (`videos/traffic.mp4`)

- **Source:** `https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4`
- **Repository:** <https://github.com/intel-iot-devkit/sample-videos>
- **License:** Creative Commons Attribution 4.0 International (**CC-BY-4.0**) — <https://creativecommons.org/licenses/by/4.0/>
- **Download Date:** `2026-12-03` (see [videos/README.md](videos/README.md))

Additional documentation:
- [docs/working-notes.md](docs/working-notes.md)
- [docs/technical-decisions.md](docs/technical-decisions.md)
- [docs/interview-preparation.md](docs/interview-preparation.md)

---

## 30. Phase 3: YOLO Vehicle Detection with Intel OpenVINO

### Architecture & Pipeline Flow

- **Configuration (`computer-vision/config.py`):** Centralizes model paths (`models/detection/openvino/yolo26s.xml`), `D:` weights location, OpenVINO device (`CPU` baseline), thresholds (`0.25` confidence, `0.45` NMS IoU), COCO vehicle filter (`Car`, `Motorcycle`, `Bus`, `Truck`), RTSP URL, and output video path.
- **Preprocessing (`computer-vision/detection/preprocessing.py`):** Aspect-ratio-preserving letterbox resize to `640x640` (`(114, 114, 114)` padding), BGR→RGB conversion, NCHW `float32` normalization `[0.0, 1.0]`, and coordinate un-letterboxing clamped to original frame bounds.
- **Detector (`computer-vision/detection/detector.py`):** Compiles OpenVINO IR directly via `openvino.Core()`, parses `metadata.yaml` for verified class IDs, picks each anchor's highest-scoring class before filtering to `{Car, Motorcycle, Bus, Truck}`, runs per-class OpenCV NMS, validates coordinates, and returns structured `Detection` + `DetectionResult` objects.
- **Visualization (`computer-vision/visualization/draw_detections.py`):** Draws bounding boxes, `Category | XX.X%` labels, resolution/FPS/inference HUD, and saves annotated MP4 videos (`videos/output/traffic_detected.mp4`, `mpeg4` codec) while refusing to overwrite input files.
- **Pipeline (`computer-vision/pipeline.py`):** Supports Mode A (local MP4) and Mode B (live RTSP reusing `video-ingestion/rtsp_receiver.py` TCP/reconnection utilities).

> **Note:** OpenVINO is our Intel-compatible local inference engine—not NVIDIA DeepStream/CUDA/TensorRT.

### Model Download & OpenVINO Export

See [models/README.md](models/README.md) for the exact `D:\vehicle-analytics-cache` download and FP32 OpenVINO export commands.

### Execution Commands (PowerShell)

*(Note: because the folder is named `computer-vision/` with a hyphen, run `python .\computer-vision\pipeline.py` directly rather than `python -m computer_vision.pipeline`.)*

**Mode A — Local Video Detection (saving annotated MP4):**
```powershell
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\Activate.ps1
python .\computer-vision\pipeline.py --source .\videos\traffic.mp4 --save
```

**Mode B — Live RTSP Detection (Startup & Shutdown Order):**
1. Start the Phase 2 stream manager in Terminal 1:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python .\video-ingestion\stream_manager.py --input .\videos\traffic.mp4
   ```
2. Confirm `Verified RTSP stream rtsp://127.0.0.1:8554/traffic` appears in the stream manager logs.
3. Start detection in Terminal 2:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python .\computer-vision\pipeline.py --source rtsp://127.0.0.1:8554/traffic
   ```
4. Press `Q` or `ESC` (or `Ctrl+C`) to stop the detection pipeline cleanly.
5. Press `Ctrl+C` in Terminal 1 to stop `stream_manager.py` gracefully.

**Annotated Output Location:** `videos/output/traffic_detected.mp4` (gitignored).

### Measured Phase 3 Results (CPU Baseline)

| Metric | Mode A (`videos/traffic.mp4`) | Mode B (`rtsp://127.0.0.1:8554/traffic`, 150 frames) |
|---|---|---|
| Model | `YOLO26s` (FP32 OpenVINO IR) | `YOLO26s` (FP32 OpenVINO IR) |
| Inference device | `CPU` (`Intel Core Ultra 7 255U`) | `CPU` (`Intel Core Ultra 7 255U`) |
| Input resolution | `768x432` (`12.50 fps` source) | `768x432` (`12.50 fps` live stream) |
| Total frames processed | `377` | `150` |
| Frames with detections | `111` | `51` |
| Car detections (frame-level) | `148` | `87` |
| Motorcycle detections | `0` | `0` |
| Bus detections | `0` | `0` |
| Truck detections | `0` | `0` |
| Average inference time | `104.8 ms` | `96.6 ms` |
| Average processing FPS | `8.80 fps` | `5.20 fps` (includes initial RTSP startup) |
| Annotated video output | **PASS** (`2,683,549` bytes, `mpeg4`, decodable) | Not saved (`output=None`) |

> **Important Note:** Frame-level detection counts (`148` / `87`) are **not** unique vehicle counts—ByteTrack tracking and boundary line-crossing deduplication are not implemented yet. Also, `CPU` processing (`8.80 fps`) is slower than the `12.50 fps` source rate. Runtime probes also verified OpenVINO `GPU` (`17.6 ms` avg inference) and `NPU` (`20.0 ms` avg inference) on sampled frames.

### Current Limitations (Phase 3)

- No multi-object tracking (same vehicle is counted once per frame in summary counts).
- No vehicle color classification or boundary line-crossing logic yet.
- CPU sequential inference (`~96–105 ms/frame`) trails `12.5 fps` real-time pacing; GPU/NPU acceleration can be selected via `--device GPU` or `--device NPU` after explicit validation.
- No ground-truth dataset annotations exist on `traffic.mp4`, so precision/recall accuracy metrics are not claimed.

---

## 31. Phase 4: SORT Multi-Object Tracking & Line-Crossing Vehicle Counting

### Why SORT Was Selected

The Elansol Technologies assignment specifies **NvDCF or SORT** for tracking. Because this development system uses Intel Core Ultra 7 255U + Intel OpenVINO instead of NVIDIA DeepStream/CUDA, **SORT (Simple Online and Realtime Tracking)** is implemented here (`computer-vision/tracking/`). SORT is explicitly **not** NvDCF and OpenVINO is **not** NVIDIA DeepStream.

### How SORT Tracking Differs from YOLO Detection

- **YOLO26s Detection:** Processes each frame independently and outputs raw per-frame bounding boxes (`148` frame-level `Car` detections across `111` detected frames in `videos/traffic.mp4`) with no identity across frames.
- **SORT Tracking (`SORTTracker`):** Connects detections across consecutive frames into persistent `Track` identities (`4` confirmed vehicle tracks in `videos/traffic.mp4`) using:
  1. **Kalman Filtering (`kalman_filter.py`):** 7-state constant-velocity model `[u, v, s, r, du, dv, ds]` predicting next frame position and smoothing jitter.
  2. **IoU & Class-Consistent Hungarian Assignment (`association.py`):** Computes pairwise IoU between detections and predicted tracks, forbids cross-class matching (`Car` vs `Truck`), and solves optimal assignment via `scipy.optimize.linear_sum_assignment` gated by `SORT_IOU_THRESHOLD`.
  3. **Track Lifecycle (`sort_tracker.py`):** New unmatched detections create tentative tracks (`hits = 1`); tracks become confirmed once `hits >= SORT_MIN_HITS` (`3`), bridge short detection gaps up to `SORT_MAX_AGE` (`15`) via Kalman prediction, and are deleted when `time_since_update > SORT_MAX_AGE`.

### Line-Crossing Analytics & Duplicate-Count Prevention

- `LineCounter` (`computer-vision/counting/line_counter.py`) evaluates **confirmed tracks only** against a directed line segment `COUNTING_LINE_START -> COUNTING_LINE_END` (`(0, 216) -> (768, 216)`).
- Signed perpendicular distance with `CROSSING_HYSTERESIS` (`8.0 px`) prevents bounding-box jitter right on the line from triggering false crossings.
- Genuine side transitions (`A -> B` = `A_TO_B`, `B -> A` = `B_TO_A`) intersected against the finite segment emit one `CrossingEvent` (`event_id`, `track_id`, `vehicle_class`, `direction`, `timestamp`, `line_id`, `crossing_position`).
- Per-track `has_crossed` state guarantees a track never counts twice on the same line even if it pauses or reverses.

### Execution Commands (PowerShell)

**Mode A — Local Video Tracking & Counting (saves `videos/output/traffic_tracked_counted.mp4`):**
```powershell
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\Activate.ps1
python .\computer-vision\pipeline.py --source .\videos\traffic.mp4 --save
```

**Mode B — Live RTSP Tracking & Counting:**
```powershell
# Terminal 1: Start MediaMTX + FFmpeg stream manager
.\.venv\Scripts\Activate.ps1
python .\video-ingestion\stream_manager.py --input .\videos\traffic.mp4

# Terminal 2: Run YOLO26s/OpenVINO + SORT + LineCounter on live RTSP
.\.venv\Scripts\Activate.ps1
python .\computer-vision\pipeline.py --source rtsp://127.0.0.1:8554/traffic
```

*(Pass `--no-tracking` to run Phase 3 detection-only mode saving to `videos/output/traffic_detected.mp4`.)*

### Measured Phase 4 Results (`CPU` Baseline)

| Metric | Mode A (`videos/traffic.mp4`) | Mode B (`rtsp://127.0.0.1:8554/traffic`, 240 frames) |
|---|---|---|
| Detection model | `YOLO26s` (FP32 OpenVINO IR) | `YOLO26s` (FP32 OpenVINO IR) |
| Tracker & counting | `SORT` (`max_age=15, min_hits=3, iou=0.30`) + `LineCounter` (`(0,216)->(768,216)`) | Same |
| Frame-level detections | `148` (`111` frames) | `110` (`74` frames) |
| Confirmed unique `track_id`s | `4` | `3` |
| Unique crossing events | `4` | `3` |
| Directional totals | `A_TO_B = 2`, `B_TO_A = 2` | `A_TO_B = 2`, `B_TO_A = 1` |
| Avg detection inference time | `93.2 ms` | `89.5 ms` |
| Avg SORT + counting time | `0.12 ms` | `0.12 ms` |
| Avg total processing FPS | `9.67 fps` | `6.67 fps` (includes RTSP startup) |
| Annotated output video | **PASS** (`videos/output/traffic_tracked_counted.mp4`, `3,553,334` bytes, `mpeg4`, `377` frames) | Not saved (`output=None`) |

### Known SORT Limitations

- Relies purely on constant-velocity Kalman motion and bounding-box IoU overlap (no deep appearance Re-ID embeddings).
- Extended full occlusion (> `SORT_MAX_AGE` frames or intersecting trajectories) can still cause **ID switches**; ID-switch counts are not reported because `videos/traffic.mp4` has no ground-truth track identity annotations.

---

## 32. Phase 5: Vehicle Body-Part Segmentation & Masked Color Classification

### End-to-End Architecture

Phase 5 preserves every Phase 2–4 capability (`MediaMTX -> FFmpeg -> OpenCV -> YOLO26s OpenVINO -> SORT -> LineCounter`) and adds a genuine two-stage OpenVINO color recognition sub-pipeline under `computer-vision/classification/`:

1. **Vehicle Crop Extraction (`body_segmenter.py`):** Extracts clamped BGR crops per updated SORT track (`time_since_update == 0`), preserving `track_id`.
2. **Genuine Body-Part Segmentation (`OpenVINOBodyPartSegmenter`):** Runs exported FP32 `carparts-seg` YOLO11n-seg OpenVINO IR (`models/segmentation/openvino/carparts_yolo11n_seg.xml`, `11.3 MB` `.bin` + `357 KB` `.xml`). Classifies pixels into **13 painted-body classes** (`hood`, `front_bumper`, `back_bumper`, `trunk`, `tailgate`, doors, mirrors) vs **9 excluded classes** (`front_glass`, `back_glass`, `wheel`, lights), subtracting `exclusion_mask` and **explicitly ignoring** the whole-car `object` silhouette class.
3. **Segmentation Quality Gate (`evaluate_mask_quality`):** Validates crop size (`>= 32 px`), non-empty mask, painted-body pixels (`>= 250 px`), crop coverage (`>= 4.0%`), and part confidence (`>= 0.20`). Invalid masks skip classifier execution and return `"Unknown"`.
4. **Strict Masked Body Construction (`color_preprocessing.py`):** Copies ONLY `painted_body_mask == True` pixels onto a zeroed `(0, 0, 0)` canvas, crops tightly around valid body pixels, letterbox-resizes to `160x160`, and verifies `(masked_crop_bgr[~painted_body_mask] == 0)` via `verify_masked_input_invariant()` (`MaskingContractError` on unmasked inputs).
5. **Trained Segmented-Body Color Classifier (`OpenVINOVehicleColorClassifier`):** Runs `MobileNetV3-Large` (`models/classification/openvino/vehicle_color_classifier.xml`, `16.8 MB` `.bin` + `190 KB` `.xml`) trained strictly on masked painted-body cutouts across 11 colors (`Black, Blue, Brown, Green, Grey, Orange, Pink, Purple, Red, White, Yellow`) with a confidence threshold (`0.35` -> `"Unknown"`).
6. **Track-Level Temporal Aggregation (`TrackColorAggregator`):** Applies per-`track_id` Exponential Moving Average (`ema_alpha=0.40`) over valid color distributions without allowing `"Unknown"` frames to pollute stabilized vehicle labels.

### Datasets, Model Provenance & Licensing

| Artifact / Dataset | Architecture / Role | Source | License |
|---|---|---|---|
| `carparts_yolo11n_seg.*` | 23-class body-part instance segmenter (`640x640` FP32 OpenVINO IR) | [`Majorburn/yolov11-carparts-seg`](https://huggingface.co/Majorburn/yolov11-carparts-seg) | `AGPL-3.0` |
| `carparts-seg` dataset | GT polygon labels (`3,156 train / 401 val / 276 test`) | Ultralytics `carparts-seg.yaml` | `AGPL-3.0` |
| `vehicle_color_classifier.*` | Masked painted-body CNN (`MobileNetV3-Large`, `160x160` FP32 OpenVINO IR) | Trained via `scripts/train_masked_color_classifier.py` (ImageNet-1K pretraining) | Project code `MIT` / OpenVINO Apache-2.0 |
| Color training/test dataset | 1,820 carparts-segmented painted body cutouts (`1,273 / 271 / 276`) | [`WandererGuy/vehicle-color-classification-dataset`](https://huggingface.co/datasets/WandererGuy/vehicle-color-classification-dataset) | Unspecified upstream (research/evaluation use) |
| External negative sanity set | 77 uniform color swatches (`empty_body_mask` `77/77`) | [`shrenik-jain/vehicle-color-recognition`](https://github.com/shrenik-jain/vehicle-color-recognition) | `MIT` |

> **Licensing Note:** Both `carparts-seg` dataset and `Majorburn/yolov11-carparts-seg` weights carry **AGPL-3.0**. Keep attribution and AGPL-3.0 compliance in mind for network/commercial distribution.

### Measured Reproducible Evaluation & Pipeline Results (`CPU` Baseline)

- **Body-Part Segmentation (`carparts-seg`, `scripts/evaluate_phase5.py`):**
  - `val` (`401` images): Painted-Body IoU = **0.8349**, Precision = **0.8621**, Recall = **0.9635**, F1 = **0.9100**, Excluded-Part IoU = **0.8187**, mean OpenVINO CPU inference = `71.34 ms`.
  - `test` (`276` images): Painted-Body IoU = **0.8402**, Precision = **0.8697**, Recall = **0.9612**, F1 = **0.9132**, Excluded-Part IoU = **0.8133**, mean OpenVINO CPU inference = `77.70 ms`.
- **Masked Color Classification (`276` held-out unseen test split):**
  - Top-1 Accuracy = **83.33%**, Macro-F1 = **0.7867** (`Red` F1 `0.9167`, `White` F1 `0.8966`, `Green` F1 `0.8889`, `Blue` F1 `0.8679`).
  - Confidence-Gated (`>= 0.35`): Coverage = **96.01%**, Accepted Accuracy = **84.15%**, OpenVINO CPU latency = `6.153 ms / crop`, Excluded-pixel invariance failures = **0 / 25**.
- **Full End-to-End Video & Live RTSP Verification (`CPU`):**
  - **Mode A (`videos/traffic.mp4`, 377 frames):** `4` confirmed tracks, `4` crossings (`A_TO_B=2`, `B_TO_A=2`), `87` valid / `61` `Unknown` color observations, avg inference `139.78 ms`, SORT `0.20 ms`, body seg + color `35.16 ms`, `5.36 fps`; tracks: `#1 White (0.7819)`, `#2 Blue (0.3922)`, `#3 Red (0.9418)`, `#4 White (0.7992)`, `#5 Unknown (0.0)`, `#6 White (0.6695)`. Output saved to `videos/output/traffic_color_annotated.mp4` (`4,355,338` bytes, `mpeg4`, `768x432`, `377` frames).
  - **Mode B (`rtsp://127.0.0.1:8554/traffic`, 120 frames):** `2` confirmed tracks, `2` crossings (`A_TO_B=1`, `B_TO_A=1`), avg inference `105.7 ms`, SORT `0.17 ms`, color `52.5 ms`, `3.74 fps`; tracks: `#1 White (0.4386)`, `#2 Red (0.9496)`, `#3 Unknown (0.0)`.
- **Automated Tests:** `39 passed` (`pytest -v -m "not integration"`, covering unit + invariance + model integration) and `4 passed` (`REQUIRE_LIVE_RTSP=1 pytest -v -m integration`).

### Execution & Reproduction Commands (PowerShell)

```powershell
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\Activate.ps1

# 1. Run full Phase 5 pipeline on local MP4 with debug artifacts (saves videos/output/traffic_color_annotated.mp4)
python .\computer-vision\pipeline.py --source .\videos\traffic.mp4 --save --debug-samples 6 --no-display

# 2. Run reproducible segmentation & masked-color evaluation suite
python .\scripts\evaluate_phase5.py

# 3. Run unit + local model integration tests (39 tests)
pytest -v -m "not integration" .\tests

# 4. Run live RTSP verification (with MediaMTX + FFmpeg stream active)
$env:REQUIRE_LIVE_RTSP="1"
pytest -v -m integration .\tests
```

See [docs/phase5-segmentation-review.md](docs/phase5-segmentation-review.md) for visual debug sample bundles (`01_original_crop.png` through `07_metadata.json`) and honest failure/limitation analysis.

---

## 33. Phase 6 & Phase 7: PostgreSQL 19.0 Integration & Backend REST API

### End-to-End Integrated Flow

```text
MediaMTX RTSP / Local MP4
  -> OpenCV VideoCapture
  -> YOLO26s (OpenVINO CPU)
  -> SORT Multi-Object Tracker (Kalman Filter + IoU + Hungarian)
  -> YOLO11n Body-Part Segmentation + Masked MobileNetV3-Large + TrackColorAggregator
  -> LineCounter (Unique Crossing Events + Direction A_TO_B / B_TO_A)
  -> CrossingPersistenceManager (Bounded Async Queue + Retries + Idempotent Upsert)
  -> Shared psycopg_pool.ConnectionPool (1..5 connections, PostgreSQL 19.0)
  -> FastAPI REST API (/api/v1/health*, /api/v1/analytics/*, /api/v1/events/*)
```

### Database Schema (`database/schema.sql`)

- **`pipeline_runs`:** Tracks each MP4 or RTSP pipeline execution session (`id`, `run_uuid`, `camera_id`, `source_type`, `source_uri`, `model_name`, `segmentation_model`, `color_model`, `device`, `line_id`, virtual line coordinates, `status`, frame/track/crossing totals, `started_at`, `ended_at`).
- **`vehicle_crossing_events`:** Stores deduplicated vehicle crossing events (`id`, `event_uuid` `UUID NOT NULL UNIQUE`, `run_id` FK `CASCADE`, `camera_id`, `local_event_id`, `track_id`, `line_id`, `vehicle_class`, `detection_confidence`, `vehicle_color` preserving `'Unknown'`, `color_confidence`, `color_sample_count`, `direction` `'A_TO_B'|'B_TO_A'`, `crossing_x`, `crossing_y`, `frame_index`, UTC `event_timestamp`, `created_at`, `updated_at`), with idempotent unique constraint `uq_crossing_run_line_track (run_id, line_id, track_id)`.

### Backend REST API Endpoints (`backend/`)

- Bootstrap compatibility routes preserved: `GET /` and `GET /health`.
- Interactive OpenAPI documentation: `GET /docs`, `GET /redoc`, `GET /openapi.json`.
- Versioned `/api/v1` endpoints returning structured `{"success": true/false, ...}` envelopes:
  - `GET /api/v1/health` — FastAPI application liveness & non-secret config status
  - `GET /api/v1/health/database` — Live PostgreSQL `SELECT 1` probe, latency ms, server version, and shared pool stats (HTTP `503` when unreachable)
  - `GET /api/v1/analytics/summary` — Totals, scoped `distinct_run_tracks`, bidirectional counts, class/color splits
  - `GET /api/v1/analytics/vehicle-classes` — Class distribution & percentages
  - `GET /api/v1/analytics/vehicle-colors` — Color distribution preserving `Unknown`
  - `GET /api/v1/analytics/directions` — `A_TO_B` / `B_TO_A` directional counts & shares
  - `GET /api/v1/analytics/timeline` — UTC `date_trunc` aggregation (`interval=minute|hour|day`)
  - `GET /api/v1/events/recent` — Paginated chronological events (`limit`, `offset`, `event_timestamp DESC, id DESC`)
  - `GET /api/v1/events/{event_id}` — Single event lookup by `event_uuid` (`404` when absent)

### Environment Setup & Live Execution Commands (PowerShell)

1. Configure `.env` from `.env.example` with local PostgreSQL 19.0 settings (`DB_HOST=127.0.0.1`, `DB_PORT=5432`, `DB_NAME=vehicle_analytics`, `DB_USER=vehicle_admin`, `DB_PASSWORD=<secret>`). Never commit `.env`.
2. Initialize schema idempotently and run CV persistence + FastAPI backend:

```powershell
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\Activate.ps1

# 1. Apply PostgreSQL schema idempotently & verify connectivity
python .\scripts\init_db.py

# 2. Run full CV pipeline persisting crossings into PostgreSQL 19.0
python .\computer-vision\pipeline.py --source videos/traffic.mp4 --no-display --require-db

# 3. Start the FastAPI backend REST API server (http://127.0.0.1:8000/docs)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 4. Run full automated unit, model, and PostgreSQL integration suite
pytest -v -m "not integration" .\tests

# 5. Run live RTSP integration tests (with stream_manager.py active)
$env:REQUIRE_LIVE_RTSP="1"
pytest -v -m integration .\tests
```

---

## 34. Phase 8: React + Vite Vehicle Analytics Dashboard & Full-Stack Integration

### Frontend Architecture (`frontend/`)

- **Stack & Visual System:** React `19.3.1`, Vite `8.4.1`, React Router `7.18.7`, Axios `1.22.0`, Recharts `3.11.3`, Lucide React `1.86.0`, styled via a cohesive CSS custom-property neumorphic design system (`src/styles/tokens.css`, `global.css`, CSS Modules) featuring a white collapsible sidebar (`228px` ↔ `76px`), indigo active navigation pill (`#403DA8`), soft raised white cards (`#FFFFFF` over `#F5F6FA`), pastel metric icon wells, progressive `<details>` disclosures, and zero extra third-party UI or animation libraries.
- **Themes:** Luminous White / Indigo neumorphic mode (`data-theme="light"`, default) and Dark Carbon-Indigo counterpart (`data-theme="dark"`), persisted in `localStorage` (`va_theme`) with pre-paint root initialization in [index.html](frontend/index.html).
- **Live Browser WebRTC Video (`video-ingestion/mediamtx.yml` & `WebRtcStreamPlayer.jsx`):**
  - MediaMTX `v1.22.0` serves native **WebRTC WHEP** (`http://127.0.0.1:8889/traffic/whep`, UDP/TCP ICE `:8189`, `webrtcAdditionalHosts: ["127.0.0.1"]`) alongside OpenCV/GStreamer RTSP (`rtsp://127.0.0.1:8554/traffic`, `hls: false`).
  - `GET /api/v1/health/stream` probes MediaMTX reachability, active RTSP `DESCRIBE` stream presence, browser WebRTC WHEP readiness, and active PostgreSQL `pipeline_runs` independently so unavailable states never fabricate live status or `<video>` tags.
- **API & Smart Polling (`src/api/httpClient.js`, `src/api/analyticsApi.js`, `src/hooks/usePollingResource.js`):**
  - Configured via `VITE_API_BASE_URL` (default `http://127.0.0.1:8000`, template in `frontend/.env.example`) plus `/api` dev proxy in `frontend/vite.config.js`.
  - Default `15s` sequential polling prevents overlapping in-flight requests, pauses automatically when `document.hidden` is true, preserves previously loaded data on transient outages with explicit stale-data/HTTP `503 DATABASE_UNAVAILABLE` error banners, and supports user-configured intervals (`5s–60s` or Manual) in Settings.

### Implemented Dashboard Routes (`9` Pages)

1. **Overview (`/`):** Four compact pastel-icon neumorphic KPI cards (`Total Crossings` with real PostgreSQL timeline sparkline when `>= 2` buckets exist, `Distinct Vehicles (run_id, track_id)`, `Direction Split A->B/B->A`, `Pipeline Runs`), Timeline AreaChart (`minute`/`hour`/`day`), Crossing Direction Split, Vehicle Class BarChart, Painted-Body Color PieChart (preserving `Unknown`), and 6-row Recent Crossing Events table with Event Audit Modal.
2. **Live Monitoring (`/live`):** Visual centerpiece featuring the reusable browser-native **WebRtcStreamPlayer** (`RTCPeerConnection` WHEP `POST`/`DELETE` signaling, live resolution/codec/FPS/RTT telemetry, `video.currentTime` HUD readout, Mute, Reconnect, Fullscreen, and honest offline/unavailable fallback), five independent telemetry cards (`MediaMTX Server`, `RTSP Ingestion`, `WebRTC Signaling`, `Browser Playback`, `CV Pipeline`), collapsible stream diagnostics `<details>`, live detection stream rail, and latest pipeline run strip.
3. **Video Test Lab (`/test-lab`):** Finite multi-video upload & testing workspace featuring Video Library (built-in curated + safe non-overwriting H.264 MP4 uploads verified via FFprobe + OpenCV under `VIDEO_STORAGE_DIR`), `FiniteVideoPlayer` with `HH:MM:SS / HH:MM:SS` duration/seeking, speed/volume/fullscreen controls and toggleable per-frame `<canvas>` overlays (bounding boxes, class, confidence, SORT track IDs, trajectories, counting line, crossings, color), bounded single-worker `VideoAnalysisJobRunner` (`queued`/`running`/`completed`/`failed`/`cancelled`) with genuine progress/cancellation, Detection/Tracking/Crossing/Color run statistics, labelled JSON ground-truth accuracy evaluation (`Precision`, `Recall`, `F1`, `mAP@0.5`, `mAP@0.5:0.95`, `MOTA`, `IDF1`, `IDSW`, `Frag`, Color confusion matrix & `Unknown` rate, Crossing `TP/FP/FN/Direction Accuracy`, and explicit `"Accuracy not evaluated — ground-truth annotations unavailable."` notice when GT is absent), side-by-side Run Comparison, and sanitized CSV/JSON exports.
4. **Vehicle Analytics (`/analytics`):** Filterable class, painted-body color (`Unknown` share highlighted), and directional breakdowns.
5. **Crossing Events (`/events`):** Multi-filter ledger (`camera_id`, `line_id`, `vehicle_class`, `vehicle_color`, `direction`, `run_id`, `start_time`, `end_time`), server-backed pagination (`10/25/50/100`), deterministic `event_timestamp DESC, id DESC` sorting, and row-level Event Detail Audit Modal (`/api/v1/events/{event_uuid}`).
6. **Historical Analytics (`/history`):** `minute`/`hour`/`day` UTC `DATE_TRUNC` trends, quick presets (`1h`, `24h`, `7d`, `All`), client-validated time ranges, and UTC bucket ledger.
7. **Pipeline Runs (`/runs`):** Queries `GET /api/v1/runs` (`pipeline_runs` table) with scannable session rows, status filters (`completed`, `running`, `queued`, `cancelled`, `failed`), multi-run comparison (`GET /api/v1/runs/compare`), collapsible `<details>` model & virtual line provenance drawer, and direct links into `/events?run_id=...` and `/test-lab?run_id=...`.
8. **System Health (`/health`):** Six honest telemetry probes (FastAPI Service, PostgreSQL `19.0` `SELECT 1` latency + `psycopg_pool` stats, MediaMTX Server, RTSP Ingestion, WebRTC Signaling, OpenVINO & Pipeline) plus collapsible protocol diagnostics.
9. **Settings (`/settings`):** Persistent Dark/Light theme, polling cadence, hidden-tab pause toggle, UTC/Local timestamp display, default camera filter, API URL override + live Test Connection probe, and optional custom stream URL override.

### Full-Stack Startup & Frontend Verification Commands (PowerShell)

```powershell
# Quick one-command local stack launcher (MediaMTX + FFmpeg -> FastAPI -> Vite)
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
powershell -ExecutionPolicy Bypass -File .\scripts\start_local_stack.ps1

# Or start manually in 3 separate terminals:
# Terminal 1: Start MediaMTX RTSP + WebRTC broker and FFmpeg loop
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\python.exe .\video-ingestion\stream_manager.py --input videos/traffic.mp4

# Terminal 2: Start FastAPI backend on http://127.0.0.1:8000
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000

# Terminal 3: Start Vite frontend on http://127.0.0.1:5173
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics\frontend
npm run dev -- --host 127.0.0.1 --port 5173

# Run automated frontend unit & SSR route tests (`node --test`) + production build
npm test
npm run build
```

---

## 35. Final System Validation, Assignment Compliance & End-to-End Demo Guide

### Original Internship Assignment Compliance Statement

| Requirement | Status | Implementation & Technical Reasoning |
|---|---|---|
| MediaMTX + RTSP + Browser WebRTC | **Fulfilled** | MediaMTX `v1.22.0` + FFmpeg `9.0.2` streaming H.264/TCP on `rtsp://127.0.0.1:8554/traffic` and native WebRTC WHEP on `http://127.0.0.1:8889/traffic/whep` |
| NVIDIA DeepStream / GStreamer Runtime | **Partially Fulfilled (Architectural Deviation)** | GStreamer `1.28.9` MSVC runtime verified cleanly on RTSP; **NVIDIA DeepStream / TensorRT / CUDA cannot run** without discrete NVIDIA hardware on this Intel Core Ultra 7 255U / Windows 11 system. Replaced inference/pipeline execution honestly with **Intel OpenVINO (`2026.5.0`) + OpenCV Python** |
| Vehicle Detection (YOLO) | **Fulfilled** | Ultralytics `YOLO26s` exported to FP32 OpenVINO IR (`models/detection/openvino/`), filtering `Car`, `Motorcycle`, `Bus`, `Truck` |
| Vehicle Tracking (NvDCF or SORT) | **Fulfilled (SORT)** | Assignment-compliant **SORT** tracker implemented from first principles (`computer-vision/tracking/`: Kalman filter, IoU, class-consistent Hungarian assignment) |
| Secondary Body-Part Color Classification | **Fulfilled** | `OpenVINOBodyPartSegmenter` (`carparts_yolo11n_seg`) isolates 13 painted-body classes, masks/zeroes glass/wheels/lights (`MaskingContractError`), validates mask quality (`Unknown` gate), classifies via masked `MobileNetV3-Large`, and smooths per `track_id` (`TrackColorAggregator`) |
| Line-Crossing Analytics | **Fulfilled** | Hysteresis-guarded directed virtual line counter (`LineCounter`) generating deduplicated `A_TO_B` / `B_TO_A` crossing events |
| PostgreSQL Persistence | **Fulfilled** | PostgreSQL `19.0` (`vehicle_analytics`), single shared `psycopg_pool` (`1..5` connections), idempotent `pipeline_runs` + `vehicle_crossing_events`, async bounded-queue worker + shutdown flush |
| Backend REST API & Frontend Dashboard | **Fulfilled** | FastAPI `/api/v1/*` (including `/api/v1/health/stream`) + OpenAPI `/docs` + Midnight Circuit 8-page Dark/Light responsive React 19 + Vite 8 dashboard with live WebRTC playback |

> **Smallest Justified Next Action for Strict NVIDIA DeepStream Target:** If deploying to an NVIDIA Jetson / discrete CUDA host in production is required later, containerize a DeepStream 7.x Linux runtime reading the same `rtsp://...:8554/traffic` stream with `nvinfer` + `nvtracker` (`NvDCF`) and keep the exact PostgreSQL schema (`pipeline_runs`, `vehicle_crossing_events`), FastAPI backend, and React dashboard unchanged.

### Measured Verification Metrics

- **Backend, Model & RTSP/WHEP Regression Suites:** `50 passed` unit/mocked + OpenVINO + Video Test Lab unit tests (`133.33s`), `6 passed` real PostgreSQL `19.0` DB integration tests (`152.37s`, including multi-video upload, OpenVINO analysis, overlays, annotated MP4 streaming, comparison, ground-truth evaluation, CSV/JSON export, and safe cancellation), `5 passed` live RTSP & MediaMTX WHEP integration tests (`120.24s`) against active MediaMTX + FFmpeg (`61/61` total pytest cases passing cleanly).
- **Frontend Unit Tests & Production Build:** `8 passed` (`node --test`, `3.44s`), `vite v8.4.1` production build clean (`2.30s`).
- **Live Browser WebRTC & Chrome CDP Audit:** Verified `FFmpeg -> MediaMTX RTSP -> MediaMTX WHEP -> Chrome <video>` decoding `768×432` H.264 frames (`readyState=4`, advancing `video.currentTime` over 2.6s intervals), `/test-lab` H.264 MP4 upload & metadata probe, `00:00:12 / 00:00:30` finite timeline seek, toggleable `<canvas>` detection/SORT/color overlays, honest `"Accuracy not evaluated — ground-truth annotations unavailable."` guard without annotations, `/runs` side-by-side comparison, and `0` console errors, `0` uncaught exceptions, `0` HTTP `>= 400` responses.
- **Event Persistence Idempotency (`uq_crossing_run_line_track`):** Safe under current single-crossing `LineCounter` rules (`_crossed_track_ids` prevents repeated triggers per track within a run while `DO UPDATE` refines color samples). Future multi-crossing loop support would require keying uniqueness on `(run_id, line_id, local_event_id)` / `event_uuid`.

### End-to-End Demo Sequence (Live Walkthrough)

1. Verify PostgreSQL 19.0 schema & connectivity: `python .\scripts\init_db.py`
2. Start FastAPI backend (`uvicorn backend.main:app --host 127.0.0.1 --port 8000`) and inspect `/docs`, `/api/v1/health/database`, & `/api/v1/health/stream`.
3. Start Vite dashboard (`cd frontend && npm run dev -- --host 127.0.0.1 --port 5173`) and open `http://127.0.0.1:5173/`.
4. Start live MediaMTX RTSP + WebRTC feed (`python .\video-ingestion\stream_manager.py --input videos/traffic.mp4`), open `/live` to observe real-time browser WebRTC video playback alongside crossings, and optionally run `python .\computer-vision\pipeline.py --source videos/traffic.mp4 --no-display --require-db` to record fresh crossings into PostgreSQL.
5. Explore the Midnight Circuit 3D Overview cockpit (`/`), inspect Event Detail UUID modals (`/events`), verify Model Provenance `<details>` (`/runs`), inspect 6-subsystem probes (`/health`), and toggle Dark/Light themes in `/settings` or header.
