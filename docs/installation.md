# Installation & Reproduction Guide (Windows 11)

This guide covers full setup and reproduction for **Vehicle Analytics** (Phases 1–8) on Windows 11.

## 1. Python Environment

Create and activate the isolated virtual environment in the project root (`Vehicle-Analytics/`):

```powershell
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install CPU-only PyTorch wheels first (avoids ~2.5 GB CUDA downloads), then install pinned dependencies (`requirements.txt` includes `psycopg[binary,pool]`, FastAPI, OpenVINO, Ultralytics, OpenCV):

```powershell
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt
```

## 2. Frontend Environment (`frontend/`)

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run build
npm run dev -- --host 127.0.0.1 --port 5173
```

## 3. Video Processing Tools (MediaMTX, FFmpeg, GStreamer)

- **FFmpeg:** `winget install -e --id Gyan.FFmpeg.Shared`. Verify with `ffmpeg -version`.
- **MediaMTX (Official):** `winget install -e --id bluenviron.mediamtx` or extract from <https://github.com/bluenviron/mediamtx/releases>. Uses [mediamtx.yml](../video-ingestion/mediamtx.yml).
- **GStreamer (Official):** Install **Windows MSVC x86_64 Runtime** (`winget install -e --id gstreamerproject.gstreamer`), prepend `C:\Users\<user>\AppData\Local\Programs\gstreamer\1.0\msvc_x86_64\bin` (or `C:\gstreamer\1.0\msvc_x86_64\bin`) to `PATH`, and verify with `gst-launch-1.0 --version`.

## 4. OpenVINO Models & Weights

See [models/README.md](../models/README.md) for full model conversion and training details:
- Export `YOLO26s` weights (`D:\vehicle-analytics-cache\weights\yolo26s.pt`) to FP32 OpenVINO IR under `models/detection/openvino/`.
- Export `Majorburn/yolov11-carparts-seg` to FP32 OpenVINO IR under `models/segmentation/openvino/`.
- Train/export masked `MobileNetV3-Large` color classifier under `models/classification/openvino/` via `python .\scripts\train_masked_color_classifier.py --warmup-epochs 3 --epochs 9 --imgsz 160`.

## 5. PostgreSQL 19.0 Configuration & Schema Initialization

1. Ensure PostgreSQL `19.0` (`postgresql-x64-19` on `127.0.0.1:5432`) is running with database `vehicle_analytics` and user `vehicle_admin`.
2. Copy `.env.example` to `.env` in `Vehicle-Analytics/` and set `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` (keep `.env` gitignored; never commit real passwords).
3. Apply `database/schema.sql` idempotently and verify connectivity:
   ```powershell
   python .\scripts\init_db.py
   ```

## 6. Full-Stack Execution Sequence

```powershell
# Terminal 1: FastAPI Backend (http://127.0.0.1:8000/docs)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2: React + Vite Dashboard (http://127.0.0.1:5173/)
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173

# Terminal 3 (Optional): Run CV Pipeline persisting real crossings into PostgreSQL
python .\computer-vision\pipeline.py --source videos/traffic.mp4 --no-display --require-db
```
