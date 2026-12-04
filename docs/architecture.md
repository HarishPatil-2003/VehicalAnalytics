# System Architecture

## Overview

The **Vehicle Analytics** system is designed as a modular real-time traffic monitoring pipeline tailored to run on **Intel Core Ultra 7 255U** hardware on **Windows 11** using **Intel OpenVINO** (CPU baseline) rather than NVIDIA CUDA / TensorRT / DeepStream.

> **Current Phase Status (Phases 1–8 Complete & Verified):** Video ingestion (MediaMTX + FFmpeg + OpenCV + GStreamer), YOLO26s OpenVINO detection, SORT tracking & line counting, YOLO11n body-part segmentation & masked MobileNetV3-Large color classification, PostgreSQL 19.0 async event persistence (`pipeline_runs`, `vehicle_crossing_events`), FastAPI analytics REST API (`/api/v1/*`), and the React 19 + Vite 8 dashboard (`frontend/`) are all implemented and verified.

## Implemented Pipeline Flow (Phases 1–8)

```text
[Video Source / File / Camera]
        │
        ▼ (FFmpeg publish)
[MediaMTX Broker (RTSP :8554/traffic + WebRTC WHEP :8889/traffic/whep | ICE :8189)]
        │
        ├──────────────────────────────┐
        ▼ (OpenCV / GStreamer RTSP)     ▼ (Browser RTCPeerConnection WHEP)
[Computer Vision Pipeline (Python)]    [Live Monitoring WebRTC Player]
   ├── Detection: YOLO26s (OpenVINO)
   ├── Tracking: SORT (Kalman + IoU + Hungarian)
   ├── Color: YOLO11n-seg Body Mask -> MobileNetV3-Large -> TrackColorAggregator
   └── Counting: LineCounter with hysteresis & unique event_uuid generation
        │
        ▼ (Async bounded queue -> Shared psycopg_pool.ConnectionPool)
[PostgreSQL 19.0 Database (`pipeline_runs`, `vehicle_crossing_events`)]
        │
        ▼ (Shared psycopg_pool.ConnectionPool -> FastAPI REST `/api/v1/*`)
[FastAPI Backend (Uvicorn `127.0.0.1:8000`)]
        │
        ▼ (Axios + Recharts + React Router + 15s Visibility-Aware Polling)
[React + Vite Dashboard (`http://127.0.0.1:5173` — White Indigo Neumorphic UI, 8 Routed Views)]
```

## Hardware Alignment

- **CPU Inference Baseline:** OpenVINO `CPU` execution device and ONNX Runtime `CPUExecutionProvider`.
- **Intel iGPU / NPU:** Disabled by default until runtime device enumeration and model compatibility are verified on the target hardware.
- **No NVIDIA Stack:** CUDA, TensorRT, `onnxruntime-gpu`, and DeepStream are excluded.
