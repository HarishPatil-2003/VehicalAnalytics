# Engineering Working Notes — Phase 2 (Video Ingestion & RTSP Configuration)

## 1. Dependencies Inspected

- **Existing Python `.venv`:** Python `3.12.10` (64-bit) with `opencv-python==5.1.0.95`, `python-dotenv==1.2.4`, `pytest==9.2.0`, `openvino==2026.5.0`, `ultralytics==8.4.226`, `onnxruntime==1.32.0`. No additional Python dependencies needed to be installed in Phase 2.
- **FFmpeg:** Already installed via WinGet (`ffmpeg version 9.0.2-full_build-www.gyan.dev`).
- **MediaMTX:** Absent at the start of Phase 2.
- **GStreamer:** Absent at the start of Phase 2.
- **Input MP4 videos:** No sample `.mp4` existed in `Vehicle-Analytics/videos/` or `C:\Users\haris\Videos`.

## 2. Dependencies Installed (Phase 2)

- **MediaMTX `1.22.0`:** Installed via `winget install -e --id bluenviron.mediamtx` (`C:\Users\haris\AppData\Local\Microsoft\WinGet\Packages\bluenviron.mediamtx_Microsoft.Winget.Source_8wekyb3d8bbwe\mediamtx.exe`). Added to User `PATH` via WinGet.
- **GStreamer `1.28.9` (MSVC `x86_64`):** Installed via `winget install -e --id gstreamerproject.gstreamer`.
  - Installed binaries location: `C:\Users\haris\AppData\Local\Programs\gstreamer\1.0\msvc_x86_64\bin`.

## 3. Configuration Changes

- **`video-ingestion/mediamtx.yml`:** Updated against MediaMTX `v1.22.0`'s bundled schema:
  - Replaced deprecated `protocols: [tcp, udp]` with `rtspTransports: [tcp, udp]`.
  - Enabled RTSP on `:8554` (`rtsp: true`, `rtspEncryption: "no"`, `rtspAddress: :8554`).
  - Explicitly disabled `api`, `metrics`, `pprof`, `playback`, `rtmp`, `hls`, `webrtc`, `srt`, and `moq`.
  - Configured stream path `traffic` with `source: publisher`.
- **`.env.example` & `backend/config.py`:** Standardized RTSP defaults to `rtsp://127.0.0.1:8554/traffic` and added `RTSP_HOST`, `RTSP_PORT`, `RTSP_PATH`, `MEDIAMTX_CONFIG`, `VIDEO_INPUT`, and `FFMPEG_PRESET`.

## 4. Installation & Environment Observations

1. **GStreamer MSI Elevation & Path Behavior:**
   - The WinGet GStreamer installer (`gstreamer-1.0-msvc-x86_64-1.28.9.exe`) requested Windows UAC elevation and installed per-user to `C:\Users\haris\AppData\Local\Programs\gstreamer\1.0\msvc_x86_64\bin` rather than `C:\gstreamer` or `C:\Program Files\gstreamer`, and did **not** automatically add that `bin` folder to `PATH`.
   - Commands in `README.md` document calling `gst-launch-1.0.exe` / `gst-inspect-1.0.exe` via full path or adding that `bin` directory to `PATH`.
2. **GStreamer Plugin Availability (`gst-inspect-1.0`):**
   - Verified present: `rtspsrc`, `rtph264depay`, `h264parse`, `avdec_h264`, `openh264dec`, `d3d11h264dec`, `videoconvert`, `autovideosink`, `d3d11videosink`, `fakesink`, `appsink`.
   - Verified missing: `mfh264dec` (not needed because `avdec_h264`, `openh264dec`, and `d3d11h264dec` are present).
3. **System Drive Space (`C:`):**
   - Installing MediaMTX and GStreamer (`~1.95 GB`) reduced `C:` free space from `4.85 GB` to `2.90 GB` (`D:` remains at `112.20 GB` free).
4. **MediaMTX Schema Compatibility:**
   - Inspecting MediaMTX `v1.22.0`'s default `mediamtx.yml` prevented leaving deprecated `protocols:` keys in `video-ingestion/mediamtx.yml`.

## 5. RTSP Testing Observations & Resolutions

- **Sample Traffic Video Prepared (`videos/traffic.mp4`):** Downloaded `car-detection.mp4` (`2,811,553` bytes, `768x432`, H.264, `12.5 fps`, `377` frames, `30.16s`) from `https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4` (License: CC-BY-4.0; downloaded `2026-12-03`).
- **Unit Tests (`pytest -v -s -m "not integration"`):** All 13 unit tests passed (8 ingestion unit tests + 5 Phase 1 tests).
- **Live RTSP Integration Test (`REQUIRE_LIVE_RTSP=1 pytest -v -s -m integration tests/test_video_ingestion.py`):** Passed (`19.96s`), retrieving 10 live frames at `768x432` over RTSP/TCP.
- **OpenCV Live Continuity Verification:** Decoded `40` continuous frames at `768x432` with measured processing rate `12.53 fps`.
- **GStreamer `1.28.9` Live RTSP Verification:** `gst-launch-1.0 -e rtspsrc location=rtsp://127.0.0.1:8554/traffic protocols=tcp latency=0 ! rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! fakesink num-buffers=30` exited `0` cleanly after `EOS` in `2.348s`.
- **Disconnect & Reconnection Verification:** Stopped FFmpeg publisher mid-stream; `RTSPReceiver` detected `8/8` consecutive read failures, ran reconnect cycle `1/5`, logged `404 Not Found` on attempt `1/5` while publisher restarted, reconnected cleanly on attempt `2/5`, and decoded `60` total frames before graceful `StreamManager.stop()`.
- **Observed Warnings (Non-Blocking):**
  - MediaMTX logged `RTP packets are too big (1472 > 1452), remuxing them into smaller ones` and automatically remuxed packets cleanly.
  - GStreamer emitted `Failed to load module: .../lib/gio/modules/giolibproxy.dll` on stderr; local RTSP/TCP pipeline completed cleanly with exit code `0`.
  - During the initial millisecond before FFmpeg finished RTSP `ANNOUNCE`, `StreamManager.verify_stream_ready()` logged one expected `Connection attempt 1 failed` retry and succeeded on retry `500 ms` later.

## 6. Remaining Limitations

- **OpenCV vs. GStreamer Backend:** OpenCV's prebuilt PyPI wheel (`opencv-python==5.1.0.95`) uses its bundled FFmpeg backend (`cv2.CAP_FFMPEG`), not GStreamer (`CAP_GSTREAMER`); GStreamer is verified separately via `gst-launch-1.0` CLI pipelines.
- **Hardware Video Encoding:** Software encoding (`libx264`, `preset=ultrafast`) is used intentionally because no NVIDIA NVENC exists and Intel QuickSync hardware encoding stability is out of scope for Phase 2.
- **Computer Vision Modules:** Vehicle detection, tracking, color classification, line counting, database schemas, and dashboard visualizations remain unimplemented (planned for Phases 3–7).

---

# Engineering Working Notes — Phase 3 (YOLO Vehicle Detection with Intel OpenVINO)

## 1. Model Selection, Validation & Export

- **Selected Model:** `YOLO26s` (`yolo26s.pt`, Ultralytics `8.4.226`, asset tag `v8.4.0`), `20,422,725` bytes (`19.5 MB`), `120` layers, `9,496,140` parameters, `20.9 GFLOPs`.
- **Fallback Check:** `YOLO26n` fallback was not needed because `YOLO26s` loaded cleanly, verified COCO vehicle class IDs (`2: car, 3: motorcycle, 5: bus, 7: truck`), and exported cleanly to FP32 OpenVINO IR.
- **Storage Management:** Configured `YOLO_CONFIG_DIR=D:\vehicle-analytics-cache\ultralytics` and stored raw `.pt` weights at `D:\vehicle-analytics-cache\weights\yolo26s.pt` to preserve free space on `C:` (`~2.89 GB` free vs `112.20 GB` free on `D:`).
- **OpenVINO Export (`models/detection/openvino/`):**
  - `yolo26s.xml` (`365,482` bytes)
  - `yolo26s.bin` (`38,085,584` bytes / `36.3 MB`)
  - `metadata.yaml` (`1,672` bytes)
  - Export precision: FP32 (`half=False`), input `[1, 3, 640, 640]` `float32`, output `[1, 84, 8400]` `float32`, `end2end: false`.

## 2. Compatibility & Runtime Issues Encountered

1. **OpenVINO Telemetry `PermissionError` in Sandboxed Runs:**
   - After OpenVINO created `C:\Users\haris\AppData\Local\Intel Corporation\openvino_ga_cid` outside the sandbox, sandboxed Python processes failed on `import openvino` with `PermissionError: [Errno 13]`.
   - **Resolution:** Set `os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")` in `computer-vision/config.py`, `detector.py`, `tests/conftest.py`, `tests/test_environment.py`, and `tests/test_openvino.py`, and documented it in `.env.example`.
2. **Unnamed OpenVINO Output Tensor:**
   - Calling `ov_model.output(0).any_name` threw `RuntimeError: Attempt to get a name for a Tensor without names`.
   - **Resolution:** Bound input and output ports strictly by index (`compiled_model.input(0)`, `compiled_model.output(0)`).
3. **Missing `PyYAML` Package in `.venv`:**
   - `PyYAML` is not installed in `.venv` (`ultralytics==8.4.226` does not depend on it).
   - **Resolution:** Implemented a lightweight standard-library parser in `load_model_class_names()` to parse `metadata.yaml` without adding dependencies.
4. **Synthetic Unit Test Tensor Orientation Heuristic:**
   - A synthetic `(1, 84, 4)` test tensor with 4 anchors caused the `shape[0] < shape[1]` heuristic in `_postprocess` to skip transposition.
   - **Resolution:** Checked `expected_width = 4 + self.num_classes` (`84`) before falling back to shape comparison.
5. **Hyphenated Directory (`computer-vision/`):**
   - Cannot be invoked as `python -m computer_vision.pipeline`; adapted execution command to `python .\computer-vision\pipeline.py`.

## 3. OpenVINO Device Discovery & Sampled Inference Benchmark

- Runtime `ov.Core().available_devices`: `['CPU', 'GPU', 'NPU']`.
- Sampled 6 frames (`[0, 50, 100, 150, 200, 250]`) of `videos/traffic.mp4` (`768x432`):
  - `CPU` (`Intel(R) Core(TM) Ultra 7 255U`): compile `0.34s`, avg inference `95.3 ms`.
  - `GPU` (`Intel(R) Graphics (iGPU)`): compile `13.38s`, avg inference `17.6 ms`.
  - `NPU` (`Intel(R) AI Boost`): compile `1.98s`, avg inference `20.0 ms`.

## 4. Pipeline Execution & Test Results

- **Mode A Full Local MP4 (`videos/traffic.mp4`, `CPU`):** `377` frames processed, `111` frames with detections, `Car: 148` (frame-level), `Motorcycle: 0`, `Bus: 0`, `Truck: 0`, avg inference `104.8 ms`, avg processing `8.80 fps` (slower than `12.50 fps` source rate), saved `videos/output/traffic_detected.mp4` (`2,683,549` bytes, `mpeg4`, `768x432`, `377` frames, verified decodable via `ffprobe` & `cv2.VideoCapture`).
- **Mode B Live RTSP (`rtsp://127.0.0.1:8554/traffic`, `CPU`, 150 frames):** `150` frames processed, `51` frames with detections, `Car: 87`, avg inference `96.6 ms`, avg processing `5.20 fps` (includes initial RTSP stream startup wait).
- **Pytest Suite:**
  - `pytest -v -s -m "not integration"`: **21 passed, 2 deselected** (`11.45s`).
  - `REQUIRE_LIVE_RTSP=1 pytest -v -s -m integration`: **2 passed, 21 deselected** (`35.39s`).

---

# Engineering Working Notes — Phase 4 (SORT Tracking & Line-Crossing Counting)

## 1. Dependency & Environment Updates

- Installed `scipy==1.18.1` (`36.7 MB` wheel, compatible with `numpy==2.5.4`) into `.venv` for `scipy.optimize.linear_sum_assignment` (Hungarian matching) and pinned it in `requirements.txt`. `pip check`: `No broken requirements found.`
- Free space after Phase 4 artifacts: `C:` `2.80 GB`, `D:` `112.14 GB`.

## 2. Trajectory Inspection & Counting Line Placement

- Sampled vehicle center coordinates across `videos/traffic.mp4` (`768x432`):
  - Car 1 (`frames 75–100`): `y = 274.8 -> 202.7 -> 36.6` (`B_TO_A`, upward).
  - Car 2 (`frames 190–225`): `y = 58.3 -> 129.6 -> 272.2 -> 347.6` (`A_TO_B`, downward).
  - Car 3 (`frames 200–230`): `y = 323.2 -> 230.0 -> 108.9 -> 48.4` (`B_TO_A`, upward).
  - Car 4 (`frames 330–345`): `y = 162.5 -> 265.5 -> 322.3 -> 388.8` (`A_TO_B`, downward).
- Selected default horizontal virtual counting line `(0, 216) -> (768, 216)` with `CROSSING_HYSTERESIS=8.0` so vehicles crossing in both directions pass cleanly outside the dead-band.

## 3. Implementation & Compatibility Observations

- Implemented `computer-vision/tracking/kalman_filter.py` (7-state `[u, v, s, r, du, dv, ds]`), `association.py` (vectorized IoU + Hungarian matching with cross-class rejection), `sort_tracker.py` (`SORTTracker`, `Track`), and `computer-vision/counting/line_counter.py` (`LineCounter`, `CrossingEvent`).
- Integrated tracking and counting into `computer-vision/pipeline.py` (preserving Phase 3 behavior via `--no-tracking`) and extended `visualization/draw_detections.py` without modifying Phase 3 `traffic_detected.mp4` or `traffic.mp4`.
- Rendered only tracks with `time_since_update <= 1` in video overlays so exiting vehicles do not leave lingering 15-frame ghost boxes, while preserving `SORT_MAX_AGE=15` inside `SORTTracker` and `LineCounter` to bridge short detection gaps.

## 4. Phase 4 Execution & Verification Results

- **Mode A Full Local MP4 (`videos/traffic.mp4`, `CPU`):**
  - `377` frames processed (`111` frames with detections, `148` frame-level `Car` detections).
  - `4` confirmed SORT tracks (`track_id` `1`, `2`, `3`, `6`).
  - `4` unique crossing events (`A_TO_B = 2`, `B_TO_A = 2`):
    - Event `#1`: `track_id=1`, `Car`, `B_TO_A`, `(353.39, 216.0)`, frame `80`
    - Event `#2`: `track_id=2`, `Car`, `A_TO_B`, `(172.33, 216.0)`, frame `207`
    - Event `#3`: `track_id=3`, `Car`, `B_TO_A`, `(391.62, 216.0)`, frame `212`
    - Event `#4`: `track_id=6`, `Car`, `A_TO_B`, `(217.61, 216.0)`, frame `333`
  - Timing: `avg_infer=93.2 ms`, `avg_sort=0.12 ms`, `avg_fps=9.67`.
  - Saved annotated output: `videos/output/traffic_tracked_counted.mp4` (`3,553,334` bytes, `mpeg4`, `768x432`, `12.50 fps`, `377` frames, verified decodable via `ffprobe` and `cv2.VideoCapture`).
- **Mode B Live RTSP (`rtsp://127.0.0.1:8554/traffic`, `CPU`, 240 frames):**
  - `240` frames processed (`74` frames with detections, `110` frame-level `Car` detections).
  - `3` confirmed SORT tracks, `3` unique crossing events (`A_TO_B = 2`, `B_TO_A = 1`):
    - Event `#1`: `track_id=1`, `Car`, `A_TO_B`, `(172.19, 216.0)`, frame `84`
    - Event `#2`: `track_id=2`, `Car`, `B_TO_A`, `(391.49, 216.0)`, frame `89`
    - Event `#3`: `track_id=5`, `Car`, `A_TO_B`, `(217.70, 216.0)`, frame `210`
  - Timing: `avg_infer=89.5 ms`, `avg_sort=0.12 ms`, `avg_fps=6.67`.
- **Pytest Suite Results:**
  - Pure unit tests (`pytest -v -s -m "not integration and not model_integration"`): **29 passed, 5 deselected** (`15.55s`).
  - Local model/MP4 integration (`pytest -v -s -m model_integration`): **2 passed, 32 deselected** (`45.94s`).
  - Live RTSP integration (`REQUIRE_LIVE_RTSP=1 pytest -v -s -m integration`): **3 passed, 31 deselected** (`56.53s`).

---

# Engineering Working Notes — Phase 5 (Body-Part Segmentation & Masked Vehicle Color Classification)

## 1. Model Selection, Datasets & Provenance

- **Vehicle Body-Part Segmenter:** `Majorburn/yolov11-carparts-seg` (YOLO11n-seg, 23 classes, `AGPL-3.0`, Hugging Face) exported to FP32 OpenVINO IR (`models/segmentation/openvino/carparts_yolo11n_seg.xml` + `.bin` + `metadata.yaml`, input `[1, 3, 640, 640]`, outputs `[1, 59, 8400]` & `[1, 32, 160, 160]`).
  - Uses explicit part taxonomy separating **13 painted body classes** (`back_bumper`, `back_door`, `back_left_door`, `back_right_door`, `front_bumper`, `front_door`, `front_left_door`, `front_right_door`, `hood`, `left_mirror`, `right_mirror`, `tailgate`, `trunk`) from **9 excluded regions** (`back_glass`, `front_glass`, `wheel`, and 6 light classes) while explicitly **ignoring** the whole-vehicle `object` class so whole-car bounding/silhouette leakage cannot happen.
- **Segmentation GT Dataset:** Ultralytics `carparts-seg` (`AGPL-3.0`, `3,156 train / 401 val / 276 test`) cached at `D:\vehicle-analytics-cache\datasets\carparts-seg`.
- **Candidate Color Models Evaluated:**
  - `rifathridoy/Car-Color-Detection-Model` (`MIT`): Rejected (legacy YOLOv5 weights incompatible with Ultralytics `8.4.226`).
  - `piotreksl/vehicle-color-recognition` (`MIT`, `efficientnet_b4`, 14 classes): Converted strictly (`max abs diff 7.15e-07`), then **rejected after empirical masked testing**: trained only on natural unmasked vehicle images, so segmented painted-body inputs dropped accuracy to ~50% (`white` -> `grey`, `grey` -> `black`, overhead red Corolla in `traffic.mp4` -> `pink` 0.87).
  - **Selected Final Classifier (`models/classification/openvino/vehicle_color_classifier.xml` + `.bin`):** `torchvision.models.mobilenet_v3_large` (160x160, 11 canonical color classes: `black, blue, brown, green, grey, orange, pink, purple, red, white, yellow`), trained directly on pre-segmented painted-body cutouts (`1,273 train / 271 val / 276 unseen test` stratified `70/15/15` from `WandererGuy/vehicle-color-classification-dataset` filtered through `carparts_yolo11n_seg`, excluded pixels zeroed to `(0, 0, 0)`), exported to FP32 OpenVINO IR (`max abs diff PT vs OV = 3.93e-06`).
- **Environment Cleanup:** Installed `timm==1.0.15` temporarily (`--no-deps`) solely to inspect `piotreksl`; uninstalled afterward (`pip check` verified `No broken requirements found.`). Runtime executes strictly through `openvino.Core()`, OpenCV, and NumPy.

## 2. Quantitative Evaluation & Invariance Audit

- **Segmentation Evaluation (`carparts-seg`, `evaluate_phase5.py`):**
  - `val` (`401` images): `painted_body_iou=0.8349`, `precision=0.8621`, `recall=0.9635`, `f1=0.9100`, `excluded_part_iou=0.8187`, `mean_inference_ms=71.34 ms` (CPU).
  - `test` (`276` images): `painted_body_iou=0.8402`, `precision=0.8697`, `recall=0.9612`, `f1=0.9132`, `excluded_part_iou=0.8133`, `mean_inference_ms=77.70 ms` (CPU).
- **Masked Color Classifier Evaluation (`276` unseen held-out test samples):**
  - Unrestricted Top-1 Accuracy: **83.33%** (`0.8333`), **Macro-F1:** **0.7867** (Red F1 `0.9167`, White F1 `0.8966`, Green F1 `0.8889`, Blue F1 `0.8679`).
  - Confidence-Gated (`>= 0.35`) Coverage: **96.01%** (`11` gated to `Unknown`), **Accepted Accuracy:** **84.15%**.
  - Classifier OpenVINO CPU latency: **6.153 ms / crop**.
  - **Excluded-Pixel Invariance Audit:** **0 / 25 failures** (`0.0` tensor delta across perturbed excluded pixels).
- **External Zero-Shot Sanity Check (`shrenik-jain/vehicle-color-recognition`, MIT, `77` images):**
  - All `77/77` samples are solid uniform color swatches rather than vehicles (`empty_body_mask: 77/77`), so the quality gate honestly returned `Unknown` without calling the color classifier.

## 3. Pipeline Integration & Verification Results

- **Mode A Full Local MP4 (`videos/traffic.mp4`, `CPU`, 377 frames):**
  - `confirmed_tracks=4`, `total_crossings=4` (`A_TO_B=2`, `B_TO_A=2`), `avg_infer=139.78 ms`, `avg_sort=0.20 ms`, `avg_color=35.16 ms`, `avg_fps=5.36`.
  - Color observations: `87` valid, `61` `Unknown`. Track aggregates: `#1: White (0.7819)`, `#2: Blue (0.3922)` *(cool overcast sky reflection on silver/light-grey Prius with no separate Silver class)*, `#3: Red (0.9418)`, `#4: White (0.7992)`, `#5: Unknown (0.0)`, `#6: White (0.6695)`.
  - Saved annotated output: `videos/output/traffic_color_annotated.mp4` (`4,355,338` bytes, `mpeg4`, `768x432`, `12.50 fps`, `377` frames) + `6` debug bundles in `artifacts/phase5_debug/` + review in `docs/phase5-segmentation-review.md`.
- **Mode B Live RTSP (`rtsp://127.0.0.1:8554/traffic`, `CPU`, 120 frames):**
  - `confirmed_tracks=2`, `crossings=2` (`A_TO_B=1`, `B_TO_A=1`), `avg_infer=105.7 ms`, `avg_sort=0.17 ms`, `avg_color=52.5 ms`, `avg_fps=3.74`, track colors: `#1: White (0.4386)`, `#2: Red (0.9496)`, `#3: Unknown (0.0)`.
- **Pytest Suite Results:**
  - Unit + Local Model Integration (`pytest -v -m "not integration"`): **39 passed, 4 deselected** (`140.22s`).
  - Live RTSP Integration (`REQUIRE_LIVE_RTSP=1 pytest -v -m integration`): **4 passed, 39 deselected** (`80.55s`).

---

# Engineering Working Notes — Phase 6 & Phase 7 (PostgreSQL 19.0 & FastAPI REST API)

## 1. PostgreSQL 19.0 Connectivity & Schema Verification

- Verified live authenticated PostgreSQL connection via `.env` (`127.0.0.1:5432`, `database=vehicle_analytics`, `user=vehicle_admin`): `SELECT current_database(), current_user, version()` confirmed **PostgreSQL 19.0 on x86_64-windows**.
- Initialized idempotent DDL (`database/schema.sql`) via `scripts/init_db.py`: created `pipeline_runs` and `vehicle_crossing_events` with `event_uuid` (`UUID NOT NULL UNIQUE`, `uq_crossing_event_uuid`), `camera_id` (`VARCHAR(64) NOT NULL DEFAULT 'camera-001'`), `uq_crossing_run_line_track`, `ON DELETE CASCADE` FK, directional/status CHECK constraints, and indexes (`idx_crossing_events_camera_timestamp`, `idx_crossing_events_timestamp`, `idx_crossing_events_class_color`, `idx_crossing_events_direction`, `idx_crossing_events_run_track`).

## 2. Live Pipeline Persistence & API Probe Verification

- **Live End-to-End CV Persistence (`videos/traffic.mp4`, `--require-db`, `run_id=8`):**
  - `377` frames (`8.03 fps`), `4` confirmed tracks, `4` crossings (`A_TO_B=2`, `B_TO_A=2`), `db_persisted=4`, `db_pending=0`, track colors stabilized as `#1 White`, `#2 Blue`, `#3 Red`, `#6 White`.
- **Live FastAPI Uvicorn Verification (`http://127.0.0.1:8000`):**
  - All routes verified HTTP `200 OK` against PostgreSQL 19.0 (`SELECT 1` DB latency `1.22 ms`): `GET /`, `GET /health`, `GET /api/v1/health`, `GET /api/v1/health/database`, `GET /api/v1/analytics/summary`, `GET /api/v1/analytics/vehicle-classes`, `GET /api/v1/analytics/vehicle-colors`, `GET /api/v1/analytics/directions`, `GET /api/v1/analytics/timeline?interval=hour`, `GET /api/v1/events/recent?limit=10&offset=0`, `GET /api/v1/events/{event_uuid}`, `/docs`, `/redoc`, `/openapi.json`.
  - Error contracts verified live: missing UUID -> `404` `EVENT_NOT_FOUND`; invalid date range (`start_time > end_time`) -> `422` `VALIDATION_ERROR`.
- **Full Regression Suite After Phase 6 & Phase 7 Edits:**
  - Non-RTSP suite (`pytest -m "not integration"`, including unit, model integration, and live `@pytest.mark.db_integration` tests): **51 passed, 4 deselected** (`146.78s`).
  - Live RTSP suite (`REQUIRE_LIVE_RTSP=1 pytest -v -m integration`): **4 passed, 51 deselected** (`79.96s`).

---

# Engineering Working Notes — Phase 8 (React Dashboard & Full-Stack Verification)

## 1. Direct PostgreSQL Ground Truth vs Live Dashboard Figures

- Direct SQL verification against PostgreSQL 19.0 (`vehicle_analytics`): `total_crossings=11`, `distinct_run_tracks=11`, `a_to_b_count=5`, `b_to_a_count=6`, `total_runs=5` (`completed=3`, `failed=2`), `vehicle_class`: `Car=11`, `vehicle_color`: `White=5`, `Red=3`, `Blue=3`.
- Headless Chrome CDP verification (`http://127.0.0.1:5173` backed by Uvicorn `http://127.0.0.1:8000` and PostgreSQL 19.0) confirmed **exact numerical parity** across all KPI cards, charts (`678x265`, `312x240`), filtered color counts (`White=5`), crossing pagination (`Showing 1–10 of 11` / `Showing 11–11 of 11`), historical UTC buckets (`5` minute rows), pipeline runs (`5` rows, click-through to `/events?run_id=8`), Event Detail Audit Modal (`#160`, `cffa6048-9c9b-5fd8-874c-b2d72e6dd1e7`), System Health (`PostgreSQL 19.0 Connected`, `SELECT 1` `1.12 ms`, `4 / 5` free pool connections), Live Monitoring honest `hls: false` / `webrtc: false` state (`0` `<video>` tags), persistent Light/Dark reload theme switching, mobile `390x844` zero horizontal overflow, and **0 console errors, 0 runtime exceptions, and 0 HTTP >= 400 errors** across all 8 routes.

## 2. Frontend Test & Build Results

- `npm --prefix Vehicle-Analytics/frontend test` (`node --test tests/*.test.mjs` using Vite SSR loader & mocked Axios adapters): **6 passed, 0 failed** (`3.09s`).
- `npm --prefix Vehicle-Analytics/frontend run build`: `vite v8.4.1` transformed `2,893` modules in `1.22s` cleanly (`dist/index.html`, CSS `16.07 kB`, JS `888.84 kB`).

---

# Engineering Working Notes — Midnight Circuit UI Redesign & Browser WebRTC Integration

## 1. MediaMTX WebRTC (WHEP) & Distinct `/api/v1/health/stream` Verification

- Configured `video-ingestion/mediamtx.yml` (`MediaMTX v1.22.0`) to expose WebRTC WHEP (`webrtc: true`, `:8889`, UDP/TCP ICE `:8189`, `webrtcAdditionalHosts: ["127.0.0.1"]`) alongside existing H.264 RTSP ingestion (`rtsp: true`, `:8554/traffic`, `hls: false`).
- Added `GET /api/v1/health/stream` separating MediaMTX port reachability, real RTSP `DESCRIBE` stream verification on `/traffic`, browser WebRTC WHEP readiness (`available` / `waiting_for_stream` / `unavailable`), and active `pipeline_runs` counts (`backend/api/v1/health.py`, `backend/services/analytics_service.py`).
- Built reusable `WebRtcStreamPlayer.jsx` (`RTCPeerConnection` SDP exchange + WHEP `DELETE` cleanup, mute/fullscreen/retry, live `getStats()` resolution/FPS/RTT telemetry, and non-blocking `unavailable` state when MediaMTX or publisher is offline).

## 2. Post-Redesign & Live WebRTC Blocker End-to-End Verification

- **Pytest Full Suites (`57/57` passing):** `47 passed` unit/mocked/API/OpenVINO model tests (`148.79s`), `5 passed` real PostgreSQL 19.0 DB integration tests (`93.55s`), `5 passed` live RTSP & MediaMTX WHEP SDP integration tests (`75.95s`, including `test_live_mediamtx_whep_signaling_and_sdp_exchange`).
- **Frontend Suite & Build:** `npm test` (`7/7` passing via `node --test`), `npm run build` clean (`Vite 8.4.1`, `1.46s`).
- **Live MediaMTX Startup & Port Ownership Verification (`video-ingestion/stream_manager.py`):**
  - `StreamManager.start_mediamtx()` validates both RTSP (`:8554`) and WebRTC (`:8889`) ports and checks HTTP `OPTIONS http://127.0.0.1:8889/traffic/whep` (`HTTP 204`) alongside waiting for FFmpeg's RTSP path (`RTSP/1.0 200 OK`) before verification (`768x432`, `3` frames read on first attempt).
  - Non-destructive local stack launcher added at `scripts/start_local_stack.ps1`.
- **Chrome DevTools Audit (`127.0.0.1:5173` <-> `127.0.0.1:8000` <-> `127.0.0.1:8889`):**
  - Default Light Indigo aesthetic (`#F5F6FA` canvas, `#FFFFFF` cards & sidebar, `#403DA8` active nav pill, neumorphic shadows, pastel icon KPI cards with timeline sparklines) & Dark Carbon counterpart (`#12131A` canvas, `#1B1C27` cards, `#7569E8` active pill) verified cleanly.
  - Live WebRTC playback decoded `768x432` H.264 frames (`readyState=4`, `paused=false`, `video.currentTime` verified advancing cleanly: `0.024s -> 2.637s` initial and `0.077s -> 2.692s` after stream interruption/recovery), mute toggle verified cleanly, `/live` displays all 5 independent subsystem cards (`Online`, `Streaming`, `WHEP Ready`, `Playing Live`, `Idle`), and `/health` reports `WebRTC Signaling: WHEP Ready (HTTP 204)`.
  - Stream interruption -> offline check transitioned cleanly to `phase="unavailable"` (`videoCount=0`, honest `Offline`/`Unavailable` status cards), followed by full recovery once `stream_manager.py` restarted, with `0` console errors, `0` uncaught exceptions, and `0` HTTP `>= 400` errors.

---

# Engineering Working Notes — Video Test Lab, Multi-Video Support & Accuracy Evaluation

## 1. Architecture & Persistence Extensions (`database/schema.sql`, `backend/`)

- Added `video_sources`, `analysis_jobs`, `ground_truth_annotations`, and `evaluation_reports` tables to `database/schema.sql` and `backend/models/analytics.py`, alongside extended `pipeline_runs` status constraints (`queued`, `running`, `completed`, `failed`, `cancelled`) and run configuration telemetry columns.
- Built `VideoLibraryService` validating `.mp4` extension, configurable `MAX_UPLOAD_SIZE_MB` limit, FFprobe container/codec (`h264`)/FPS/duration/resolution inspection, OpenCV frame decode verification, safe server-side unique filenames (`VIDEO_STORAGE_DIR`), cleanup on partial/invalid uploads, and HTTP `206` byte-range streaming (`GET/HEAD /api/v1/videos/{video_id}/stream`, `GET/HEAD /api/v1/jobs/{run_id}/annotated-video`).
- Extended `DetectionPipeline.run()` (`computer-vision/pipeline.py`) with optional `progress_callback`, safe `threading.Event` cancellation, `track_summaries`, and frame overlay capture while preserving existing `YOLO26s` OpenVINO detection, `SORT`, `LineCounter`, `YOLO11n-seg`, and `MobileNetV3` pipelines.
- Built single-worker bounded `VideoAnalysisJobRunner` (`max_workers=1`) executing queued runs sequentially with real frame progress/FPS/elapsed tracking, reliable ETA only after `>= 12` processed frames, safe cancellation, FFmpeg browser-playable annotated MP4 output, and compressed per-frame overlay bundles.
- Implemented `evaluation_service.py` evaluating registered JSON `v1.0` ground-truth annotations (`Precision`, `Recall`, `F1`, `mAP@0.5`, `mAP@0.5:0.95`, CLEAR MOT `MOTA`, `IDF1`, `IDSW`, `Frag`, Color `Accuracy`, `Macro-F1`, `Unknown` rate, confusion matrix, and Line-Crossing `TP/FP/FN/Direction Accuracy`), strictly returning `"Accuracy not evaluated — ground-truth annotations unavailable."` when annotations are absent.

## 2. Verification Metrics After Final Edits

- **Pytest Full Suites (`61/61` passing):** `50 passed` non-DB unit/CV/Video Test Lab tests (`133.33s`), `6 passed` PostgreSQL `19.0` DB integration tests (`152.37s`), `5 passed` live RTSP & WHEP integration tests (`120.24s`).
- **Frontend Tests & Build:** `8 passed, 0 failed` (`node --test`, `3.44s`), `vite v8.4.1` production build clean (`2.30s`).
- **Chrome DevTools Verification:** Confirmed `/test-lab` H.264 MP4 upload, `00:00:12 / 00:00:30` timeline seeking, real CV run progress/completion, toggleable `<canvas>` overlays, unavailable-accuracy banner, `/runs` multi-run comparison, and unaffected live WebRTC `/live` playback (`0` console/page/HTTP errors).
