# Technical Decisions — Phase 2 (Video Ingestion & RTSP Pipeline)

## 1. Why MediaMTX Is Used

- **Decision:** Use **MediaMTX (`v1.22.0`)** as a dedicated local RTSP broker rather than embedding a custom RTSP server inside Python.
- **Rationale:** Implementing a compliant RTSP/RTP/RTCP server in Python is error-prone and tightly couples camera ingestion to application process crashes. MediaMTX is a lightweight, battle-tested standalone server that decouples video publishing from downstream consumers (OpenCV, GStreamer, VLC, or future analytics workers) and supports multiple concurrent readers on `rtsp://127.0.0.1:8554/traffic`.
- **Trade-off:** Introduces one additional managed local process (`mediamtx.exe`), mitigated by `video-ingestion/stream_manager.py` handling explicit lifecycle startup, port conflict detection, and graceful shutdown.

## 2. Why FFmpeg Is Used for Publishing

- **Decision:** Use **FFmpeg (`9.0.2-full_build`)** invoked via `subprocess.Popen` argument lists (`shell=False`) in `video-ingestion/ffmpeg_stream.py`.
- **Rationale:** FFmpeg natively handles MP4 demuxing, real-time frame-rate pacing (`-re`), infinite video looping (`-stream_loop -1`), H.264 transcoding, and RTSP interleaved publishing without writing custom framing code.
- **Trade-off:** Software transcoding (`libx264`) uses CPU cycles; in Phase 2 this is acceptable and reliable across test videos, and keeps ingestion uniform before live camera feeds replace MP4 playback.

## 3. Why RTSP Is Selected

- **Decision:** Standardize stream distribution on **RTSP** (`rtsp://127.0.0.1:8554/traffic`).
- **Rationale:** Real-world IP traffic cameras expose RTSP endpoints. Developing against a local RTSP broker lets downstream OpenCV and CV modules use the exact same protocol and reconnection mechanics required in production camera deployments.
- **Trade-off:** Higher protocol complexity than reading local MP4 files directly, requiring explicit timeout, reconnect, and codec negotiation handling.

## 4. Why TCP Transport Is Preferred Initially

- **Decision:** Configure `rtsp_transport=tcp` in both `ffmpeg_stream.py`, `rtsp_receiver.py` (`OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"`), and GStreamer (`protocols=tcp`).
- **Rationale:** RTSP over TCP interleaves RTP media packets inside the established TCP connection. This eliminates UDP packet loss, out-of-order frame corruption, and Windows firewall/NAT port-blocking issues on UDP ports (`8000`/`8001`), ensuring clean H.264 keyframes for subsequent vehicle detection.
- **Trade-off:** Slightly higher head-of-line latency under severe network congestion compared to UDP, which is negligible on localhost (`127.0.0.1`) and preferable to corrupted macroblocks on LAN streams.

## 5. Why OpenCV (`cv2.CAP_FFMPEG`) Is Used as the Initial Primary Receiver

- **Decision:** Use `cv2.VideoCapture(..., cv2.CAP_FFMPEG)` in `video-ingestion/rtsp_receiver.py` as the primary frame consumer feeding Phase 3+ computer vision.
- **Rationale:** PyPI `opencv-python` ships precompiled on Windows with bundled FFmpeg libraries, producing NumPy BGR frames ready for OpenVINO/Ultralytics preprocessing with zero native C++ GStreamer/OpenCV rebuilds.
- **Trade-off:** OpenCV's `VideoCapture` has limited fine-grained pipeline control compared to GStreamer, mitigated by configuring explicit open/read timeouts, `CAP_PROP_BUFFERSIZE=1`, and bounded exponential-backoff reconnection.

## 6. Why GStreamer Is Retained for Multimedia Pipeline Verification

- **Decision:** Verify **GStreamer (`1.28.9`)** (`rtspsrc`, `rtph264depay`, `h264parse`, `avdec_h264`, `videoconvert`, `autovideosink`/`fakesink`/`appsink`) alongside OpenCV.
- **Rationale:** GStreamer provides explicit element-level diagnostics (`gst-launch-1.0`, `gst-inspect-1.0`), hardware decoder flexibility (`d3d11h264dec`), and a clear migration path if future multi-stream pipelines require zero-copy decoding or custom sink routing.
- **Trade-off:** Separate Windows binary footprint (`~1.95 GB`) and manual `PATH` consideration (`%LOCALAPPDATA%\Programs\gstreamer\1.0\msvc_x86_64\bin`).

## 7. Why Software-Based H.264 Encoding (`libx264`, `ultrafast`) Is Selected Initially

- **Decision:** Encode published streams using `libx264` with `-preset ultrafast`, `-tune zerolatency`, and `-pix_fmt yuv420p`.
- **Rationale:** This machine has an Intel Core Ultra 7 255U without an NVIDIA GPU (`nvenc` unavailable). Hardware encoders like `h264_qsv` require explicit driver/SDK verification and can behave inconsistently across driver versions; `libx264` with `ultrafast` + `zerolatency` minimizes encoding latency and guarantees standard `yuv420p` H.264 compatibility across OpenCV and GStreamer decoders.
- **Trade-off:** Higher CPU utilization than hardware QSV encoding, so `ultrafast` is chosen to minimize encoder CPU overhead while preserving resolution.

---

# Technical Decisions — Phase 3 (YOLO Vehicle Detection with Intel OpenVINO)

## 1. Why Intel OpenVINO Is Suitable for This Hardware

- **Decision:** Run exported YOLO detection directly through `openvino.Core()` rather than PyTorch CPU or NVIDIA TensorRT/DeepStream.
- **Rationale:** The Samsung Galaxy Book 5 AI Metal (`Intel Core Ultra 7 255U`, `16 GB RAM`, integrated Intel Graphics + Intel AI Boost NPU, no NVIDIA GPU) cannot run CUDA, TensorRT, or DeepStream. OpenVINO optimizes neural network graphs into OpenVINO IR (`.xml`/`.bin`) natively for Intel x86 AVX/VNNI CPUs and provides a single API across Intel CPU, iGPU, and NPU.

## 2. Why `CPU` Is the Initial Baseline

- **Decision:** Default `OPENVINO_DEVICE` to `CPU`, while validating runtime device enumeration and supporting explicit `--device GPU` / `--device NPU` selection.
- **Rationale:** `CPU` compiled in `0.34s` (vs `13.38s` on iGPU) with zero GPU driver compilation stalls or thermal/shared-VRAM surprises, making it the safest initial baseline. Measured `CPU` inference (`95–105 ms`) proves the full pipeline end-to-end while highlighting the exact gap relative to `12.5 fps` (`80 ms/frame` budget) that motivates evaluating `GPU` (`17.6 ms`) or `NPU` (`20.0 ms`) in later tuning.

## 3. Why `YOLO26s` Was Selected

- **Decision:** Retain initial candidate `YOLO26s` (`19.5 MB` `.pt`, `20.9 GFLOPs`) instead of dropping to `YOLO26n`.
- **Rationale:** `ultralytics==8.4.226` natively includes `YOLO26s` weights and exports cleanly to FP32 OpenVINO IR (`36.7 MB`), detecting cars in `videos/traffic.mp4` with strong confidence (`up to 0.950` on sampled frames) and ~`95–105 ms` CPU inference latency.

## 4. Model Export Decisions (FP32 First, Direct `ov.Core`)

- **Decision:** Export to **FP32** OpenVINO IR (`half=False`, static `640x640` input) and run inference directly through `openvino.Core()` rather than wrapping `ultralytics.YOLO` at runtime.
- **Rationale:** Static FP32 IR guarantees broad compatibility across CPU/iGPU/NPU without FP16 overflow or INT8 calibration drift. Using `openvino.Core()` + OpenCV/NumPy directly avoids importing PyTorch (`~126 MB` runtime footprint) during live detection runs and exposes explicit pre/postprocessing and timing telemetry.
- **Trade-off:** Requires implementing letterbox preprocessing, top-class-first filtering, and OpenCV NMS explicitly in `preprocessing.py` and `detector.py`, verified against `metadata.yaml` and unit/integration tests.

## 5. Frame-Processing Strategy

- **Decision:** Process frames sequentially in both Mode A (local MP4) and Mode B (live RTSP with `CAP_PROP_BUFFERSIZE=1` and bounded reconnection) without spawning unbounded frame queues.
- **Rationale:** Sequential processing preserves 100% deterministic frame coverage on local MP4 (`377/377` frames) and prevents OOM memory growth on 16 GB RAM when CPU inference (`~96–105 ms`) is slower than incoming video FPS (`12.5 fps` = `80 ms/frame`).
- **Trade-off:** Under sustained RTSP streaming on CPU, `VideoCapture` buffer depth `1` or FFmpeg internal buffering determines latency; moving to `GPU`/`NPU` or introducing a drop-oldest single-slot reader thread is straightforward if higher-FPS cameras (`30 fps`) are connected later.

## 6. Current Limitations of the Detection Pipeline

- **Frame-level counts only:** Without tracking (ByteTrack), one stationary or moving vehicle generates one detection per frame (`148` Car detections across `111` frames in `traffic.mp4`).
- **No ground-truth accuracy benchmark:** Detection quality is confirmed visually/programmatically on `traffic.mp4`, not scored with mAP against labeled ground truth.
- **Output codec choice (`mp4v`):** OpenCV's built-in `mp4v` (`mpeg4`) writer is used instead of `avc1` to avoid missing external OpenH264 DLL errors on Windows; verified decodable by `ffprobe` and `cv2.VideoCapture`.

---

# Technical Decisions — Phase 4 (SORT Multi-Object Tracking & Line-Crossing Counting)

## 1. Why SORT Was Selected Over Alternatives

- **Decision:** Implement **SORT (Simple Online and Realtime Tracking)** rather than ByteTrack, DeepSORT, or claiming NVIDIA NvDCF.
- **Rationale:** The Elansol Technologies assignment requires **NvDCF or SORT**. Since NvDCF belongs to NVIDIA DeepStream (unavailable without NVIDIA GPU/CUDA), SORT is the assignment-compliant tracking algorithm for our OpenVINO pipeline. We explicitly distinguish SORT from NvDCF and OpenVINO from DeepStream.
- **Trade-off:** SORT omits DeepSORT appearance Re-ID embeddings and ByteTrack low-score second-stage recovery, keeping runtime overhead tiny (`0.12 ms/frame`) at the expense of higher ID-switch risk during long occlusions.

## 2. Class-Consistent Hungarian Association

- **Decision:** Enforce `det_class_id == track_class_id` inside `associate_detections_to_tracks` before running `scipy.optimize.linear_sum_assignment` on `-IoU`.
- **Rationale:** Prevents a truck overtaking or overlapping a car from hijacking the car's `track_id` and corrupting per-class analytics.

## 3. Separate `kalman_filter.py` and `association.py`

- **Decision:** Split 7-state Kalman box prediction (`kalman_filter.py`), IoU + Hungarian matching (`association.py`), and track lifecycle management (`sort_tracker.py`).
- **Rationale:** Allows deterministic unit testing of Kalman velocity prediction, exact IoU matrices, and Hungarian assignment independently from end-to-end tracker lifecycle state.

## 4. Signed-Distance Hysteresis & Per-Track State in `LineCounter`

- **Decision:** Use signed perpendicular distance from directed segment `P1 -> P2` with a `CROSSING_HYSTERESIS` dead-band (`8.0 px`), segment projection bounds (`[0, 1]`), and permanent per-track `has_crossed` state on confirmed tracks only.
- **Rationale:** Prevents noisy unconfirmed false-positive tracks, bounding-box jitter directly over the line, off-segment crossings, and duplicate counting when a vehicle lingers or reverses.
- **Trade-off:** A track must be observed on one committed side (`|d| >= 8.0`) before moving to the opposite committed side (`|d| >= 8.0`); very fast vehicles that appear for `< min_hits` frames before crossing would not be confirmed until after passing the line unless `SORT_MIN_HITS` is tuned appropriately.

---

# Technical Decisions — Phase 5 (Body-Part Segmentation & Masked Color Classification)

## 1. Genuine Body-Part Segmentation Over Color/Heuristic Car Cropping

- **Decision:** Run `OpenVINOBodyPartSegmenter` (`Majorburn/yolov11-carparts-seg` exported to OpenVINO FP32 IR) on every SORT-updated vehicle crop, partitioning its 23 part classes strictly into **painted body** (13 classes: `hood`, `front_bumper`, `back_bumper`, `trunk`, `tailgate`, doors, mirrors), **excluded** (9 classes: `front_glass`, `back_glass`, `wheel`, lights), and **ignored** (`object`).
- **Rationale:** Passing unmasked vehicle bounding-box crops or whole-car silhouettes (`object`) exposes color models to dark tinted windshields, tires, headlights, shadows, and asphalt roads. Ignoring the `object` class and subtracting `exclusion_mask` ensures `painted_body_mask` isolates genuine painted surface panels whenever visible.
- **Trade-off:** Steep overhead traffic angles that diverge from `carparts-seg`'s street-level view can occasionally miss painted panels or include unannotated glass edges; addressed conservatively via `evaluate_mask_quality` (`Unknown` fallback) rather than falling back to whole-box color guesses.

## 2. Training a Dedicated Masked-Body Classifier Over Zero-Shot Whole-Car Models

- **Decision:** Train `MobileNetV3-Large` (`160x160`, OpenVINO FP32 IR) strictly on segmented painted-body cutouts (all excluded/background pixels zeroed to `(0, 0, 0)`), replacing the zero-shot `piotreksl/vehicle-color-recognition` (`efficientnet_b4`) candidate.
- **Rationale:** Empirical testing showed `piotreksl` suffered severe domain shift when excluded pixels were zeroed or neutralized (`~50%` masked accuracy, predicting `"black"` or `"grey"` from background fill and `"pink"` (`0.87`) on an overcast red sedan in `traffic.mp4`). Training directly on masked body cutouts eliminated fill-color bias, raised held-out masked test accuracy to `83.33%` (`84.15%` confidence-gated), accurately classified `traffic.mp4` Track `#3` as `Red (0.9418)`, and cut per-crop OpenVINO inference latency to `~6.15 ms`.
- **Trade-off:** `WandererGuy/vehicle-color-classification-dataset` defines 11 color classes without a separate `Silver` label, so metallic silver paint under cool sky glare falls near `White`, `Grey`, or pale `Blue`. Adding a dedicated `Silver` dataset split later only requires retraining via `scripts/train_masked_color_classifier.py`.

## 3. Structural Masking Contract (`MaskingContractError`)

- **Decision:** Enforce non-body pixel zeroing inside `build_masked_body_payload()` and verify `(masked_crop_bgr[~painted_body_mask] == 0)` via `verify_masked_input_invariant()` inside `OpenVINOVehicleColorClassifier` before inference.
- **Rationale:** Guarantees mathematically that modifying excluded pixels (`exclusion_mask` or background) leaves the exact `(1, 3, 160, 160)` float32 tensor bit-identical and prevents callers from accidentally passing raw unmasked vehicle crops.

## 4. Separation of Quality-Gated Frame Output vs Track-Level Temporal EMA Aggregation

- **Decision:** Short-circuit invalid masks to `Unknown` (`classifier_called=False`), enforce `color_confidence_threshold=0.35`, and smooth valid class probability distributions per SORT `track_id` inside `TrackColorAggregator` using Exponential Moving Average (`ema_alpha=0.40`).
- **Rationale:** Invalid or occluded frames (e.g., Frame `#66` entering edge) neither fabricate frame-level colors nor corrupt an established track's accumulated color (`White` / `Red`), preserving track identity continuity from `SORTTracker` through live overlays and analytics summaries.

---

# Technical Decisions — Phase 6 & Phase 7 (PostgreSQL 19.0 Persistence & FastAPI REST API)

## 1. Single Shared `psycopg_pool.ConnectionPool` Singleton Across Writer & API

- **Decision:** Manage one thread-safe `psycopg_pool.ConnectionPool` (`DB_MIN_CONNECTIONS=1`, `DB_MAX_CONNECTIONS=5`, `dict_row`, `statement_timeout`) in `backend/database.py` reused by both `CrossingPersistenceManager` (Phase 6) and `AnalyticsRepository` (Phase 7), initialized via FastAPI `lifespan` and closed cleanly on shutdown.
- **Rationale:** Avoids duplicate connection pools exhausting PostgreSQL worker slots, handles idle connection validation (`ConnectionPool.check_connection`), keeps SQLAlchemy optional for lightweight SQLite unit tests, and eliminates per-request TCP/TLS/SCRAM handshake latency (`SELECT 1` latency drops from `~103 ms` cold to `~1.2 ms` pooled).

## 2. Bounded Async Writer Queue With Deterministic UUIDv5 & Composite Idempotency

- **Decision:** Offload database writes in `CrossingPersistenceManager` to a daemon background worker reading from a bounded `queue.Queue(maxsize=256)` paired with a synchronized `_pending_records` buffer, writing via `INSERT ... ON CONFLICT ON CONSTRAINT uq_crossing_run_line_track DO UPDATE` and a deterministic `event_uuid` (`uuid5`).
- **Rationale:** Decouples CV video frame loops from transient PostgreSQL latency spikes, bounds memory on prolonged DB outages without crashing frame processing, allows post-crossing track color refinement without duplicating event rows, and flushes buffered events before closing runs.

## 3. Parameterized Analytical SQL & Strict Allowlisted Timeline Granularity

- **Decision:** Execute read analytics directly in PostgreSQL (`backend/repositories/analytics_repository.py`) using `%s` bound filter clauses, explicit `COALESCE(NULLIF(BTRIM(vehicle_color), ''), 'Unknown')`, scoped `COUNT(DISTINCT (run_id, track_id))`, and a typed `TimelineInterval` enum allowlist (`minute`, `hour`, `day`) driving UTC `DATE_TRUNC`.
- **Rationale:** Prevents SQL injection by construction, preserves Phase 5 `"Unknown"` quality-gated observations accurately, prevents SORT track ID collisions across runs (where each new run restarts `track_id=1`), and guarantees deterministic UTC pagination order (`event_timestamp DESC, id DESC`).

---

# Technical Decisions — Phase 8 (React + Vite Dashboard & Full-Stack Integration)

## 1. CSS Design Tokens + Pure CSS Modules Without Additional UI/Motion Dependencies

- **Decision:** Build Dark Slate default (`[data-theme="dark"]`) and Light Operations (`[data-theme="light"]`) themes purely via CSS custom properties (`tokens.css`, `ui.module.css`, `layout.module.css`) and CSS transitions rather than installing Tailwind, MUI, or Framer Motion.
- **Rationale:** Keeps the bundle lightweight (`16.07 KB` CSS gzip `3.94 KB`), enforces consistent tabular telemetry styling (`tabular-nums`, `JetBrains Mono` + `Space Grotesk` + `IBM Plex Sans`), prevents competing UI styling systems, and executes zero-flash pre-paint theme restoration via inline script in `index.html`.

## 2. Sequential Visibility-Aware `usePollingResource` Hook With Stale-Data Preservation

- **Decision:** Implement sequential `setTimeout` scheduling (triggered only after the previous Axios request finishes) with `AbortController` cancellation, `inFlight` exclusion, `document.hidden` visibility pause, and preserved `data` during refresh errors (`isStale: true`).
- **Rationale:** Prevents overlapping network queues when backend or PostgreSQL stalls, eliminates silent polling when tabs are backgrounded, and keeps operators informed via stale-data / HTTP `503 DATABASE_UNAVAILABLE` banners without wiping previously loaded tables and charts.

## 3. Honest Browser Stream Inspection Over Synthetic Video Placeholders

- **Decision:** Read `stream_playback` flags dynamically from `video-ingestion/mediamtx.yml` via `GET /api/v1/health` (`hls: false`, `webrtc: false`, `rtsp: true`).
- **Rationale:** Preserves Phase 2 `mediamtx.yml` compatibility (`test_mediamtx_configuration_available_and_valid`) while transparently informing operators why browsers cannot play `rtsp://127.0.0.1:8554/traffic` directly, surfacing exact MediaMTX HLS/WebRTC requirements alongside live PostgreSQL crossing telemetry rather than showing a fake static video.

## 4. Additive Read-Only `/api/v1/runs` Endpoint Backing Pipeline Runs View

- **Decision:** Add read-only `GET /api/v1/runs` and `GET /api/v1/runs/{run_id}` endpoints (`backend/api/v1/runs.py`) reusing the existing shared `psycopg_pool` repository.
- **Rationale:** Exposes genuine PostgreSQL `pipeline_runs` metadata (model provenance, device, frame/track/crossing counts, status, duration) directly to the Pipeline Runs page without changing any existing Phase 1–7 endpoints or CV pipeline contracts.

---

# Technical Decisions — Midnight Circuit UI Redesign & Browser WebRTC Playback

## 1. MediaMTX Native WebRTC WHEP (`:8889/traffic/whep`) Alongside RTSP (`:8554/traffic`)

- **Decision:** Enable MediaMTX `v1.22.0` built-in WebRTC server (`webrtc: true`, `:8889` HTTP WHEP + `:8189` UDP/TCP ICE with `webrtcAdditionalHosts: ["127.0.0.1"]` and empty STUN `webrtcICEServers2: []`) alongside existing H.264 RTSP ingestion (`rtsp: true`, `:8554/traffic`), while consuming it natively in React via browser `RTCPeerConnection` and SDP HTTP `POST`/`DELETE` in `WebRtcStreamPlayer.jsx`.
- **Rationale:** Zero external browser media dependencies (no `hls.js` or transcoding daemon required because `ffmpeg_stream.py` already encodes zero-latency H.264 `yuv420p` without B-frames), ultra-low local latency, explicit session cleanup via WHEP `DELETE`, and full preservation of Phase 2 OpenCV/GStreamer RTSP capture.

## 2. Distinct Multi-Signal `/api/v1/health/stream` Probe Diagnostics

- **Decision:** Introduce `GET /api/v1/health/stream` (`backend/api/v1/health.py`, `backend/services/analytics_service.py`) combining MediaMTX port reachability, real RTSP `DESCRIBE` stream verification on `/traffic`, browser WebRTC WHEP readiness (`available`, `waiting_for_stream`, `unavailable`), and PostgreSQL active `pipeline_runs` counts.
- **Rationale:** Prevents conflating an active MediaMTX listener with a live video feed, eliminates unnecessary failing WHEP retries when FFmpeg is offline, and ensures UI status badges only report green when video frames are genuinely publishable.

## 3. White Neumorphic Indigo Palette, Pastel Indicators, and Dark Carbon Counterpart

- **Decision:** Default the dashboard to a white neumorphic indigo palette (`#F5F6FA` canvas, `#FFFFFF` sidebar and panels, `#403DA8` active navigation & primary indigo, `#7569E8` violet accent, pastel icon wells `#DCEBFA`/`#DDF5EC`/`#FDF1DC`/`#FCE8EA`) with a redesigned Obsidian-Carbon dark counterpart (`#12131A` canvas, `#1B1C27` panels, `#7569E8` indigo/violet accents), cohesive soft raised/inset shadows (`--shadow-panel`, `--neu-raised`, `--neu-inset`), collapsible navigation (`228px` <-> `76px` with stacked collapsed header preventing icon/button overlap), and `<details>` disclosures for advanced technical provenance.
- **Rationale:** Matches executive automotive telemetry clarity, separates active/inactive status visually without cluttered YAML blocks or blue-grey gloom, honors `prefers-reduced-motion`, and adds optional SVG KPI sparklines computed strictly from real backend timeline buckets.

## 4. Shared Chart Design System, Custom Tooltip & Chronological Zero-Fill Normalization

- **Decision:** Standardize Recharts visualizations around `chartTheme.js` (Indigo `#403DA8` + Teal `#1F9D8B` light / `#857BF2` + `#36B88D` dark), reusable neumorphic `<ChartTooltip />`, horizontal rounded bar comparisons (`DirectionSplitChart`, `VehicleClassChart`), and ring+legend `VehicleColorChart` preserving `Unknown`. Normalize timeline buckets via `transformTimelineBuckets()` to sort strictly ascending UTC and insert explicit `0`-count entries for bounded intermediate idle buckets (e.g., `15:00 UTC` between `14:00 UTC` `[5, 6]` and `16:00 UTC` `[2, 2]`).
- **Rationale:** PostgreSQL `GROUP BY date_trunc(...)` naturally omits empty time buckets, causing sparse charts to draw a misleading downward slope across zero-activity intervals; explicit zero-filling preserves total counts identically while honestly reflecting idle hours/minutes and marking zero intervals clearly in tooltips.
