# Interview Preparation — Video Ingestion & RTSP (Phase 2)

### 1. What is RTSP?
**RTSP (Real Time Streaming Protocol)** is an application-layer network control protocol (RFC 2326 / RFC 7826) used to establish, control, and tear down real-time media sessions (`DESCRIBE`, `SETUP`, `PLAY`, `PAUSE`, `TEARDOWN`). It negotiates media streams (typically carried over RTP/RTCP) between servers, IP cameras, publishers, and clients.

### 2. What is MediaMTX?
**MediaMTX** (formerly `rtsp-simple-server`) is a zero-dependency, ready-to-run media server and RTSP/RTMP/HLS/WebRTC router. In this project, MediaMTX runs on `127.0.0.1:8554` (`video-ingestion/mediamtx.yml`) and acts as the central RTSP broker: FFmpeg publishes frames to `/traffic`, and OpenCV or GStreamer clients subscribe to that same path.

### 3. What is FFmpeg?
**FFmpeg** is a cross-platform multimedia framework and CLI tool for decoding, encoding, transcoding, muxing, demuxing, and streaming audio/video. Here, `video-ingestion/ffmpeg_stream.py` uses FFmpeg (`-re -stream_loop -1 -i <mp4> -c:v libx264 -preset ultrafast -tune zerolatency -f rtsp -rtsp_transport tcp`) to simulate a live camera stream from an MP4 file.

### 4. What is GStreamer?
**GStreamer** is a pipeline-based multimedia framework where modular elements (sources, demuxers, depayloaders, parsers, decoders, converters, and sinks) are linked together. In Phase 2, we verified GStreamer `1.28.9` plugins (`rtspsrc`, `rtph264depay`, `h264parse`, `avdec_h264`, `videoconvert`, `autovideosink`, `fakesink`) as an independent RTSP receiver and diagnostic tool.

### 5. What is the difference between RTSP and HTTP?
- **RTSP** is stateful and designed specifically for low-latency real-time streaming control (`SETUP`/`PLAY`/`TEARDOWN`), separating session control from RTP packet delivery and avoiding buffering large segments before playback.
- **HTTP** is stateless request/response over TCP optimized for reliable file transfer or segmented streaming (like HLS/DASH), which introduces multi-second segment latency unsuitable for real-time traffic analytics.

### 6. What is video encoding?
Video encoding compresses raw uncompressed video frames (which would require hundreds of megabytes per second at 1080p RGB) into a compact bitstream by exploiting spatial redundancy (within a frame) and temporal redundancy (predicting changes between consecutive frames using I, P, and B frames).

### 7. What is H.264?
**H.264 (MPEG-4 AVC)** is a widely supported block-oriented video compression standard. It achieves high compression efficiency with universal hardware/software decoder support across FFmpeg, OpenCV, GStreamer, MediaMTX, and IP cameras. We use `libx264` with `-tune zerolatency` and `-pix_fmt yuv420p` so frames arrive with minimal buffering and maximum decoder compatibility.

### 8. What is the difference between a video publisher and receiver?
- **Publisher (`ffmpeg_stream.py`):** Reads media from a source (MP4/camera), encodes it, and pushes an active RTSP `ANNOUNCE`/`RECORD` stream *into* the MediaMTX server.
- **Server / Broker (`mediamtx`):** Accepts the incoming stream and distributes it to zero or more clients.
- **Receiver (`rtsp_receiver.py` / `gst-launch-1.0`):** Connects as an RTSP `PLAY` client, pulls the stream from MediaMTX, decodes packets back into raw frames, and passes them for display or CV inference.

### 9. What is an RTSP stream URL?
An RTSP URL identifies the protocol, host, port, and stream path on a streaming server—for example `rtsp://127.0.0.1:8554/traffic`, where `rtsp` is the scheme, `127.0.0.1` is the MediaMTX host, `8554` is the RTSP port, and `/traffic` is the configured stream path in `mediamtx.yml`.

### 10. Why use TCP transport?
When RTSP negotiates **TCP interleaved transport** (`rtsp_transport=tcp`), RTP media packets travel over the same reliable TCP socket as RTSP control messages. This prevents UDP packet drops, firewall blocking on ephemeral UDP ports (`8000`/`8001`), and gray/corrupted H.264 P-frames caused by lost UDP packets.

### 11. How does OpenCV receive a video stream?
`cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)` delegates RTSP demuxing and H.264 decoding to OpenCV's bundled FFmpeg backend (configured via `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"`). Calling `cap.read()` pulls the next decoded frame as a BGR NumPy `ndarray` (`height x width x 3`) ready for display (`cv2.imshow`) or downstream OpenVINO inference.

### 12. What happens when an RTSP connection is interrupted?
If MediaMTX stops or FFmpeg drops, `cap.read()` returns `(False, None)`. Instead of spinning in an infinite tight loop or crashing silently, `rtsp_receiver.py` counts consecutive failed reads up to `consecutive_failure_limit`, releases the stale `VideoCapture`, sleeps with bounded exponential backoff (`reconnect_delay_seconds` capped at `max_reconnect_delay_seconds`), checks TCP reachability, and attempts clean reconnection up to `max_reconnect_attempts` before raising an actionable `RTSPReceiverError`.

---

# Interview Preparation — Object Detection & OpenVINO (Phase 3)

### 1. What is object detection?
Object detection is a computer vision task that simultaneously localizes objects within an image (via bounding box coordinates `[x1, y1, x2, y2]`) and classifies each object into a predefined category (e.g., `Car`, `Motorcycle`, `Bus`, `Truck`) with a confidence score.

### 2. How does YOLO architecture work at a high level?
**YOLO (You Only Look Once)** is a single-stage object detector. Unlike two-stage detectors (like Faster R-CNN) that propose regions first and classify them second, YOLO passes the resized image (`640x640`) through a convolutional backbone, multi-scale feature neck, and detection head in a single forward pass—predicting candidate bounding boxes (`cx, cy, w, h`) and class probabilities across a dense grid (`8400` anchors at `640x640` stride 8/16/32) simultaneously.

### 3. What is Intel OpenVINO?
**OpenVINO (Open Visual Inference and Neural Network Optimization)** is Intel's cross-device inference runtime and model optimization toolkit. It executes Intermediate Representation (IR) models (`.xml` graph topology + `.bin` weights) efficiently on Intel CPUs (using AVX/VNNI instructions), integrated GPUs, and NPUs without requiring NVIDIA CUDA or TensorRT.

### 4. How does model export and OpenVINO inference work in this project?
During preparation, `YOLO26s` (`.pt`) is exported once via Ultralytics (`format="openvino", half=False, imgsz=640`) into `models/detection/openvino/yolo26s.xml`, `yolo26s.bin`, and `metadata.yaml`. At runtime, `OpenVINOVehicleDetector` (`computer-vision/detection/detector.py`) loads `yolo26s.xml` via `ov.Core().compile_model(..., "CPU")` without loading PyTorch, passes preprocessed `(1, 3, 640, 640)` tensors to `infer_request.infer(...)`, and decodes the `(1, 84, 8400)` output tensor.

### 5. What are bounding boxes?
Bounding boxes are axis-aligned rectangles enclosing detected objects, represented either as center-size `[cx, cy, w, h]` in raw YOLO model output or corner coordinates `[x1, y1, x2, y2]` in original image pixel space (`0 <= x1 < x2 <= width`, `0 <= y1 < y2 <= height`).

### 6. What are confidence scores?
A confidence score in `[0.0, 1.0]` represents the detector's estimated probability that a predicted box contains a specific object class. In `computer-vision/config.py`, `CONFIDENCE_THRESHOLD` defaults to `0.25` (`25%`), discarding weak background noise before NMS.

### 7. What are IoU and NMS?
- **IoU (Intersection over Union)** measures spatial overlap between two boxes: `Area(A ∩ B) / Area(A ∪ B)`.
- **NMS (Non-Maximum Suppression)** removes duplicate overlapping boxes predicting the same object: it sorts boxes by confidence descending, keeps the highest-confidence box, and suppresses any box of the same class whose IoU exceeds `IOU_THRESHOLD` (`0.45` via `cv2.dnn.NMSBoxes`).

### 8. What happens during preprocessing and postprocessing?
- **Preprocessing (`preprocessing.py`):** Aspect-ratio-preserving letterbox resize to `640x640` with `(114, 114, 114)` padding, BGR→RGB conversion, `HWC → NCHW`, and `float32` scaling (`1/255.0`).
- **Postprocessing (`detector.py`):** Selects each anchor's highest-scoring class first, filters by `confidence_threshold` and verified vehicle classes (`Car`, `Motorcycle`, `Bus`, `Truck`), runs per-class NMS, un-letterboxes boxes back to `(768, 432)`, and clamps coordinates within frame bounds.

### 9. What are the trade-offs of CPU inference?
Running FP32 `YOLO26s` on the Intel Core Ultra 7 255U `CPU` compiles almost instantly (`0.34s`) and runs reliably (`~95–105 ms/frame`, `~8.8 fps` full pipeline), which is slightly slower than `12.5 fps` real-time video. Intel `GPU` (`17.6 ms` inference) and `NPU` (`20.0 ms` inference) offer much lower latency after a longer initial compile (`13.38s` on GPU) once thoroughly validated.

### 10. What is the difference between FPS and latency?
- **Latency** is the end-to-end time taken to process a single frame (`~104.8 ms` inference / `~113.6 ms` total per frame on `CPU`).
- **FPS (Frames Per Second)** is throughput (`1000 / avg_processing_ms ≈ 8.80 fps`). Lower per-frame latency increases throughput FPS, though RTSP startup delays or source frame pacing can make pipeline FPS lower than raw `1000 / inference_ms`.

### 11. What is the difference between detection and tracking?
**Detection** identifies vehicles independently in every single frame with no memory across frames (yielding `148` frame-level `Car` detections across `111` frames in `traffic.mp4`). **Tracking** (Phase 4, SORT — chosen for assignment compliance alongside OpenVINO) associates detections across consecutive frames into persistent track IDs so each unique vehicle is tracked over time and counted only once when crossing a boundary line.

### 12. How does a decoded RTSP frame reach YOLO in this codebase?
1. `FFmpegPublisher` (`ffmpeg_stream.py`) encodes `videos/traffic.mp4` (`libx264`) and pushes H.264 packets to MediaMTX (`rtsp://127.0.0.1:8554/traffic`).
2. `DetectionPipeline` (`pipeline.py`) connects using `cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)` with `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"` and `CAP_PROP_BUFFERSIZE=1`.
3. `cap.read()` returns a decoded `(432, 768, 3)` BGR NumPy frame, which is passed directly to `OpenVINOVehicleDetector.detect(frame)`, preprocessed into `(1, 3, 640, 640)`, executed by OpenVINO, filtered, and rendered via `draw_detections()`.

---

# Interview Preparation — SORT Tracking & Line-Crossing Analytics (Phase 4)

### 1. What is the difference between YOLO object detection and SORT tracking?
**YOLO** detects objects independently in every frame (`148` frame-level `Car` boxes in `traffic.mp4`) without knowing whether a box in frame `t` is the same car from frame `t-1`. **SORT** links detections across time into persistent `track_id`s (`4` confirmed vehicles in `traffic.mp4`), maintaining state and motion history across frames.

### 2. Why was SORT selected for this project?
The assignment specifies **NvDCF or SORT**. Because NvDCF is tied to NVIDIA DeepStream (unsupported without an NVIDIA GPU), **SORT** provides the assignment-compliant tracking implementation alongside Intel OpenVINO, adding only `~0.12 ms/frame` overhead on CPU.

### 3. How does Kalman filtering work in SORT?
`KalmanBoxTracker` (`kalman_filter.py`) models each vehicle with a 7-dimensional constant-velocity state `[u, v, s, r, du, dv, ds]` (`center x`, `center y`, `area s`, `aspect ratio r`, and velocities `du, dv, ds`). In every frame, `predict()` projects where the vehicle should be based on prior velocity, and `update()` blends the predicted box with the matched YOLO detection via Kalman gain `K`.

### 4. What is Intersection over Union (IoU) in data association?
`compute_iou_matrix` (`association.py`) measures `Area(pred ∩ det) / Area(pred ∪ det)` in `[0.0, 1.0]` between every predicted track box and every current detection box. Higher IoU indicates stronger spatial agreement between where the Kalman filter predicted a vehicle and where YOLO detected it.

### 5. What is Hungarian assignment?
The **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`) solves minimum-cost one-to-one bipartite matching in polynomial time across the `-IoU` cost matrix, finding the globally optimal detection-to-track pairing instead of greedy matching, while gating matches below `SORT_IOU_THRESHOLD` (`0.30`) and rejecting cross-class pairs.

### 6. Explain Track IDs and Track Lifecycle in SORT.
1. **Creation (Tentative):** An unmatched detection initializes a new `KalmanBoxTracker` with a unique `track_id`, `hits=1`, `age=1`, `is_confirmed=False`.
2. **Confirmation:** Once matched consecutively enough times (`hits >= SORT_MIN_HITS`, default `3`), `is_confirmed` becomes `True`.
3. **Coasting:** If YOLO misses a detection for a frame, `time_since_update` increments while Kalman `predict()` carries the box smoothly forward.
4. **Deletion:** If `time_since_update > SORT_MAX_AGE` (`15`), the track is retired to free memory and avoid stale matches.

### 7. How does line-crossing detection determine direction (`A_TO_B` vs `B_TO_A`)?
`LineCounter` computes the signed perpendicular distance `d` from the directed vector `line_start -> line_end`. Points on the negative side (`d <= -hysteresis`) are side `"A"`, and points on the positive side (`d >= +hysteresis`) are side `"B"`. Transitioning from `"A"` to `"B"` yields `A_TO_B`; transitioning from `"B"` to `"A"` yields `B_TO_A` (provided the interpolated crossing point lies along the finite segment).

### 8. How does the system prevent duplicate counting and jitter false positives?
1. Only **confirmed** tracks (`is_confirmed=True`) are evaluated.
2. A **hysteresis margin** (`CROSSING_HYSTERESIS=8.0 px`) ignores small bounding-box oscillations right on the counting line.
3. Each `track_id` stores a `has_crossed` state for `line_id`; once counted, that track can never trigger a second event even if it slows down or reverses back across the line.

### 9. What are the known limitations of SORT?
- **No visual appearance model:** SORT uses only bounding-box motion and IoU overlap, so overlapping vehicles or long occlusions (> `max_age`) can cause **ID switches** or split tracks.
- **Linear constant-velocity assumption:** Rapid acceleration, sharp turns, or sudden camera shakes reduce Kalman prediction accuracy.
- **Sensitivity to detector drops:** Prolonged missed detections exceeding `SORT_MAX_AGE` terminate the track and assign a new ID when the vehicle reappears.

---

# Interview Preparation — Body-Part Segmentation & Masked Color Classification (Phase 5)

### 1. Why shouldn't you run a vehicle color classifier directly on YOLO bounding-box crops?
A vehicle bounding box contains dark windshields, tinted side windows, black rubber tires, headlights, chrome grilles, cast shadows, and asphalt road pixels—often exceeding 40–60% of the box area. A classifier trained on raw boxes can mistakenly infer `"Black"` from dark tires/glass on a white car, or confuse road illumination and specular glare with paint color.

### 2. How does our Phase 5 body-part segmenter separate painted panels from non-body regions?
`OpenVINOBodyPartSegmenter` runs a 23-class `YOLO11n-seg` model trained on `carparts-seg` through OpenVINO, decoding `(1, 59, 8400)` detections/mask coefficients and `(1, 32, 160, 160)` prototype masks. Only the **13 painted body classes** (`hood`, `front_bumper`, `back_bumper`, `trunk`, `tailgate`, doors, mirrors) contribute to `painted_body_mask`; the **9 excluded classes** (windows, wheels, lights) form `exclusion_mask` (`painted_body_mask &= ~exclusion_mask`), and the whole-car `object` class is explicitly ignored.

### 3. Why did zero-shot `efficientnet_b4` (`piotreksl`) fail on segmented body cutouts while `mobilenet_v3_large` succeeded?
`piotreksl/vehicle-color-recognition` was trained strictly on unmasked natural vehicle images. When masked body images replaced background/glass with black `(0, 0, 0)` or neutral gray `(124, 116, 104)`, its global statistics shifted (`~50%` masked accuracy; predicting `"pink"` on an overcast red sedan). Training `MobileNetV3-Large` (`160x160`) directly on segmented painted-body cutouts with canonical `(0, 0, 0)` zeroed exterior eliminated domain mismatch (`83.33%` unseen test accuracy / `84.15%` confidence-gated, `Red` F1 `0.9167`).

### 4. How is the masking invariant enforced in code and proved by tests?
`build_masked_body_payload()` reads vehicle image pixels exclusively at `painted_body_mask == True` and writes them onto a zeroed array. Before running inference, `OpenVINOVehicleColorClassifier` invokes `verify_masked_input_invariant()` to assert every pixel outside `painted_body_mask` is strictly `0` (raising `MaskingContractError` on unmasked inputs). Automated tests overwrite excluded pixels (glass/wheels/road) with neon noise and prove the exact classifier input tensor `(1, 3, 160, 160)` remains bit-for-bit identical, while mutating valid body pixels changes the tensor.

### 5. What happens when segmentation fails or yields too few painted-body pixels?
`evaluate_mask_quality()` validates crop size (`>= 32 px`), non-empty mask (`>= 250 px`), painted-body area ratio (`>= 4%`), and segmentation confidence (`>= 0.20`). Any failure returns `quality.is_valid = False` and skips classifier execution (`classifier_called=False`), returning `"Unknown"` so the system never guesses from noise or glass-only crops.

### 6. How does track-level color aggregation work with SORT?
`VehicleColorPipeline` preserves the exact `track_id` emitted by `SORTTracker` and feeds each valid observation's softmax probability distribution into `TrackColorAggregator` using Exponential Moving Average (`ema_alpha=0.40`). Transient invalid (`Unknown`) or low-confidence frames do not corrupt the running track EMA, stabilizing displayed vehicle colors cleanly across frames.

---

# Interview Preparation — PostgreSQL Integration & FastAPI Backend API (Phases 6 & 7)

### 1. Why share one `psycopg_pool.ConnectionPool` singleton across CV persistence and the REST API?
Creating fresh database connections per crossing event or HTTP request adds ~100 ms of TCP + SCRAM handshake overhead and risks exhausting PostgreSQL connection limits under load. A single bounded `psycopg_pool.ConnectionPool` (`DB_MIN_CONNECTIONS=1`, `DB_MAX_CONNECTIONS=5`) initialized in FastAPI `lifespan` and reused by `CrossingPersistenceManager` keeps steady query latency around `~1.2 ms` while cleanly closing idle connections at shutdown.

### 2. How does the CV pipeline persist crossings without stalling real-time video inference?
`CrossingPersistenceManager` records crossing payloads immediately into a thread-safe in-memory buffer (`_pending_records`) and pushes keys onto a bounded `queue.Queue(maxsize=256)` drained by a background worker thread. If PostgreSQL stalls or briefly disconnects, video frame processing continues without blocking, failed writes roll back cleanly and retry with backoff, and `finish_run()` drains all queued/buffered events before completing the `pipeline_runs` session row.

### 3. How does the database prevent duplicate crossings while still refining vehicle color after a track crosses?
`vehicle_crossing_events` enforces a composite unique constraint `uq_crossing_run_line_track (run_id, line_id, track_id)` alongside a unique `event_uuid` (`UUIDv5`). `upsert_crossing_event` executes PostgreSQL `INSERT ... ON CONFLICT ON CONSTRAINT uq_crossing_run_line_track DO UPDATE` so later EMA-refined color updates modify the existing crossing row in place without incrementing crossing counts or changing its `event_uuid`.

### 4. Why does `distinct_run_tracks` count `COUNT(DISTINCT (run_id, track_id))` instead of `COUNT(DISTINCT track_id)`?
Because SORT assigns sequential `track_id` values starting from `1` on each new `DetectionPipeline` execution (`run_id`). Counting `DISTINCT track_id` across multiple runs would incorrectly merge `track_id=1` from two different videos into one vehicle. Pairing `(run_id, track_id)` keeps per-run SORT IDs isolated and accurate across historical queries.

### 5. How are `Unknown` colors, timezones, and SQL safety handled in the FastAPI analytics endpoints?
All queries use parameterized `%s` placeholders and strict enum/Pydantic validation (`TimelineInterval` allowlist for `DATE_TRUNC`, `start_time <= end_time`, bounded `limit`/`offset`, valid UUIDs). Null or blank colors normalize explicitly to `'Unknown'` (`COALESCE(NULLIF(BTRIM(vehicle_color), ''), 'Unknown')`), timestamps normalize cleanly to UTC, DB connectivity outages return structured HTTP `503` JSON envelopes without credential leaks, and missing event UUIDs return HTTP `404`.

---

# Interview Preparation — React Dashboard & Full-Stack Architecture (Phase 8)

### 1. Why doesn't the Live Monitoring view embed a static MP4 or raw `rtsp://` video tag?
Standard browsers cannot decode raw `rtsp://` streams directly, and `video-ingestion/mediamtx.yml` enables `rtsp: true` on port `:8554` while setting `hls: false` and `webrtc: false`. Rather than faking live video with a looped MP4 file, `GET /api/v1/health` inspects `mediamtx.yml` dynamically so the UI renders an honest unavailability notice with the exact HLS/WebRTC MediaMTX settings needed alongside real PostgreSQL telemetry.

### 2. How does the dashboard prevent overlapping polling loops and flickering on temporary errors?
`usePollingResource` uses a sequential `setTimeout` loop (scheduling the next `15s` timer only after the prior request resolves), tracks `inFlightRef` with `AbortController`, pauses timers automatically when `document.hidden` is true, and transitions failures via `transitionPollFailure()` so existing KPI/table state stays visible under a stale-data or HTTP `503` alert banner.

### 3. How does theme switching stay consistent without a white flash on reload?
A tiny inline `<script>` inside `frontend/index.html` reads `localStorage.va_theme` (defaulting to `'dark'`) and applies `data-theme` to `<html>` before CSS/React mount, while `PreferencesContext` keeps CSS token attributes, `colorScheme`, and `localStorage` synchronized across reloads.
