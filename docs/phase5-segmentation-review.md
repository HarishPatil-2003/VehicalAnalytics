# Phase 5 Segmentation & Masked Color Classification Review

## 1. Pipeline Architecture

Every detected and SORT-tracked vehicle (`time_since_update == 0`) follows a strict sequential pipeline preserving `track_id` end-to-end:

```text
Detected Vehicle Box (YOLO26s OpenVINO + SORT track_id)
        │
        ▼
[1. Vehicle Crop Extraction] (`extract_vehicle_crop`)
        │
        ▼
[2. Genuine Body-Part Segmentation] (`OpenVINOBodyPartSegmenter` — YOLO11n-seg carparts OpenVINO IR)
        ├── Painted-Body Classes (13): back_bumper, back_door, back_left_door, back_right_door,
        │   front_bumper, front_door, front_left_door, front_right_door, hood,
        │   left_mirror, right_mirror, tailgate, trunk
        ├── Excluded Classes (9): back_glass, back_left_light, back_light, back_right_light,
        │   front_glass, front_left_light, front_light, front_right_light, wheel
        └── Ignored Whole-Car Class (1): object (never included in painted_body_mask)
        │
        ▼
[3. Mask Quality Gate] (`evaluate_mask_quality`)
        ├── Fail (empty / <250 px / <4.0% crop area / <0.20 part conf) ──▶ Frame = "Unknown" (classifier skipped)
        └── Pass
               │
               ▼
[4. Strict Masked Body Extraction] (`build_masked_body_payload`)
        │   Copies strictly `painted_body_mask` pixels; all excluded & background pixels = (0, 0, 0).
        │   Enforced by `verify_masked_input_invariant()` (MaskingContractError on unmasked input).
        ▼
[5. Segmented-Body Color Classifier] (`OpenVINOVehicleColorClassifier` — MobileNetV3-Large 160x160 OpenVINO IR)
        │   Frame confidence < 0.35 ──▶ Frame = "Unknown"
        ▼
[6. Track-Level Temporal Aggregation] (`TrackColorAggregator` keyed by SORT `track_id`)
```

---

## 2. Quantitative Evaluation Results

Metrics measured reproducibly via `python .\scripts\evaluate_phase5.py` ([artifacts/phase5_evaluation.json](file:///c:/Users/haris/OneDrive/Desktop/ElansoleAssignment/Vehicle-Analytics/artifacts/phase5_evaluation.json)).

### 2.1 Vehicle Body-Part Segmentation (`carparts-seg`, AGPL-3.0)

| Split | Images | GT Body Images | Valid Mask Rate | Painted-Body IoU | Body Precision | Body Recall | Body F1 | Excluded Part IoU | Mean OpenVINO CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` | 401 | 385 | 0.9975 (400/401) | **0.8349** | 0.8621 | 0.9635 | **0.9100** | **0.8187** | 71.34 ms |
| `test` | 276 | 266 | 0.9964 (275/276) | **0.8402** | 0.8697 | 0.9612 | **0.9132** | **0.8133** | 77.70 ms |

### 2.2 Masked Painted-Body Color Classification (`WandererGuy/vehicle-color-classification-dataset`, Stratified Unseen Test Split)

- **Evaluation Constraint:** All test crops are pre-segmented painted-body masks (`carparts-seg` filtered, excluded parts & background strictly zeroed) from the held-out `15%` test split (`276` samples), never seen during training (`1,273` train / `271` val / `276` test).
- **Unrestricted Top-1 Accuracy:** **83.33%** (`0.8333`), **Macro-F1:** **0.7867**
- **Confidence-Gated (`>= 0.35`) Coverage:** **96.01%** (`11` ambiguous crops gated to `Unknown`), **Accepted Accuracy:** **84.15%** (`0.8415`)
- **OpenVINO Classifier Latency (CPU):** **6.153 ms / crop**
- **Excluded-Pixel Invariance Audit:** **0 / 25 failures** (bit-exact `0.0` tensor delta across perturbed excluded pixels)

| Color Class | Test Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Black | 37 | 0.7222 | 0.7027 | 0.7123 |
| Blue | 29 | 0.9583 | 0.7931 | 0.8679 |
| Brown | 7 | 1.0000 | 0.5714 | 0.7273 |
| Green | 9 | 0.8889 | 0.8889 | 0.8889 |
| Grey | 29 | 0.7308 | 0.6552 | 0.6909 |
| Orange | 4 | 0.4286 | 0.7500 | 0.5455 |
| Pink | 9 | 0.8000 | 0.8889 | 0.8421 |
| Purple | 6 | 0.8000 | 0.6667 | 0.7273 |
| Red | 48 | 0.9167 | 0.9167 | **0.9167** |
| White | 84 | 0.8667 | 0.9286 | **0.8966** |
| Yellow | 14 | 0.7647 | 0.9286 | 0.8387 |

- **Top Test Confusion Pairs:** `Grey -> Black (5)`, `Grey -> White (5)`, `Black -> Grey (4)`, `Black -> White (3)`, `Blue -> Black (3)`, `White -> Grey (3)`.

### 2.3 External Unseen Dataset Sanity Check (`shrenik-jain/vehicle-color-recognition`, MIT, 77 images)

- All `77 / 77` files in `shrenik-jain/vehicle-color-recognition/training_dataset` are solid uniform color swatches (`black1.png`, `blue.jpg`, etc.) rather than vehicle photographs.
- `OpenVINOBodyPartSegmenter` honestly detected zero vehicle body parts (`empty_body_mask: 77/77`), rejected all `77` samples without calling the color classifier, and emitted `Unknown`. This verifies that quality gating prevents non-vehicle patches from producing fabricated color predictions.

---

## 3. End-to-End `videos/traffic.mp4` Results & Visual Debug Review

Running the full Phase 5 pipeline across all `377` frames of `videos/traffic.mp4` (`768x432 @ 12.5 fps`, CPU):
- **Detection + SORT + Counting:** `111` frames with detections, `4` confirmed SORT tracks (`track_id` `1`, `2`, `3`, `6`), `4` line crossings (`A_TO_B: 2`, `B_TO_A: 2`).
- **Color Observations:** `87` valid frame observations, `61` `Unknown` observations (partial entry/exit frames or low-confidence metallic glare).
- **Mean Latencies:** Detection `139.78 ms`, SORT `0.20 ms`, Body Seg + Masked Color `35.16 ms`, End-to-end throughput `5.36 fps`.
- **Track Color Aggregation Results:**
  - **Track ID `#1`** (White Prius): `White` (`0.7819`, `21/34` valid samples)
  - **Track ID `#2`** (Silver/Light-Grey Prius under cool overcast reflection): `Blue` (`0.3922`, `17/42` valid samples)
  - **Track ID `#3`** (Red Sedan): `Red` (`0.9418`, `34/46` valid samples)
  - **Track ID `#4`** (Transient 1-frame detection of Track 1 before track split/exit): `White` (`0.7992`, `1/1`)
  - **Track ID `#5`** (Transient 1-frame detection): `Unknown` (`0.0000`, `0/1`)
  - **Track ID `#6`** (White Car): `White` (`0.6695`, `14/24` valid samples)

### Curated Visual Sample Inspection

All 7 per-sample artifacts (`01_original_crop.png`, `02_raw_segmentation.png`, `03_painted_body_mask.png`, `04_exclusion_mask.png`, `05_masked_body_image.png`, `06_exact_classifier_input.png`, `07_metadata.json`) are stored under `artifacts/phase5_debug/`, with their canonical summary panels archived under `docs/screenshots/`.

#### Sample 1 — Frame #66, Track ID #1 (`empty_body_mask` -> `Unknown`)
![Sample 1 Invalid Mask Panel](screenshots/phase5_sample_01_f066_tid1_invalid.png)
- **Observation:** Vehicle enters at bottom edge; segmenter detects `front_light (0.54)` and `front_glass (0.20)` inside `exclusion_mask`, with `0` painted-body pixels (`empty_body_mask`). Quality gate skips classifier inference (`ClassifierCalled=False`) and returns `Unknown`.

#### Sample 2 — Frame #73, Track ID #1 (`White 85.4%`)
![Sample 2 Track 1 Valid Panel](screenshots/phase5_sample_02_f073_tid1_valid.png)
- **Observation & Limitation Note:** Segmenter identifies `back_glass (0.52)` (top exclusion polygon) and `hood (0.66)` (`24,904 px / 44.7%`), predicting `White (85.4%)`. Under steep overhead angles not common in `carparts-seg`, the Prius rear hatch window inside the lower `hood` polygon was not separately tagged as `back_glass`, showing domain sensitivity between street-level `carparts-seg` training views and elevated overhead cameras.

#### Sample 3 — Frame #184, Track ID #2 (`Unknown` on borderline metallic bumper)
![Sample 3 Track 2 Bumper Panel](screenshots/phase5_sample_03_f184_tid2_valid.png)
- **Observation & Limitation Note:** Segmenter isolates `front_bumper (0.33)` (`3,662 px / 79.0%`). On this frame, cool overcast sky glare (`B > G > R`) split classifier probability across `White`/`Grey`/`Blue` below `0.35`, yielding `FrameColor=Unknown (0.0%)`. Across 42 frames of Track ID `#2`, cool blue-grey tint plus the absence of a dedicated `Silver` class in the 11-class dataset produced an aggregated borderline prediction of `Blue (0.3922)`.

#### Sample 4 — Frame #195, Track ID #3 (`Red 83.1%`, Track Aggregate `Red 94.18%`)
![Sample 4 Track 3 Hood Isolation Panel](screenshots/phase5_sample_04_f195_tid3_valid.png)
- **Observation:** Segmenter isolates `front_glass (0.92)` into the red `exclusion_mask` and `hood (0.42)` into `painted_body_mask` (`4,115 px / 15.0%`). The classifier receives strictly the masked painted hood cutout on `(0, 0, 0)` background and predicts `Red (83.1%)` (stabilizing at `94.18%` across Track #3).

#### Sample 5 — Frame #227, Track ID #4 (`White 79.9%`)
![Sample 5 Track 4 Panel](screenshots/phase5_sample_05_f227_tid4_valid.png)
- **Observation:** Partial `back_door (0.30)` exiting vehicle edge (`4,053 px / 75.7%`) cleanly classified as `White (79.9%)`.

#### Sample 6 — Frame #321, Track ID #6 (`White 88.9%`)
![Sample 6 Track 6 Headlight Exclusion Panel](screenshots/phase5_sample_06_f321_tid6_valid.png)
- **Observation:** Segmenter isolates `front_bumper (0.62)` and subtracts `front_light (0.33)` cleanly via `exclusion_mask`, feeding strictly the painted white bumper surface into OpenVINO (`White 88.9%`).
