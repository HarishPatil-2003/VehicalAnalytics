# Models Directory

This directory stores model artifacts for the Vehicle Analytics system.

## Directory Layout

- `detection/openvino/` — Exported **YOLO26s** FP32 OpenVINO Intermediate Representation (`yolo26s.xml`, `yolo26s.bin`, `metadata.yaml`) used for Phase 3 vehicle detection.
- `segmentation/openvino/` — Exported **carparts-seg YOLO11n-seg** FP32 OpenVINO Intermediate Representation (`carparts_yolo11n_seg.xml`, `carparts_yolo11n_seg.bin`, `metadata.yaml`) used for Phase 5 vehicle body-part segmentation (`Majorburn/yolov11-carparts-seg`, `AGPL-3.0`).
- `classification/openvino/` — Exported **MobileNetV3-Large** FP32 OpenVINO Intermediate Representation (`vehicle_color_classifier.xml`, `vehicle_color_classifier.bin`, `metadata.yaml`) trained strictly on masked painted-body cutouts for Phase 5 vehicle color classification.

## Verified Detection Model (Phase 3)

- **Model:** Ultralytics `YOLO26s` (`v8.4.0` asset via `ultralytics==8.4.226`)
- **Original Weights (Stored on `D:`):** `D:\vehicle-analytics-cache\weights\yolo26s.pt` (`20,422,725` bytes / `19.5 MB`)
- **Exported OpenVINO IR (`models/detection/openvino/`):**
  - `yolo26s.xml` (`365,482` bytes)
  - `yolo26s.bin` (`38,085,584` bytes / `36.3 MB`)
  - `metadata.yaml` (`1,672` bytes)
- **Precision & Shapes:** FP32 (`half=False`), input `[1, 3, 640, 640]`, output `[1, 84, 8400]`, `end2end: false`
- **COCO Vehicle Class Mapping Verified:** `{2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}`

## Verified Body-Part Segmentation Model (Phase 5)

- **Model:** `Majorburn/yolov11-carparts-seg` (YOLO11n-seg trained on `carparts-seg`, `AGPL-3.0`)
- **Exported OpenVINO IR (`models/segmentation/openvino/`):**
  - `carparts_yolo11n_seg.xml` (`357,485` bytes)
  - `carparts_yolo11n_seg.bin` (`11,457,352` bytes / `10.9 MB`)
  - `metadata.yaml` (`961` bytes)
- **Precision & Shapes:** FP32 (`half=False`), input `[1, 3, 640, 640]`, outputs `[1, 59, 8400]` and `[1, 32, 160, 160]`
- **Class Role Partitioning:** `13` painted-body classes (`hood`, `front_bumper`, `back_bumper`, `trunk`, `tailgate`, doors, mirrors), `9` excluded classes (`front_glass`, `back_glass`, `wheel`, lights), `1` ignored whole-car class (`object`).
- **Measured GT Performance (`evaluate_phase5.py`):** `val` (`401` imgs) Body IoU `0.8349` / F1 `0.9100`, `test` (`276` imgs) Body IoU `0.8402` / F1 `0.9132`.

## Verified Masked Color Classification Model (Phase 5)

- **Model Architecture:** `torchvision.models.mobilenet_v3_large` (`160x160` RGB)
- **Training Data & Masking:** Trained strictly on `1,820` `carparts_yolo11n_seg`-segmented painted-body cutouts (`1,273 train / 271 val / 276 unseen test`) from `WandererGuy/vehicle-color-classification-dataset` with all excluded regions (`glass`, `wheels`, `lights`, background) strictly zeroed to `(0, 0, 0)`.
- **Exported OpenVINO IR (`models/classification/openvino/`):**
  - `vehicle_color_classifier.xml` (`189,797` bytes)
  - `vehicle_color_classifier.bin` (`16,815,724` bytes / `16.0 MB`)
  - `metadata.yaml` (`385` bytes)
- **Classes (11):** `black`, `blue`, `brown`, `green`, `grey`, `orange`, `pink`, `purple`, `red`, `white`, `yellow`
- **Reproduce Training & Export:** `python .\scripts\train_masked_color_classifier.py --warmup-epochs 3 --epochs 9 --imgsz 160`
- **Measured Performance:** `83.33%` top-1 accuracy / `0.7867` Macro-F1 on held-out `276` test cutouts (`84.15%` confidence-gated accuracy at `96.01%` coverage; `6.153 ms` OpenVINO CPU latency; `3.93e-06` PyTorch-to-OpenVINO parity).

## How to Download & Regenerate the OpenVINO Model

```powershell
cd C:\Users\haris\OneDrive\Desktop\ElansoleAssignment\Vehicle-Analytics
.\.venv\Scripts\Activate.ps1
$env:YOLO_CONFIG_DIR = "D:\vehicle-analytics-cache\ultralytics"
python -c "from ultralytics import YOLO; m = YOLO(r'D:\vehicle-analytics-cache\weights\yolo26s.pt'); m.export(format='openvino', half=False, imgsz=640)"
Copy-Item "D:\vehicle-analytics-cache\weights\yolo26s_openvino_model\*" -Destination ".\models\detection\openvino\" -Force
```

## Hardware & Inference Notes

- Target development hardware: **Intel Core Ultra 7 255U**, 16 GB RAM, Windows 11, no NVIDIA GPU.
- Initial inference backend: **Intel OpenVINO (`CPU`)**. Runtime discovery also verified `GPU` (`Intel(R) Graphics (iGPU)`) and `NPU` (`Intel(R) AI Boost`), while `CPU` remains the default baseline.
- NVIDIA CUDA / TensorRT / DeepStream artifacts are **not** used.
- Large model weights (`*.pt`, `*.onnx`, `*.xml`, `*.bin`) are excluded in `.gitignore`.
