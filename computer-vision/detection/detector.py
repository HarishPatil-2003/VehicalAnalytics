"""YOLO vehicle detector running on Intel OpenVINO runtime."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
import openvino as ov  # noqa: E402

from config import (  # noqa: E402
    DEFAULT_COCO_VEHICLE_CLASSES,
    TARGET_VEHICLE_CLASS_NAMES,
    DetectionConfig,
)
from .preprocessing import LetterboxInfo, preprocess_frame, scale_boxes_to_original


class DetectorError(RuntimeError):
    """Raised when model loading, device initialization, or inference fails."""


@dataclass(frozen=True)
class Detection:
    """Structured vehicle detection bounding box in original image coordinates."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class DetectionResult:
    """Per-frame detection output with timing telemetry."""

    detections: list[Detection]
    inference_time_ms: float
    preprocess_time_ms: float
    postprocess_time_ms: float
    frame_width: int
    frame_height: int
    device: str


def discover_openvino_devices() -> list[str]:
    """Discover OpenVINO execution devices genuinely available at runtime."""
    core = ov.Core()
    return list(core.available_devices)


def load_model_class_names(model_xml_path: Path) -> dict[int, str]:
    """Parse class index -> class name mapping from `metadata.yaml` beside `.xml`.

    Uses standard-library parsing so OpenVINO inference requires no PyYAML dependency.
    """
    metadata_path = model_xml_path.with_name("metadata.yaml")
    if not metadata_path.is_file():
        return {}

    names: dict[int, str] = {}
    in_names_section = False
    entry_pattern = re.compile(r"^\s+(\d+)\s*:\s*(.+?)\s*$")

    for raw_line in metadata_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if re.match(r"^names\s*:\s*$", raw_line):
            in_names_section = True
            continue
        if in_names_section:
            if not raw_line.startswith(" "):
                break
            match = entry_pattern.match(raw_line)
            if match:
                cls_id = int(match.group(1))
                cls_label = match.group(2).strip().strip("\"'")
                names[cls_id] = cls_label
    return names


def build_vehicle_class_filter(
    model_names: dict[int, str],
    target_names: dict[str, str] | None = None,
    fallback_classes: dict[int, str] | None = None,
) -> dict[int, str]:
    """Map model class IDs to canonical vehicle labels using verified model metadata."""
    targets = target_names if target_names is not None else TARGET_VEHICLE_CLASS_NAMES
    normalized_targets = {k.strip().lower(): v for k, v in targets.items()}

    if not model_names:
        if fallback_classes is not None:
            return dict(fallback_classes)
        return dict(DEFAULT_COCO_VEHICLE_CLASSES)

    matched: dict[int, str] = {}
    for cls_id, raw_label in model_names.items():
        key = raw_label.strip().lower()
        if key in normalized_targets:
            matched[cls_id] = normalized_targets[key]

    if not matched:
        raise DetectorError(
            "Model class metadata does not contain any expected vehicle categories "
            f"({list(targets.values())}). Found model names: {model_names}"
        )
    return matched


class OpenVINOVehicleDetector:
    """Vehicle detector executing exported YOLO OpenVINO IR models via `ov.Core`."""

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config if config is not None else DetectionConfig()
        self.core = ov.Core()
        self.available_devices = list(self.core.available_devices)
        self.device = self._validate_device(self.config.device)

        xml_path = self.config.openvino_model_xml
        bin_path = xml_path.with_suffix(".bin")
        if not xml_path.is_file():
            raise DetectorError(
                f"OpenVINO model XML not found: {xml_path}. Export the YOLO model first."
            )
        if not bin_path.is_file():
            raise DetectorError(
                f"OpenVINO model weights (.bin) not found beside XML: {bin_path}."
            )

        self.model_names = load_model_class_names(xml_path)
        self.num_classes = len(self.model_names) if self.model_names else 80
        self.vehicle_classes = build_vehicle_class_filter(
            self.model_names,
            target_names=self.config.target_vehicle_names,
            fallback_classes=self.config.fallback_vehicle_classes,
        )

        try:
            ov_model = self.core.read_model(str(xml_path))
            self.compiled_model = self.core.compile_model(ov_model, self.device)
        except Exception as exc:
            raise DetectorError(
                f"Failed to compile OpenVINO model {xml_path} on device '{self.device}': {exc}"
            ) from exc

        self.input_port = self.compiled_model.input(0)
        self.output_port = self.compiled_model.output(0)
        self.infer_request = self.compiled_model.create_infer_request()

        input_shape = list(ov_model.input(0).shape)
        if len(input_shape) == 4 and all(isinstance(d, int) and d > 0 for d in input_shape[2:]):
            self.input_size = (int(input_shape[3]), int(input_shape[2]))
        else:
            self.input_size = self.config.input_size

    def _validate_device(self, requested_device: str) -> str:
        device = requested_device.strip().upper()
        if not device:
            device = "CPU"
        if device == "AUTO":
            return device
        if device not in self.available_devices:
            raise DetectorError(
                f"Requested OpenVINO device '{device}' is not available. "
                f"Detected devices: {self.available_devices}"
            )
        return device

    def _postprocess(
        self,
        raw_output: np.ndarray,
        letterbox: LetterboxInfo,
    ) -> list[Detection]:
        """Decode `(1, 4+C, N)` YOLO predictions, filter vehicles, apply NMS, and clamp boxes."""
        if raw_output.ndim != 3 or raw_output.shape[0] < 1:
            raise DetectorError(f"Unexpected OpenVINO output shape: {raw_output.shape}")

        # Transpose from (1, 4 + num_classes, num_anchors) -> (num_anchors, 4 + num_classes)
        predictions = raw_output[0]
        expected_width = 4 + getattr(self, "num_classes", 80)
        if predictions.shape[1] == expected_width:
            pass
        elif predictions.shape[0] == expected_width:
            predictions = predictions.T
        elif predictions.shape[0] < predictions.shape[1] and predictions.shape[0] >= 5:
            predictions = predictions.T

        if predictions.shape[1] < 5:
            raise DetectorError(f"Unexpected prediction tensor width: {predictions.shape}")

        boxes_xywh = predictions[:, :4]
        class_scores = predictions[:, 4:]

        best_class_ids = np.argmax(class_scores, axis=1)
        best_confidences = class_scores[np.arange(len(predictions)), best_class_ids]

        conf_mask = best_confidences >= self.config.confidence_threshold
        if not np.any(conf_mask):
            return []

        candidate_boxes = boxes_xywh[conf_mask]
        candidate_classes = best_class_ids[conf_mask]
        candidate_confs = best_confidences[conf_mask]

        # Keep only detections whose highest-scoring class is one of the vehicle categories.
        vehicle_mask = np.isin(candidate_classes, list(self.vehicle_classes.keys()))
        if not np.any(vehicle_mask):
            return []

        veh_xywh = candidate_boxes[vehicle_mask]
        veh_classes = candidate_classes[vehicle_mask]
        veh_confs = candidate_confs[vehicle_mask]

        # Convert center (cx, cy, w, h) -> top-left (x, y, w, h) for OpenCV NMSBoxes.
        nms_boxes_xywh = np.empty_like(veh_xywh)
        nms_boxes_xywh[:, 0] = veh_xywh[:, 0] - veh_xywh[:, 2] / 2.0
        nms_boxes_xywh[:, 1] = veh_xywh[:, 1] - veh_xywh[:, 3] / 2.0
        nms_boxes_xywh[:, 2] = veh_xywh[:, 2]
        nms_boxes_xywh[:, 3] = veh_xywh[:, 3]

        kept_indices: list[int] = []
        for cls_id in np.unique(veh_classes):
            cls_mask_idx = np.where(veh_classes == cls_id)[0]
            cls_boxes = nms_boxes_xywh[cls_mask_idx].tolist()
            cls_scores = veh_confs[cls_mask_idx].astype(float).tolist()
            indices = cv2.dnn.NMSBoxes(
                cls_boxes,
                cls_scores,
                float(self.config.confidence_threshold),
                float(self.config.iou_threshold),
            )
            if len(indices) > 0:
                flat = np.asarray(indices).reshape(-1)
                kept_indices.extend(int(cls_mask_idx[i]) for i in flat)

        if not kept_indices:
            return []

        kept_indices.sort(key=lambda idx: float(veh_confs[idx]), reverse=True)

        selected_xywh = veh_xywh[kept_indices]
        selected_xyxy = np.empty_like(selected_xywh)
        selected_xyxy[:, 0] = selected_xywh[:, 0] - selected_xywh[:, 2] / 2.0
        selected_xyxy[:, 1] = selected_xywh[:, 1] - selected_xywh[:, 3] / 2.0
        selected_xyxy[:, 2] = selected_xywh[:, 0] + selected_xywh[:, 2] / 2.0
        selected_xyxy[:, 3] = selected_xywh[:, 1] + selected_xywh[:, 3] / 2.0

        scaled_xyxy = scale_boxes_to_original(selected_xyxy, letterbox)

        detections: list[Detection] = []
        for idx_pos, orig_idx in enumerate(kept_indices):
            x1, y1, x2, y2 = (float(v) for v in scaled_xyxy[idx_pos])
            if x2 <= x1 or y2 <= y1:
                continue
            if (
                x1 < 0.0
                or y1 < 0.0
                or x2 > float(letterbox.orig_width)
                or y2 > float(letterbox.orig_height)
            ):
                continue

            cls_id = int(veh_classes[orig_idx])
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=self.vehicle_classes[cls_id],
                    confidence=float(veh_confs[orig_idx]),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Run end-to-end OpenVINO preprocessing, inference, and vehicle filtering."""
        t_pre_start = time.perf_counter()
        blob, letterbox = preprocess_frame(frame, input_size=self.input_size)
        preprocess_ms = (time.perf_counter() - t_pre_start) * 1000.0

        t_inf_start = time.perf_counter()
        outputs = self.infer_request.infer({self.input_port: blob})
        raw_output = outputs[self.output_port]
        inference_ms = (time.perf_counter() - t_inf_start) * 1000.0

        t_post_start = time.perf_counter()
        detections = self._postprocess(raw_output, letterbox)
        postprocess_ms = (time.perf_counter() - t_post_start) * 1000.0

        return DetectionResult(
            detections=detections,
            inference_time_ms=inference_ms,
            preprocess_time_ms=preprocess_ms,
            postprocess_time_ms=postprocess_ms,
            frame_width=letterbox.orig_width,
            frame_height=letterbox.orig_height,
            device=self.device,
        )
