"""Vehicle detection subpackage backed by Intel OpenVINO."""

from .detector import (
    Detection,
    DetectionResult,
    DetectorError,
    OpenVINOVehicleDetector,
    build_vehicle_class_filter,
    discover_openvino_devices,
    load_model_class_names,
)
from .preprocessing import LetterboxInfo, preprocess_frame, scale_boxes_to_original

__all__ = [
    "Detection",
    "DetectionResult",
    "DetectorError",
    "LetterboxInfo",
    "OpenVINOVehicleDetector",
    "build_vehicle_class_filter",
    "discover_openvino_devices",
    "load_model_class_names",
    "preprocess_frame",
    "scale_boxes_to_original",
]
