"""Phase 5 vehicle body-part segmentation, masking, color classification, and track aggregation."""

from classification.body_segmenter import (
    CARPARTS_DEFAULT_NAMES,
    EXCLUDED_PART_CLASS_NAMES,
    IGNORED_PART_CLASS_NAMES,
    PAINTED_BODY_CLASS_NAMES,
    BodySegmentationResult,
    OpenVINOBodyPartSegmenter,
    SegmentationError,
    SegmentationQuality,
    SegmentedPart,
    evaluate_mask_quality,
    extract_vehicle_crop,
)
from classification.color_aggregator import TrackColorAggregator, VehicleColorPrediction
from classification.color_classifier import (
    DEFAULT_COLOR_CLASS_NAMES,
    ColorClassifierError,
    ColorInferenceResult,
    OpenVINOVehicleColorClassifier,
    VehicleColorAnalysis,
    VehicleColorPipeline,
)
from classification.color_preprocessing import (
    MaskedBodyPayload,
    MaskingContractError,
    build_masked_body_payload,
    letterbox_masked_image,
    preprocess_classifier_image,
    verify_masked_input_invariant,
)

__all__ = [
    "CARPARTS_DEFAULT_NAMES",
    "PAINTED_BODY_CLASS_NAMES",
    "EXCLUDED_PART_CLASS_NAMES",
    "IGNORED_PART_CLASS_NAMES",
    "DEFAULT_COLOR_CLASS_NAMES",
    "SegmentationError",
    "SegmentedPart",
    "SegmentationQuality",
    "BodySegmentationResult",
    "OpenVINOBodyPartSegmenter",
    "extract_vehicle_crop",
    "evaluate_mask_quality",
    "MaskingContractError",
    "MaskedBodyPayload",
    "build_masked_body_payload",
    "letterbox_masked_image",
    "preprocess_classifier_image",
    "verify_masked_input_invariant",
    "TrackColorAggregator",
    "VehicleColorPrediction",
    "ColorClassifierError",
    "ColorInferenceResult",
    "OpenVINOVehicleColorClassifier",
    "VehicleColorAnalysis",
    "VehicleColorPipeline",
]
