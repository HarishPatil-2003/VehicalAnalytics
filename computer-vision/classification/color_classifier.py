"""OpenVINO vehicle color classifier operating strictly on segmented painted bodies."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
import openvino as ov  # noqa: E402

from classification.body_segmenter import (  # noqa: E402
    BodySegmentationResult,
    OpenVINOBodyPartSegmenter,
    SegmentationQuality,
    extract_vehicle_crop,
)
from classification.color_aggregator import (  # noqa: E402
    TrackColorAggregator,
    VehicleColorPrediction,
)
from classification.color_preprocessing import (  # noqa: E402
    MaskedBodyPayload,
    build_masked_body_payload,
    letterbox_masked_image,
    preprocess_classifier_image,
    verify_masked_input_invariant,
)
from detection.detector import load_model_class_names  # noqa: E402

DEFAULT_COLOR_CLASS_NAMES: dict[int, str] = {
    0: "Black",
    1: "Blue",
    2: "Brown",
    3: "Green",
    4: "Grey",
    5: "Orange",
    6: "Pink",
    7: "Purple",
    8: "Red",
    9: "White",
    10: "Yellow",
}


class ColorClassifierError(RuntimeError):
    """Raised when color classifier loading, input verification, or inference fails."""


@dataclass(frozen=True)
class ColorInferenceResult:
    """Single-frame vehicle color classification output with contract verification."""

    color: str
    confidence: float
    classifier_called: bool
    quality_reason: str
    inference_time_ms: float
    probabilities: dict[str, float]


@dataclass(frozen=True)
class VehicleColorAnalysis:
    """End-to-end Phase 5 analysis bundle for one tracked vehicle crop."""

    crop_bgr: np.ndarray
    crop_bbox_xyxy: tuple[int, int, int, int]
    segmentation: BodySegmentationResult
    payload: MaskedBodyPayload | None
    inference: ColorInferenceResult
    prediction: VehicleColorPrediction


def _canonical_color_name(raw_name: str) -> str:
    clean = raw_name.strip().replace("_", " ")
    if not clean:
        return "Unknown"
    return clean.title()


class OpenVINOVehicleColorClassifier:
    """Executes an OpenVINO IR vehicle color classifier strictly on masked painted bodies."""

    def __init__(
        self,
        model_xml: str | Path,
        device: str = "CPU",
        min_confidence: float = 0.35,
    ) -> None:
        self.model_xml = Path(model_xml)
        bin_path = self.model_xml.with_suffix(".bin")
        if not self.model_xml.is_file():
            raise ColorClassifierError(f"Color OpenVINO XML not found: {self.model_xml}")
        if not bin_path.is_file():
            raise ColorClassifierError(f"Color OpenVINO weights (.bin) not found: {bin_path}")
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be in [0.0, 1.0], got {min_confidence}")

        self.core = ov.Core()
        self.device = device.strip().upper() or "CPU"
        if self.device != "AUTO" and self.device not in self.core.available_devices:
            raise ColorClassifierError(
                f"Requested OpenVINO device '{self.device}' unavailable: {self.core.available_devices}"
            )
        self.min_confidence = float(min_confidence)

        loaded_names = load_model_class_names(self.model_xml)
        self.class_names: dict[int, str] = (
            {cid: _canonical_color_name(lbl) for cid, lbl in loaded_names.items()}
            if loaded_names
            else dict(DEFAULT_COLOR_CLASS_NAMES)
        )

        try:
            ov_model = self.core.read_model(str(self.model_xml))
            self.compiled_model = self.core.compile_model(ov_model, self.device)
        except Exception as exc:
            raise ColorClassifierError(
                f"Failed to compile OpenVINO color classifier {self.model_xml}: {exc}"
            ) from exc

        self.input_port = self.compiled_model.input(0)
        self.output_port = self.compiled_model.output(0)
        self.infer_request = self.compiled_model.create_infer_request()

        in_shape = list(ov_model.input(0).shape)
        if len(in_shape) == 4 and all(isinstance(d, int) and d > 0 for d in in_shape[2:]):
            self.input_size = (int(in_shape[3]), int(in_shape[2]))
        else:
            self.input_size = (224, 224)

    def classify_masked_body(
        self,
        payload: MaskedBodyPayload,
        painted_body_mask: np.ndarray,
        quality: SegmentationQuality,
    ) -> ColorInferenceResult:
        """Run color classification ONLY when quality is valid and masking holds."""
        if not quality.is_valid:
            return ColorInferenceResult(
                color="Unknown",
                confidence=0.0,
                classifier_called=False,
                quality_reason=quality.reason,
                inference_time_ms=0.0,
                probabilities={},
            )

        verify_masked_input_invariant(payload.masked_crop_bgr, painted_body_mask)
        return self._run_tensor(payload.classifier_tensor, quality.reason)

    def classify_from_masked_image(
        self,
        masked_crop_bgr: np.ndarray,
        painted_body_mask: np.ndarray,
        quality: SegmentationQuality,
    ) -> ColorInferenceResult:
        """Alternative entry verifying an already-masked crop before preprocessing & inference."""
        if not quality.is_valid:
            return ColorInferenceResult(
                color="Unknown",
                confidence=0.0,
                classifier_called=False,
                quality_reason=quality.reason,
                inference_time_ms=0.0,
                probabilities={},
            )

        verify_masked_input_invariant(masked_crop_bgr, painted_body_mask)
        ys, xs = np.where(painted_body_mask.astype(bool, copy=False))
        tight_masked = masked_crop_bgr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
        classifier_input_bgr = letterbox_masked_image(tight_masked, target_size=self.input_size)
        tensor = preprocess_classifier_image(classifier_input_bgr)
        return self._run_tensor(tensor, quality.reason)

    def _run_tensor(self, tensor: np.ndarray, quality_reason: str) -> ColorInferenceResult:
        t_start = time.perf_counter()
        outputs = self.infer_request.infer({self.input_port: tensor})
        logits = outputs[self.output_port][0].astype(np.float32)
        inference_ms = (time.perf_counter() - t_start) * 1000.0

        shifted = logits - float(np.max(logits))
        exp = np.exp(shifted)
        probs = exp / float(np.sum(exp))

        prob_map = {
            self.class_names.get(idx, f"Class_{idx}"): float(probs[idx])
            for idx in range(len(probs))
        }
        best_idx = int(np.argmax(probs))
        best_color = self.class_names.get(best_idx, f"Class_{best_idx}")
        best_conf = float(probs[best_idx])

        if best_conf < self.min_confidence:
            return ColorInferenceResult(
                color="Unknown",
                confidence=best_conf,
                classifier_called=True,
                quality_reason="low_classifier_confidence",
                inference_time_ms=inference_ms,
                probabilities=prob_map,
            )

        return ColorInferenceResult(
            color=best_color,
            confidence=best_conf,
            classifier_called=True,
            quality_reason=quality_reason,
            inference_time_ms=inference_ms,
            probabilities=prob_map,
        )


class VehicleColorPipeline:
    """Coordinates crop -> body-part segmentation -> masking -> classification -> track aggregation."""

    def __init__(
        self,
        segmenter: OpenVINOBodyPartSegmenter,
        classifier: OpenVINOVehicleColorClassifier,
        aggregator: TrackColorAggregator | None = None,
        crop_pad_fraction: float = 0.0,
    ) -> None:
        self.segmenter = segmenter
        self.classifier = classifier
        self.aggregator = aggregator if aggregator is not None else TrackColorAggregator(
            min_confidence=classifier.min_confidence
        )
        self.crop_pad_fraction = float(crop_pad_fraction)

    def analyze_vehicle(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[float, float, float, float],
        track_id: int,
    ) -> VehicleColorAnalysis:
        """Analyze one tracked vehicle's color preserving `track_id` across all stages."""
        crop_bgr, crop_bbox = extract_vehicle_crop(
            frame_bgr, bbox, pad_fraction=self.crop_pad_fraction
        )
        segmentation = self.segmenter.segment_crop(crop_bgr)

        if segmentation.quality.is_valid:
            payload = build_masked_body_payload(
                crop_bgr,
                segmentation.painted_body_mask,
                classifier_input_size=self.classifier.input_size,
            )
            inference = self.classifier.classify_masked_body(
                payload,
                segmentation.painted_body_mask,
                segmentation.quality,
            )
        else:
            payload = None
            inference = ColorInferenceResult(
                color="Unknown",
                confidence=0.0,
                classifier_called=False,
                quality_reason=segmentation.quality.reason,
                inference_time_ms=0.0,
                probabilities={},
            )

        prediction = self.aggregator.update(
            track_id=track_id,
            frame_color=inference.color,
            frame_confidence=inference.confidence,
            probabilities=inference.probabilities,
            is_valid_segmentation=segmentation.quality.is_valid,
            quality_reason=inference.quality_reason,
        )
        return VehicleColorAnalysis(
            crop_bgr=crop_bgr,
            crop_bbox_xyxy=crop_bbox,
            segmentation=segmentation,
            payload=payload,
            inference=inference,
            prediction=prediction,
        )
