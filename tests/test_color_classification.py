"""Automated unit and integration tests for Phase 5 body segmentation & color classification."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CV_DIR = PROJECT_ROOT / "computer-vision"
INGESTION_DIR = PROJECT_ROOT / "video-ingestion"

for p in (str(CV_DIR), str(INGESTION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from classification.body_segmenter import (  # noqa: E402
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
from classification.color_aggregator import (  # noqa: E402
    TrackColorAggregator,
    VehicleColorPrediction,
)
from classification.color_classifier import (  # noqa: E402
    ColorClassifierError,
    ColorInferenceResult,
    OpenVINOVehicleColorClassifier,
    VehicleColorPipeline,
)
from classification.color_preprocessing import (  # noqa: E402
    MaskingContractError,
    build_masked_body_payload,
    verify_masked_input_invariant,
)
from config import load_detection_config  # noqa: E402
from detection.detector import Detection  # noqa: E402
from pipeline import DetectionPipeline, PipelineError  # noqa: E402
from rtsp_receiver import is_tcp_endpoint_reachable, resolve_rtsp_url  # noqa: E402
from tracking.sort_tracker import SORTTracker  # noqa: E402


def _make_synthetic_vehicle_crop() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic (160, 160, 3) crop with distinct body, glass, wheel, and road regions."""
    crop = np.full((160, 160, 3), 65, dtype=np.uint8)  # dark asphalt background

    body_mask = np.zeros((160, 160), dtype=bool)
    excl_mask = np.zeros((160, 160), dtype=bool)

    # Painted blue body shell + hood + doors
    body_mask[25:130, 30:130] = True
    # Excluded windshield + rear glass + two wheels + headlights
    excl_mask[35:65, 45:115] = True  # windshield
    excl_mask[108:132, 30:48] = True  # left wheel
    excl_mask[108:132, 112:130] = True  # right wheel
    excl_mask[25:34, 32:46] = True  # left headlight

    body_mask &= ~excl_mask

    crop[body_mask] = (200, 90, 30)  # BGR rich blue paint
    crop[excl_mask] = (20, 20, 20)  # dark glass/wheels/lights
    return crop, body_mask, excl_mask


def test_part_taxonomy_distinguishes_painted_body_from_excluded_and_object() -> None:
    """Whole-car 'object' and glass/light/wheel regions must never be treated as painted body."""
    assert "hood" in PAINTED_BODY_CLASS_NAMES
    assert "front_bumper" in PAINTED_BODY_CLASS_NAMES
    assert "front_door" in PAINTED_BODY_CLASS_NAMES
    assert "front_glass" in EXCLUDED_PART_CLASS_NAMES
    assert "back_glass" in EXCLUDED_PART_CLASS_NAMES
    assert "wheel" in EXCLUDED_PART_CLASS_NAMES
    assert "front_light" in EXCLUDED_PART_CLASS_NAMES
    assert "object" in IGNORED_PART_CLASS_NAMES

    assert PAINTED_BODY_CLASS_NAMES.isdisjoint(EXCLUDED_PART_CLASS_NAMES)
    assert PAINTED_BODY_CLASS_NAMES.isdisjoint(IGNORED_PART_CLASS_NAMES)


def test_modifying_excluded_pixels_does_not_change_classifier_input() -> None:
    """Altering excluded regions (glass, wheels, lights, road) leaves classifier input bit-identical."""
    crop, body_mask, excl_mask = _make_synthetic_vehicle_crop()
    payload_clean = build_masked_body_payload(crop, body_mask, classifier_input_size=(224, 224))

    mutated = crop.copy()
    # Replace ALL non-body pixels (windshield, wheels, headlights, road) with bright neon noise
    rng = np.random.default_rng(123)
    noise = rng.integers(0, 256, size=mutated.shape, dtype=np.uint8)
    mutated[~body_mask] = noise[~body_mask]
    mutated[excl_mask] = (0, 255, 255)  # stark yellow painted directly on windshield/wheels

    payload_mutated = build_masked_body_payload(
        mutated, body_mask, classifier_input_size=(224, 224)
    )

    assert np.array_equal(payload_clean.masked_crop_bgr, payload_mutated.masked_crop_bgr)
    assert np.array_equal(payload_clean.tight_masked_bgr, payload_mutated.tight_masked_bgr)
    assert np.array_equal(
        payload_clean.classifier_input_bgr, payload_mutated.classifier_input_bgr
    )
    assert np.array_equal(payload_clean.classifier_tensor, payload_mutated.classifier_tensor)
    assert np.all(payload_clean.masked_crop_bgr[~body_mask] == 0)


def test_modifying_valid_body_pixels_changes_classifier_input() -> None:
    """Modifying pixels inside painted_body_mask must change the exact classifier input tensor."""
    crop, body_mask, _ = _make_synthetic_vehicle_crop()
    payload_blue = build_masked_body_payload(crop, body_mask, classifier_input_size=(224, 224))

    red_crop = crop.copy()
    red_crop[body_mask] = (30, 30, 220)  # change painted body BGR to red while background stays same
    payload_red = build_masked_body_payload(
        red_crop, body_mask, classifier_input_size=(224, 224)
    )

    assert not np.array_equal(
        payload_blue.classifier_input_bgr, payload_red.classifier_input_bgr
    )
    assert not np.array_equal(payload_blue.classifier_tensor, payload_red.classifier_tensor)
    assert float(np.max(np.abs(payload_blue.classifier_tensor - payload_red.classifier_tensor))) > 1.0


def test_classifier_enforces_masked_body_and_rejects_unmasked_crop() -> None:
    """Passing an unmasked crop with non-zero excluded/background pixels must fail loudly."""
    crop, body_mask, excl_mask = _make_synthetic_vehicle_crop()
    assert np.any(crop[~body_mask] != 0)
    assert np.any(crop[excl_mask] != 0)

    with pytest.raises(MaskingContractError, match="Unmasked excluded/background pixels"):
        verify_masked_input_invariant(crop, body_mask)

    quality = evaluate_mask_quality(body_mask, crop.shape[:2], max_body_confidence=0.85)
    assert quality.is_valid

    clf = OpenVINOVehicleColorClassifier.__new__(OpenVINOVehicleColorClassifier)
    clf.min_confidence = 0.35
    clf.input_size = (224, 224)
    clf.class_names = {0: "Blue"}
    with pytest.raises(MaskingContractError, match="Unmasked excluded/background pixels"):
        clf.classify_from_masked_image(crop, body_mask, quality)

    # Now construct properly masked payload and capture exact payload inspected by spy classifier
    captured_payloads = []

    class _SpySegmenter:
        def segment_crop(self, crop_bgr: np.ndarray) -> BodySegmentationResult:
            return BodySegmentationResult(
                crop_shape=crop_bgr.shape[:2],
                painted_body_mask=body_mask,
                exclusion_mask=excl_mask,
                label_map=np.where(body_mask, 16, np.where(excl_mask, 10, -1)).astype(np.int16),
                parts=[
                    SegmentedPart(
                        class_id=16,
                        class_name="hood",
                        confidence=0.85,
                        bbox_xyxy=(30.0, 25.0, 130.0, 130.0),
                        mask=body_mask,
                        role="painted_body",
                    )
                ],
                quality=quality,
                inference_time_ms=1.0,
                postprocess_time_ms=0.5,
                device="CPU",
            )

    class _SpyClassifier:
        input_size = (224, 224)
        min_confidence = 0.35

        def classify_masked_body(self, payload, mask, q):
            verify_masked_input_invariant(payload.masked_crop_bgr, mask)
            captured_payloads.append((payload, mask.copy()))
            return ColorInferenceResult(
                color="Blue",
                confidence=0.92,
                classifier_called=True,
                quality_reason=q.reason,
                inference_time_ms=1.0,
                probabilities={"Blue": 0.92, "Black": 0.08},
            )

    pipe = VehicleColorPipeline(
        segmenter=_SpySegmenter(),  # type: ignore[arg-type]
        classifier=_SpyClassifier(),  # type: ignore[arg-type]
    )
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    frame[50:210, 60:220] = crop
    analysis = pipe.analyze_vehicle(frame, (60.0, 50.0, 220.0, 210.0), track_id=42)

    assert len(captured_payloads) == 1
    passed_payload, passed_mask = captured_payloads[0]
    assert np.all(passed_payload.masked_crop_bgr[~passed_mask] == 0)
    assert np.array_equal(passed_payload.masked_crop_bgr[passed_mask], crop[body_mask])
    assert analysis.prediction.track_id == 42
    assert analysis.prediction.aggregated_color == "Blue"


def test_invalid_or_empty_segmentation_returns_unknown_without_invoking_classifier() -> None:
    """Empty, tiny, low-confidence, or glass-only masks must yield Unknown without guessing."""
    h, w = 120, 120
    empty_mask = np.zeros((h, w), dtype=bool)
    q_empty = evaluate_mask_quality(empty_mask, (h, w), max_body_confidence=0.0)
    assert not q_empty.is_valid
    assert q_empty.reason == "empty_body_mask"

    tiny_mask = np.zeros((h, w), dtype=bool)
    tiny_mask[10:15, 10:15] = True  # 25 px < min_body_pixels=250
    q_tiny = evaluate_mask_quality(tiny_mask, (h, w), max_body_confidence=0.9, min_body_pixels=250)
    assert not q_tiny.is_valid
    assert q_tiny.reason == "insufficient_body_pixels"

    sparse_mask = np.zeros((200, 200), dtype=bool)
    sparse_mask[0:20, 0:20] = True  # 400 px = 1.0% < 4.0% area ratio
    q_ratio = evaluate_mask_quality(
        sparse_mask, (200, 200), max_body_confidence=0.9, min_body_pixels=250, min_body_area_ratio=0.04
    )
    assert not q_ratio.is_valid
    assert q_ratio.reason == "insufficient_body_area_ratio"

    valid_shape_mask = np.zeros((h, w), dtype=bool)
    valid_shape_mask[10:70, 10:70] = True
    q_low_conf = evaluate_mask_quality(
        valid_shape_mask, (h, w), max_body_confidence=0.10, min_part_confidence=0.20
    )
    assert not q_low_conf.is_valid
    assert q_low_conf.reason == "low_segmentation_confidence"

    q_small_crop = evaluate_mask_quality(np.ones((20, 20), dtype=bool), (20, 20), 0.9, min_crop_side=32)
    assert not q_small_crop.is_valid
    assert q_small_crop.reason == "invalid_crop_size"

    class _FailIfCalledClassifier:
        input_size = (224, 224)
        min_confidence = 0.35

        def classify_masked_body(self, *args, **kwargs):
            raise AssertionError("Color classifier must never be called when segmentation is invalid!")

    class _EmptyBodySeg:
        def segment_crop(self, crop_bgr: np.ndarray) -> BodySegmentationResult:
            excl = np.ones(crop_bgr.shape[:2], dtype=bool)
            body = np.zeros(crop_bgr.shape[:2], dtype=bool)
            q = evaluate_mask_quality(body, crop_bgr.shape[:2], max_body_confidence=0.0)
            return BodySegmentationResult(
                crop_shape=crop_bgr.shape[:2],
                painted_body_mask=body,
                exclusion_mask=excl,
                label_map=np.full(crop_bgr.shape[:2], 10, dtype=np.int16),
                parts=[],
                quality=q,
                inference_time_ms=1.0,
                postprocess_time_ms=0.2,
                device="CPU",
            )

    pipe = VehicleColorPipeline(
        segmenter=_EmptyBodySeg(),  # type: ignore[arg-type]
        classifier=_FailIfCalledClassifier(),  # type: ignore[arg-type]
    )
    frame = np.full((240, 240, 3), 120, dtype=np.uint8)
    analysis = pipe.analyze_vehicle(frame, (20.0, 20.0, 160.0, 160.0), track_id=9)

    assert not analysis.inference.classifier_called
    assert analysis.payload is None
    assert analysis.inference.color == "Unknown"
    assert analysis.inference.confidence == 0.0
    assert analysis.prediction.track_id == 9
    assert analysis.prediction.frame_color == "Unknown"
    assert analysis.prediction.aggregated_color == "Unknown"


def test_sort_track_id_preserved_and_temporal_aggregation_stabilizes_color() -> None:
    """SORT track ID propagates through aggregation and keeps label stable across invalid frames."""
    tracker = SORTTracker(max_age=5, min_hits=2, iou_threshold=0.3)
    aggregator = TrackColorAggregator(min_confidence=0.35, ema_alpha=0.45)

    t_id_red = None
    t_id_white = None
    for step in range(4):
        tracks = tracker.update(
            [
                Detection(2, "Car", 0.9, 100 + step * 5, 100, 190 + step * 5, 190),
                Detection(2, "Car", 0.9, 400 + step * 5, 120, 490 + step * 5, 210),
            ]
        )
        assert len(tracks) == 2
        if t_id_red is None:
            t_id_red = tracks[0].track_id
            t_id_white = tracks[1].track_id

        for trk in tracks:
            if trk.track_id == t_id_red:
                # Frame 2 simulates an invalid mask (e.g., partial occlusion) in the middle of a Red track.
                if step == 2:
                    pred = aggregator.update(
                        trk.track_id, "Unknown", 0.0, {}, False, "empty_body_mask"
                    )
                    assert pred.frame_color == "Unknown"
                    assert pred.aggregated_color == "Red"
                else:
                    pred = aggregator.update(
                        trk.track_id,
                        "Red",
                        0.88,
                        {"Red": 0.88, "Orange": 0.08, "Black": 0.04},
                        True,
                        "valid",
                    )
                    assert pred.aggregated_color == "Red"
            elif trk.track_id == t_id_white:
                pred = aggregator.update(
                    trk.track_id,
                    "White",
                    0.91,
                    {"White": 0.91, "Grey": 0.09},
                    True,
                    "valid",
                )
                assert pred.aggregated_color == "White"

    assert t_id_red is not None and t_id_white is not None and t_id_red != t_id_white
    red_summary = aggregator.get_track_prediction(t_id_red)
    white_summary = aggregator.get_track_prediction(t_id_white)
    assert red_summary is not None and red_summary.aggregated_color == "Red"
    assert red_summary.valid_sample_count == 3 and red_summary.total_observations == 4
    assert white_summary is not None and white_summary.aggregated_color == "White"


def test_missing_phase5_openvino_models_fail_cleanly(tmp_path: Path) -> None:
    """Missing segmentation or color XML/BIN weights must raise clear domain errors."""
    missing = tmp_path / "does_not_exist.xml"
    with pytest.raises(SegmentationError, match="not found"):
        OpenVINOBodyPartSegmenter(missing)
    with pytest.raises(ColorClassifierError, match="not found"):
        OpenVINOVehicleColorClassifier(missing)


# ---------------------------------------------------------------------------
# Real OpenVINO integration tests (videos/traffic.mp4 & live RTSP)
# ---------------------------------------------------------------------------


@pytest.mark.model_integration
def test_phase5_real_models_segmented_color_on_traffic_mp4(tmp_path: Path) -> None:
    """End-to-end Phase 5 check: real part seg, excluded invariance, debug artifacts, MP4 output."""
    cfg = load_detection_config(
        device="CPU",
        color_output_video_path=tmp_path / "traffic_color_test.mp4",
        show_display=False,
    )
    if (
        not cfg.openvino_model_xml.is_file()
        or not cfg.segmentation_model_xml.is_file()
        or not cfg.color_model_xml.is_file()
        or not cfg.default_video_input.is_file()
    ):
        pytest.skip("Required Phase 5 OpenVINO models or videos/traffic.mp4 not present.")

    # 1. Verify excluded-pixel invariance on a real car crop from frame 200 using real models
    cap = cv2.VideoCapture(str(cfg.default_video_input))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
        ok, frame200 = cap.read()
    finally:
        cap.release()
    assert ok and frame200 is not None

    segmenter = OpenVINOBodyPartSegmenter(cfg.segmentation_model_xml, device="CPU")
    classifier = OpenVINOVehicleColorClassifier(cfg.color_model_xml, device="CPU")

    # Right car crop in frame 200 (approx x=315..500, y=215..432)
    car_crop, _ = extract_vehicle_crop(frame200, (315.0, 215.0, 500.0, 432.0))
    seg = segmenter.segment_crop(car_crop)
    assert seg.quality.is_valid
    assert any(p.role == "painted_body" for p in seg.parts)
    assert any(p.role == "excluded" for p in seg.parts)
    assert not np.any(seg.painted_body_mask & seg.exclusion_mask)

    payload1 = build_masked_body_payload(
        car_crop, seg.painted_body_mask, classifier_input_size=classifier.input_size
    )
    mutated_crop = car_crop.copy()
    mutated_crop[~seg.painted_body_mask] = (20, 250, 20)  # overwrite glass/wheels/road bright green
    payload2 = build_masked_body_payload(
        mutated_crop, seg.painted_body_mask, classifier_input_size=classifier.input_size
    )
    assert np.array_equal(payload1.classifier_tensor, payload2.classifier_tensor)

    res1 = classifier.classify_masked_body(payload1, seg.painted_body_mask, seg.quality)
    res2 = classifier.classify_masked_body(payload2, seg.painted_body_mask, seg.quality)
    assert res1.classifier_called and res2.classifier_called
    assert res1.color == res2.color
    assert res1.probabilities == pytest.approx(res2.probabilities)

    # 2. Verify full DetectionPipeline + debug artifact export across local MP4
    debug_dir = tmp_path / "debug_samples"
    pipe = DetectionPipeline(
        cfg,
        enable_tracking=True,
        enable_color=True,
        save_debug_samples=3,
        debug_artifacts_dir=debug_dir,
        enable_db=False,
    )
    summary = pipe.run(source=cfg.default_video_input, save_output=True, max_frames=230)

    assert summary.total_frames_processed == 230
    assert summary.confirmed_tracks >= 1
    assert summary.valid_color_observations >= 1
    assert len(summary.track_colors) >= 1
    assert summary.output_video_path is not None
    assert Path(summary.output_video_path).is_file()

    sample_dirs = [d for d in debug_dir.iterdir() if d.is_dir()]
    assert len(sample_dirs) >= 1
    expected_files = {
        "00_summary_panel.png",
        "01_original_crop.png",
        "02_raw_segmentation.png",
        "03_painted_body_mask.png",
        "04_exclusion_mask.png",
        "05_masked_body_image.png",
        "06_exact_classifier_input.png",
        "07_metadata.json",
    }
    for sdir in sample_dirs:
        assert expected_files.issubset({f.name for f in sdir.iterdir()})
        meta = json.loads((sdir / "07_metadata.json").read_text(encoding="utf-8"))
        assert "track_id" in meta and meta["track_id"] is not None


@pytest.mark.integration
def test_live_rtsp_phase5_segmented_color_pipeline() -> None:
    """Verify full Phase 5 pipeline over a live RTSP stream."""
    rtsp_url = resolve_rtsp_url()
    require_live = os.getenv("REQUIRE_LIVE_RTSP", "").strip() == "1"

    if not is_tcp_endpoint_reachable(rtsp_url):
        msg = f"Live RTSP server not reachable at {rtsp_url}."
        if require_live:
            pytest.fail(msg)
        pytest.skip(msg)

    cfg = load_detection_config(device="CPU", show_display=False)
    if (
        not cfg.openvino_model_xml.is_file()
        or not cfg.segmentation_model_xml.is_file()
        or not cfg.color_model_xml.is_file()
    ):
        pytest.skip("Required Phase 5 OpenVINO models not present.")

    pipe = DetectionPipeline(
        cfg,
        max_reconnect_attempts=2,
        reconnect_delay_seconds=1.0,
        enable_tracking=True,
        enable_color=True,
        enable_db=False,
    )
    try:
        summary = pipe.run(source=rtsp_url, save_output=False, max_frames=90)
    except PipelineError as exc:
        if require_live:
            pytest.fail(f"Live RTSP Phase 5 pipeline failed: {exc}")
        pytest.skip(f"RTSP reachable, stream unavailable: {exc}")

    assert summary.total_frames_processed == 90
    assert summary.avg_inference_ms > 0.0
    assert summary.avg_color_ms >= 0.0
