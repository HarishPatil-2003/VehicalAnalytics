"""Unit and integration tests for Phase 3 OpenVINO YOLO vehicle detection."""

from __future__ import annotations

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

from config import DetectionConfig, load_detection_config  # noqa: E402
from detection.detector import (  # noqa: E402
    Detection,
    DetectionResult,
    DetectorError,
    OpenVINOVehicleDetector,
    build_vehicle_class_filter,
    discover_openvino_devices,
    load_model_class_names,
)
from detection.preprocessing import (  # noqa: E402
    LetterboxInfo,
    preprocess_frame,
    scale_boxes_to_original,
)
from pipeline import DetectionPipeline, PipelineError  # noqa: E402
from rtsp_receiver import is_tcp_endpoint_reachable, resolve_rtsp_url  # noqa: E402
from visualization.draw_detections import (  # noqa: E402
    create_video_writer,
    draw_detections,
    format_detection_label,
)


# ---------------------------------------------------------------------------
# Unit tests (no exported model weights, video files, or RTSP server needed)
# ---------------------------------------------------------------------------


def test_detection_config_defaults_and_validation() -> None:
    """Verify DetectionConfig centralizes paths and validates threshold ranges."""
    cfg = load_detection_config(device="CPU", confidence_threshold=0.3, iou_threshold=0.5)
    assert cfg.device == "CPU"
    assert cfg.confidence_threshold == 0.3
    assert cfg.iou_threshold == 0.5
    assert cfg.input_size == (640, 640)
    assert cfg.openvino_model_xml.name.endswith(".xml")

    with pytest.raises(ValueError, match="confidence_threshold"):
        DetectionConfig(confidence_threshold=0.0)
    with pytest.raises(ValueError, match="iou_threshold"):
        DetectionConfig(iou_threshold=1.5)


def test_openvino_device_discovery_contains_cpu() -> None:
    """Verify OpenVINO runtime reports available devices including CPU."""
    devices = discover_openvino_devices()
    assert len(devices) > 0
    assert "CPU" in devices


def test_vehicle_class_mapping_and_validation() -> None:
    """Verify COCO vehicle classes map accurately and invalid datasets fail cleanly."""
    coco_names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    mapping = build_vehicle_class_filter(coco_names)
    assert mapping == {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

    # Non-COCO custom order should map by class name, not hardcoded IDs.
    custom_names = {0: "truck", 1: "car", 2: "pedestrian"}
    custom_mapping = build_vehicle_class_filter(custom_names)
    assert custom_mapping == {0: "Truck", 1: "Car"}

    with pytest.raises(DetectorError, match="expected vehicle categories"):
        build_vehicle_class_filter({0: "cat", 1: "dog"})


def test_preprocessing_and_coordinate_rescaling() -> None:
    """Verify RGB NCHW float32 preprocessing and accurate coordinate un-letterboxing."""
    frame = np.zeros((432, 768, 3), dtype=np.uint8)
    blob, info = preprocess_frame(frame, input_size=(640, 640))

    assert blob.shape == (1, 3, 640, 640)
    assert blob.dtype == np.float32
    assert 0.0 <= float(blob.min()) and float(blob.max()) <= 1.0
    assert info.orig_width == 768 and info.orig_height == 432

    # Box covering full letterboxed content region should map to (0, 0, 768, 432).
    content_w = info.orig_width * info.scale
    content_h = info.orig_height * info.scale
    boxes = np.array(
        [[info.pad_left, info.pad_top, info.pad_left + content_w, info.pad_top + content_h]],
        dtype=np.float32,
    )
    rescaled = scale_boxes_to_original(boxes, info)
    assert np.allclose(rescaled[0], [0.0, 0.0, 768.0, 432.0], atol=1e-2)

    # Out-of-bounds predictions must clamp cleanly to frame boundaries.
    clipped = scale_boxes_to_original(np.array([[-50.0, -50.0, 900.0, 900.0]]), info)
    assert clipped[0, 0] == 0.0 and clipped[0, 1] == 0.0
    assert clipped[0, 2] == 768.0 and clipped[0, 3] == 432.0


def test_postprocess_filtering_confidence_classes_and_structure() -> None:
    """Verify postprocessing filters unrelated classes, low confidence, and builds Detections."""
    detector = OpenVINOVehicleDetector.__new__(OpenVINOVehicleDetector)
    detector.config = DetectionConfig(confidence_threshold=0.4, iou_threshold=0.45)
    detector.vehicle_classes = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
    detector.device = "CPU"

    # Synthetic raw tensor (1, 84, 4) for 4 candidate anchors:
    # 0: high-conf person (cls 0 = 0.95) even with secondary car score 0.45 -> must be filtered out
    # 1: low-conf car (cls 2 = 0.30 < 0.40) -> must be filtered out
    # 2: valid car (cls 2 = 0.90)
    # 3: valid truck (cls 7 = 0.85)
    raw = np.zeros((1, 84, 4), dtype=np.float32)
    raw[0, :4, 0] = [100.0, 100.0, 40.0, 40.0]
    raw[0, 4 + 0, 0] = 0.95
    raw[0, 4 + 2, 0] = 0.45

    raw[0, :4, 1] = [200.0, 200.0, 50.0, 50.0]
    raw[0, 4 + 2, 1] = 0.30

    raw[0, :4, 2] = [320.0, 320.0, 80.0, 60.0]
    raw[0, 4 + 2, 2] = 0.90

    raw[0, :4, 3] = [480.0, 300.0, 100.0, 90.0]
    raw[0, 4 + 7, 3] = 0.85

    info = LetterboxInfo(
        scale=1.0,
        pad_left=0,
        pad_top=0,
        orig_width=640,
        orig_height=640,
        input_width=640,
        input_height=640,
    )
    detections = detector._postprocess(raw, info)
    assert len(detections) == 2
    assert all(isinstance(d, Detection) for d in detections)
    assert [d.class_name for d in detections] == ["Car", "Truck"]
    assert detections[0].confidence == pytest.approx(0.90)
    assert detections[1].confidence == pytest.approx(0.85)
    for d in detections:
        assert 0.0 <= d.x1 < d.x2 <= 640.0
        assert 0.0 <= d.y1 < d.y2 <= 640.0


def test_visualization_label_drawing_and_overwrite_guard(tmp_path: Path) -> None:
    """Verify overlay drawing modifies frame without mutating input and guards source file."""
    frame = np.zeros((432, 768, 3), dtype=np.uint8)
    det = Detection(class_id=2, class_name="Car", confidence=0.924, x1=100, y1=120, x2=240, y2=260)
    assert format_detection_label(det) == "Car | 92.4%"

    annotated = draw_detections(
        frame, [det], processing_fps=12.5, inference_ms=88.2, device="CPU"
    )
    assert annotated.shape == frame.shape
    assert np.array_equal(frame, np.zeros_like(frame))  # input untouched
    assert annotated.sum() > 0

    src_video = tmp_path / "input.mp4"
    src_video.write_bytes(b"source")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        create_video_writer(src_video, fps=12.5, frame_size=(768, 432), source_path=src_video)


def test_error_handling_missing_model_invalid_device_and_missing_video(tmp_path: Path) -> None:
    """Verify clear errors when model files, device, or input video are missing/invalid."""
    missing_xml = tmp_path / "missing.xml"
    with pytest.raises(DetectorError, match="not found"):
        OpenVINOVehicleDetector(DetectionConfig(openvino_model_xml=missing_xml))

    xml_without_bin = tmp_path / "only.xml"
    xml_without_bin.write_text("<net/>", encoding="utf-8")
    with pytest.raises(DetectorError, match="weights"):
        OpenVINOVehicleDetector(DetectionConfig(openvino_model_xml=xml_without_bin))

    with pytest.raises(DetectorError, match="not available"):
        OpenVINOVehicleDetector(
            DetectionConfig(openvino_model_xml=missing_xml, device="INVALID_DEVICE")
        )

    # Missing video file in pipeline (using real model if present, else check open failure directly)
    cfg = load_detection_config(show_display=False)
    if cfg.openvino_model_xml.is_file():
        pipeline = DetectionPipeline(cfg, enable_db=False)
        with pytest.raises(PipelineError, match="not found"):
            pipeline.run(source=tmp_path / "no_such_video.mp4")


# ---------------------------------------------------------------------------
# Model & local video integration tests (requires real exported model + MP4)
# ---------------------------------------------------------------------------


@pytest.mark.model_integration
def test_exported_openvino_model_loads_and_detects_traffic_frame(tmp_path: Path) -> None:
    """Run real OpenVINO CPU inference on a decoded frame from videos/traffic.mp4."""
    cfg = load_detection_config(device="CPU", show_display=False)
    if not cfg.openvino_model_xml.is_file() or not cfg.default_video_input.is_file():
        pytest.skip("Exported OpenVINO model or videos/traffic.mp4 not present.")

    names = load_model_class_names(cfg.openvino_model_xml)
    assert names.get(2) == "car"
    assert names.get(3) == "motorcycle"
    assert names.get(5) == "bus"
    assert names.get(7) == "truck"

    detector = OpenVINOVehicleDetector(cfg)
    cap = cv2.VideoCapture(str(cfg.default_video_input))
    assert cap.isOpened()
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
        ok, frame = cap.read()
    finally:
        cap.release()

    assert ok and frame is not None and frame.shape == (432, 768, 3)

    result = detector.detect(frame)
    assert isinstance(result, DetectionResult)
    assert result.device == "CPU"
    assert result.inference_time_ms > 0.0
    assert len(result.detections) >= 1
    assert any(d.class_name == "Car" for d in result.detections)
    for det in result.detections:
        assert det.class_name in {"Car", "Motorcycle", "Bus", "Truck"}
        assert det.confidence >= cfg.confidence_threshold
        assert 0.0 <= det.x1 < det.x2 <= 768.0
        assert 0.0 <= det.y1 < det.y2 <= 432.0

    # Also verify saving annotated video output produces a decodable MP4 file.
    out_video = tmp_path / "annotated_slice.mp4"
    slice_cfg = load_detection_config(
        device="CPU", output_video_path=out_video, show_display=False
    )
    pipeline = DetectionPipeline(slice_cfg, enable_tracking=False, enable_db=False)
    summary = pipeline.run(source=cfg.default_video_input, save_output=True, max_frames=15)
    assert summary.total_frames_processed == 15
    assert out_video.is_file() and out_video.stat().st_size > 0

    verify_cap = cv2.VideoCapture(str(out_video))
    try:
        assert verify_cap.isOpened()
        ok_out, out_frame = verify_cap.read()
        assert ok_out and out_frame is not None and out_frame.shape == (432, 768, 3)
    finally:
        verify_cap.release()


# ---------------------------------------------------------------------------
# Live RTSP + OpenVINO detection integration test
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_live_rtsp_detection_pipeline() -> None:
    """Run real OpenVINO vehicle detection against an active RTSP stream."""
    rtsp_url = resolve_rtsp_url()
    require_live = os.getenv("REQUIRE_LIVE_RTSP", "").strip() == "1"

    if not is_tcp_endpoint_reachable(rtsp_url):
        msg = f"Live RTSP server is not reachable at {rtsp_url}."
        if require_live:
            pytest.fail(msg)
        pytest.skip(msg)

    cfg = load_detection_config(device="CPU", show_display=False)
    if not cfg.openvino_model_xml.is_file():
        pytest.skip(f"OpenVINO model not found at {cfg.openvino_model_xml}")

    pipeline = DetectionPipeline(
        cfg, max_reconnect_attempts=2, reconnect_delay_seconds=1.0, enable_db=False
    )
    try:
        summary = pipeline.run(source=rtsp_url, save_output=False, max_frames=10)
    except PipelineError as exc:
        if require_live:
            pytest.fail(f"Live RTSP detection pipeline failed: {exc}")
        pytest.skip(f"RTSP port is open, but active stream is unavailable: {exc}")

    assert summary.total_frames_processed == 10
    assert summary.input_resolution != "0x0"
    assert summary.avg_inference_ms > 0.0
