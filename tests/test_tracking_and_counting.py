"""Deterministic unit tests and live integration tests for Phase 4 SORT & counting."""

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

from config import load_detection_config  # noqa: E402
from counting.line_counter import CrossingEvent, LineCounter  # noqa: E402
from detection.detector import Detection  # noqa: E402
from pipeline import DetectionPipeline, PipelineError  # noqa: E402
from rtsp_receiver import is_tcp_endpoint_reachable, resolve_rtsp_url  # noqa: E402
from tracking.association import associate_detections_to_tracks, compute_iou_matrix  # noqa: E402
from tracking.kalman_filter import KalmanBoxTracker  # noqa: E402
from tracking.sort_tracker import SORTTracker, Track  # noqa: E402
from visualization.draw_detections import draw_tracked_and_counted  # noqa: E402


def _det(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    class_id: int = 2,
    class_name: str = "Car",
    confidence: float = 0.90,
) -> Detection:
    return Detection(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def _track(
    track_id: int,
    cx: float,
    cy: float,
    w: float = 80.0,
    h: float = 60.0,
    is_confirmed: bool = True,
    class_name: str = "Car",
    class_id: int = 2,
) -> Track:
    return Track(
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        confidence=0.92,
        bbox=(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0),
        center=(cx, cy),
        age=5,
        hits=5 if is_confirmed else 1,
        time_since_update=0,
        is_confirmed=is_confirmed,
        trajectory=((cx, cy),),
    )


# ---------------------------------------------------------------------------
# SORT unit tests (synthetic deterministic sequences)
# ---------------------------------------------------------------------------


def test_kalman_filter_predicts_linear_motion() -> None:
    """Verify KalmanBoxTracker learns velocity and predicts continued displacement."""
    kf = KalmanBoxTracker(
        track_id=1,
        bbox=(100.0, 100.0, 180.0, 160.0),
        class_id=2,
        class_name="Car",
        confidence=0.9,
    )
    # Move +10 px in y per frame over 4 updates
    for step in range(1, 5):
        kf.predict()
        kf.update((100.0, 100.0 + 10.0 * step, 180.0, 160.0 + 10.0 * step))

    pred_bbox = kf.predict()
    pred_cy = float((pred_bbox[1] + pred_bbox[3]) / 2.0)
    last_cy = 130.0 + 40.0
    assert pred_cy > last_cy  # velocity drives center forward downward


def test_iou_matrix_exact_values() -> None:
    """Verify IoU calculation for identical, partial-overlap, and disjoint boxes."""
    a = np.array([[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 120.0, 120.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]])
    iou = compute_iou_matrix(a, b)
    assert iou.shape == (2, 2)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(50.0 / 150.0)
    assert iou[1, 0] == pytest.approx(0.0)
    assert iou[1, 1] == pytest.approx(0.0)


def test_hungarian_assignment_and_class_consistency() -> None:
    """Verify Hungarian assignment matches optimal pairs and forbids cross-class matches."""
    det_boxes = np.array([[10.0, 10.0, 50.0, 50.0], [200.0, 200.0, 260.0, 260.0]])
    trk_boxes = np.array([[202.0, 202.0, 262.0, 262.0], [12.0, 12.0, 52.0, 52.0]])
    matched, unm_d, unm_t = associate_detections_to_tracks(
        det_bboxes=det_boxes,
        det_class_ids=[2, 7],
        track_bboxes=trk_boxes,
        track_class_ids=[7, 2],
        iou_threshold=0.30,
    )
    assert sorted(matched) == [(0, 1), (1, 0)]
    assert unm_d == [] and unm_t == []

    # Same coordinates, incompatible classes (Car vs Truck) -> must NOT match
    matched_diff, unm_d2, unm_t2 = associate_detections_to_tracks(
        det_bboxes=np.array([[10.0, 10.0, 50.0, 50.0]]),
        det_class_ids=[7],
        track_bboxes=np.array([[10.0, 10.0, 50.0, 50.0]]),
        track_class_ids=[2],
        iou_threshold=0.30,
    )
    assert matched_diff == []
    assert unm_d2 == [0]
    assert unm_t2 == [0]


def test_sort_track_creation_persistence_confirmation_and_aging() -> None:
    """Verify persistent track IDs, confirmation threshold, and max_age deletion."""
    tracker = SORTTracker(max_age=2, min_hits=3, iou_threshold=0.30)

    # Frame 0..9: single continuously moving car -> same persistent track_id
    observed_ids: set[int] = set()
    confirmed_states: list[bool] = []
    for frame_idx in range(10):
        y1 = 50.0 + frame_idx * 12.0
        tracks = tracker.update([_det(100.0, y1, 180.0, y1 + 60.0)])
        assert len(tracks) == 1
        observed_ids.add(tracks[0].track_id)
        confirmed_states.append(tracks[0].is_confirmed)

    assert len(observed_ids) == 1
    assert confirmed_states[:2] == [False, False]  # hits=1, hits=2 < min_hits=3
    assert all(confirmed_states[2:])  # hits >= 3 -> confirmed
    assert tracker.confirmed_track_count == 1

    # Missing detections for max_age=2 frames -> track ages but stays alive
    t_miss1 = tracker.update([])
    assert len(t_miss1) == 1 and t_miss1[0].time_since_update == 1
    t_miss2 = tracker.update([])
    assert len(t_miss2) == 1 and t_miss2[0].time_since_update == 2

    # Frame 3 with no detection -> exceeds max_age=2, deleted
    t_miss3 = tracker.update([])
    assert t_miss3 == []


def test_sort_two_vehicles_and_class_separation() -> None:
    """Verify multi-vehicle association keeps distinct IDs and separates vehicle classes."""
    tracker = SORTTracker(max_age=5, min_hits=2, iou_threshold=0.30)

    for step in range(5):
        car = _det(100.0, 60.0 + step * 10.0, 180.0, 120.0 + step * 10.0, class_id=2, class_name="Car")
        truck = _det(350.0, 300.0 - step * 10.0, 450.0, 380.0 - step * 10.0, class_id=7, class_name="Truck")
        tracks = tracker.update([car, truck])
        assert len(tracks) == 2

    assert tracker.confirmed_track_count == 2
    by_class = {t.class_name: t.track_id for t in tracks}
    assert by_class["Car"] != by_class["Truck"]

    # Suddenly replace car detection at identical coords with Bus -> must spawn new track, not hijack Car ID
    bus_override = _det(100.0, 110.0, 180.0, 170.0, class_id=5, class_name="Bus")
    tracks_after = tracker.update([bus_override])
    bus_tracks = [t for t in tracks_after if t.class_name == "Bus"]
    assert len(bus_tracks) == 1
    assert bus_tracks[0].track_id != by_class["Car"]


# ---------------------------------------------------------------------------
# LineCounter unit tests (directions, hysteresis, gaps, duplicate prevention)
# ---------------------------------------------------------------------------


def test_line_counter_a_to_b_b_to_a_and_unconfirmed_filtering() -> None:
    """Verify A_TO_B, B_TO_A, event structure, and ignoring unconfirmed tracks."""
    counter = LineCounter(
        line_id="line-1",
        line_start=(0, 200),
        line_end=(600, 200),
        hysteresis=8.0,
    )

    # Unconfirmed track crossing must be ignored
    assert counter.update([_track(99, 200.0, 150.0, is_confirmed=False)], frame_index=0) == []
    assert counter.update([_track(99, 200.0, 250.0, is_confirmed=False)], frame_index=1) == []
    assert counter.total_count == 0

    # Track 1 moves A (y < 200) -> B (y > 200) => A_TO_B
    assert counter.update([_track(1, 200.0, 160.0)], frame_index=2) == []
    events_1 = counter.update([_track(1, 200.0, 240.0)], frame_index=3)
    assert len(events_1) == 1
    ev1 = events_1[0]
    assert isinstance(ev1, CrossingEvent)
    assert ev1.track_id == 1
    assert ev1.vehicle_class == "Car"
    assert ev1.direction == "A_TO_B"
    assert ev1.line_id == "line-1"
    assert ev1.crossing_position == pytest.approx((200.0, 200.0), abs=1.0)

    # Track 2 moves B (y > 200) -> A (y < 200) => B_TO_A
    assert counter.update([_track(2, 350.0, 240.0, class_name="Truck", class_id=7)], frame_index=4) == []
    events_2 = counter.update([_track(2, 350.0, 160.0, class_name="Truck", class_id=7)], frame_index=5)
    assert len(events_2) == 1
    assert events_2[0].direction == "B_TO_A"
    assert events_2[0].vehicle_class == "Truck"

    assert counter.total_count == 2
    assert counter.a_to_b_count == 1
    assert counter.b_to_a_count == 1


def test_line_counter_duplicate_prevention_and_jitter_rejection() -> None:
    """Verify same track never double-counts and bbox jitter inside hysteresis causes 0 events."""
    counter = LineCounter(
        line_id="line-1",
        line_start=(0, 200),
        line_end=(600, 200),
        hysteresis=10.0,
    )

    # Jitter right around y=200 within +-10px hysteresis -> 0 events
    for idx, y in enumerate([194.0, 205.0, 196.0, 204.0, 198.0, 202.0]):
        assert counter.update([_track(10, 250.0, y)], frame_index=idx) == []
    assert counter.total_count == 0

    # Genuine crossing A -> B -> hovers -> reverses back to A -> still only 1 event!
    counter.update([_track(11, 250.0, 150.0)], frame_index=10)
    ev = counter.update([_track(11, 250.0, 240.0)], frame_index=11)
    assert len(ev) == 1
    assert counter.update([_track(11, 250.0, 205.0)], frame_index=12) == []
    assert counter.update([_track(11, 250.0, 150.0)], frame_index=13) == []
    assert counter.update([_track(11, 250.0, 240.0)], frame_index=14) == []
    assert counter.total_count == 1


def test_line_counter_handles_detection_gap_and_segment_bounds() -> None:
    """Verify track reappearing after missed frames still counts, while off-segment crossings do not."""
    counter = LineCounter(
        line_id="line-1",
        line_start=(100, 200),
        line_end=(400, 200),
        hysteresis=8.0,
    )

    # Track 20 appears on side A, disappears for 3 frames, reappears on side B
    counter.update([_track(20, 250.0, 170.0)], frame_index=0)
    for gap_frame in (1, 2, 3):
        assert counter.update([], frame_index=gap_frame) == []
    events = counter.update([_track(20, 250.0, 230.0)], frame_index=4)
    assert len(events) == 1
    assert events[0].direction == "A_TO_B"

    # Track 21 crosses at x=550 (completely outside segment [100, 400]) -> ignored
    counter.update([_track(21, 550.0, 170.0)], frame_index=5)
    assert counter.update([_track(21, 550.0, 230.0)], frame_index=6) == []
    assert counter.total_count == 1


def test_tracked_visualization_draws_overlay() -> None:
    """Verify tracked, segmented & counted overlay renders masks, centers, crossings without mutating input."""
    frame = np.zeros((432, 768, 3), dtype=np.uint8)
    tracks = [_track(3, 250.0, 210.0, is_confirmed=True)]
    # Painted body mask inside crop (210,180,290,240): circular/shaped interior only, glass/corners excluded
    mask = np.zeros((60, 80), dtype=bool)
    mask[20:45, 25:60] = True
    annotated = draw_tracked_and_counted(
        frame,
        tracks=tracks,
        line_start=(0, 216),
        line_end=(768, 216),
        line_id="line-1",
        total_crossings=1,
        a_to_b_count=1,
        b_to_a_count=0,
        recent_events=[
            CrossingEvent(
                event_id=1,
                track_id=3,
                vehicle_class="Car",
                direction="A_TO_B",
                timestamp="2026-12-04T00:00:00Z",
                line_id="line-1",
                crossing_position=(250.0, 216.0),
                frame_index=10,
            )
        ],
        processing_fps=10.5,
        inference_ms=95.0,
        tracking_ms=0.5,
        device="CPU",
        track_segmentations={3: ((210, 180, 290, 240), mask)},
        frame_index=12,
    )
    assert annotated.shape == frame.shape
    assert np.array_equal(frame, np.zeros_like(frame))
    assert annotated.sum() > 0
    # Mask interior pixels strictly blended (>0), whereas unmasked crop corner inside bbox remains dark
    assert annotated[210, 260].sum() > 0
    assert annotated[185, 215].sum() == 0


# ---------------------------------------------------------------------------
# Local MP4 & Live RTSP integration tests (real YOLO + OpenVINO + real SORT)
# ---------------------------------------------------------------------------


@pytest.mark.model_integration
def test_local_mp4_sort_tracking_and_line_counting_integration(tmp_path: Path) -> None:
    """Run real YOLO26s OpenVINO + SORT + LineCounter across videos/traffic.mp4."""
    cfg = load_detection_config(
        device="CPU",
        tracked_output_video_path=tmp_path / "tracked_test.mp4",
        show_display=False,
    )
    if not cfg.openvino_model_xml.is_file() or not cfg.default_video_input.is_file():
        pytest.skip("Exported OpenVINO model or videos/traffic.mp4 not present.")

    pipeline = DetectionPipeline(cfg, enable_tracking=True, enable_db=False)
    summary = pipeline.run(source=cfg.default_video_input, save_output=True)

    assert summary.total_frames_processed == 377
    assert summary.confirmed_tracks >= 1
    assert summary.total_crossings >= 1
    assert summary.total_crossings == (summary.a_to_b_count + summary.b_to_a_count)
    assert summary.output_video_path is not None
    out_file = Path(summary.output_video_path)
    assert out_file.is_file() and out_file.stat().st_size > 0

    cap = cv2.VideoCapture(str(out_file))
    try:
        assert cap.isOpened()
        ok, decoded = cap.read()
        assert ok and decoded is not None and decoded.shape == (432, 768, 3)
    finally:
        cap.release()


@pytest.mark.integration
def test_live_rtsp_sort_tracking_and_counting_integration() -> None:
    """Run real YOLO26s OpenVINO + SORT + LineCounter on an active RTSP stream."""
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
        cfg,
        max_reconnect_attempts=2,
        reconnect_delay_seconds=1.0,
        enable_tracking=True,
        enable_db=False,
    )
    try:
        summary = pipeline.run(source=rtsp_url, save_output=False, max_frames=120)
    except PipelineError as exc:
        if require_live:
            pytest.fail(f"Live RTSP tracking pipeline failed: {exc}")
        pytest.skip(f"RTSP port is open, but active stream is unavailable: {exc}")

    assert summary.total_frames_processed == 120
    assert summary.input_resolution != "0x0"
    assert summary.avg_inference_ms > 0.0
    assert summary.avg_tracking_ms >= 0.0
