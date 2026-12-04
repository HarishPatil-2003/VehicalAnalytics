"""OpenCV visualization utilities for detection, SORT tracks, and counting lines."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from classification.color_aggregator import VehicleColorPrediction
from counting.line_counter import CrossingEvent
from detection.detector import Detection
from tracking.sort_tracker import Track

VEHICLE_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Car": (0, 210, 0),
    "Motorcycle": (255, 175, 0),
    "Bus": (0, 165, 255),
    "Truck": (0, 80, 255),
}
DEFAULT_BOX_COLOR: tuple[int, int, int] = (200, 200, 50)
COUNTING_LINE_COLOR: tuple[int, int, int] = (0, 255, 255)
TRAJECTORY_COLOR: tuple[int, int, int] = (255, 220, 80)


def format_detection_label(detection: Detection) -> str:
    """Format category and confidence percentage label cleanly."""
    return f"{detection.class_name} | {detection.confidence * 100.0:.1f}%"


def format_track_label(
    track: Track,
    color_prediction: VehicleColorPrediction | None = None,
) -> str:
    """Format SORT track ID, category, optional color, and confidence score cleanly."""
    status = "" if track.is_confirmed else " (tentative)"
    if color_prediction is not None:
        if color_prediction.aggregated_color != "Unknown":
            color_txt = (
                f"{color_prediction.aggregated_color} "
                f"({color_prediction.aggregated_confidence * 100.0:.0f}%)"
            )
        else:
            color_txt = "Unknown"
        return (
            f"ID #{track.track_id} | {track.class_name} | {color_txt} | "
            f"{track.confidence * 100.0:.1f}%{status}"
        )
    return f"ID #{track.track_id} | {track.class_name} | {track.confidence * 100.0:.1f}%{status}"


def _draw_dashed_rect(
    canvas: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 7,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for sx, sy, ex, ey in (
        (x1, y1, x2, y1),
        (x2, y1, x2, y2),
        (x2, y2, x1, y2),
        (x1, y2, x1, y1),
    ):
        dist = int(round(np.hypot(ex - sx, ey - sy)))
        if dist <= 0:
            continue
        steps = max(1, dist // (dash_len * 2))
        for i in range(steps + 1):
            t0 = (i * dash_len * 2) / dist
            t1 = min(1.0, (i * dash_len * 2 + dash_len) / dist)
            if t0 >= 1.0:
                break
            p0 = (int(round(sx + (ex - sx) * t0)), int(round(sy + (ey - sy) * t0)))
            p1_d = (int(round(sx + (ex - sx) * t1)), int(round(sy + (ey - sy) * t1)))
            cv2.line(canvas, p0, p1_d, color, thickness, cv2.LINE_AA)


def _draw_labeled_box(
    canvas: np.ndarray,
    bbox: tuple[float, float, float, float],
    label: str,
    color: tuple[int, int, int],
    *,
    is_confirmed: bool = True,
) -> None:
    frame_h, frame_w = canvas.shape[:2]
    x1 = max(0, min(int(round(bbox[0])), frame_w - 1))
    y1 = max(0, min(int(round(bbox[1])), frame_h - 1))
    x2 = max(0, min(int(round(bbox[2])), frame_w - 1))
    y2 = max(0, min(int(round(bbox[3])), frame_h - 1))

    if is_confirmed:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    else:
        _draw_dashed_rect(canvas, (x1, y1), (x2, y2), color, thickness=1)

    (text_w, text_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
    )
    label_y_top = y1 - text_h - baseline - 6
    if label_y_top < 0:
        label_y_top = min(frame_h - text_h - baseline - 6, y1 + 2)
    label_y_bottom = label_y_top + text_h + baseline + 6
    label_x_right = min(frame_w - 1, x1 + text_w + 8)

    cv2.rectangle(
        canvas,
        (x1, max(0, label_y_top)),
        (label_x_right, min(frame_h - 1, label_y_bottom)),
        color,
        -1,
    )
    cv2.putText(
        canvas,
        label,
        (x1 + 4, min(frame_h - 4, label_y_bottom - baseline - 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def _draw_painted_body_masks(
    canvas: np.ndarray,
    visible_tracks: list[Track],
    track_segmentations: dict[int, tuple[tuple[int, int, int, int], np.ndarray]] | None,
) -> int:
    """Blend genuine YOLO11n painted-body masks (excluding glass/wheels/lights) onto frame."""
    if not track_segmentations:
        return 0

    frame_h, frame_w = canvas.shape[:2]
    drawn_masks = 0
    mask_tint = np.array([240, 210, 45], dtype=np.float32)  # High-contrast cyan/aqua BGR
    contour_color = (255, 240, 120)

    for track in visible_tracks:
        seg_entry = track_segmentations.get(track.track_id)
        if seg_entry is None:
            continue
        crop_bbox, raw_mask = seg_entry
        if raw_mask is None or not isinstance(raw_mask, np.ndarray) or raw_mask.size == 0:
            continue
        x1, y1, x2, y2 = (int(v) for v in crop_bbox)
        cx1 = max(0, min(x1, frame_w))
        cy1 = max(0, min(y1, frame_h))
        cx2 = max(0, min(x2, frame_w))
        cy2 = max(0, min(y2, frame_h))
        if cx2 <= cx1 or cy2 <= cy1:
            continue

        mh, mw = raw_mask.shape[:2]
        roi_w = min(cx2 - cx1, mw)
        roi_h = min(cy2 - cy1, mh)
        if roi_w <= 0 or roi_h <= 0:
            continue

        mask_roi = raw_mask[:roi_h, :roi_w].astype(bool, copy=False)
        if not np.any(mask_roi):
            continue

        roi = canvas[cy1 : cy1 + roi_h, cx1 : cx1 + roi_w]
        blended = (
            roi[mask_roi].astype(np.float32) * 0.56 + mask_tint * 0.44
        ).clip(0, 255).astype(np.uint8)
        roi[mask_roi] = blended

        contours, _ = cv2.findContours(
            mask_roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            cv2.drawContours(
                canvas[cy1 : cy1 + roi_h, cx1 : cx1 + roi_w],
                contours,
                -1,
                contour_color,
                1,
                cv2.LINE_AA,
            )
        drawn_masks += 1
    return drawn_masks


def _draw_hud_lines(canvas: np.ndarray, lines: list[str]) -> None:
    if not lines:
        return
    max_w = 0
    for line in lines:
        (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        max_w = max(max_w, tw)

    frame_h, frame_w = canvas.shape[:2]
    box_w = min(frame_w - 16, max_w + 20)
    box_h = min(frame_h - 16, len(lines) * 20 + 14)
    if box_w > 20 and box_h > 20:
        roi = canvas[6 : 6 + box_h, 8 : 8 + box_w]
        canvas[6 : 6 + box_h, 8 : 8 + box_w] = (roi.astype(np.float32) * 0.38).astype(np.uint8)
        cv2.rectangle(canvas, (8, 6), (8 + box_w, 6 + box_h), (70, 90, 120), 1)

    for idx, line in enumerate(lines):
        y_pos = 23 + idx * 20
        if y_pos >= frame_h - 4:
            break
        cv2.putText(
            canvas,
            line,
            (16, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (110, 255, 175),
            1,
            cv2.LINE_AA,
        )


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    processing_fps: float = 0.0,
    inference_ms: float = 0.0,
    device: str = "CPU",
    in_place: bool = False,
) -> np.ndarray:
    """Render vehicle bounding boxes, labels, dimensions, and FPS HUD onto a frame."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Cannot draw detections on an empty frame.")

    canvas = frame if in_place else frame.copy()
    frame_h, frame_w = canvas.shape[:2]

    for det in detections:
        color = VEHICLE_COLORS_BGR.get(det.class_name, DEFAULT_BOX_COLOR)
        _draw_labeled_box(
            canvas,
            (det.x1, det.y1, det.x2, det.y2),
            format_detection_label(det),
            color,
        )

    _draw_hud_lines(
        canvas,
        [
            f"Resolution: {frame_w}x{frame_h} | Device: {device}",
            f"Processing FPS: {processing_fps:.1f} | Inference: {inference_ms:.1f} ms",
            f"Vehicles (frame): {len(detections)}",
        ],
    )
    return canvas


def draw_tracked_and_counted(
    frame: np.ndarray,
    tracks: list[Track],
    line_start: tuple[int, int],
    line_end: tuple[int, int],
    line_id: str,
    total_crossings: int,
    a_to_b_count: int,
    b_to_a_count: int,
    recent_events: list[CrossingEvent] | None = None,
    track_colors: dict[int, VehicleColorPrediction] | None = None,
    processing_fps: float = 0.0,
    inference_ms: float = 0.0,
    tracking_ms: float = 0.0,
    color_ms: float = 0.0,
    device: str = "CPU",
    in_place: bool = False,
    track_segmentations: dict[int, tuple[tuple[int, int, int, int], np.ndarray]] | None = None,
    frame_index: int | None = None,
) -> np.ndarray:
    """Render detections, SORT tracks, centers, trajectories, YOLO11n body masks, colors, & crossings."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Cannot draw tracking overlays on an empty frame.")

    canvas = frame if in_place else frame.copy()
    frame_h, frame_w = canvas.shape[:2]

    visible_tracks = [t for t in tracks if t.time_since_update <= 1]

    # 1. Genuine YOLO11n painted-body segmentation masks (below boxes/lines/labels)
    masked_count = _draw_painted_body_masks(canvas, visible_tracks, track_segmentations)

    # 2. Virtual counting line with accurate A/B directional side indicators
    p1 = (max(0, min(int(line_start[0]), frame_w - 1)), max(0, min(int(line_start[1]), frame_h - 1)))
    p2 = (max(0, min(int(line_end[0]), frame_w - 1)), max(0, min(int(line_end[1]), frame_h - 1)))
    cv2.line(canvas, p1, p2, COUNTING_LINE_COLOR, 3, cv2.LINE_AA)
    cv2.circle(canvas, p1, 4, COUNTING_LINE_COLOR, -1, cv2.LINE_AA)
    cv2.circle(canvas, p2, 4, COUNTING_LINE_COLOR, -1, cv2.LINE_AA)

    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    seg_len = float(np.hypot(dx, dy)) or 1.0
    nx, ny = -dy / seg_len, dx / seg_len  # Side B normal matching LineCounter.signed_distance

    line_lbl_x = max(12, min(frame_w - 140, int(p1[0] + dx * 0.08)))
    line_lbl_y = max(22, min(frame_h - 10, int(p1[1] + dy * 0.08) - 8))
    cv2.putText(
        canvas,
        f"LINE {line_id}",
        (line_lbl_x, line_lbl_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"LINE {line_id}",
        (line_lbl_x, line_lbl_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        COUNTING_LINE_COLOR,
        1,
        cv2.LINE_AA,
    )
    anchor_x = int(p1[0] + dx * 0.88)
    anchor_y = int(p1[1] + dy * 0.88)
    side_a_pt = (max(8, min(frame_w - 72, int(anchor_x - nx * 24 - 22))), max(18, min(frame_h - 8, int(anchor_y - ny * 24))))
    side_b_pt = (max(8, min(frame_w - 72, int(anchor_x + nx * 24 - 22))), max(18, min(frame_h - 8, int(anchor_y + ny * 24))))
    for txt, pt in (("SIDE A", side_a_pt), ("SIDE B", side_b_pt)):
        cv2.putText(canvas, txt, pt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, txt, pt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 240, 255), 1, cv2.LINE_AA)

    # 3. Real LineCounter crossing markers at exact crossing positions
    if recent_events:
        visible_events = [
            ev for ev in recent_events
            if frame_index is None or ev.frame_index is None or ev.frame_index <= frame_index
        ]
        for ev in visible_events[-12:]:
            cx = max(4, min(frame_w - 5, int(round(ev.crossing_position[0]))))
            cy = max(4, min(frame_h - 5, int(round(ev.crossing_position[1]))))
            is_fresh = (
                frame_index is None
                or ev.frame_index is None
                or (frame_index - ev.frame_index) <= 30
            )
            ring_color = (255, 230, 40) if is_fresh else (180, 195, 110)
            cv2.circle(canvas, (cx, cy), 8 if is_fresh else 5, ring_color, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 4 if is_fresh else 3, (0, 255, 255), -1, cv2.LINE_AA)
            badge = f"CROSS #{ev.track_id} {ev.direction}"
            bx = max(8, min(frame_w - 170, cx + 10))
            by = max(18, min(frame_h - 8, cy - 6))
            cv2.putText(canvas, badge, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, badge, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.44, ring_color, 1, cv2.LINE_AA)

    # 4. Trajectories, track centers, bounding boxes, class, confidence, track IDs, & color labels
    for track in visible_tracks:
        color = VEHICLE_COLORS_BGR.get(track.class_name, DEFAULT_BOX_COLOR)
        if not track.is_confirmed:
            color = (170, 170, 170)

        if len(track.trajectory) >= 2:
            pts = np.array(
                [[int(round(px)), int(round(py))] for px, py in track.trajectory],
                dtype=np.int32,
            ).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=False, color=TRAJECTORY_COLOR, thickness=2, lineType=cv2.LINE_AA)

        tcx = max(0, min(frame_w - 1, int(round(track.center[0]))))
        tcy = max(0, min(frame_h - 1, int(round(track.center[1]))))
        cv2.circle(canvas, (tcx, tcy), 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, (tcx, tcy), 3, color, -1, cv2.LINE_AA)

        color_pred = track_colors.get(track.track_id) if track_colors is not None else None
        _draw_labeled_box(
            canvas,
            track.bbox,
            format_track_label(track, color_prediction=color_pred),
            color,
            is_confirmed=track.is_confirmed,
        )

    latest_dir = recent_events[-1].direction if recent_events else "None"
    latest_id = f"#{recent_events[-1].track_id}" if recent_events else "-"
    hud_lines = [
        f"Res: {frame_w}x{frame_h} | Device: {device} | FPS: {processing_fps:.1f}",
        f"Detect: {inference_ms:.1f}ms | SORT: {tracking_ms:.1f}ms | Tracks: {len(visible_tracks)} | Seg Masks: {masked_count}",
        f"Crossings: {total_crossings} (A_TO_B: {a_to_b_count} | B_TO_A: {b_to_a_count}) | Last: {latest_id} {latest_dir}",
    ]
    if track_colors is not None:
        color_summary = ", ".join(
            f"#{t.track_id}:{track_colors[t.track_id].aggregated_color}"
            for t in visible_tracks
            if t.track_id in track_colors
        )
        hud_lines.append(
            f"Seg+Color: {color_ms:.1f}ms | Colors: {color_summary or 'None'}"
        )
    _draw_hud_lines(canvas, hud_lines)
    return canvas


def create_video_writer(
    output_path: Path,
    fps: float,
    frame_size: tuple[int, int],
    source_path: Path | None = None,
    preferred_codecs: tuple[str, ...] = ("mp4v", "avc1", "H264"),
) -> tuple[cv2.VideoWriter, str]:
    """Initialize a verified OpenCV VideoWriter without overwriting the source video."""
    resolved_out = output_path.resolve()
    if source_path is not None and resolved_out == source_path.resolve():
        raise ValueError(f"Refusing to overwrite original input video: {resolved_out}")

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = fps if fps and fps > 0.0 else 12.5
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid output video frame_size: {frame_size}")

    for codec in preferred_codecs:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(resolved_out), fourcc, safe_fps, (width, height))
        if writer.isOpened():
            return writer, codec
        writer.release()

    raise RuntimeError(
        f"Failed to initialize OpenCV VideoWriter for {resolved_out} using codecs {preferred_codecs}."
    )
