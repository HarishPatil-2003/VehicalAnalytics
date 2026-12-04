"""SORT (Simple Online and Realtime Tracking) implementation for Vehicle Analytics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from detection.detector import Detection
from .association import associate_detections_to_tracks
from .kalman_filter import KalmanBoxTracker


@dataclass(frozen=True)
class Track:
    """Structured state snapshot for an active tracked vehicle."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    age: int
    hits: int
    time_since_update: int
    is_confirmed: bool
    trajectory: tuple[tuple[float, float], ...] = ()


class SORTTracker:
    """SORT tracker coupling Kalman motion prediction with IoU + Hungarian matching."""

    def __init__(
        self,
        max_age: int = 15,
        min_hits: int = 3,
        iou_threshold: float = 0.30,
        trajectory_history_length: int = 30,
    ) -> None:
        if max_age < 0:
            raise ValueError(f"max_age must be >= 0, got {max_age}")
        if min_hits < 1:
            raise ValueError(f"min_hits must be >= 1, got {min_hits}")
        if not (0.0 < iou_threshold <= 1.0):
            raise ValueError(f"iou_threshold must be in (0.0, 1.0], got {iou_threshold}")

        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trajectory_history_length = trajectory_history_length

        self._trackers: list[KalmanBoxTracker] = []
        self._next_track_id = 1
        self._confirmed_ids_seen: set[int] = set()

    @property
    def confirmed_track_count(self) -> int:
        """Total number of distinct track IDs that reached confirmed status."""
        return len(self._confirmed_ids_seen)

    def update(self, detections: list[Detection]) -> list[Track]:
        """Advance SORT by one frame with current frame detections and return active tracks."""
        predicted_boxes: list[np.ndarray] = []
        predicted_class_ids: list[int] = []
        valid_trackers: list[KalmanBoxTracker] = []

        for tracker in self._trackers:
            pred = tracker.predict()
            if np.any(np.isnan(pred)):
                continue
            valid_trackers.append(tracker)
            predicted_boxes.append(pred)
            predicted_class_ids.append(tracker.class_id)
        self._trackers = valid_trackers

        det_bboxes = (
            np.array([[d.x1, d.y1, d.x2, d.y2] for d in detections], dtype=np.float64)
            if detections
            else np.empty((0, 4), dtype=np.float64)
        )
        det_class_ids = [d.class_id for d in detections]

        trk_bboxes = (
            np.array(predicted_boxes, dtype=np.float64)
            if predicted_boxes
            else np.empty((0, 4), dtype=np.float64)
        )

        matched, unmatched_dets, _ = associate_detections_to_tracks(
            det_bboxes=det_bboxes,
            det_class_ids=det_class_ids,
            track_bboxes=trk_bboxes,
            track_class_ids=predicted_class_ids,
            iou_threshold=self.iou_threshold,
        )

        for det_idx, trk_idx in matched:
            det = detections[det_idx]
            self._trackers[trk_idx].update(
                (det.x1, det.y1, det.x2, det.y2),
                confidence=det.confidence,
            )

        for det_idx in unmatched_dets:
            det = detections[det_idx]
            new_tracker = KalmanBoxTracker(
                track_id=self._next_track_id,
                bbox=(det.x1, det.y1, det.x2, det.y2),
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                trajectory_history_length=self.trajectory_history_length,
            )
            self._next_track_id += 1
            self._trackers.append(new_tracker)

        # Prune tracks that exceeded max_age without matching detections.
        surviving: list[KalmanBoxTracker] = []
        tracks_out: list[Track] = []
        for tracker in self._trackers:
            if tracker.time_since_update > self.max_age:
                continue
            surviving.append(tracker)
            is_confirmed = tracker.hits >= self.min_hits
            if is_confirmed:
                self._confirmed_ids_seen.add(tracker.track_id)

            tracks_out.append(
                Track(
                    track_id=tracker.track_id,
                    class_id=tracker.class_id,
                    class_name=tracker.class_name,
                    confidence=tracker.confidence,
                    bbox=tracker.current_bbox(),
                    center=tracker.current_center(),
                    age=tracker.age,
                    hits=tracker.hits,
                    time_since_update=tracker.time_since_update,
                    is_confirmed=is_confirmed,
                    trajectory=tuple(tracker.trajectory),
                )
            )
        self._trackers = surviving
        return tracks_out
