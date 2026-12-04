"""IoU calculation and Hungarian assignment for SORT data association."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou_matrix(bboxes_a: np.ndarray, bboxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise Intersection over Union (IoU) between two `[N, 4]` and `[M, 4]` arrays."""
    if bboxes_a.size == 0 or bboxes_b.size == 0:
        return np.zeros((len(bboxes_a), len(bboxes_b)), dtype=np.float64)

    a = bboxes_a.astype(np.float64)[:, None, :]  # (N, 1, 4)
    b = bboxes_b.astype(np.float64)[None, :, :]  # (1, M, 4)

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])

    union_area = area_a + area_b - inter_area
    return np.where(union_area > 0.0, inter_area / union_area, 0.0)


def associate_detections_to_tracks(
    det_bboxes: np.ndarray,
    det_class_ids: list[int],
    track_bboxes: np.ndarray,
    track_class_ids: list[int],
    iou_threshold: float = 0.30,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match detections to predicted track boxes via IoU + Hungarian assignment.

    Enforces vehicle class consistency: detections and tracks with different
    `class_id` values are never matched together.
    """
    num_dets = len(det_bboxes)
    num_tracks = len(track_bboxes)

    if num_dets == 0:
        return [], [], list(range(num_tracks))
    if num_tracks == 0:
        return [], list(range(num_dets)), []

    iou_matrix = compute_iou_matrix(det_bboxes, track_bboxes)

    # Disallow cross-class matching via large cost penalty before Hungarian assignment.
    cost_matrix = -iou_matrix.copy()
    for d_idx in range(num_dets):
        for t_idx in range(num_tracks):
            if det_class_ids[d_idx] != track_class_ids[t_idx]:
                cost_matrix[d_idx, t_idx] = 1e6

    row_indices, col_indices = linear_sum_assignment(cost_matrix)

    matched: list[tuple[int, int]] = []
    matched_dets: set[int] = set()
    matched_tracks: set[int] = set()

    for d_idx, t_idx in zip(row_indices, col_indices):
        if det_class_ids[d_idx] != track_class_ids[t_idx]:
            continue
        if iou_matrix[d_idx, t_idx] < iou_threshold:
            continue
        matched.append((int(d_idx), int(t_idx)))
        matched_dets.add(int(d_idx))
        matched_tracks.add(int(t_idx))

    unmatched_detections = [d for d in range(num_dets) if d not in matched_dets]
    unmatched_tracks = [t for t in range(num_tracks) if t not in matched_tracks]
    return matched, unmatched_detections, unmatched_tracks
