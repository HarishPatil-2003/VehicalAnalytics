"""Constant-velocity Kalman filter for SORT bounding-box state estimation."""

from __future__ import annotations

from collections import deque

import numpy as np


def convert_bbox_to_z(bbox: np.ndarray | tuple[float, float, float, float]) -> np.ndarray:
    """Convert `[x1, y1, x2, y2]` bounding box into SORT state observation `[u, v, s, r]`."""
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    w = max(1e-3, x2 - x1)
    h = max(1e-3, y2 - y1)
    u = x1 + w / 2.0
    v = y1 + h / 2.0
    s = w * h
    r = w / h
    return np.array([[u], [v], [s], [r]], dtype=np.float64)


def convert_x_to_bbox(state: np.ndarray) -> np.ndarray:
    """Convert SORT Kalman state `[u, v, s, r, ...]` back into `[x1, y1, x2, y2]`."""
    u = float(state[0, 0])
    v = float(state[1, 0])
    s = max(1e-3, float(state[2, 0]))
    r = max(1e-3, float(state[3, 0]))
    w = float(np.sqrt(s * r))
    h = s / max(1e-3, w)
    return np.array(
        [u - w / 2.0, v - h / 2.0, u + w / 2.0, v + h / 2.0],
        dtype=np.float32,
    )


class KalmanBoxTracker:
    """Tracks an individual object bounding box using a 7-state Kalman filter.

    State vector: `x = [u, v, s, r, du, dv, ds]^T`
    where `(u, v)` is box center, `s = w * h` is scale/area, and `r = w / h`
    is aspect ratio.
    """

    def __init__(
        self,
        track_id: int,
        bbox: np.ndarray | tuple[float, float, float, float],
        class_id: int,
        class_name: str,
        confidence: float,
        trajectory_history_length: int = 30,
    ) -> None:
        self.track_id = track_id
        self.class_id = int(class_id)
        self.class_name = class_name
        self.confidence = float(confidence)

        # 7x7 constant-velocity state transition matrix
        self._F = np.eye(7, dtype=np.float64)
        self._F[0, 4] = 1.0
        self._F[1, 5] = 1.0
        self._F[2, 6] = 1.0

        # 4x7 observation matrix mapping state -> [u, v, s, r]
        self._H = np.zeros((4, 7), dtype=np.float64)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0
        self._H[2, 2] = 1.0
        self._H[3, 3] = 1.0

        # Measurement noise covariance R
        self._R = np.eye(4, dtype=np.float64)
        self._R[2:, 2:] *= 10.0

        # State estimate covariance P (high initial uncertainty on unobservable velocities)
        self._P = np.eye(7, dtype=np.float64) * 10.0
        self._P[4:, 4:] *= 100.0

        # Process noise covariance Q
        self._Q = np.eye(7, dtype=np.float64)
        self._Q[4:, 4:] *= 0.01
        self._Q[6, 6] *= 0.01

        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4] = convert_bbox_to_z(bbox)

        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        self.trajectory: deque[tuple[float, float]] = deque(maxlen=trajectory_history_length)
        self.trajectory.append((float(self.x[0, 0]), float(self.x[1, 0])))

    def predict(self) -> np.ndarray:
        """Advance state estimate by one time step and return predicted `[x1, y1, x2, y2]`."""
        # Guard against predicted area becoming non-positive before square root.
        if (self.x[2, 0] + self.x[6, 0]) <= 0.0:
            self.x[6, 0] = 0.0

        self.x = self._F @ self.x
        self._P = self._F @ self._P @ self._F.T + self._Q

        self.age += 1
        self.time_since_update += 1
        return convert_x_to_bbox(self.x)

    def update(
        self,
        bbox: np.ndarray | tuple[float, float, float, float],
        confidence: float | None = None,
    ) -> None:
        """Update Kalman state with a matched detection bounding box."""
        z = convert_bbox_to_z(bbox)
        y = z - (self._H @ self.x)
        S = self._H @ self._P @ self._H.T + self._R
        K = self._P @ self._H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ y)
        identity = np.eye(7, dtype=np.float64)
        self._P = (identity - (K @ self._H)) @ self._P

        self.time_since_update = 0
        self.hits += 1
        if confidence is not None:
            self.confidence = float(confidence)
        self.trajectory.append((float(self.x[0, 0]), float(self.x[1, 0])))

    def current_bbox(self) -> tuple[float, float, float, float]:
        """Return current estimated `(x1, y1, x2, y2)` tuple."""
        arr = convert_x_to_bbox(self.x)
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))

    def current_center(self) -> tuple[float, float]:
        """Return current estimated `(cx, cy)` center point."""
        return (float(self.x[0, 0]), float(self.x[1, 0]))
