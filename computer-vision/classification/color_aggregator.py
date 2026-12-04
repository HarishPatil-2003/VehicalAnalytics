"""Track-level temporal vehicle color aggregation keyed by SORT track_id."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class VehicleColorPrediction:
    """Structured per-frame and track-aggregated vehicle color output."""

    track_id: int | None
    frame_color: str
    frame_confidence: float
    aggregated_color: str
    aggregated_confidence: float
    is_valid_segmentation: bool
    quality_reason: str
    valid_sample_count: int
    total_observations: int
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass
class _TrackColorState:
    ema_probs: dict[str, float] = field(default_factory=dict)
    valid_count: int = 0
    total_count: int = 0
    recent_labels: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=20))
    last_frame_color: str = "Unknown"
    last_frame_confidence: float = 0.0
    aggregated_color: str = "Unknown"
    aggregated_confidence: float = 0.0


class TrackColorAggregator:
    """Maintains temporally stabilized color predictions keyed by SORT `track_id`."""

    def __init__(
        self,
        min_confidence: float = 0.35,
        ema_alpha: float = 0.40,
        history_window: int = 20,
    ) -> None:
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be in [0.0, 1.0], got {min_confidence}")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0.0, 1.0], got {ema_alpha}")
        if history_window < 1:
            raise ValueError(f"history_window must be >= 1, got {history_window}")

        self.min_confidence = float(min_confidence)
        self.ema_alpha = float(ema_alpha)
        self.history_window = int(history_window)
        self._states: dict[int, _TrackColorState] = {}

    def update(
        self,
        track_id: int,
        frame_color: str,
        frame_confidence: float,
        probabilities: dict[str, float],
        is_valid_segmentation: bool,
        quality_reason: str,
    ) -> VehicleColorPrediction:
        """Record an observation for `track_id` and return its temporally stabilized color."""
        tid = int(track_id)
        state = self._states.get(tid)
        if state is None:
            state = _TrackColorState(recent_labels=deque(maxlen=self.history_window))
            self._states[tid] = state

        state.total_count += 1
        effective_frame_color = "Unknown"
        effective_frame_conf = 0.0

        if (
            is_valid_segmentation
            and frame_color != "Unknown"
            and probabilities
            and float(frame_confidence) > 0.0
        ):
            effective_frame_color = (
                frame_color if frame_confidence >= self.min_confidence else "Unknown"
            )
            effective_frame_conf = (
                float(frame_confidence) if frame_confidence >= self.min_confidence else 0.0
            )
            state.valid_count += 1
            state.recent_labels.append((frame_color, float(frame_confidence)))

            if not state.ema_probs:
                state.ema_probs = {k: float(v) for k, v in probabilities.items()}
            else:
                alpha = self.ema_alpha
                all_keys = set(state.ema_probs) | set(probabilities)
                updated: dict[str, float] = {}
                for k in all_keys:
                    prev = state.ema_probs.get(k, 0.0)
                    curr = float(probabilities.get(k, 0.0))
                    updated[k] = (1.0 - alpha) * prev + alpha * curr
                norm = sum(updated.values())
                if norm > 0.0:
                    state.ema_probs = {k: v / norm for k, v in updated.items()}

            if state.ema_probs:
                best_color, best_prob = max(
                    state.ema_probs.items(), key=lambda kv: kv[1]
                )
                if best_prob >= self.min_confidence:
                    state.aggregated_color = best_color
                    state.aggregated_confidence = float(best_prob)
                else:
                    state.aggregated_color = "Unknown"
                    state.aggregated_confidence = 0.0

        state.last_frame_color = effective_frame_color
        state.last_frame_confidence = effective_frame_conf

        return VehicleColorPrediction(
            track_id=tid,
            frame_color=effective_frame_color,
            frame_confidence=effective_frame_conf,
            aggregated_color=state.aggregated_color,
            aggregated_confidence=state.aggregated_confidence,
            is_valid_segmentation=bool(is_valid_segmentation),
            quality_reason=quality_reason,
            valid_sample_count=state.valid_count,
            total_observations=state.total_count,
            probabilities=dict(state.ema_probs),
        )

    def get_track_prediction(self, track_id: int) -> VehicleColorPrediction | None:
        """Return latest aggregated prediction for `track_id`, if present."""
        state = self._states.get(int(track_id))
        if state is None:
            return None
        return VehicleColorPrediction(
            track_id=int(track_id),
            frame_color=state.last_frame_color,
            frame_confidence=state.last_frame_confidence,
            aggregated_color=state.aggregated_color,
            aggregated_confidence=state.aggregated_confidence,
            is_valid_segmentation=state.valid_count > 0,
            quality_reason="aggregated",
            valid_sample_count=state.valid_count,
            total_observations=state.total_count,
            probabilities=dict(state.ema_probs),
        )

    def all_track_summaries(self) -> dict[int, dict[str, object]]:
        """Export per-track final aggregated color summaries keyed by SORT `track_id`."""
        return {
            tid: {
                "track_id": tid,
                "aggregated_color": st.aggregated_color,
                "aggregated_confidence": round(st.aggregated_confidence, 4),
                "valid_samples": st.valid_count,
                "total_observations": st.total_count,
            }
            for tid, st in sorted(self._states.items())
        }

    def prune(self, active_track_ids: set[int]) -> int:
        """Remove tracks no longer active in tracker to keep memory bounded."""
        stale = [tid for tid in self._states if tid not in active_track_ids]
        for tid in stale:
            del self._states[tid]
        return len(stale)
