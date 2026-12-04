"""Virtual counting-line crossing logic with hysteresis and duplicate prevention."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone

from tracking.sort_tracker import Track


@dataclass(frozen=True)
class CrossingEvent:
    """Structured crossing event generated once per valid track crossing."""

    event_id: int
    track_id: int
    vehicle_class: str
    direction: str
    timestamp: str
    line_id: str
    crossing_position: tuple[float, float]
    frame_index: int | None = None


@dataclass
class _TrackCrossingState:
    """Per-track state remembering prior position, committed side, and crossing flag."""

    last_position: tuple[float, float]
    committed_side: str | None
    has_crossed: bool = False


class LineCounter:
    """Counts unique confirmed tracks crossing a virtual line with direction and hysteresis.

    For directed line `P1 -> P2`:
    - `signed_distance < -hysteresis` corresponds to side `"A"`.
    - `signed_distance > +hysteresis` corresponds to side `"B"`.
    - Transitions `"A" -> "B"` produce direction `"A_TO_B"`.
    - Transitions `"B" -> "A"` produce direction `"B_TO_A"`.
    """

    def __init__(
        self,
        line_id: str,
        line_start: tuple[int | float, int | float],
        line_end: tuple[int | float, int | float],
        hysteresis: float = 8.0,
        segment_margin: float = 0.02,
    ) -> None:
        if line_start == line_end:
            raise ValueError("Counting line start and end points must be distinct.")
        if hysteresis < 0.0:
            raise ValueError(f"hysteresis must be >= 0.0, got {hysteresis}")

        self.line_id = line_id
        self.line_start = (float(line_start[0]), float(line_start[1]))
        self.line_end = (float(line_end[0]), float(line_end[1]))
        self.hysteresis = float(hysteresis)
        self.segment_margin = float(segment_margin)

        self._dx = self.line_end[0] - self.line_start[0]
        self._dy = self.line_end[1] - self.line_start[1]
        self._length = math.hypot(self._dx, self._dy)
        self._length_sq = self._dx * self._dx + self._dy * self._dy

        self._track_states: dict[int, _TrackCrossingState] = {}
        self._crossed_track_ids: set[int] = set()
        self._events: list[CrossingEvent] = []
        self._next_event_id = 1
        self._a_to_b_count = 0
        self._b_to_a_count = 0

    @property
    def total_count(self) -> int:
        """Total unique crossing events across both directions."""
        return len(self._events)

    @property
    def a_to_b_count(self) -> int:
        """Total unique crossing events in the A_TO_B direction."""
        return self._a_to_b_count

    @property
    def b_to_a_count(self) -> int:
        """Total unique crossing events in the B_TO_A direction."""
        return self._b_to_a_count

    @property
    def events(self) -> list[CrossingEvent]:
        """Return all recorded crossing events in chronological order."""
        return list(self._events)

    def signed_distance(self, point: tuple[float, float]) -> float:
        """Compute signed perpendicular distance from the directed line P1 -> P2."""
        px, py = point
        x1, y1 = self.line_start
        return ((self._dx * (py - y1)) - (self._dy * (px - x1))) / self._length

    def projection_ratio(self, point: tuple[float, float]) -> float:
        """Return normalized projection scalar `t` along line segment P1 -> P2."""
        px, py = point
        x1, y1 = self.line_start
        return ((px - x1) * self._dx + (py - y1) * self._dy) / self._length_sq

    def classify_side(self, signed_dist: float) -> str | None:
        """Return `'A'`, `'B'`, or `None` when inside the hysteresis dead-band."""
        if signed_dist <= -self.hysteresis:
            return "A"
        if signed_dist >= self.hysteresis:
            return "B"
        return None

    def _compute_crossing_point(
        self,
        prev_pos: tuple[float, float],
        curr_pos: tuple[float, float],
    ) -> tuple[float, float]:
        d_prev = self.signed_distance(prev_pos)
        d_curr = self.signed_distance(curr_pos)
        denom = abs(d_prev) + abs(d_curr)
        if denom <= 1e-6:
            return (
                (prev_pos[0] + curr_pos[0]) / 2.0,
                (prev_pos[1] + curr_pos[1]) / 2.0,
            )
        alpha = abs(d_prev) / denom
        return (
            prev_pos[0] + alpha * (curr_pos[0] - prev_pos[0]),
            prev_pos[1] + alpha * (curr_pos[1] - prev_pos[1]),
        )

    def update(
        self,
        tracks: list[Track],
        frame_index: int | None = None,
        timestamp: str | None = None,
    ) -> list[CrossingEvent]:
        """Evaluate confirmed tracks against the virtual line and return new events."""
        new_events: list[CrossingEvent] = []
        event_ts = (
            timestamp
            if timestamp is not None
            else datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        )

        for track in tracks:
            if not track.is_confirmed:
                continue

            curr_pos = track.center
            dist = self.signed_distance(curr_pos)
            observed_side = self.classify_side(dist)

            state = self._track_states.get(track.track_id)
            if state is None:
                self._track_states[track.track_id] = _TrackCrossingState(
                    last_position=curr_pos,
                    committed_side=observed_side,
                    has_crossed=(track.track_id in self._crossed_track_ids),
                )
                continue

            prev_pos = state.last_position
            state.last_position = curr_pos

            if state.has_crossed or track.track_id in self._crossed_track_ids:
                state.has_crossed = True
                continue

            if observed_side is None:
                # Inside hysteresis margin: retain previous committed side to prevent jitter.
                continue

            if state.committed_side is None:
                state.committed_side = observed_side
                continue

            if observed_side != state.committed_side:
                crossing_pos = self._compute_crossing_point(prev_pos, curr_pos)
                proj_t = self.projection_ratio(crossing_pos)
                if -self.segment_margin <= proj_t <= (1.0 + self.segment_margin):
                    direction = (
                        "A_TO_B"
                        if state.committed_side == "A" and observed_side == "B"
                        else "B_TO_A"
                    )
                    event = CrossingEvent(
                        event_id=self._next_event_id,
                        track_id=track.track_id,
                        vehicle_class=track.class_name,
                        direction=direction,
                        timestamp=event_ts,
                        line_id=self.line_id,
                        crossing_position=(
                            round(crossing_pos[0], 2),
                            round(crossing_pos[1], 2),
                        ),
                        frame_index=frame_index,
                    )
                    self._next_event_id += 1
                    state.has_crossed = True
                    state.committed_side = observed_side
                    self._crossed_track_ids.add(track.track_id)
                    self._events.append(event)
                    new_events.append(event)
                    if direction == "A_TO_B":
                        self._a_to_b_count += 1
                    else:
                        self._b_to_a_count += 1
                    continue

                # Crossed outside finite segment span; update side without counting.
                state.committed_side = observed_side

        return new_events
