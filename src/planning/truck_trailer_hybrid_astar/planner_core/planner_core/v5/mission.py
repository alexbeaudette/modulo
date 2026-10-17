"""Stage segments and exact mission stitching.

Each stage returns a ``MissionTrajectory`` that starts at the previous stage's
*actual* terminal state and steering. Stitching concatenates their controls
and refuses any discontinuity in position, truck heading, trailer heading
(hence articulation), steering or incoming gear: stages are never joined by
teleporting between terminal states. A stop needed at a boundary (gear change
or steering in place) is explicit in the controls and reported per boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from planner_core.common import PlannerState, wrap_to_pi
from planner_core.full_mission_repair.types import MissionTrajectory


class StitchingError(ValueError):
    """Raised when adjacent stages do not share an exact boundary state."""


def _end_direction(trajectory: MissionTrajectory, start_direction: int) -> int:
    for direction in reversed(trajectory.directions):
        return int(direction)
    return int(start_direction)


@dataclass(frozen=True)
class StageSegment:
    stage: str
    label: str
    trajectory: MissionTrajectory
    start_direction: int

    @property
    def start_state(self) -> PlannerState:
        return self.trajectory.states[0]

    @property
    def end_state(self) -> PlannerState:
        return self.trajectory.states[-1]

    @property
    def start_steering(self) -> float:
        return float(self.trajectory.initial_steering)

    @property
    def end_steering(self) -> float:
        return float(self.trajectory.steering[-1]) if self.trajectory.steering else self.start_steering

    @property
    def end_direction(self) -> int:
        return _end_direction(self.trajectory, self.start_direction)

    @property
    def length(self) -> float:
        return float(sum(self.trajectory.travel_increments))

    @property
    def interval_count(self) -> int:
        return len(self.trajectory.steering)


@dataclass(frozen=True)
class StageBoundary:
    interval_index: int
    from_label: str
    to_label: str
    state: PlannerState
    position_error: float
    truck_yaw_error: float
    trailer_yaw_error: float
    articulation_error: float
    steering_error: float
    direction_before: int
    direction_after: int
    stop_required: bool
    continuous: bool

    def to_dict(self) -> dict:
        return {
            "interval_index": self.interval_index,
            "from": self.from_label,
            "to": self.to_label,
            "position_error_m": self.position_error,
            "truck_yaw_error_deg": math.degrees(self.truck_yaw_error),
            "trailer_yaw_error_deg": math.degrees(self.trailer_yaw_error),
            "articulation_error_deg": math.degrees(self.articulation_error),
            "steering_error_deg": math.degrees(self.steering_error),
            "direction_before": self.direction_before,
            "direction_after": self.direction_after,
            "stop_required": self.stop_required,
            "continuous": self.continuous,
        }


@dataclass(frozen=True)
class StitchedMission:
    trajectory: MissionTrajectory
    interval_labels: tuple[str, ...]
    segments: tuple[StageSegment, ...]
    boundaries: tuple[StageBoundary, ...]
    start_direction: int

    @property
    def continuous(self) -> bool:
        return all(boundary.continuous for boundary in self.boundaries)


def boundary_report(previous: StageSegment, following: StageSegment, interval_index: int,
                    tolerance: float) -> StageBoundary:
    a, b = previous.end_state, following.start_state
    position = math.hypot(a.x1 - b.x1, a.y1 - b.y1)
    truck = abs(wrap_to_pi(a.psi1 - b.psi1))
    trailer = abs(wrap_to_pi(a.psi2 - b.psi2))
    articulation = abs(wrap_to_pi(a.gamma - b.gamma))
    steering = abs(previous.end_steering - following.start_steering)
    before = previous.end_direction
    incoming_ok = following.start_direction == before
    after = following.trajectory.directions[0] if following.trajectory.directions else before
    starts_stationary = bool(following.trajectory.travel_increments) and following.trajectory.travel_increments[0] == 0.0
    continuous = (
        max(position, truck, trailer, articulation, steering) <= tolerance and incoming_ok
    )
    return StageBoundary(
        interval_index, previous.label, following.label, a, position, truck, trailer, articulation, steering,
        before, int(after), bool(after != before or starts_stationary), continuous,
    )


def stitch(segments, start_direction: int, *, tolerance: float = 1.0e-9) -> StitchedMission:
    """Concatenate exact-boundary stage segments into one mission."""

    segments = tuple(segments)
    if not segments:
        raise StitchingError("at least one stage segment is required")
    if segments[0].start_direction != start_direction:
        raise StitchingError("first stage does not start in the mission's initial gear")
    states = list(segments[0].trajectory.states)
    steering = list(segments[0].trajectory.steering)
    increments = list(segments[0].trajectory.travel_increments)
    directions = list(segments[0].trajectory.directions)
    durations = list(segments[0].trajectory.stationary_steering_durations)
    labels = [segments[0].label] * segments[0].interval_count
    boundaries = []
    for previous, following in zip(segments, segments[1:]):
        report = boundary_report(previous, following, len(steering), tolerance)
        boundaries.append(report)
        if not report.continuous:
            raise StitchingError(
                f"discontinuity between {previous.label} and {following.label}: "
                f"position {report.position_error:.3g} m, truck yaw {report.truck_yaw_error:.3g} rad, "
                f"trailer yaw {report.trailer_yaw_error:.3g} rad, steering {report.steering_error:.3g} rad, "
                f"incoming gear {following.start_direction} after {report.direction_before}"
            )
        states.extend(following.trajectory.states[1:])
        steering.extend(following.trajectory.steering)
        increments.extend(following.trajectory.travel_increments)
        directions.extend(following.trajectory.directions)
        durations.extend(following.trajectory.stationary_steering_durations)
        labels.extend([following.label] * following.interval_count)
    trajectory = MissionTrajectory(
        tuple(states), tuple(steering), tuple(increments), tuple(directions),
        segments[0].start_steering, tuple(durations),
    )
    return StitchedMission(trajectory, tuple(labels), segments, tuple(boundaries), int(start_direction))


def distance_since_switch(trajectory: MissionTrajectory, start_direction: int, initial_distance, minimum: float) -> float:
    """Travel since the last gear change at the end of ``trajectory``."""

    distance = minimum if initial_distance is None else float(initial_distance)
    previous = int(start_direction)
    for travel, direction in zip(trajectory.travel_increments, trajectory.directions):
        if direction != previous:
            distance = 0.0
            previous = direction
        distance += travel
    return distance


__all__ = [
    "StageBoundary", "StageSegment", "StitchedMission", "StitchingError", "boundary_report",
    "distance_since_switch", "stitch",
]
