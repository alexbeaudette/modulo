"""Continuous-steering refinement with mandatory replay validation.

Two optional passes over one stage segment:

1. *Stop-and-steer removal*: a zero-distance steering interval that is not at
   a gear change forces a stop. It is replaced by a moving ramp at the spatial
   steering-rate limit that converges back onto the original profile.
2. *Smoothing*: within same-gear moving runs, the steering profile is
   low-pass filtered (moving average), rate limited, and pinned to the run's
   original end steering. As in the imported ``lane_steering`` cascade, the
   windows ``smoothing_windows_m`` (2, 1, 0.5, 0.25 m) are tried in order and
   the first one whose rebuilt path passes ``accept`` is kept.

Smoothing changes the path, so it is never assumed safe: every candidate is
rebuilt with the authoritative propagation and must pass the caller's
``accept`` callback (full replay and the stage's terminal contract). A
rejected change leaves the original, already-valid controls untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from planner_core.common import propagate_steering
from planner_core.full_mission_repair.types import MissionTrajectory


@dataclass(frozen=True)
class RefinementReport:
    attempted: bool
    stop_and_steer_events: int = 0
    stop_and_steer_removed: int = 0
    smoothing_attempted: bool = False
    smoothing_accepted: bool = False
    rejections: tuple[str, ...] = field(default_factory=tuple)
    steering_variation_before: float = 0.0
    steering_variation_after: float = 0.0
    smoothing_window_m: float | None = None

    def to_dict(self) -> dict:
        return {
            "attempted": self.attempted,
            "stop_and_steer_events": self.stop_and_steer_events,
            "stop_and_steer_removed": self.stop_and_steer_removed,
            "smoothing_attempted": self.smoothing_attempted,
            "smoothing_accepted": self.smoothing_accepted,
            "smoothing_window_m": self.smoothing_window_m,
            "rejections": list(self.rejections),
            "steering_variation_before_rad": self.steering_variation_before,
            "steering_variation_after_rad": self.steering_variation_after,
        }


def steering_variation(trajectory: MissionTrajectory) -> float:
    total = 0.0
    previous = trajectory.initial_steering
    for value in trajectory.steering:
        total += abs(value - previous)
        previous = value
    return total


def rebuild(trajectory: MissionTrajectory, steering, increments, directions, durations, geometry) -> MissionTrajectory:
    """Recompute states for rate-feasible per-interval steering values."""

    states = [trajectory.states[0]]
    for target, distance, direction in zip(steering, increments, directions):
        if distance == 0.0:
            states.append(states[-1])
        else:
            states.append(propagate_steering(states[-1], target, direction * distance, geometry))
    return MissionTrajectory(
        tuple(states), tuple(steering), tuple(increments), tuple(directions),
        trajectory.initial_steering, tuple(durations),
    )


def _stop_and_steer_events(trajectory: MissionTrajectory, start_direction: int) -> list[int]:
    events = []
    previous_direction = start_direction
    count = len(trajectory.steering)
    for index in range(count):
        if trajectory.travel_increments[index] == 0.0:
            following = next(
                (trajectory.directions[k] for k in range(index + 1, count) if trajectory.travel_increments[k] > 0.0),
                None,
            )
            if following is not None and following == previous_direction and trajectory.directions[index] == previous_direction:
                events.append(index)
        else:
            previous_direction = trajectory.directions[index]
    return events


def _remove_event(trajectory: MissionTrajectory, event: int, rate: float, geometry):
    steering = list(trajectory.steering)
    increments = list(trajectory.travel_increments)
    directions = list(trajectory.directions)
    durations = list(trajectory.stationary_steering_durations)
    current = trajectory.initial_steering if event == 0 else steering[event - 1]
    del steering[event], increments[event], directions[event], durations[event]
    for index in range(event, len(steering)):
        if increments[index] == 0.0:
            return None  # another stop follows before convergence: keep original
        target = steering[index]
        change = max(-rate * increments[index], min(rate * increments[index], target - current))
        current += change
        converged = abs(current - target) <= 1e-12
        steering[index] = target if converged else current
        if converged:
            break
    else:
        return None
    return rebuild(trajectory, steering, increments, directions, durations, geometry)


def _smooth(trajectory: MissionTrajectory, window_m: float, passes: int, rate: float, geometry):
    steering = list(trajectory.steering)
    increments = trajectory.travel_increments
    directions = trajectory.directions
    count = len(steering)
    index = 0
    changed = False
    while index < count:
        if increments[index] == 0.0:
            index += 1
            continue
        end = index
        while end + 1 < count and increments[end + 1] > 0.0 and directions[end + 1] == directions[index]:
            end += 1
        run = list(range(index, end + 1))
        if len(run) >= 3:
            mean_step = sum(increments[k] for k in run) / len(run)
            half = max(1, int(round(0.5 * window_m / max(mean_step, 1e-9))))
            values = [steering[k] for k in run]
            for _ in range(passes):
                values = [
                    sum(values[max(0, j - half):j + half + 1]) / len(values[max(0, j - half):j + half + 1])
                    for j in range(len(values))
                ]
            before = trajectory.initial_steering if index == 0 else steering[index - 1]
            last = steering[end]
            # Forward rate limit from the preceding steering, then pin the end.
            current = before
            for j, k in enumerate(run):
                limit = rate * increments[k]
                current += max(-limit, min(limit, values[j] - current))
                values[j] = current
            current = last
            values[-1] = last
            for j in range(len(run) - 2, -1, -1):
                limit = rate * increments[run[j + 1]]
                values[j] = max(current - limit, min(current + limit, values[j]))
                current = values[j]
            # The backward pass can break the forward limit at the run start.
            first_limit = rate * increments[run[0]]
            if abs(values[0] - before) > first_limit + 1e-12:
                return None
            for j, k in enumerate(run):
                if abs(values[j] - steering[k]) > 1e-12:
                    changed = True
                steering[k] = values[j]
        index = end + 1
    if not changed:
        return None
    return rebuild(trajectory, steering, trajectory.travel_increments, directions,
                   trajectory.stationary_steering_durations, geometry)


def refine_segment(trajectory: MissionTrajectory, start_direction: int, geometry, limits, config,
                   accept: Callable[[MissionTrajectory], tuple[bool, str]]):
    """Return the refined (or unchanged) segment and a report."""

    before = steering_variation(trajectory)
    rate = limits.maximum_steering_change_per_metre
    rejections = []
    current = trajectory
    events = _stop_and_steer_events(current, start_direction) if config.remove_stop_and_steer else []
    removed = 0
    # Last to first, so removing one event leaves earlier indices unchanged;
    # a rejected event keeps its stop and the next one is still tried.
    for event in reversed(events):
        candidate = _remove_event(current, event, rate, geometry)
        if candidate is None:
            rejections.append("stop_and_steer_not_convergent")
            continue
        ok, reason = accept(candidate)
        if not ok:
            rejections.append(f"stop_and_steer_rejected:{reason}")
            continue
        current = candidate
        removed += 1
    smoothing_attempted = smoothing_accepted = False
    accepted_window = None
    if config.smoothing_passes > 0:
        for window in config.smoothing_windows_m:
            candidate = _smooth(current, window, config.smoothing_passes, rate, geometry)
            if candidate is None:
                continue
            smoothing_attempted = True
            ok, reason = accept(candidate)
            if ok:
                current = candidate
                smoothing_accepted = True
                accepted_window = window
                break
            rejections.append(f"smoothing_rejected[{window:g} m]:{reason}")
    report = RefinementReport(
        True, len(events), removed, smoothing_attempted, smoothing_accepted, tuple(rejections),
        before, steering_variation(current), accepted_window,
    )
    return current, report


__all__ = ["RefinementReport", "rebuild", "refine_segment", "steering_variation"]
