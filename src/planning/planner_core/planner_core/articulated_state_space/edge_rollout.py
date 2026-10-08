"""Validated physical edge rollout for articulated Hybrid A* search."""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass

from ..common import (
    OccupancyGridCollisionChecker,
    PlannerGeometry,
    PlannerState,
    propagate_steering,
)
from .types import FORWARD, REVERSE


@dataclass(frozen=True)
class EdgeRolloutProfileSummary:
    """Timing data collected by the physical rollout implementation."""

    enabled: bool
    timings: tuple[tuple[str, float], ...]
    counts: tuple[tuple[str, int], ...]

    def seconds(self, phase: str) -> float:
        return dict(self.timings).get(phase, 0.0)


class EdgeRolloutProfiler:
    """Low-overhead profiler independent of the Frenet planner."""

    _PHASES = (
        "propagation",
        "numerical_and_articulation",
        "collision",
        "allocation_and_copying",
    )

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self._timings = {name: 0.0 for name in self._PHASES}
        self._counts = {name: 0 for name in self._PHASES}

    @contextmanager
    def measure(self, phase: str):
        if not self.enabled:
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            self._timings[phase] += time.perf_counter() - started
            self._counts[phase] += 1

    def add_time(self, phase: str, seconds: float) -> None:
        if self.enabled:
            self._timings[phase] += max(0.0, float(seconds))
            self._counts[phase] += 1

    def summary(self) -> EdgeRolloutProfileSummary:
        return EdgeRolloutProfileSummary(
            enabled=self.enabled,
            timings=tuple(self._timings.items()),
            counts=tuple(self._counts.items()),
        )


@dataclass(frozen=True)
class ValidatedEdgeResult:
    """Immutable result of one physical steering-transition rollout."""

    states: tuple[PlannerState, ...]
    steering: float
    direction: float
    travel_increments: tuple[float, ...]
    final_state: PlannerState
    max_articulation: float
    minimum_clearance: float | None
    valid: bool
    invalid_reason: str
    failure_substep: int | None
    collision_checked: bool
    production_feasible: bool
    steering_profile: tuple[float, ...] = ()
    target_steering: float = float("nan")
    final_steering: float = float("nan")
    maximum_steering_change_per_metre: float = 0.0
    integrated_squared_steering_change: float = 0.0
    steering_sign_change_count: int = 0
    steering_saturation_count: int = 0
    rejection_category: str = ""
    stationary_steering_durations: tuple[float, ...] = ()
    directions: tuple[int, ...] = ()

    @property
    def mode(self) -> str:
        return "collision_checked" if self.collision_checked else "kinematic_only"

    @property
    def reason(self) -> str:
        return self.invalid_reason

    @property
    def propagation_distance(self) -> tuple[float, ...]:
        return self.travel_increments


def rollout_transition_edge(
    initial_state: PlannerState,
    parent_steering: float,
    target_steering: float,
    total_distance: float,
    geometry: PlannerGeometry,
    *,
    propagation_resolution: float = 0.15,
    maximum_steering: float,
    maximum_steering_change_per_metre: float,
    maximum_articulation: float,
    collision_checker: OccupancyGridCollisionChecker | None = None,
    direction: float = FORWARD,
    profiler: EdgeRolloutProfiler | None = None,
    initial_state_prevalidated: bool = False,
    steering_limit_comparison_tolerance: float = 0.0,
) -> ValidatedEdgeResult:
    """Roll out a spatially rate-limited physical steering transition.

    Direction changes are intentionally allowed: ``initial_state.reverse``
    records how the parent was reached, while ``direction`` is the control for
    this new edge. Every propagated state is checked against numerical,
    steering, articulation, and optional collision constraints.
    """

    active_profiler = profiler or EdgeRolloutProfiler(False)
    collision_checked = collision_checker is not None
    states = [initial_state]
    increments: list[float] = []
    profile: list[float] = []
    error = _validate_parameters(
        initial_state,
        parent_steering,
        target_steering,
        total_distance,
        geometry,
        propagation_resolution,
        maximum_steering,
        maximum_steering_change_per_metre,
        maximum_articulation,
        collision_checker,
        direction,
        initial_state_prevalidated,
        steering_limit_comparison_tolerance,
    )
    if error:
        return _package_result(
            states,
            increments,
            profile,
            parent_steering,
            target_steering,
            maximum_steering,
            direction,
            valid=False,
            reason=error,
            failure_substep=0,
            collision_checked=collision_checked,
            profiler=active_profiler,
        )

    with active_profiler.measure("numerical_and_articulation"):
        initial_reason = (
            "nonfinite_state"
            if not _finite_state(initial_state)
            else ("articulation_limit_exceeded" if abs(initial_state.gamma) > maximum_articulation else "")
        )
    if not initial_reason and collision_checker is not None and not initial_state_prevalidated:
        with active_profiler.measure("collision"):
            initial_reason = collision_checker.state_invalid_reason(initial_state, geometry) or ""
    if initial_reason:
        return _package_result(
            states,
            increments,
            profile,
            parent_steering,
            target_steering,
            maximum_steering,
            direction,
            valid=False,
            reason=f"initial_state_invalid: {initial_reason}",
            failure_substep=0,
            collision_checked=collision_checked,
            profiler=active_profiler,
        )

    count = max(1, math.ceil(total_distance / propagation_resolution))
    increment = total_distance / count
    current_state = initial_state
    current_steering = float(parent_steering)
    reason = ""
    substep = 0
    for substep in range(1, count + 1):
        steering_difference = float(target_steering) - current_steering
        maximum_change = maximum_steering_change_per_metre * increment
        applied_change = max(-maximum_change, min(maximum_change, steering_difference))
        next_steering = current_steering + applied_change
        try:
            with active_profiler.measure("propagation"):
                next_state = propagate_steering(current_state, next_steering, direction * increment, geometry)
        except (TypeError, ValueError, OverflowError):
            reason = "nonfinite_state: propagation failed"
            break

        states.append(next_state)
        increments.append(increment)
        profile.append(next_steering)
        with active_profiler.measure("numerical_and_articulation"):
            reason = (
                "nonfinite_state"
                if not _finite_state(next_state)
                else (
                    "steering_limit_exceeded"
                    if abs(next_steering) > maximum_steering + steering_limit_comparison_tolerance
                    else ("articulation_limit_exceeded" if abs(next_state.gamma) > maximum_articulation else "")
                )
            )
        if reason:
            break
        if collision_checker is not None:
            with active_profiler.measure("collision"):
                reason = collision_checker.state_invalid_reason(next_state, geometry) or ""
            if reason:
                break
        current_state = next_state
        current_steering = next_steering

    return _package_result(
        states,
        increments,
        profile,
        parent_steering,
        target_steering,
        maximum_steering,
        direction,
        valid=not reason,
        reason=reason,
        failure_substep=substep if reason else None,
        collision_checked=collision_checked,
        profiler=active_profiler,
    )


def _validate_parameters(
    initial_state,
    parent_steering,
    target_steering,
    total_distance,
    geometry,
    propagation_resolution,
    maximum_steering,
    maximum_steering_change_per_metre,
    maximum_articulation,
    collision_checker,
    direction,
    initial_state_prevalidated,
    steering_limit_comparison_tolerance,
) -> str:
    if not isinstance(initial_state, PlannerState):
        return "invalid_initial_state: PlannerState is required"
    if not isinstance(geometry, PlannerGeometry):
        return "invalid_geometry: PlannerGeometry is required"
    if collision_checker is not None and not isinstance(collision_checker, OccupancyGridCollisionChecker):
        return "invalid_collision_checker"
    if direction not in (FORWARD, REVERSE):
        return "invalid_parameter: direction must be +1.0 or -1.0"
    if not isinstance(initial_state_prevalidated, bool):
        return "invalid_parameter: initial_state_prevalidated"
    positive = {
        "total_distance": total_distance,
        "propagation_resolution": propagation_resolution,
        "maximum_steering": maximum_steering,
        "maximum_steering_change_per_metre": maximum_steering_change_per_metre,
        "maximum_articulation": maximum_articulation,
    }
    for name, value in positive.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
            return f"invalid_parameter: {name} must be finite and positive"
    if maximum_steering >= 0.5 * math.pi:
        return "invalid_parameter: maximum_steering must be less than pi/2"
    if maximum_articulation > math.pi:
        return "invalid_parameter: maximum_articulation must not exceed pi"
    if (
        isinstance(steering_limit_comparison_tolerance, bool)
        or not isinstance(steering_limit_comparison_tolerance, (int, float))
        or not math.isfinite(steering_limit_comparison_tolerance)
        or steering_limit_comparison_tolerance < 0.0
    ):
        return "invalid_parameter: steering_limit_comparison_tolerance must be finite and nonnegative"
    for label, value in (
        ("parent steering", parent_steering),
        ("target steering", target_steering),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return "invalid_parameter: steering transition values must be finite"
        if abs(value) > maximum_steering + steering_limit_comparison_tolerance:
            return (
                "steering_limit_exceeded: parent steering" if label == "parent steering" else "steering_limit_exceeded"
            )
    return ""


def _finite_state(state: PlannerState) -> bool:
    return all(math.isfinite(value) for value in (state.x1, state.y1, state.psi1, state.psi2))


def _finite_scalar(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _package_result(
    states,
    increments,
    profile,
    parent_steering,
    target_steering,
    maximum_steering,
    direction,
    *,
    valid,
    reason,
    failure_substep,
    collision_checked,
    profiler,
) -> ValidatedEdgeResult:
    started = time.perf_counter() if profiler.enabled else 0.0
    missing = float("nan")
    previous = float(parent_steering) if _finite_scalar(parent_steering) else missing
    target = float(target_steering) if _finite_scalar(target_steering) else missing
    rates: list[float] = []
    squared_change = 0.0
    signs = [1 if previous > 0.0 else -1] if abs(previous) > 1.0e-12 else []
    for value, distance in zip(profile, increments):
        change = value - previous
        rates.append(abs(change) / distance)
        squared_change += change * change / distance
        if abs(value) > 1.0e-12:
            signs.append(1 if value > 0.0 else -1)
        previous = value
    result = ValidatedEdgeResult(
        states=tuple(states),
        steering=target,
        direction=float(direction) if _finite_scalar(direction) else missing,
        travel_increments=tuple(float(value) for value in increments),
        final_state=states[-1],
        max_articulation=max(
            (abs(state.gamma) for state in states if _finite_state(state)),
            default=float("nan"),
        ),
        minimum_clearance=None,
        valid=bool(valid),
        invalid_reason=str(reason),
        failure_substep=failure_substep,
        collision_checked=bool(collision_checked),
        production_feasible=bool(valid and collision_checked),
        steering_profile=tuple(float(value) for value in profile),
        target_steering=target,
        final_steering=(profile[-1] if profile else previous),
        maximum_steering_change_per_metre=max(rates, default=0.0),
        integrated_squared_steering_change=squared_change,
        steering_sign_change_count=sum(left != right for left, right in zip(signs[:-1], signs[1:])),
        steering_saturation_count=sum(abs(abs(value) - maximum_steering) <= 1.0e-9 for value in profile),
        rejection_category="hard_invalid" if reason else "",
    )
    if profiler.enabled:
        profiler.add_time("allocation_and_copying", time.perf_counter() - started)
    return result


__all__ = [
    "EdgeRolloutProfiler",
    "EdgeRolloutProfileSummary",
    "ValidatedEdgeResult",
    "rollout_transition_edge",
]
