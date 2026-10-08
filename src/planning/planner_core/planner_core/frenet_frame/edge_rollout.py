"""Validated fixed-direction edge rollout for Frenet lattice planning."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from ..common import (
    OccupancyGridCollisionChecker,
    PlannerGeometry,
    PlannerState,
    propagate_steering,
    trailer_rear_axle_position,
    wrap_to_pi,
)
from .coordinate_transform import project_point_to_reference
from .local_projection import FrenetProjectionCache
from .profiling import FrenetProfiler
from .reference import FORWARD, REVERSE, FrenetReference, sample_reference_at_station
from .search_envelope import FrenetSearchEnvelope


@dataclass(frozen=True)
class FrenetSampleMetrics:
    """Frenet quantities evaluated at one complete articulated state."""

    truck_station: float
    trailer_station: float
    truck_lateral_error: float
    trailer_lateral_error: float
    truck_heading_error: float
    trailer_heading_error: float
    articulation: float
    articulation_error: float | None = None

    @property
    def station(self) -> float:
        """Return the trailer-reference station used by lattice nodes."""

        return self.trailer_station


@dataclass(frozen=True)
class ValidatedEdgeResult:
    """Immutable result of one constant-steering forward edge rollout."""

    states: tuple[PlannerState, ...]
    steering: float
    direction: float
    travel_increments: tuple[float, ...]
    sample_metrics: tuple[FrenetSampleMetrics, ...]
    final_state: PlannerState
    final_station: float
    final_truck_lateral_error: float
    final_trailer_lateral_error: float
    final_truck_heading_error: float
    final_trailer_heading_error: float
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
        """Label whether occupancy feasibility was evaluated."""

        return "collision_checked" if self.collision_checked else "kinematic_only"

    @property
    def reason(self) -> str:
        """Compatibility alias for the invalid diagnostic."""

        return self.invalid_reason

    @property
    def propagation_distance(self) -> tuple[float, ...]:
        """Compatibility alias for the positive truck travel increments."""

        return self.travel_increments


def rollout_forward_edge(
    initial_state: PlannerState,
    steering: float,
    total_distance: float,
    geometry: PlannerGeometry,
    reference: FrenetReference,
    *,
    propagation_resolution: float = 0.15,
    maximum_steering: float,
    maximum_articulation: float,
    collision_checker: OccupancyGridCollisionChecker | None = None,
    maximum_station_regression: float | None = None,
    minimum_station_progress: float | None = None,
    direction: float = FORWARD,
    allow_reference_direction_mismatch: bool = False,
) -> ValidatedEdgeResult:
    """Roll out one forward edge and apply every enabled hard constraint.

    ``valid`` describes the kinematic and optional collision checks requested by
    the caller. ``production_feasible`` additionally requires that a shared
    occupancy-grid collision checker was supplied.
    """

    collision_checked = collision_checker is not None
    states = [initial_state]
    increments: list[float] = []
    metrics: list[FrenetSampleMetrics] = []

    parameter_error = _validate_parameters(
        initial_state,
        steering,
        total_distance,
        geometry,
        reference,
        propagation_resolution,
        maximum_steering,
        maximum_articulation,
        collision_checker,
        maximum_station_regression,
        minimum_station_progress,
        direction,
        allow_reference_direction_mismatch,
    )
    if parameter_error:
        return _package_result(
            states,
            steering,
            increments,
            metrics,
            valid=False,
            reason=parameter_error,
            failure_substep=0,
            collision_checked=collision_checked,
        )

    try:
        initial_metrics = _sample_metrics(initial_state, geometry, reference)
    except (TypeError, ValueError, OverflowError):
        return _package_result(
            states,
            steering,
            increments,
            metrics,
            valid=False,
            reason="reference_projection_failed: initial state",
            failure_substep=0,
            collision_checked=collision_checked,
        )
    metrics.append(initial_metrics)

    initial_reason = _state_invalid_reason(
        initial_state,
        maximum_articulation,
        geometry,
        collision_checker,
    )
    if initial_reason:
        return _package_result(
            states,
            steering,
            increments,
            metrics,
            valid=False,
            reason=f"initial_state_invalid: {initial_reason}",
            failure_substep=0,
            collision_checked=collision_checked,
        )

    substep_count = max(1, math.ceil(total_distance / propagation_resolution))
    increment = total_distance / substep_count
    current_state = initial_state
    previous_station = initial_metrics.trailer_station

    for substep in range(1, substep_count + 1):
        try:
            next_state = propagate_steering(
                current_state, steering, direction * increment, geometry
            )
        except (TypeError, ValueError, OverflowError):
            return _package_result(
                states,
                steering,
                increments,
                metrics,
                valid=False,
                reason="nonfinite_state: propagation failed",
                failure_substep=substep,
                collision_checked=collision_checked,
            )

        states.append(next_state)
        increments.append(increment)
        state_reason = _state_invalid_reason(
            next_state,
            maximum_articulation,
            geometry,
            collision_checker,
        )
        if state_reason:
            if _finite_state(next_state):
                try:
                    metrics.append(
                        _sample_metrics(next_state, geometry, reference)
                    )
                except (TypeError, ValueError, OverflowError):
                    pass
            return _package_result(
                states,
                steering,
                increments,
                metrics,
                valid=False,
                reason=state_reason,
                failure_substep=substep,
                collision_checked=collision_checked,
            )

        try:
            next_metrics = _sample_metrics(next_state, geometry, reference)
        except (TypeError, ValueError, OverflowError):
            return _package_result(
                states,
                steering,
                increments,
                metrics,
                valid=False,
                reason="reference_projection_failed",
                failure_substep=substep,
                collision_checked=collision_checked,
            )
        metrics.append(next_metrics)

        if (
            maximum_station_regression is not None
            and previous_station - next_metrics.trailer_station
            > maximum_station_regression
        ):
            return _package_result(
                states,
                steering,
                increments,
                metrics,
                valid=False,
                reason="station_regression_exceeded",
                failure_substep=substep,
                collision_checked=collision_checked,
            )
        previous_station = next_metrics.trailer_station
        current_state = next_state

    station_progress = metrics[-1].trailer_station - metrics[0].trailer_station
    if (
        minimum_station_progress is not None
        and station_progress < minimum_station_progress
    ):
        return _package_result(
            states,
            steering,
            increments,
            metrics,
            valid=False,
            reason="minimum_station_progress_not_met",
            failure_substep=substep_count,
            collision_checked=collision_checked,
        )

    return _package_result(
        states,
        steering,
        increments,
        metrics,
        valid=True,
        reason="",
        failure_substep=None,
        collision_checked=collision_checked,
    )


def rollout_forward_transition_edge(
    initial_state: PlannerState,
    parent_steering: float,
    target_steering: float,
    total_distance: float,
    geometry: PlannerGeometry,
    reference: FrenetReference | None,
    *,
    propagation_resolution: float = 0.15,
    maximum_steering: float,
    maximum_steering_change_per_metre: float,
    maximum_articulation: float,
    collision_checker: OccupancyGridCollisionChecker | None = None,
    maximum_station_regression: float | None = None,
    minimum_station_progress: float | None = None,
    search_envelope: FrenetSearchEnvelope | None = None,
    projection_cache: FrenetProjectionCache | None = None,
    projection_window_segments: int = 12,
    use_local_projection: bool = True,
    profiler: FrenetProfiler | None = None,
    initial_state_prevalidated: bool = False,
    follow_reference_steering: bool = False,
    direction: float = FORWARD,
    allow_reference_direction_mismatch: bool = False,
    steering_limit_comparison_tolerance: float = 0.0,
) -> ValidatedEdgeResult:
    """Roll out a spatially rate-limited steering transition.

    The steering applied to each propagation interval moves toward
    ``target_steering`` by at most
    ``maximum_steering_change_per_metre * interval_distance``. Every
    intermediate state is validated.
    """

    active_profiler = profiler or FrenetProfiler(False)
    collision_checked = collision_checker is not None
    states = [initial_state]
    increments: list[float] = []
    metrics: list[FrenetSampleMetrics] = []
    profile: list[float] = []
    common_error = _validate_parameters(
        initial_state,
        target_steering,
        total_distance,
        geometry,
        reference,
        propagation_resolution,
        maximum_steering,
        maximum_articulation,
        collision_checker,
        maximum_station_regression,
        minimum_station_progress,
        direction,
        allow_reference_direction_mismatch,
        reference_required=False,
        steering_limit_comparison_tolerance=steering_limit_comparison_tolerance,
    )
    transition_values = (parent_steering, maximum_steering_change_per_metre)
    if common_error:
        return _package_result(
            states,
            target_steering,
            increments,
            metrics,
            valid=False,
            reason=common_error,
            failure_substep=0,
            collision_checked=collision_checked,
            steering_profile=profile,
            target_steering=target_steering,
            parent_steering=parent_steering,
            maximum_steering=maximum_steering,
            rejection_category="hard_invalid",
            profiler=active_profiler,
        )
    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in transition_values
    ):
        common_error = "invalid_parameter: steering transition values must be finite"
    elif abs(parent_steering) > (
        maximum_steering + steering_limit_comparison_tolerance
    ):
        common_error = "steering_limit_exceeded: parent steering"
    elif maximum_steering_change_per_metre <= 0.0:
        common_error = (
            "invalid_parameter: maximum_steering_change_per_metre "
            "must be finite and positive"
        )
    elif search_envelope is not None and not isinstance(
        search_envelope, FrenetSearchEnvelope
    ):
        common_error = "invalid_parameter: search_envelope"
    elif projection_cache is not None and (
        not isinstance(projection_cache, FrenetProjectionCache)
        or projection_cache.reference is not reference
    ):
        common_error = "invalid_parameter: projection_cache reference mismatch"
    elif (
        isinstance(projection_window_segments, bool)
        or not isinstance(projection_window_segments, int)
        or projection_window_segments < 1
    ):
        common_error = "invalid_parameter: projection_window_segments"
    elif not isinstance(use_local_projection, bool):
        common_error = "invalid_parameter: use_local_projection"
    elif not isinstance(follow_reference_steering, bool):
        common_error = "invalid_parameter: follow_reference_steering"
    elif not isinstance(initial_state_prevalidated, bool):
        common_error = "invalid_parameter: initial_state_prevalidated"
    elif (
        reference is not None
        and follow_reference_steering
        and reference.front_steering is None
    ):
        common_error = "invalid_parameter: guided steering profile unavailable"
    elif reference is None and any(
        value is not None
        for value in (
            maximum_station_regression,
            minimum_station_progress,
            search_envelope,
            projection_cache,
        )
    ):
        common_error = "invalid_parameter: Frenet options require a reference"
    elif reference is None and follow_reference_steering:
        common_error = "invalid_parameter: guided steering requires a reference"
    if common_error:
        return _package_result(
            states,
            target_steering,
            increments,
            metrics,
            valid=False,
            reason=common_error,
            failure_substep=0,
            collision_checked=collision_checked,
            steering_profile=profile,
            target_steering=target_steering,
            parent_steering=parent_steering,
            maximum_steering=maximum_steering,
            rejection_category="hard_invalid",
            profiler=active_profiler,
        )

    cache = (
        None
        if reference is None
        else projection_cache or FrenetProjectionCache(reference)
    )
    truck_hint = trailer_hint = None
    initial_metrics = None
    if reference is not None:
        try:
            with active_profiler.measure("projection"):
                if use_local_projection:
                    initial_metrics, truck_hint, trailer_hint = _sample_metrics_cached(
                        initial_state,
                        geometry,
                        reference,
                        cache,
                        truck_hint,
                        trailer_hint,
                        projection_window_segments,
                    )
                else:
                    initial_metrics = _sample_metrics(
                        initial_state,
                        geometry,
                        reference,
                    )
        except (TypeError, ValueError, OverflowError):
            return _package_result(
                states,
                target_steering,
                increments,
                metrics,
                valid=False,
                reason="reference_projection_failed: initial state",
                failure_substep=0,
                collision_checked=collision_checked,
                steering_profile=profile,
                target_steering=target_steering,
                parent_steering=parent_steering,
                maximum_steering=maximum_steering,
                rejection_category="hard_invalid",
                profiler=active_profiler,
            )
        metrics.append(initial_metrics)
    with active_profiler.measure("numerical_and_articulation"):
        initial_reason = (
            "nonfinite_state"
            if not _finite_state(initial_state)
            else (
                "articulation_limit_exceeded"
                if abs(initial_state.gamma) > maximum_articulation
                else ""
            )
        )
    if not initial_reason and search_envelope is not None:
        initial_reason = search_envelope.invalid_reason(initial_metrics) or ""
        category = "search_envelope" if initial_reason else ""
    else:
        category = "hard_invalid" if initial_reason else ""
    if (
        not initial_reason
        and collision_checker is not None
        and not initial_state_prevalidated
    ):
        with active_profiler.measure("collision"):
            initial_reason = (
                collision_checker.state_invalid_reason(initial_state, geometry) or ""
            )
        category = "hard_invalid" if initial_reason else ""
    if initial_reason:
        return _package_result(
            states,
            target_steering,
            increments,
            metrics,
            valid=False,
            reason=f"initial_state_invalid: {initial_reason}",
            failure_substep=0,
            collision_checked=collision_checked,
            steering_profile=profile,
            target_steering=target_steering,
            parent_steering=parent_steering,
            maximum_steering=maximum_steering,
            rejection_category=category,
            profiler=active_profiler,
        )

    count = max(1, math.ceil(total_distance / propagation_resolution))
    increment = total_distance / count
    current_state = initial_state
    current_steering = float(parent_steering)
    furthest_station = (
        initial_metrics.trailer_station if initial_metrics is not None else 0.0
    )
    for substep in range(1, count + 1):
        active_target = float(target_steering)
        if follow_reference_steering:
            sample_station = min(
                float(reference.station[-1]),
                max(
                    float(reference.station[0]),
                    metrics[-1].trailer_station
                    + (increment if direction == reference.direction else -increment),
                ),
            )
            active_target = float(
                sample_reference_at_station(sample_station, reference).front_steering
            )
        steering_difference = active_target - current_steering
        maximum_change = maximum_steering_change_per_metre * increment
        applied_change = max(-maximum_change, min(maximum_change, steering_difference))
        next_steering = current_steering + applied_change
        spatial_rate = abs(applied_change) / increment
        if spatial_rate > maximum_steering_change_per_metre + 1.0e-12:
            reason = "steering_change_per_metre_exceeded"
            category = "hard_invalid"
            break
        try:
            with active_profiler.measure("propagation"):
                next_state = propagate_steering(
                    current_state, next_steering, direction * increment, geometry
                )
        except (TypeError, ValueError, OverflowError):
            reason = "nonfinite_state: propagation failed"
            category = "hard_invalid"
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
                    if abs(next_steering)
                    > maximum_steering + steering_limit_comparison_tolerance
                    else (
                        "articulation_limit_exceeded"
                        if abs(next_state.gamma) > maximum_articulation
                        else ""
                    )
                )
            )
        category = "hard_invalid" if reason else ""
        if reason:
            break
        if reference is not None:
            try:
                with active_profiler.measure("projection"):
                    if use_local_projection:
                        next_metrics, truck_hint, trailer_hint = _sample_metrics_cached(
                            next_state,
                            geometry,
                            reference,
                            cache,
                            truck_hint,
                            trailer_hint,
                            projection_window_segments,
                        )
                    else:
                        next_metrics = _sample_metrics(
                            next_state,
                            geometry,
                            reference,
                        )
            except (TypeError, ValueError, OverflowError):
                reason = "reference_projection_failed"
                category = "hard_invalid"
                break
            metrics.append(next_metrics)
            if (
                maximum_station_regression is not None
                and furthest_station - next_metrics.trailer_station
                > maximum_station_regression
            ):
                reason = "station_regression_exceeded"
                category = "hard_invalid"
                break
            furthest_station = max(furthest_station, next_metrics.trailer_station)
            if search_envelope is not None:
                reason = search_envelope.invalid_reason(next_metrics) or ""
                if reason:
                    category = "search_envelope"
                    break
        if collision_checker is not None:
            with active_profiler.measure("collision"):
                reason = (
                    collision_checker.state_invalid_reason(next_state, geometry) or ""
                )
            if reason:
                category = "hard_invalid"
                break
        current_state = next_state
        current_steering = next_steering
    else:
        reason = ""
        category = ""

    if reason:
        return _package_result(
            states,
            target_steering,
            increments,
            metrics,
            valid=False,
            reason=reason,
            failure_substep=substep,
            collision_checked=collision_checked,
            steering_profile=profile,
            target_steering=target_steering,
            parent_steering=parent_steering,
            maximum_steering=maximum_steering,
            rejection_category=category,
            profiler=active_profiler,
        )
    progress = (
        metrics[-1].trailer_station - metrics[0].trailer_station
        if metrics
        else 0.0
    )
    if minimum_station_progress is not None and progress < minimum_station_progress:
        return _package_result(
            states,
            target_steering,
            increments,
            metrics,
            valid=False,
            reason="minimum_station_progress_not_met",
            failure_substep=count,
            collision_checked=collision_checked,
            steering_profile=profile,
            target_steering=target_steering,
            parent_steering=parent_steering,
            maximum_steering=maximum_steering,
            rejection_category="hard_invalid",
            profiler=active_profiler,
        )
    return _package_result(
        states,
        target_steering,
        increments,
        metrics,
        valid=True,
        reason="",
        failure_substep=None,
        collision_checked=collision_checked,
        steering_profile=profile,
        target_steering=target_steering,
        parent_steering=parent_steering,
        maximum_steering=maximum_steering,
        rejection_category="",
        profiler=active_profiler,
    )


def _validate_parameters(
    initial_state,
    steering,
    total_distance,
    geometry,
    reference,
    propagation_resolution,
    maximum_steering,
    maximum_articulation,
    collision_checker,
    maximum_station_regression,
    minimum_station_progress,
    direction,
    allow_reference_direction_mismatch,
    reference_required=True,
    steering_limit_comparison_tolerance=0.0,
) -> str:
    if not isinstance(initial_state, PlannerState):
        return "invalid_initial_state: PlannerState is required"
    if not isinstance(geometry, PlannerGeometry):
        return "invalid_geometry: PlannerGeometry is required"
    if reference_required and not isinstance(reference, FrenetReference):
        return "invalid_reference: FrenetReference is required"
    if reference is not None and not isinstance(reference, FrenetReference):
        return "invalid_reference: FrenetReference or None is required"
    if direction not in (FORWARD, REVERSE):
        return "invalid_parameter: direction must be +1.0 or -1.0"
    if not isinstance(allow_reference_direction_mismatch, bool):
        return "invalid_parameter: allow_reference_direction_mismatch must be boolean"
    if (
        reference is not None
        and reference.direction != direction
        and not allow_reference_direction_mismatch
    ):
        return "invalid_reference: reference direction does not match rollout"
    if collision_checker is not None and not isinstance(
        collision_checker, OccupancyGridCollisionChecker
    ):
        return "invalid_collision_checker"
    if not _finite_state(initial_state):
        return "nonfinite_state: initial state"
    if (
        bool(initial_state.reverse) != bool(direction == REVERSE)
        and not allow_reference_direction_mismatch
    ):
        if direction == FORWARD:
            return "invalid_initial_state: forward rollout rejects reverse state"
        return "invalid_initial_state: state direction does not match rollout"
    positive_parameters = {
        "total_distance": total_distance,
        "propagation_resolution": propagation_resolution,
        "maximum_steering": maximum_steering,
        "maximum_articulation": maximum_articulation,
    }
    for name, value in positive_parameters.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0.0
        ):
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
        return (
            "invalid_parameter: steering_limit_comparison_tolerance must be "
            "finite and nonnegative"
        )
    if (
        isinstance(steering, bool)
        or not isinstance(steering, (int, float))
        or not math.isfinite(steering)
    ):
        return "nonfinite_steering"
    if abs(steering) > maximum_steering + steering_limit_comparison_tolerance:
        return "steering_limit_exceeded"
    optional_nonnegative = {
        "maximum_station_regression": maximum_station_regression,
        "minimum_station_progress": minimum_station_progress,
    }
    for name, value in optional_nonnegative.items():
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0.0
        ):
            return f"invalid_parameter: {name} must be finite and nonnegative"
    return ""


def _state_invalid_reason(
    state: PlannerState,
    maximum_articulation: float,
    geometry: PlannerGeometry,
    collision_checker: OccupancyGridCollisionChecker | None,
) -> str:
    if not _finite_state(state):
        return "nonfinite_state"
    if abs(state.gamma) > maximum_articulation:
        return "articulation_limit_exceeded"
    if collision_checker is not None:
        collision_reason = collision_checker.state_invalid_reason(state, geometry)
        if collision_reason is not None:
            return collision_reason
    return ""


def _sample_metrics(
    state: PlannerState,
    geometry: PlannerGeometry,
    reference: FrenetReference,
) -> FrenetSampleMetrics:
    x2, y2 = trailer_rear_axle_position(state, geometry)
    truck_projection = project_point_to_reference(
        state.x1, state.y1, reference, use_truck_trace=True
    )
    trailer_projection = project_point_to_reference(x2, y2, reference)
    truck_sample = sample_reference_at_station(truck_projection[2], reference)
    trailer_sample = sample_reference_at_station(trailer_projection[2], reference)
    truck_lateral = _signed_lateral_error(
        state.x1,
        state.y1,
        truck_projection[0],
        truck_projection[1],
        _physical_reference_heading(truck_sample),
    )
    trailer_lateral = _signed_lateral_error(
        x2,
        y2,
        trailer_projection[0],
        trailer_projection[1],
        trailer_sample.motion_yaw,
    )
    truck_heading = wrap_to_pi(
        state.psi1 - _physical_reference_heading(truck_sample)
    )
    trailer_heading = wrap_to_pi(state.psi2 - trailer_sample.psi2)
    values = (
        truck_projection[2],
        trailer_projection[2],
        truck_lateral,
        trailer_lateral,
        truck_heading,
        trailer_heading,
        state.gamma,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("nonfinite Frenet sample")
    return FrenetSampleMetrics(
        truck_station=float(truck_projection[2]),
        trailer_station=float(trailer_projection[2]),
        truck_lateral_error=truck_lateral,
        trailer_lateral_error=trailer_lateral,
        truck_heading_error=truck_heading,
        trailer_heading_error=trailer_heading,
        articulation=state.gamma,
        articulation_error=(
            None
            if trailer_sample.articulation is None
            else wrap_to_pi(state.gamma - trailer_sample.articulation)
        ),
    )


def _sample_metrics_cached(
    state,
    geometry,
    reference,
    cache,
    truck_hint,
    trailer_hint,
    window_segments,
):
    x2, y2 = trailer_rear_axle_position(state, geometry)
    truck_projection = cache.project_truck(
        state.x1,
        state.y1,
        hint_segment=truck_hint,
        window_segments=window_segments,
    )
    trailer_projection = cache.project(
        x2,
        y2,
        hint_segment=trailer_hint,
        window_segments=window_segments,
    )
    truck_sample = sample_reference_at_station(truck_projection.station, reference)
    trailer_sample = sample_reference_at_station(
        trailer_projection.station, reference
    )
    metrics = FrenetSampleMetrics(
        truck_station=truck_projection.station,
        trailer_station=trailer_projection.station,
        truck_lateral_error=_signed_lateral_error(
            state.x1,
            state.y1,
            truck_projection.x,
            truck_projection.y,
            _physical_reference_heading(truck_sample),
        ),
        trailer_lateral_error=_signed_lateral_error(
            x2,
            y2,
            trailer_projection.x,
            trailer_projection.y,
            trailer_sample.motion_yaw,
        ),
        truck_heading_error=wrap_to_pi(
            state.psi1 - _physical_reference_heading(truck_sample)
        ),
        trailer_heading_error=wrap_to_pi(state.psi2 - trailer_sample.psi2),
        articulation=state.gamma,
        articulation_error=(
            None
            if trailer_sample.articulation is None
            else wrap_to_pi(state.gamma - trailer_sample.articulation)
        ),
    )
    if not all(
        value is None or math.isfinite(float(value))
        for value in (
            getattr(metrics, name) for name in metrics.__dataclass_fields__
        )
    ):
        raise ValueError("nonfinite Frenet sample")
    return metrics, truck_projection.segment_index, trailer_projection.segment_index


def _signed_lateral_error(
    x: float,
    y: float,
    projection_x: float,
    projection_y: float,
    motion_yaw: float,
) -> float:
    return (
        (x - projection_x) * -math.sin(motion_yaw)
        + (y - projection_y) * math.cos(motion_yaw)
    )


def _physical_reference_heading(sample) -> float:
    """Return the expected physical vehicle yaw, not its travel direction."""

    if sample.truck_heading is not None:
        return float(sample.truck_heading)
    return float(sample.motion_yaw if sample.direction == FORWARD else sample.psi2)


def _finite_state(state: PlannerState) -> bool:
    return all(
        math.isfinite(value)
        for value in (state.x1, state.y1, state.psi1, state.psi2)
    )


def _package_result(
    states,
    steering,
    increments,
    metrics,
    *,
    valid,
    reason,
    failure_substep,
    collision_checked,
    steering_profile=None,
    target_steering=None,
    parent_steering=None,
    maximum_steering=None,
    direction=None,
    rejection_category="",
    profiler=None,
) -> ValidatedEdgeResult:
    packaging_started = (
        time.perf_counter()
        if profiler is not None and profiler.enabled
        else 0.0
    )
    final_state = states[-1]
    endpoint = metrics[-1] if metrics else None
    finite_articulation = [
        abs(state.gamma) for state in states if _finite_state(state)
    ]
    missing = float("nan")
    profile = tuple(
        float(value)
        for value in (
            steering_profile
            if steering_profile is not None
            else [steering] * len(increments)
        )
    )
    target = (
        float(target_steering)
        if isinstance(target_steering, (int, float))
        else float(steering)
        if isinstance(steering, (int, float))
        else missing
    )
    parent = (
        float(parent_steering)
        if isinstance(parent_steering, (int, float))
        else target
    )
    previous = parent
    rates = []
    squared_change = 0.0
    signs = [1 if parent > 0.0 else -1] if abs(parent) > 1.0e-12 else []
    for value, distance in zip(profile, increments):
        change = value - previous
        rates.append(abs(change) / float(distance))
        squared_change += change * change / float(distance)
        if abs(value) > 1.0e-12:
            signs.append(1 if value > 0.0 else -1)
        previous = value
    sign_changes = sum(
        left != right for left, right in zip(signs[:-1], signs[1:])
    )
    saturation_count = (
        sum(
            abs(abs(value) - float(maximum_steering)) <= 1.0e-9
            for value in profile
        )
        if isinstance(maximum_steering, (int, float))
        else 0
    )
    result = ValidatedEdgeResult(
        states=tuple(states),
        steering=float(steering) if isinstance(steering, (int, float)) else missing,
        direction=(
            float(direction)
            if direction in (FORWARD, REVERSE)
            else (REVERSE if final_state.reverse else FORWARD)
        ),
        travel_increments=tuple(float(value) for value in increments),
        sample_metrics=tuple(metrics),
        final_state=final_state,
        final_station=endpoint.trailer_station if endpoint else missing,
        final_truck_lateral_error=(
            endpoint.truck_lateral_error if endpoint else missing
        ),
        final_trailer_lateral_error=(
            endpoint.trailer_lateral_error if endpoint else missing
        ),
        final_truck_heading_error=(
            endpoint.truck_heading_error if endpoint else missing
        ),
        final_trailer_heading_error=(
            endpoint.trailer_heading_error if endpoint else missing
        ),
        max_articulation=max(finite_articulation, default=missing),
        minimum_clearance=None,
        valid=bool(valid),
        invalid_reason=str(reason),
        failure_substep=failure_substep,
        collision_checked=bool(collision_checked),
        production_feasible=bool(valid and collision_checked),
        steering_profile=profile,
        target_steering=target,
        final_steering=profile[-1] if profile else parent,
        maximum_steering_change_per_metre=max(rates, default=0.0),
        integrated_squared_steering_change=squared_change,
        steering_sign_change_count=sign_changes,
        steering_saturation_count=saturation_count,
        rejection_category=str(rejection_category),
    )
    if profiler is not None and profiler.enabled:
        profiler.add_time(
            "allocation_and_copying", time.perf_counter() - packaging_started
        )
    return result


__all__ = [
    "FrenetSampleMetrics",
    "ValidatedEdgeResult",
    "rollout_forward_edge",
    "rollout_forward_transition_edge",
    "rollout_edge",
    "rollout_transition_edge",
]


# Direction-neutral name for new callers.  The established forward names stay
# public compatibility wrappers, with ``direction=FORWARD`` as their default.
rollout_edge = rollout_forward_edge
rollout_transition_edge = rollout_forward_transition_edge
