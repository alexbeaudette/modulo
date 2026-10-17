"""Direction-aware dense physical replay for complete missions."""

from __future__ import annotations

import math

from ..common import (
    OccupancyGridCollisionChecker,
    PlannerGeometry,
    PlannerState,
    trailer_rear_axle_position,
    wrap_to_pi,
)
from ..frenet_frame.edge_rollout import rollout_transition_edge
from .types import (
    FinalGoalErrors,
    MissionConflict,
    MissionTrajectory,
    MissionValidationResult,
)


def validate_control_mission(
    initial_state: PlannerState,
    steering: tuple[float, ...],
    travel_increments: tuple[float, ...],
    directions: tuple[int, ...],
    geometry: PlannerGeometry,
    collision_checker: OccupancyGridCollisionChecker,
    *,
    initial_steering: float,
    stationary_steering_durations: tuple[float, ...] | None = None,
    stationary_steering_rate: float | None = None,
    maximum_steering: float,
    steering_limit_comparison_tolerance: float = 0.0,
    maximum_steering_change_per_metre: float,
    maximum_articulation: float,
    minimum_direction_switch_distance: float,
    expected_states: tuple[PlannerState, ...] | None = None,
    replay_tolerance: float = 1.0e-10,
    propagation_resolution: float = 0.15,
) -> MissionValidationResult:
    """Replay all controls without Frenet projection and stop at first failure."""

    count = len(steering)
    if len(travel_increments) != count or len(directions) != count:
        raise ValueError("mission interval arrays must have equal lengths")
    stationary_durations = (
        (0.0,) * count
        if stationary_steering_durations is None
        else tuple(stationary_steering_durations)
    )
    if len(stationary_durations) != count:
        raise ValueError("stationary duration count must match controls")
    if expected_states is not None and len(expected_states) != count + 1:
        raise ValueError("expected states must equal control count plus one")
    replay = initial_state
    states = [initial_state]
    clearances: list[float] = []
    maximum_gamma = abs(initial_state.gamma)
    maximum_control = abs(initial_steering)
    maximum_disagreement = 0.0
    station = 0.0
    previous_steering = float(initial_steering)
    previous_direction = -1 if initial_state.reverse else 1
    distance_since_switch = minimum_direction_switch_distance
    initial_reason = (
        "articulation_limit_exceeded"
        if abs(initial_state.gamma) > maximum_articulation
        else collision_checker.state_invalid_reason(initial_state, geometry)
    )
    initial_clearance = collision_checker.state_occupancy_clearance(
        initial_state, geometry
    )
    clearances.append(initial_clearance)
    if initial_reason:
        return _result(
            False,
            states,
            MissionConflict(-1, 0.0, str(initial_reason), _category(initial_reason), replay, None),
            station,
            maximum_control,
            maximum_gamma,
            clearances,
            maximum_disagreement,
            directions,
        )

    for index, (target, distance, direction, stationary_duration) in enumerate(
        zip(steering, travel_increments, directions, stationary_durations)
    ):
        if not math.isfinite(distance) or distance < 0.0:
            conflict = MissionConflict(index, station, "invalid_travel_increment", "travel", replay, target)
            return _result(False, states, conflict, station, maximum_control, maximum_gamma, clearances, maximum_disagreement, directions[:index])
        if direction not in (-1, 1):
            conflict = MissionConflict(index, station, "invalid_direction", "direction", replay, target)
            return _result(False, states, conflict, station, maximum_control, maximum_gamma, clearances, maximum_disagreement, directions[:index])
        if (
            not math.isfinite(target)
            or abs(target)
            > maximum_steering + steering_limit_comparison_tolerance
        ):
            conflict = MissionConflict(index, station, "steering_limit_exceeded", "steering", replay, target)
            return _result(False, states, conflict, station, max(maximum_control, abs(target)), maximum_gamma, clearances, maximum_disagreement, directions[:index])
        if distance == 0.0:
            valid_stationary = (
                stationary_steering_rate is not None
                and math.isfinite(stationary_steering_rate)
                and stationary_steering_rate > 0.0
                and math.isfinite(stationary_duration)
                and stationary_duration > 0.0
                and abs(target - previous_steering)
                <= stationary_steering_rate * stationary_duration + 1.0e-12
            )
            if not valid_stationary:
                conflict = MissionConflict(
                    index, station, "invalid_stationary_steering_transition",
                    "steering_rate", replay, target,
                )
                return _result(False, states, conflict, station, maximum_control, maximum_gamma, clearances, maximum_disagreement, directions[:index])
            if direction != previous_direction:
                if distance_since_switch + 1.0e-12 < minimum_direction_switch_distance:
                    conflict = MissionConflict(index, station, "minimum_switch_distance_not_met", "direction_switch", replay, target)
                    return _result(False, states, conflict, station, maximum_control, maximum_gamma, clearances, maximum_disagreement, directions[:index])
                distance_since_switch = 0.0
            states.append(replay)
            maximum_control = max(maximum_control, abs(target))
            if expected_states is not None:
                expected = expected_states[index + 1]
                disagreement = max(
                    math.hypot(replay.x1 - expected.x1, replay.y1 - expected.y1),
                    abs(wrap_to_pi(replay.psi1 - expected.psi1)),
                    abs(wrap_to_pi(replay.psi2 - expected.psi2)),
                )
                maximum_disagreement = max(maximum_disagreement, disagreement)
                if disagreement > replay_tolerance or replay.reverse != expected.reverse:
                    conflict = MissionConflict(index, station, "stationary_replay_disagreement", "replay", replay, target)
                    return _result(False, states, conflict, station, maximum_control, maximum_gamma, clearances, maximum_disagreement, directions[: index + 1])
            previous_steering = target
            previous_direction = direction
            clearances.append(clearances[-1])
            continue
        rate = abs(target - previous_steering) / distance
        if rate > maximum_steering_change_per_metre + 1.0e-12:
            conflict = MissionConflict(index, station, "steering_rate_limit_exceeded", "steering_rate", replay, target)
            return _result(False, states, conflict, station, max(maximum_control, abs(target)), maximum_gamma, clearances, maximum_disagreement, directions[:index])
        if direction != previous_direction:
            if distance_since_switch + 1.0e-12 < minimum_direction_switch_distance:
                conflict = MissionConflict(index, station, "minimum_switch_distance_not_met", "direction_switch", replay, target)
                return _result(False, states, conflict, station, maximum_control, maximum_gamma, clearances, maximum_disagreement, directions[:index])
            distance_since_switch = 0.0

        edge = rollout_transition_edge(
            replay,
            previous_steering,
            target,
            distance,
            geometry,
            None,
            propagation_resolution=min(distance, propagation_resolution),
            maximum_steering=maximum_steering,
            maximum_steering_change_per_metre=maximum_steering_change_per_metre,
            maximum_articulation=maximum_articulation,
            collision_checker=collision_checker,
            direction=float(direction),
            allow_reference_direction_mismatch=True,
            steering_limit_comparison_tolerance=(
                steering_limit_comparison_tolerance
            ),
        )
        maximum_control = max(maximum_control, *(abs(value) for value in edge.steering_profile))
        maximum_gamma = max(maximum_gamma, edge.max_articulation)
        if not edge.valid:
            failure_state = edge.states[-1]
            failure_station = station + sum(edge.travel_increments)
            conflict = MissionConflict(
                index,
                failure_station,
                edge.invalid_reason,
                _category(edge.invalid_reason),
                failure_state,
                target,
            )
            states.extend(edge.states[1:])
            clearances.extend(
                collision_checker.state_occupancy_clearance(state, geometry)
                for state in edge.states[1:]
            )
            return _result(False, states, conflict, failure_station, maximum_control, maximum_gamma, clearances, maximum_disagreement, directions[: index + 1])

        replay = edge.final_state
        states.append(replay)
        station += distance
        clearances.append(collision_checker.state_occupancy_clearance(replay, geometry))
        if expected_states is not None:
            expected = expected_states[index + 1]
            disagreement = max(
                math.hypot(replay.x1 - expected.x1, replay.y1 - expected.y1),
                abs(wrap_to_pi(replay.psi1 - expected.psi1)),
                abs(wrap_to_pi(replay.psi2 - expected.psi2)),
            )
            maximum_disagreement = max(maximum_disagreement, disagreement)
            if disagreement > replay_tolerance or replay.reverse != expected.reverse:
                conflict = MissionConflict(index, station, "kinematic_replay_disagreement", "replay", replay, target)
                return _result(False, states, conflict, station, maximum_control, maximum_gamma, clearances, maximum_disagreement, directions[: index + 1])
        previous_steering = target
        if direction == previous_direction:
            distance_since_switch += distance
        else:
            distance_since_switch = distance
        previous_direction = direction

    return _result(True, states, None, station, maximum_control, maximum_gamma, clearances, maximum_disagreement, directions)


def final_goal_errors(
    state: PlannerState,
    goal: PlannerState,
    geometry: PlannerGeometry,
    *,
    actual_direction: int,
    requested_direction: int,
    actual_steering: float,
    requested_steering: float,
) -> FinalGoalErrors:
    x2, y2 = trailer_rear_axle_position(state, geometry)
    gx2, gy2 = trailer_rear_axle_position(goal, geometry)
    return FinalGoalErrors(
        truck_position=math.hypot(state.x1 - goal.x1, state.y1 - goal.y1),
        trailer_position=math.hypot(x2 - gx2, y2 - gy2),
        truck_yaw=abs(wrap_to_pi(state.psi1 - goal.psi1)),
        trailer_yaw=abs(wrap_to_pi(state.psi2 - goal.psi2)),
        articulation=abs(wrap_to_pi(state.gamma - goal.gamma)),
        direction=int(actual_direction),
        requested_direction=int(requested_direction),
        steering=float(actual_steering),
        requested_steering=float(requested_steering),
    )


def _category(reason: str) -> str:
    value = str(reason).lower()
    if "steering_rate" in value or "steering_change" in value:
        return "steering_rate"
    if "steering" in value:
        return "steering"
    if "articulation" in value or "gamma" in value:
        return "articulation"
    if "truck" in value:
        return "truck_collision_or_map_bounds"
    if "trailer" in value:
        return "trailer_collision_or_map_bounds"
    return "vehicle"


def _result(valid, states, conflict, travel, steering, gamma, clearances, disagreement, directions):
    initial_direction = -1 if states[0].reverse else 1
    sequence = (initial_direction, *directions)
    switches = sum(left != right for left, right in zip(sequence[:-1], sequence[1:]))
    return MissionValidationResult(
        bool(valid),
        tuple(states),
        conflict,
        float(travel),
        float(steering),
        float(gamma),
        min(clearances) if clearances else None,
        float(disagreement),
        switches,
    )


__all__ = ["final_goal_errors", "validate_control_mission"]
