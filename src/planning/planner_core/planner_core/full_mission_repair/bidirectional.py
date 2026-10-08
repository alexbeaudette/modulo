"""Fast forward-prefix/reverse-suffix boundary discovery."""

from __future__ import annotations

import bisect
import math
from dataclasses import replace

from pathlib import Path

from planner_core.common.project_paths import project_root

from ..articulated_state_space import ArticulatedRejoinGoal
from ..common import PlannerState, trailer_rear_axle_position, wrap_to_pi
from ..frenet_frame import plan_reverse_frenet_lattice
from ..lane_graph_global_planner import (
    GlobalPathPoint,
    LaneGraphGlobalPlanner,
    LaneGraphParameters,
    TrailerPose,
)
from .types import (
    build_mission_trajectory,
    FullMissionRepairParameters,
    MissionTrajectory,
    RepairGoalCandidate,
    RepairStartCandidate,
)
from .validation import final_goal_errors, validate_control_mission


def reseed_reverse_frenet_suffix(
    terminal_state,
    terminal_steering,
    scenario,
    final_goal,
    config: FullMissionRepairParameters,
    parameters,
    *,
    reverse_planner=plan_reverse_frenet_lattice,
    candidate_id=1,
    route_station=None,
):
    """Plan a bounded reverse suffix from the actual local terminal q*."""

    steering = float(terminal_steering)
    if not terminal_state.reverse:
        raise ValueError("reverse suffix reseed requires a reverse terminal state")
    if not math.isfinite(steering) or abs(steering) > config.maximum_steering + 1.0e-12:
        raise ValueError("reverse suffix reseed steering is invalid")
    tail = _direct_reverse_path(terminal_state, final_goal.state, scenario.geometry)
    active = _active_reverse_parameters(parameters, float(tail[-1].station))
    result = reverse_planner(
        terminal_state,
        scenario.geometry,
        tail,
        parameters=active,
        collision_checker=scenario.collision_checker,
        goal_state=final_goal.state,
        initial_steering=steering,
    )
    valid, reason, clearance, suffix = _assess_reverse_suffix(
        result, steering, scenario, final_goal, config
    )
    goal = ArticulatedRejoinGoal(
        terminal_state,
        requested_direction=-1,
        terminal_steering=steering,
        position_tolerance=0.75,
        truck_yaw_tolerance=math.radians(7.5),
        trailer_yaw_tolerance=math.radians(7.5),
        steering_tolerance=math.radians(10.0),
        require_terminal_steering=False,
    )
    return RepairGoalCandidate(
        int(candidate_id), "reverse_suffix_rejoin", None, route_station, goal,
        valid, f"actual-terminal reseed: {reason}", clearance,
        suffix if valid else None,
    )


def select_bidirectional_frenet_boundaries(
    nominal_result,
    nominal,
    scenario,
    final_goal,
    config: FullMissionRepairParameters,
    frenet_parameters,
    *,
    reverse_planner=plan_reverse_frenet_lattice,
):
    """Return A, checked reverse B candidates, selected B, and turn bounds."""

    path = tuple(scenario.global_path)
    turn_entry, turn_exit = _turn_bounds(path, config.turn_heading_tolerance)
    a = _select_forward_a(
        nominal_result, nominal, scenario, turn_entry, config
    )
    checked = []
    selected = None
    for seed in _reverse_candidate_seeds(
        path, turn_exit, config.reverse_turn_reserve,
        config.reverse_candidate_spacing, final_goal, scenario.geometry,
    ):
        candidate = _plan_reverse_suffix(
            seed, scenario, final_goal, config,
            frenet_parameters, reverse_planner,
        )
        checked.append(candidate)
        if candidate.suffix_valid:
            selected = candidate
            break
    return a, tuple(checked), selected, turn_entry, turn_exit


def _turn_bounds(path, tolerance):
    if len(path) < 3:
        raise ValueError("bidirectional preflight requires a routed turn")
    segment_yaws = tuple(
        math.atan2(right.y2-left.y2, right.x2-left.x2)
        for left, right in zip(path[:-1], path[1:])
    )
    north = [
        index for index, yaw in enumerate(segment_yaws)
        if abs(wrap_to_pi(yaw - 0.5*math.pi)) <= tolerance
    ]
    west = [
        index for index, yaw in enumerate(segment_yaws)
        if abs(wrap_to_pi(yaw - math.pi)) <= tolerance
    ]
    if not north or not west:
        raise ValueError("global route lacks north-approach or west-exit geometry")
    west_start = next((index for index in west if index > north[0]), None)
    if west_start is None:
        raise ValueError("global route has no west exit after its north approach")
    north_end = max(index for index in north if index < west_start)
    return float(path[north_end].station), float(path[west_start + 1].station)


def generate_upstream_a_candidates(
    nominal_result,
    nominal,
    scenario,
    gap_start_station,
    config: FullMissionRepairParameters,
    *,
    requested_direction: int | None = None,
):
    """Return conservative, physically checked A choices before a Frenet gap.

    ``selected_nodes`` are the nodes on the directional Frenet solution, whose
    incoming edges have already passed its authoritative dense rollout.  This
    routine adds a complete-state collision/clearance check at each possible
    handoff and applies configurable steering, articulation, and manoeuvring
    reserve gates.  It is deliberately independent of route shape and station
    landmarks.

    The returned tuple is ordered upstream-to-downstream and deterministically
    spans the complete qualifying prefix.  It contains at most
    ``a_candidate_count`` representatives (subject to the configured minimum
    station spacing), always including the latest valid handoff.
    """

    gap_start = float(gap_start_station)
    if not math.isfinite(gap_start):
        raise ValueError("gap start station must be finite")
    limit = gap_start - config.a_minimum_manoeuvring_reserve
    nodes = tuple(getattr(nominal_result, "selected_nodes", ()))
    state_indices = {id(state): index for index, state in enumerate(nominal.states)}
    qualifying = []
    for node in nodes:
        station = float(node.reference_station)
        if not math.isfinite(station) or station > limit + 1.0e-12:
            continue
        state = node.state
        index = state_indices.get(id(state))
        if index is None:
            try:
                index = nominal.states.index(state)
            except ValueError:
                continue
        if index <= 0:
            steering = float(getattr(node, "incoming_steering", nominal.initial_steering))
            direction = -1 if state.reverse else 1
        else:
            steering = float(node.incoming_steering)
            direction = int(nominal.directions[index - 1])
        if requested_direction is not None and direction != requested_direction:
            continue
        if state.reverse != (direction == -1):
            continue
        if (
            not math.isfinite(steering)
            or abs(steering) > config.a_maximum_steering + 1.0e-12
            or abs(state.gamma) > config.a_maximum_articulation + 1.0e-12
        ):
            continue
        checker = scenario.collision_checker
        if checker.state_invalid_reason(state, scenario.geometry) is not None:
            continue
        clearance = float(checker.state_occupancy_clearance(state, scenario.geometry))
        if (
            math.isnan(clearance)
            or clearance + 1.0e-12 < config.a_minimum_clearance_reserve
        ):
            continue
        qualifying.append(
            RepairStartCandidate(
                0,
                gap_start - station,
                index,
                station,
                state,
                steering,
                direction,
                clearance,
            )
        )
    qualifying.sort(key=lambda item: (item.nominal_station, item.nominal_index))
    if not qualifying:
        bounds = (
            min((float(node.reference_station) for node in nodes), default=math.nan),
            max((float(node.reference_station) for node in nodes), default=math.nan),
        )
        raise RuntimeError(
            "no directional Frenet prefix state satisfies the A handoff contract: "
            f"gap_start={gap_start:.3f}, limit={limit:.3f}, node_range={bounds}"
        )

    # Reduce dense lattice nodes at the existing physical station scale, then
    # choose evenly distributed representatives from that complete span.
    spaced = [qualifying[0]]
    for candidate in qualifying[1:-1]:
        if (
            candidate.nominal_station - spaced[-1].nominal_station
            >= config.a_candidate_spacing - 1.0e-12
        ):
            spaced.append(candidate)
    if qualifying[-1] is not spaced[-1]:
        spaced.append(qualifying[-1])
    if len(spaced) <= config.a_candidate_count:
        sampled = spaced
    else:
        last = len(spaced) - 1
        sampled = [
            spaced[round(slot * last / (config.a_candidate_count - 1))]
            for slot in range(config.a_candidate_count)
        ]
    return tuple(replace(candidate, candidate_id=index) for index, candidate in enumerate(sampled, 1))


def select_conservative_latest_a(
    nominal_result,
    nominal,
    scenario,
    gap_start_station,
    config: FullMissionRepairParameters,
    *,
    requested_direction: int | None = None,
):
    """Choose the latest state satisfying the generic A handoff contract."""

    return generate_upstream_a_candidates(
        nominal_result,
        nominal,
        scenario,
        gap_start_station,
        config,
        requested_direction=requested_direction,
    )[-1]


def _select_forward_a(nominal_result, nominal, scenario, gap_start, config):
    return select_conservative_latest_a(
        nominal_result,
        nominal,
        scenario,
        gap_start,
        config,
        requested_direction=1,
    )


def _reverse_candidate_seeds(path, turn_exit, reserve, spacing, final_goal, geometry):
    stations = tuple(float(point.station) for point in path)
    exit_index = min(len(path)-1, bisect.bisect_left(stations, turn_exit))
    exit_point = path[exit_index]
    goal_x2, _ = trailer_rear_axle_position(final_goal.state, geometry)
    connector_start_x = goal_x2 + 15.0
    first_x = float(exit_point.x2) - reserve
    result = []
    x = first_x
    candidate_id = 1
    while x >= connector_start_x - 0.25:
        route_station = turn_exit + (float(exit_point.x2) - x)
        result.append((candidate_id, route_station, x, 1.85, 0.0, False))
        candidate_id += 1
        x -= spacing
    if not result or result[-1][2] > connector_start_x + 0.25:
        route_station = turn_exit + (float(exit_point.x2) - connector_start_x)
        result.append((candidate_id, route_station, connector_start_x, 1.85, 0.0, False))
        candidate_id += 1
    goal_x2, goal_y2 = trailer_rear_axle_position(final_goal.state, geometry)
    anchored_x = goal_x2 + 15.0
    anchored_station = turn_exit + math.hypot(
        float(exit_point.x2)-anchored_x, float(exit_point.y2)-goal_y2
    )
    result.append((candidate_id, anchored_station, anchored_x, goal_y2, 0.0, True))
    result.sort(key=lambda item: item[1])
    return tuple((index, *item[1:]) for index, item in enumerate(result, start=1))


def _plan_reverse_suffix(
    seed, scenario, final_goal, config, parameters, reverse_planner,
):
    candidate_id, route_station, b_x2, b_y2, b_yaw, goal_anchored = seed
    goal_x2, goal_y2 = trailer_rear_axle_position(final_goal.state, scenario.geometry)
    if goal_anchored:
        length = math.hypot(goal_x2-b_x2, goal_y2-b_y2)
        count = max(2, math.ceil(length / 0.25))
        planned = tuple(
            GlobalPathPoint(
                b_x2 + (goal_x2-b_x2)*index/count,
                b_y2 + (goal_y2-b_y2)*index/count,
                0.0, length*index/count, -1.0,
            )
            for index in range(count+1)
        )
        lane_planner = None
    else:
        root = project_root()
        lane_planner = LaneGraphGlobalPlanner(
            root / "assets/maps/t_intersection_01/lane_graph.yaml",
            LaneGraphParameters(
                direction_mode="reverse", endpoint_connector_length_m=15.0
            ),
        )
        planned = lane_planner.plan(
            TrailerPose(b_x2, b_y2, b_yaw),
            TrailerPose(goal_x2, goal_y2, float(final_goal.state.psi2)),
        )
    if planned is None:
        return RepairGoalCandidate(
            candidate_id, "reverse_suffix_rejoin", None, route_station,
            ArticulatedRejoinGoal(
                _aligned_reverse_pose(b_x2, b_y2, b_yaw, scenario.geometry),
                requested_direction=-1, terminal_steering=0.0,
            ),
            False, f"reverse lane route failed: {lane_planner.last_error}", None, None,
        )
    tail = tuple(planned)
    b_state = _aligned_reverse_state(tail[0], scenario.geometry)
    active = _active_reverse_parameters(
        parameters, float(tail[-1].station)
    )
    result = reverse_planner(
        b_state, scenario.geometry, tail, parameters=active,
        collision_checker=scenario.collision_checker,
        goal_state=final_goal.state, initial_steering=0.0,
    )
    valid, reason, minimum_clearance, suffix = _assess_reverse_suffix(
        result, 0.0, scenario, final_goal, config
    )
    goal = ArticulatedRejoinGoal(
        b_state, requested_direction=-1, terminal_steering=0.0,
        position_tolerance=0.75,
        truck_yaw_tolerance=math.radians(7.5),
        trailer_yaw_tolerance=math.radians(7.5),
        steering_tolerance=math.radians(10.0),
        require_terminal_steering=False,
    )
    return RepairGoalCandidate(
        candidate_id, "reverse_suffix_rejoin", None, route_station, goal,
        valid, reason, minimum_clearance, suffix if valid else None,
    )


def _active_reverse_parameters(parameters, horizon):
    steering_limit = math.radians(30.0)
    return replace(
        parameters,
        planning_horizon=float(horizon),
        record_branch_diagnostics=False,
        maximum_steering=steering_limit,
        steering_samples=tuple(
            max(-steering_limit, min(steering_limit, float(value)))
            for value in parameters.steering_samples
        ),
        maximum_nodes_per_layer=max(128, parameters.maximum_nodes_per_layer),
        nodes_per_bin=max(3, parameters.nodes_per_bin),
        goal_capture_distance=max(8.0, parameters.goal_capture_distance),
        goal_layer_distance=min(0.5, parameters.goal_layer_distance),
        goal_heading_tolerance=max(
            math.radians(7.5), parameters.goal_heading_tolerance
        ),
        goal_articulation_weight=max(50.0, parameters.goal_articulation_weight),
        goal_steering_weight=max(5.0, parameters.goal_steering_weight),
        truck_lateral_weight=max(2.0, parameters.truck_lateral_weight),
        trailer_lateral_weight=max(10.0, parameters.trailer_lateral_weight),
        truck_heading_weight=max(2.0, parameters.truck_heading_weight),
        trailer_heading_weight=max(5.0, parameters.trailer_heading_weight),
        reverse_articulation_weight=max(
            5.0, parameters.reverse_articulation_weight
        ),
        steering_reference_weight=max(
            1.0, parameters.steering_reference_weight
        ),
    )


def _assess_reverse_suffix(
    result, initial_steering, scenario, final_goal, config
):
    suffix = None
    minimum_clearance = None
    reason = result.failure_reason or f"reverse_frenet_status={result.status.value}"
    valid = False
    if result.states:
        suffix = build_mission_trajectory(
            "reverse suffix construction",
            tuple(result.states), tuple(float(value) for value in result.steering),
            tuple(float(value) for value in result.travel_increments),
            tuple(-1 for _ in result.travel_increments), float(initial_steering),
        )
        replay = validate_control_mission(
            suffix.states[0], suffix.steering, suffix.travel_increments,
            suffix.directions, scenario.geometry, scenario.collision_checker,
            initial_steering=suffix.initial_steering,
            maximum_steering=config.maximum_steering,
            steering_limit_comparison_tolerance=config.steering_limit_comparison_tolerance,
            maximum_steering_change_per_metre=config.maximum_steering_change_per_metre,
            maximum_articulation=config.maximum_articulation,
            minimum_direction_switch_distance=config.minimum_direction_switch_distance,
            expected_states=suffix.states,
            replay_tolerance=config.replay_tolerance,
            propagation_resolution=config.dense_replay_resolution,
        )
        minimum_clearance = replay.minimum_clearance
        errors = final_goal_errors(
            replay.states[-1], final_goal.state, scenario.geometry,
            actual_direction=-1, requested_direction=final_goal.requested_direction,
            actual_steering=suffix.steering[-1] if suffix.steering else 0.0,
            requested_steering=final_goal.terminal_steering,
        )
        terminal_valid = (
            errors.truck_position <= final_goal.position_tolerance
            and errors.trailer_position <= final_goal.position_tolerance
            and errors.truck_yaw <= final_goal.truck_yaw_tolerance
            and errors.trailer_yaw <= final_goal.trailer_yaw_tolerance
            and errors.direction == errors.requested_direction
            and abs(errors.steering-errors.requested_steering) <= final_goal.steering_tolerance
        )
        reserve_valid = (
            minimum_clearance is None
            or minimum_clearance >= config.suffix_minimum_clearance_reserve - 1.0e-12
        )
        valid = bool(result.goal_reached and replay.valid and terminal_valid and reserve_valid)
        if valid:
            reason = "reverse Frenet goal capture, dense replay, and clearance reserve valid"
        elif not replay.valid:
            reason = replay.conflict.reason if replay.conflict else "reverse suffix replay failed"
        elif not terminal_valid:
            reason = (
                "reverse suffix complete terminal contract failed: "
                f"truck_pos={errors.truck_position:.3f}, "
                f"trailer_pos={errors.trailer_position:.3f}, "
                f"truck_yaw_deg={math.degrees(errors.truck_yaw):.3f}, "
                f"trailer_yaw_deg={math.degrees(errors.trailer_yaw):.3f}, "
                f"steering_deg={math.degrees(errors.steering):.3f}"
            )
        elif not reserve_valid:
            reason = "reverse suffix clearance reserve failed"
    return valid, reason, minimum_clearance, suffix


def _direct_reverse_path(start_state, goal_state, geometry):
    """Build a smooth reverse reference preserving both trailer poses."""

    x0, y0 = trailer_rear_axle_position(start_state, geometry)
    x3, y3 = trailer_rear_axle_position(goal_state, geometry)
    distance = math.hypot(x3 - x0, y3 - y0)
    if distance <= 1.0e-6:
        raise ValueError("reverse suffix reseed requires a nonzero goal distance")
    handle = max(0.45 * distance, 0.25)
    motion0 = wrap_to_pi(float(start_state.psi2) + math.pi)
    motion3 = wrap_to_pi(float(goal_state.psi2) + math.pi)
    x1 = x0 + handle * math.cos(motion0)
    y1 = y0 + handle * math.sin(motion0)
    x2 = x3 - handle * math.cos(motion3)
    y2 = y3 - handle * math.sin(motion3)
    count = max(12, math.ceil(distance / 0.15))
    dense = []
    for index in range(count + 1):
        t = index / count
        u = 1.0 - t
        x = u**3*x0 + 3*u*u*t*x1 + 3*u*t*t*x2 + t**3*x3
        y = u**3*y0 + 3*u*u*t*y1 + 3*u*t*t*y2 + t**3*y3
        dx = 3*u*u*(x1-x0) + 6*u*t*(x2-x1) + 3*t*t*(x3-x2)
        dy = 3*u*u*(y1-y0) + 6*u*t*(y2-y1) + 3*t*t*(y3-y2)
        dense.append((x, y, math.atan2(dy, dx)))
    stations = [0.0]
    for left, right in zip(dense[:-1], dense[1:]):
        stations.append(
            stations[-1] + math.hypot(right[0]-left[0], right[1]-left[1])
        )
    return tuple(
        GlobalPathPoint(
            x, y, wrap_to_pi(motion_yaw + math.pi), station, -1.0
        )
        for (x, y, motion_yaw), station in zip(dense, stations)
    )


def _aligned_reverse_state(point, geometry):
    return _aligned_reverse_pose(
        float(point.x2), float(point.y2), float(point.psi2), geometry
    )


def _aligned_reverse_pose(x2, y2, psi2, geometry):
    hitch_x = x2 + geometry.trailer_wheelbase * math.cos(psi2)
    hitch_y = y2 + geometry.trailer_wheelbase * math.sin(psi2)
    return PlannerState(
        hitch_x - geometry.hitch_offset * math.cos(psi2),
        hitch_y - geometry.hitch_offset * math.sin(psi2),
        psi2, psi2, True,
    )


__all__ = [
    "generate_upstream_a_candidates",
    "reseed_reverse_frenet_suffix",
    "select_conservative_latest_a",
    "select_bidirectional_frenet_boundaries",
]
