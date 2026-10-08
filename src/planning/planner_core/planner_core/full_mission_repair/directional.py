"""Direction-generic Frenet preflight helpers.

These helpers deliberately do not construct the articulated OPEN-list planner.
They adapt one lane-graph motion route to either vehicle direction and run only
the existing fixed-direction Frenet planners.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, replace

from ..articulated_state_space import ArticulatedRejoinGoal
from ..common import PlannerState, trailer_rear_axle_position, wrap_to_pi
from ..common.parking_goal import ParkingGoalRegion
from ..frenet_frame import plan_forward_frenet_lattice, plan_reverse_frenet_lattice
from ..lane_graph_global_planner import GlobalPathPoint
from .types import (
    FRENET_RECOVERY_FAILURE_CATEGORIES,
    FrenetRecoverySolveDiagnostic,
    FrenetRecoveryViabilityResult,
    FullMissionRepairParameters,
    MissionTrajectory,
    RepairGoalCandidate,
    build_mission_trajectory,
)
from .validation import final_goal_errors, validate_control_mission


def _direction(value: int | float) -> int:
    direction = int(value)
    if float(value) != float(direction) or direction not in (-1, 1):
        raise ValueError("direction must be +1 (forward) or -1 (reverse)")
    return direction


def _parking_terminal_evaluator(final_goal, scenario):
    if not isinstance(final_goal, ParkingGoalRegion):
        return None
    return lambda state, steering, direction: final_goal.evaluate(
        state,
        steering=steering,
        arrival_direction=direction,
        stopped=True,
        collision_checker=scenario.collision_checker,
    )


def _parking_terminal_kwargs(final_goal, scenario):
    evaluator = _parking_terminal_evaluator(final_goal, scenario)
    return {} if evaluator is None else {"terminal_evaluator": evaluator}


def directionalize_route(route, direction: int) -> tuple[GlobalPathPoint, ...]:
    """Copy a motion-ordered lane route with direction-correct body headings.

    ``GlobalPathPoint.psi2`` is a body heading.  The direction-neutral quantity
    retained from the input route is therefore its effective travel heading:
    body heading for forward points and body heading plus pi for reverse points.
    Geometry and station are unchanged.
    """

    requested = _direction(direction)
    points = tuple(route)
    if len(points) < 2:
        raise ValueError("directional Frenet route requires at least two points")
    previous_station = -math.inf
    output = []
    for point in points:
        is_topology_point = hasattr(point, "motion_yaw")
        source_yaw = (
            float(point.motion_yaw) if is_topology_point else float(point.psi2)
        )
        values = [
            float(point.x2),
            float(point.y2),
            source_yaw,
            float(point.station),
        ]
        if not is_topology_point:
            values.append(float(point.direction))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("directional Frenet route must be finite")
        if float(point.station) <= previous_station:
            raise ValueError("directional Frenet route station must strictly increase")
        motion_yaw = source_yaw
        if not is_topology_point:
            source_direction = _direction(point.direction)
            motion_yaw = wrap_to_pi(
                source_yaw + (math.pi if source_direction < 0 else 0.0)
            )
        body_yaw = wrap_to_pi(
            motion_yaw + (math.pi if requested < 0 else 0.0)
        )
        output.append(
            GlobalPathPoint(
                float(point.x2),
                float(point.y2),
                body_yaw,
                float(point.station),
                float(requested),
            )
        )
        previous_station = float(point.station)
    return tuple(output)


def directional_route_suffix(
    route, start_index: int, direction: int
) -> tuple[GlobalPathPoint, ...]:
    """Return a direction-correct suffix with station rebased to zero."""

    points = directionalize_route(route, direction)
    if not isinstance(start_index, int) or not 0 <= start_index < len(points) - 1:
        raise ValueError("directional suffix start index must leave a nonzero route")
    origin = float(points[start_index].station)
    return tuple(
        GlobalPathPoint(
            point.x2,
            point.y2,
            point.psi2,
            float(point.station) - origin,
            point.direction,
        )
        for point in points[start_index:]
    )


def aligned_route_state(point, geometry, direction: int | None = None) -> PlannerState:
    """Build an aligned complete state preserving a route trailer-axle pose."""

    requested = _direction(point.direction if direction is None else direction)
    source_direction = _direction(point.direction)
    motion_yaw = wrap_to_pi(
        float(point.psi2) + (math.pi if source_direction < 0 else 0.0)
    )
    body_yaw = wrap_to_pi(
        motion_yaw + (math.pi if requested < 0 else 0.0)
    )
    hitch_x = float(point.x2) + geometry.trailer_wheelbase * math.cos(body_yaw)
    hitch_y = float(point.y2) + geometry.trailer_wheelbase * math.sin(body_yaw)
    return PlannerState(
        hitch_x - geometry.hitch_offset * math.cos(body_yaw),
        hitch_y - geometry.hitch_offset * math.sin(body_yaw),
        body_yaw,
        body_yaw,
        requested < 0,
    )


def plan_fixed_direction_frenet(
    initial_state,
    geometry,
    reference_or_global_path,
    *,
    direction: int,
    forward_planner=plan_forward_frenet_lattice,
    reverse_planner=plan_reverse_frenet_lattice,
    **kwargs,
):
    """Dispatch to the existing forward- or reverse-only Frenet planner."""

    requested = _direction(direction)
    if bool(initial_state.reverse) != (requested < 0):
        raise ValueError("initial state direction does not match requested Frenet direction")
    planner = forward_planner if requested > 0 else reverse_planner
    if (
        requested < 0
        and "parameters" in kwargs
        and hasattr(kwargs["parameters"], "maximum_steering")
        and hasattr(kwargs["parameters"], "steering_samples")
    ):
        parameters = kwargs["parameters"]
        steering_limit = min(
            float(parameters.maximum_steering), math.radians(30.0)
        )
        kwargs["parameters"] = replace(
            parameters,
            maximum_steering=steering_limit,
            steering_samples=tuple(
                max(-steering_limit, min(steering_limit, float(value)))
                for value in parameters.steering_samples
            ),
        )
    return planner(initial_state, geometry, reference_or_global_path, **kwargs)


def trajectory_from_fixed_direction_result(
    result,
    direction: int,
    *,
    initial_steering: float = 0.0,
    stage: str = "directional Frenet construction",
) -> MissionTrajectory:
    """Convert a fixed-direction Frenet result without altering its controls."""

    requested = _direction(direction)
    return build_mission_trajectory(
        stage,
        tuple(result.states),
        tuple(float(value) for value in result.steering),
        tuple(float(value) for value in result.travel_increments),
        tuple(requested for _ in result.travel_increments),
        float(initial_steering),
    )


@dataclass(frozen=True)
class DirectionalSuffixAssessment:
    valid: bool
    reason: str
    minimum_clearance: float | None
    trajectory: MissionTrajectory | None


@dataclass(frozen=True)
class DirectionalSuffixProbe:
    candidate_id: int
    route_index: int
    route_station: float
    state: PlannerState
    assessment: DirectionalSuffixAssessment


@dataclass(frozen=True)
class DirectionalRecoveryProjection:
    route_index: int
    route_station: float
    distance: float
    motion_yaw: float
    suffix_route: tuple[GlobalPathPoint, ...]


def project_actual_state_to_route(state, topology_route, geometry, direction: int):
    """Associate an actual searched q* with the original motion route."""

    requested = _direction(direction)
    route = directionalize_route(topology_route, requested)
    x, y = trailer_rear_axle_position(state, geometry)
    best = None
    for index, (left, right) in enumerate(zip(route[:-1], route[1:])):
        dx, dy = right.x2 - left.x2, right.y2 - left.y2
        length2 = dx * dx + dy * dy
        if length2 <= 1.0e-12:
            continue
        fraction = max(0.0, min(1.0, ((x-left.x2)*dx + (y-left.y2)*dy) / length2))
        px, py = left.x2 + fraction * dx, left.y2 + fraction * dy
        distance = math.hypot(x-px, y-py)
        station = left.station + fraction * (right.station-left.station)
        rank = (distance, -station)
        if best is None or rank < best[0]:
            best = (rank, index, fraction, px, py, station, math.atan2(dy, dx))
    if best is None:
        raise ValueError("recovery route has no nonzero segment")
    _, index, fraction, px, py, station, motion_yaw = best
    body_yaw = wrap_to_pi(motion_yaw + (math.pi if requested < 0 else 0.0))
    suffix = [GlobalPathPoint(px, py, body_yaw, 0.0, float(requested))]
    for point in route[index + 1:]:
        relative = float(point.station) - station
        if relative > 1.0e-9:
            suffix.append(
                GlobalPathPoint(point.x2, point.y2, point.psi2, relative, point.direction)
            )
    if len(suffix) < 2:
        raise ValueError("recovery projection leaves no original route suffix")
    return DirectionalRecoveryProjection(
        index, station, best[0][0], wrap_to_pi(motion_yaw), tuple(suffix)
    )


def gate_actual_frenet_recovery(
    state, steering, direction, topology_route, scenario,
    config: FullMissionRepairParameters, final_goal,
):
    """Cheap permissive gate; authoritative feasibility remains the Frenet solve."""

    requested = _direction(final_goal.requested_direction)
    if _direction(direction) != requested:
        return None, "direction_mismatch"
    if bool(state.reverse) != (requested < 0):
        return None, "state_direction_mismatch"
    try:
        projection = project_actual_state_to_route(
            state, topology_route, scenario.geometry, requested
        )
    except ValueError as exc:
        return None, str(exc)
    if projection.distance > config.recovery_maximum_route_distance + 1.0e-12:
        return None, "route_distance"
    expected_body = wrap_to_pi(
        projection.motion_yaw + (math.pi if requested < 0 else 0.0)
    )
    if max(
        abs(wrap_to_pi(state.psi1-expected_body)),
        abs(wrap_to_pi(state.psi2-expected_body)),
    ) > config.recovery_maximum_heading_error + 1.0e-12:
        return None, "heading_error"
    if abs(state.gamma) > config.maximum_articulation-config.recovery_articulation_reserve + 1.0e-12:
        return None, "articulation_reserve"
    if abs(float(steering)) > config.maximum_steering-config.recovery_steering_reserve + 1.0e-12:
        return None, "steering_reserve"
    checker = scenario.collision_checker
    if checker is not None and checker.state_invalid_reason(state, scenario.geometry) is not None:
        return None, "collision_or_clearance"
    return projection, "candidate"


def solve_actual_state_frenet_recovery(
    terminal_state, terminal_steering, projection, scenario, final_goal,
    config, parameters, *, forward_planner=plan_forward_frenet_lattice,
    reverse_planner=plan_reverse_frenet_lattice, candidate_id=1,
):
    """Solve from q* on the remaining ORIGINAL topology/reference suffix."""

    direction = _direction(final_goal.requested_direction)
    active = _active_suffix_parameters(
        parameters, float(projection.suffix_route[-1].station), direction
    )
    result = plan_fixed_direction_frenet(
        terminal_state, scenario.geometry, projection.suffix_route,
        direction=direction, forward_planner=forward_planner,
        reverse_planner=reverse_planner, parameters=active,
        collision_checker=scenario.collision_checker,
        goal_state=final_goal.state, initial_steering=float(terminal_steering),
        **_parking_terminal_kwargs(final_goal, scenario),
    )
    assessment = assess_directional_suffix(
        result, float(terminal_steering), direction, scenario, final_goal, config
    )
    if (
        assessment.valid
        and assessment.trajectory is not None
        and assessment.trajectory.states[0] != terminal_state
    ):
        assessment = DirectionalSuffixAssessment(
            False, "directional suffix did not preserve actual q*",
            assessment.minimum_clearance, None,
        )
    solve_diagnostic = (
        None
        if assessment.valid
        else _recovery_solve_diagnostic(result, assessment)
    )
    return RepairGoalCandidate(
        int(candidate_id), "directional_suffix_rejoin", None,
        projection.route_station,
        ArticulatedRejoinGoal(
            terminal_state, requested_direction=direction,
            terminal_steering=float(terminal_steering), require_terminal_steering=False,
        ),
        assessment.valid, f"actual-state original-route suffix: {assessment.reason}",
        assessment.minimum_clearance,
        assessment.trajectory if assessment.valid else None,
        solve_diagnostic,
    )


def screen_actual_state_frenet_recovery(
    terminal_state,
    terminal_steering,
    projection,
    scenario,
    final_goal,
    config,
    parameters,
    *,
    forward_planner=plan_forward_frenet_lattice,
    reverse_planner=plan_reverse_frenet_lattice,
):
    """Reject only a proven short-horizon Frenet prefix extinction."""

    distance = config.recovery_viability_distance
    if distance is None:
        return FrenetRecoveryViabilityResult(True, bypassed=True)
    direction = _direction(final_goal.requested_direction)
    suffix_horizon = float(projection.suffix_route[-1].station)
    full_parameters = _active_suffix_parameters(
        parameters, suffix_horizon, direction
    )
    # Near the terminal goal, the complete solve switches to its finer goal
    # layers. A no-goal prefix screen would then no longer be structurally
    # identical, so conservatively launch the complete solve directly.
    if (
        suffix_horizon
        <= float(distance) + float(full_parameters.goal_capture_distance) + 1.0e-12
    ):
        return FrenetRecoveryViabilityResult(True, bypassed=True)
    screen_parameters = replace(
        full_parameters,
        planning_horizon=float(distance),
        record_branch_diagnostics=False,
    )
    result = plan_fixed_direction_frenet(
        terminal_state,
        scenario.geometry,
        projection.suffix_route,
        direction=direction,
        forward_planner=forward_planner,
        reverse_planner=reverse_planner,
        parameters=screen_parameters,
        collision_checker=scenario.collision_checker,
        goal_state=None,
        initial_steering=float(terminal_steering),
    )
    diagnostics = getattr(result, "diagnostics", None)
    layers = tuple(getattr(diagnostics, "layers", ()))
    expected_stages = max(
        1, int(math.ceil(float(distance) / screen_parameters.layer_distance))
    )
    stages_reached = int(getattr(diagnostics, "furthest_layer", 0))
    structurally_extinct = bool(
        layers
        and int(getattr(layers[-1], "retained_count", 0)) == 0
        and stages_reached < expected_stages
    )
    if not structurally_extinct:
        return FrenetRecoveryViabilityResult(True)
    distance_reached = sum(
        float(layer.travel_distance)
        for layer in layers
        if int(getattr(layer, "retained_count", 0)) > 0
    )
    rejection_reasons = tuple(
        getattr(layers[-1], "rejection_reasons", ())
    ) or tuple(getattr(diagnostics, "rejection_reasons", ()))
    dominant_reason = (
        min(
            rejection_reasons,
            key=lambda item: (-int(item[1]), str(item[0])),
        )[0]
        if rejection_reasons
        else "structural_prefix_extinction"
    )
    category = _recovery_failure_category(dominant_reason)
    diagnostic = FrenetRecoverySolveDiagnostic(
        category,
        str(dominant_reason),
        stages_reached,
        float(distance_reached),
    )
    return FrenetRecoveryViabilityResult(False, diagnostic=diagnostic)


def _recovery_solve_diagnostic(result, assessment):
    """Summarize a failed solve without retaining its branch-level records."""

    diagnostics = getattr(result, "diagnostics", None)
    layers = tuple(getattr(diagnostics, "layers", ()))
    stages_reached = int(getattr(diagnostics, "furthest_layer", 0))
    if not layers:
        stages_reached = max(
            stages_reached,
            max(0, len(tuple(getattr(result, "selected_nodes", ()))) - 1),
        )
    distance_reached = sum(
        float(layer.travel_distance)
        for layer in layers
        if int(getattr(layer, "retained_count", 0)) > 0
    )
    if not layers:
        distance_reached = sum(
            float(value) for value in getattr(result, "travel_increments", ())
        )

    rejection_reasons = tuple(
        getattr(diagnostics, "rejection_reasons", ())
    )
    raw_reason = str(getattr(result, "failure_reason", "") or "").strip()
    dominant_reason = (
        min(
            rejection_reasons,
            key=lambda item: (-int(item[1]), str(item[0])),
        )[0]
        if rejection_reasons
        else raw_reason or str(assessment.reason)
    )
    if getattr(result, "states", ()) and not bool(
        getattr(result, "goal_reached", False)
    ):
        category = "candidate_exhaustion"
        reason = "goal_not_reached"
    elif getattr(result, "states", ()):
        category = _recovery_failure_category(str(assessment.reason))
        reason = _normalized_recovery_failure_reason(
            assessment.reason, category, from_branch=False
        )
    else:
        category_counts = {name: 0 for name in FRENET_RECOVERY_FAILURE_CATEGORIES}
        for rejection_reason, count in rejection_reasons:
            category_counts[_recovery_failure_category(rejection_reason)] += int(count)
        if any(category_counts.values()):
            category = min(
                FRENET_RECOVERY_FAILURE_CATEGORIES,
                key=lambda name: (
                    -category_counts[name],
                    FRENET_RECOVERY_FAILURE_CATEGORIES.index(name),
                ),
            )
        else:
            category = _recovery_failure_category(
                raw_reason or str(assessment.reason)
            )
        reason = _normalized_recovery_failure_reason(
            dominant_reason,
            category,
            from_branch=bool(rejection_reasons or raw_reason),
        )
    return FrenetRecoverySolveDiagnostic(
        category,
        reason,
        stages_reached,
        float(distance_reached),
    )


def _recovery_failure_category(reason):
    text = str(reason).lower()
    if any(token in text for token in ("collid", "occupied", "out-of-bounds")):
        return "collision"
    if "articulation" in text or "gamma" in text:
        return "articulation"
    if "steering" in text:
        return "steering"
    if any(
        token in text
        for token in (
            "envelope",
            "heading",
            "lateral",
            "station_regression",
            "station_progress",
            "reference_projection",
        )
    ):
        return "heading_envelope"
    if any(
        token in text
        for token in (
            "goal_not_reached",
            "candidate exhaustion",
            "terminal contract failed",
        )
    ):
        return "candidate_exhaustion"
    return "other"


def _normalized_recovery_failure_reason(reason, category, *, from_branch):
    text = str(reason).strip()
    if from_branch:
        return text or category
    lowered = text.lower()
    if "terminal contract failed" in lowered:
        return "terminal_contract_failed"
    if "clearance reserve failed" in lowered:
        return "clearance_reserve_failed"
    if "did not preserve actual q*" in lowered:
        return "actual_q_star_not_preserved"
    if "replay failed" in lowered:
        return "dense_replay_failed"
    return category


def assess_directional_suffix(
    result,
    initial_steering: float,
    direction: int,
    scenario,
    final_goal: ArticulatedRejoinGoal | ParkingGoalRegion,
    config: FullMissionRepairParameters,
) -> DirectionalSuffixAssessment:
    """Apply authoritative dense replay and the complete final-goal contract."""

    requested = _direction(direction)
    if not getattr(result, "states", ()):
        reason = getattr(result, "failure_reason", "") or "directional Frenet returned no states"
        return DirectionalSuffixAssessment(False, reason, None, None)

    suffix = trajectory_from_fixed_direction_result(
        result,
        requested,
        initial_steering=initial_steering,
        stage="directional suffix construction",
    )
    replay = validate_control_mission(
        suffix.states[0],
        suffix.steering,
        suffix.travel_increments,
        suffix.directions,
        scenario.geometry,
        scenario.collision_checker,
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
    if not replay.valid:
        reason = replay.conflict.reason if replay.conflict else "directional suffix replay failed"
        return DirectionalSuffixAssessment(False, reason, minimum_clearance, None)

    if isinstance(final_goal, ParkingGoalRegion):
        parking = final_goal.evaluate(
            replay.states[-1],
            steering=suffix.steering[-1] if suffix.steering else initial_steering,
            arrival_direction=requested,
            stopped=True,
            collision_checker=scenario.collision_checker,
        )
        if not parking.parking_region_reached:
            return DirectionalSuffixAssessment(
                False,
                "directional suffix complete parking contract failed: "
                + parking.rejection_reason,
                minimum_clearance,
                None,
            )
        errors = parking
        terminal_valid = True
    else:
        errors = final_goal_errors(
            replay.states[-1],
            final_goal.state,
            scenario.geometry,
            actual_direction=requested,
            requested_direction=final_goal.requested_direction,
            actual_steering=suffix.steering[-1] if suffix.steering else initial_steering,
            requested_steering=final_goal.terminal_steering,
        )
        terminal_valid = (
            errors.truck_position <= final_goal.position_tolerance + 1.0e-12
            and errors.trailer_position <= final_goal.position_tolerance + 1.0e-12
            and errors.truck_yaw <= final_goal.truck_yaw_tolerance + 1.0e-12
            and errors.trailer_yaw <= final_goal.trailer_yaw_tolerance + 1.0e-12
            and errors.direction == errors.requested_direction
            and (
                not final_goal.require_terminal_steering
                or abs(errors.steering - errors.requested_steering)
                <= final_goal.steering_tolerance + 1.0e-12
            )
        )
    if not terminal_valid:
        return DirectionalSuffixAssessment(
            False,
            "directional suffix complete terminal contract failed: "
            f"truck_pos={errors.truck_position:.3f}, "
            f"trailer_pos={errors.trailer_position:.3f}, "
            f"truck_yaw_deg={math.degrees(errors.truck_yaw):.3f}, "
            f"trailer_yaw_deg={math.degrees(errors.trailer_yaw):.3f}, "
            f"direction={errors.direction}",
            minimum_clearance,
            None,
        )
    if (
        minimum_clearance is not None
        and minimum_clearance
        < config.suffix_minimum_clearance_reserve - 1.0e-12
    ):
        return DirectionalSuffixAssessment(
            False, "directional suffix clearance reserve failed", minimum_clearance, None
        )
    if not bool(getattr(result, "goal_reached", False)):
        reason = getattr(result, "failure_reason", "") or "directional Frenet goal not reached"
        return DirectionalSuffixAssessment(False, reason, minimum_clearance, None)
    return DirectionalSuffixAssessment(
        True,
        "directional Frenet goal capture, dense replay, and clearance reserve valid",
        minimum_clearance,
        suffix,
    )


def probe_directional_suffixes(
    topology_route,
    candidate_indices,
    direction: int,
    scenario,
    final_goal,
    config,
    frenet_parameters,
    *,
    initial_steering: float = 0.0,
    forward_planner=plan_forward_frenet_lattice,
    reverse_planner=plan_reverse_frenet_lattice,
) -> tuple[tuple[DirectionalSuffixProbe, ...], DirectionalSuffixProbe | None]:
    """Return checked downstream suffix probes and the first valid one."""

    requested = _direction(direction)
    if final_goal.requested_direction != requested:
        raise ValueError("suffix direction must match the final-goal direction")
    if bool(final_goal.state.reverse) != (requested < 0):
        raise ValueError("final-goal state direction does not match its contract")
    route = tuple(topology_route)
    checked = []
    for candidate_id, route_index in enumerate(candidate_indices, start=1):
        suffix_route = directional_route_suffix(route, int(route_index), requested)
        state = aligned_route_state(suffix_route[0], scenario.geometry, requested)
        active_parameters = _active_suffix_parameters(
            frenet_parameters, float(suffix_route[-1].station), requested
        )
        result = plan_fixed_direction_frenet(
            state,
            scenario.geometry,
            suffix_route,
            direction=requested,
            forward_planner=forward_planner,
            reverse_planner=reverse_planner,
            parameters=active_parameters,
            collision_checker=scenario.collision_checker,
            goal_state=final_goal.state,
            initial_steering=float(initial_steering),
            **_parking_terminal_kwargs(final_goal, scenario),
        )
        assessment = assess_directional_suffix(
            result, initial_steering, requested, scenario, final_goal, config
        )
        probe = DirectionalSuffixProbe(
            candidate_id,
            int(route_index),
            float(route[int(route_index)].station),
            state,
            assessment,
        )
        checked.append(probe)
        if assessment.valid:
            return tuple(checked), probe
    return tuple(checked), None


def _candidate_route_indices(
    route, spacing: float, *, minimum_station: float | None = None
) -> tuple[int, ...]:
    """Return increasing downstream samples while retaining the last suffix."""

    points = tuple(route)
    if len(points) < 2:
        return ()
    selected = []
    last_station = -math.inf
    lower_bound = (
        float(points[0].station)
        if minimum_station is None
        else float(minimum_station)
    )
    for index in range(1, len(points) - 1):
        station = float(points[index].station)
        if station < lower_bound - 1.0e-12:
            continue
        if station - last_station >= spacing - 1.0e-12:
            selected.append(index)
            last_station = station
    final_index = len(points) - 2
    if (
        float(points[final_index].station) >= lower_bound - 1.0e-12
        and (not selected or selected[-1] != final_index)
    ):
        selected.append(final_index)
    return tuple(selected)


def select_directional_frenet_boundaries(
    nominal_result,
    nominal,
    scenario,
    final_goal,
    config: FullMissionRepairParameters,
    frenet_parameters,
    *,
    topology_route=None,
    prefix_gap_station=None,
    forward_planner=plan_forward_frenet_lattice,
    reverse_planner=plan_reverse_frenet_lattice,
    a_selector=None,
    probe_suffixes=True,
):
    """Return generic feasibility frontiers and margin-expanded A/B handoffs.

    The suffix frontier is found independently of the prefix: coarse probes
    bracket the first valid suffix and every route sample in that bracket is
    then checked.  A and B are moved into their respective validated Frenet
    regions by the configured margins.  This routine performs Frenet probes
    only and never constructs the OPEN-list planner.
    """

    direction = _direction(final_goal.requested_direction)
    if bool(final_goal.state.reverse) != (direction < 0):
        raise ValueError("final-goal state direction does not match its contract")
    route = tuple(topology_route or scenario.global_path)
    if not probe_suffixes:
        prefix_nodes = tuple(getattr(nominal_result, "selected_nodes", ()))
        prefix_frontier_station = max(
            (float(node.reference_station) for node in prefix_nodes),
            default=sum(float(value) for value in nominal.travel_increments),
        )
        gap_start = (
            prefix_frontier_station
            if prefix_gap_station is None
            else min(prefix_frontier_station, float(prefix_gap_station))
        )
        if a_selector is None:
            from .bidirectional import select_conservative_latest_a
            a_selector = select_conservative_latest_a
        prefix_direction = (
            int(nominal.directions[-1]) if nominal.directions
            else (-1 if nominal.states[0].reverse else 1)
        )
        a = a_selector(
            nominal_result, nominal, scenario, gap_start,
            replace(config, a_minimum_manoeuvring_reserve=config.repair_upstream_margin),
            requested_direction=prefix_direction,
        )
        return a, (), None, gap_start, float(route[-1].station)
    indices = _candidate_route_indices(
        route,
        config.directional_b_candidate_spacing,
    )
    coarse_checked, coarse_selected = probe_directional_suffixes(
        route,
        indices,
        direction,
        scenario,
        final_goal,
        config,
        frenet_parameters,
        forward_planner=forward_planner,
        reverse_planner=reverse_planner,
    )
    checked_probes = coarse_checked
    selected_probe = coarse_selected
    if coarse_selected is not None:
        previous_invalid_index = 0
        for probe in coarse_checked:
            if probe.route_index >= coarse_selected.route_index:
                break
            if not probe.assessment.valid:
                previous_invalid_index = probe.route_index
        lower = previous_invalid_index + 1
        upper = coarse_selected.route_index
        refined = []
        while lower < upper:
            middle = (lower + upper) // 2
            probes, probe = probe_directional_suffixes(
                route, (middle,), direction, scenario, final_goal, config,
                frenet_parameters, forward_planner=forward_planner,
                reverse_planner=reverse_planner,
            )
            refined.extend(probes)
            if probe is None:
                lower = middle + 1
            else:
                upper = middle
        final_probes, refined_selected = probe_directional_suffixes(
            route, (lower,), direction, scenario, final_goal, config,
            frenet_parameters, forward_planner=forward_planner,
            reverse_planner=reverse_planner,
        )
        refined.extend(final_probes)
        refined_checked = tuple(refined)
        combined = tuple(
            probe for probe in coarse_checked if probe.route_index <= previous_invalid_index
        ) + refined_checked
        checked_probes = tuple(
            next(probe for probe in combined if probe.route_index == route_index)
            for route_index in sorted({probe.route_index for probe in combined})
        )
        selected_probe = refined_selected

    checked = tuple(
        _goal_candidate_from_probe(probe, direction) for probe in checked_probes
    )
    selected = None
    if selected_probe is not None:
        stations = tuple(float(point.station) for point in route)
        target = selected_probe.route_station + config.repair_downstream_margin
        target_index = min(
            len(route) - 2,
            max(selected_probe.route_index, bisect.bisect_left(stations, target)),
        )
        margin_checked, margin_probe = probe_directional_suffixes(
            route,
            (target_index,),
            direction,
            scenario,
            final_goal,
            config,
            frenet_parameters,
            forward_planner=forward_planner,
            reverse_planner=reverse_planner,
        )
        existing = {probe.route_index for probe in checked_probes}
        checked_probes = checked_probes + tuple(
            probe for probe in margin_checked if probe.route_index not in existing
        )
        checked = tuple(
            _goal_candidate_from_probe(probe, direction)
            for probe in checked_probes
        )
        if margin_probe is not None:
            selected = next(
                candidate
                for candidate in checked
                if candidate.nominal_station == margin_probe.route_station
            )
        else:
            # The requested margin is clipped to the validated suffix region.
            # The raw frontier itself was authoritatively replayed above.
            selected = next(
                candidate
                for candidate in checked
                if candidate.nominal_station == selected_probe.route_station
            )
    suffix_rejoin_station = (
        float(selected_probe.route_station)
        if selected_probe is not None
        else float(route[-1].station)
    )
    prefix_nodes = tuple(getattr(nominal_result, "selected_nodes", ()))
    prefix_frontier_station = max(
        (float(node.reference_station) for node in prefix_nodes),
        default=(
            sum(float(value) for value in nominal.travel_increments)
            if nominal.travel_increments
            else suffix_rejoin_station
        ),
    )
    gap_start = (
        prefix_frontier_station
        if prefix_gap_station is None
        else min(prefix_frontier_station, float(prefix_gap_station))
    )
    if a_selector is None:
        from .bidirectional import select_conservative_latest_a

        a_selector = select_conservative_latest_a
    prefix_direction = (
        int(nominal.directions[-1])
        if nominal.directions
        else (-1 if nominal.states[0].reverse else 1)
    )
    a = a_selector(
        nominal_result,
        nominal,
        scenario,
        gap_start,
        replace(
            config,
            a_minimum_manoeuvring_reserve=config.repair_upstream_margin,
        ),
        requested_direction=prefix_direction,
    )
    gap_end = suffix_rejoin_station
    return a, checked, selected, gap_start, gap_end


def _goal_candidate_from_probe(probe, direction: int) -> RepairGoalCandidate:
    assessment = probe.assessment
    return RepairGoalCandidate(
        probe.candidate_id,
        "directional_suffix_rejoin",
        None,
        probe.route_station,
        ArticulatedRejoinGoal(
            probe.state,
            requested_direction=direction,
            terminal_steering=0.0,
            position_tolerance=0.75,
            truck_yaw_tolerance=math.radians(7.5),
            trailer_yaw_tolerance=math.radians(7.5),
            steering_tolerance=math.radians(10.0),
            require_terminal_steering=False,
        ),
        assessment.valid,
        assessment.reason,
        assessment.minimum_clearance,
        assessment.trajectory if assessment.valid else None,
    )


def _direct_directional_path(start_state, goal_state, geometry, direction: int):
    """Build a smooth reference preserving both trailer poses and body yaws."""

    from ..common import trailer_rear_axle_position

    requested = _direction(direction)
    x0, y0 = trailer_rear_axle_position(start_state, geometry)
    x3, y3 = trailer_rear_axle_position(goal_state, geometry)
    distance = math.hypot(x3 - x0, y3 - y0)
    if distance <= 1.0e-6:
        raise ValueError("directional suffix reseed requires a nonzero goal distance")
    offset = math.pi if requested < 0 else 0.0
    motion0 = wrap_to_pi(float(start_state.psi2) + offset)
    motion3 = wrap_to_pi(float(goal_state.psi2) + offset)
    handle = max(0.45 * distance, 0.25)
    x1 = x0 + handle * math.cos(motion0)
    y1 = y0 + handle * math.sin(motion0)
    x2 = x3 - handle * math.cos(motion3)
    y2 = y3 - handle * math.sin(motion3)
    count = max(12, math.ceil(distance / 0.15))
    samples = []
    for index in range(count + 1):
        t = index / count
        u = 1.0 - t
        x = u**3*x0 + 3*u*u*t*x1 + 3*u*t*t*x2 + t**3*x3
        y = u**3*y0 + 3*u*u*t*y1 + 3*u*t*t*y2 + t**3*y3
        dx = 3*u*u*(x1-x0) + 6*u*t*(x2-x1) + 3*t*t*(x3-x2)
        dy = 3*u*u*(y1-y0) + 6*u*t*(y2-y1) + 3*t*t*(y3-y2)
        samples.append((x, y, math.atan2(dy, dx)))
    stations = [0.0]
    for left, right in zip(samples[:-1], samples[1:]):
        stations.append(stations[-1] + math.hypot(right[0]-left[0], right[1]-left[1]))
    return tuple(
        GlobalPathPoint(
            x,
            y,
            wrap_to_pi(motion_yaw + offset),
            station,
            float(requested),
        )
        for (x, y, motion_yaw), station in zip(samples, stations)
    )


def _active_suffix_parameters(parameters, horizon: float, direction: int):
    """Preserve the proven reverse tuning; only bound a forward suffix horizon."""

    if _direction(direction) < 0:
        from .bidirectional import _active_reverse_parameters

        return _active_reverse_parameters(parameters, horizon)
    return replace(
        parameters,
        planning_horizon=float(horizon),
        record_branch_diagnostics=False,
    )


def reseed_directional_frenet_suffix(
    terminal_state,
    terminal_steering,
    scenario,
    final_goal,
    config: FullMissionRepairParameters,
    parameters,
    *,
    forward_planner=plan_forward_frenet_lattice,
    reverse_planner=plan_reverse_frenet_lattice,
    candidate_id=1,
    route_station=None,
):
    """Regenerate a goal-direction Frenet suffix from the actual local q*."""

    direction = _direction(final_goal.requested_direction)
    if bool(final_goal.state.reverse) != (direction < 0):
        raise ValueError("final-goal state direction does not match its contract")
    steering = float(terminal_steering)
    if bool(terminal_state.reverse) != (direction < 0):
        raise ValueError("directional suffix reseed terminal direction mismatch")
    if not math.isfinite(steering) or abs(steering) > config.maximum_steering + 1.0e-12:
        raise ValueError("directional suffix reseed steering is invalid")
    tail = _direct_directional_path(
        terminal_state, final_goal.state, scenario.geometry, direction
    )
    active = _active_suffix_parameters(parameters, float(tail[-1].station), direction)
    result = plan_fixed_direction_frenet(
        terminal_state,
        scenario.geometry,
        tail,
        direction=direction,
        forward_planner=forward_planner,
        reverse_planner=reverse_planner,
        parameters=active,
        collision_checker=scenario.collision_checker,
        goal_state=final_goal.state,
        initial_steering=steering,
        **_parking_terminal_kwargs(final_goal, scenario),
    )
    assessment = assess_directional_suffix(
        result, steering, direction, scenario, final_goal, config
    )
    return RepairGoalCandidate(
        int(candidate_id),
        "directional_suffix_rejoin",
        None,
        route_station,
        ArticulatedRejoinGoal(
            terminal_state,
            requested_direction=direction,
            terminal_steering=steering,
            position_tolerance=0.75,
            truck_yaw_tolerance=math.radians(7.5),
            trailer_yaw_tolerance=math.radians(7.5),
            steering_tolerance=math.radians(10.0),
            require_terminal_steering=False,
        ),
        assessment.valid,
        f"actual-terminal reseed: {assessment.reason}",
        assessment.minimum_clearance,
        assessment.trajectory if assessment.valid else None,
    )


__all__ = [
    "DirectionalSuffixAssessment",
    "DirectionalSuffixProbe",
    "aligned_route_state",
    "assess_directional_suffix",
    "directional_route_suffix",
    "directionalize_route",
    "DirectionalRecoveryProjection",
    "gate_actual_frenet_recovery",
    "plan_fixed_direction_frenet",
    "probe_directional_suffixes",
    "reseed_directional_frenet_suffix",
    "project_actual_state_to_route",
    "solve_actual_state_frenet_recovery",
    "screen_actual_state_frenet_recovery",
    "select_directional_frenet_boundaries",
    "trajectory_from_fixed_direction_result",
]
