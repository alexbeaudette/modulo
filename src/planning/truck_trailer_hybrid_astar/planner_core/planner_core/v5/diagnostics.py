"""JSON-ready V5 mission report: which stage solved what, and why.

Angles are reported in degrees for people; states keep radians alongside
degree fields so reports can be replayed.
"""

from __future__ import annotations

import math

from planner_core.common import trailer_rear_axle_position


def _state(state, geometry, steering=None, direction=None) -> dict | None:
    if state is None:
        return None
    x2, y2 = trailer_rear_axle_position(state, geometry)
    payload = {
        "x1": state.x1, "y1": state.y1, "psi1": state.psi1, "psi2": state.psi2, "reverse": state.reverse,
        "x2": x2, "y2": y2,
        "psi1_deg": math.degrees(state.psi1), "psi2_deg": math.degrees(state.psi2),
        "articulation_deg": math.degrees(state.gamma),
    }
    if steering is not None:
        payload["steering_deg"] = math.degrees(steering)
    if direction is not None:
        payload["direction"] = int(direction)
    return payload


def _stage_lengths(stitched) -> dict:
    lengths: dict[str, float] = {}
    if stitched is None:
        return lengths
    for label, distance in zip(stitched.interval_labels, stitched.trajectory.travel_increments):
        lengths[label] = lengths.get(label, 0.0) + distance
    return lengths


def mission_metrics(result, geometry) -> dict:
    stitched = result.stitched
    final = result.final_replay
    timed = result.timed_reference
    if stitched is None:
        return {"available": False}
    trajectory = stitched.trajectory
    steering_rate = None
    maximum_speed = maximum_acceleration = None
    if timed is not None:
        summary = timed.summary()
        steering_rate = summary["maximum_abs_steering_rate_degps"]
        maximum_speed = summary["maximum_speed_mps"]
        maximum_acceleration = max(summary["maximum_acceleration_mps2"], summary["maximum_deceleration_mps2"])
    switches = 0
    previous = stitched.start_direction
    for direction in trajectory.directions:
        if direction != previous:
            switches += 1
            previous = direction
    trailer = [trailer_rear_axle_position(state, geometry) for state in trajectory.states]
    trailer_length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(trailer, trailer[1:]))
    return {
        "available": True,
        "accepted": bool(result.success),
        "truck_path_length_m": float(sum(trajectory.travel_increments)),
        "trailer_path_length_m": trailer_length,
        "stage_lengths_m": _stage_lengths(stitched),
        "direction_changes": switches,
        "maximum_articulation_deg": math.degrees(max(abs(state.gamma) for state in trajectory.states)),
        "minimum_clearance_m": None if final is None else final.minimum_clearance,
        "maximum_steering_deg": math.degrees(max(
            (abs(value) for value in (trajectory.initial_steering, *trajectory.steering)), default=0.0
        )),
        "maximum_steering_rate_degps": steering_rate,
        "maximum_speed_mps": maximum_speed,
        "maximum_acceleration_mps2": maximum_acceleration,
        "duration_s": None if timed is None else timed.duration,
        "stationary_steering_intervals": sum(1 for value in trajectory.travel_increments if value == 0.0),
        "boundaries": [boundary.to_dict() for boundary in stitched.boundaries],
    }


def mission_report(result, geometry) -> dict:
    lane = result.lane
    region = result.approach_region
    parking = result.parking_start
    parallel = result.parallel
    report = {
        "planner_version": result.planner_version,
        "success": result.success,
        "failure_reason": result.failure_reason,
        "solved_by": result.solved_by,
        "runtime_seconds": result.runtime_seconds,
        "stage_seconds": dict(result.stage_seconds),
        "random_seed": result.random_seed,
        "lane_failure_policy_applied": result.lane_failure_policy_applied,
        "transit": None if result.transit is None else {
            "blocked_parking_spaces": len(result.transit.blocked_space_ids),
            "exempt_parking_spaces": list(result.transit.exempt_space_ids),
            "build_seconds": result.transit.build_seconds,
        },
        "parking_map": None if result.parking_map is None else {
            "blocked_parking_spaces": len(result.parking_map.blocked_space_ids),
            "exempt_parking_spaces": list(result.parking_map.exempt_space_ids),
        },
        "approach_region": None if region is None else {
            **region.summary(),
            "setups": [
                {"setup_id": setup.setup_id, "template": setup.exit.template,
                 "exit_lengths_m": list(setup.exit.lengths),
                 "exit_steering_deg": [math.degrees(value) for value in setup.exit.steering],
                 "state": _state(setup.state, geometry)}
                for setup in region.setups
            ],
        },
        "lane": None if lane is None else {
            "success": lane.success,
            "failure_reason": lane.failure_reason,
            "expansions": lane.expansions,
            "generated": lane.generated,
            "runtime_seconds": lane.search_seconds,
            "route_field_seconds": lane.route_field_seconds,
            "already_in_region": lane.already_in_region,
            "primary_setup_id": lane.primary_setup_id,
            "route_points": len(lane.route),
            "length_m": None if lane.trajectory is None else float(sum(lane.trajectory.travel_increments)),
            "refined": lane.search_trajectory is not None,
            "handoff_match": None if lane.match is None else {
                "setup_id": lane.match.setup_id,
                "longitudinal_error_m": lane.match.longitudinal_error,
                "lateral_error_m": lane.match.lateral_error,
                "trailer_yaw_error_deg": math.degrees(lane.match.trailer_yaw_error),
                "articulation_deg": math.degrees(lane.match.articulation),
                "score": lane.match.score,
            },
            "closest_state": _state(lane.closest_state, geometry),
            "closest_score": lane.closest_score,
        },
        "lane_refinement": None if result.lane_refinement is None else result.lane_refinement.to_dict(),
        "parking_start": None if parking is None else {
            "source": parking.source,
            "state": _state(parking.state, geometry, parking.steering, parking.direction),
            "distance_since_switch_m": parking.distance_since_switch,
        },
        "parallel_v4": None if parallel is None else {
            "success": parallel.success,
            "stage": parallel.stage,
            "failure_reason": parallel.failure_reason,
            "runtime_seconds": parallel.runtime_seconds,
            "path_length_m": parallel.path_length_m,
            "search_counters": dict(parallel.search_counters),
            "connector_attempts": len(parallel.connector_attempts),
        },
        # Start recovery (stages.start_recovery).
        "start_recovery": None if getattr(result, "start_recovery", None) is None else {
            "success": result.start_recovery.success,
            "failure_reason": result.start_recovery.failure_reason,
            "tier": result.start_recovery.tier,
            "tiers_tried": list(result.start_recovery.tiers_tried),
            "expansions": result.start_recovery.expansions,
            "seconds": result.start_recovery.seconds,
            "length_m": None if result.start_recovery.trajectory is None
            else float(sum(result.start_recovery.trajectory.travel_increments)),
            "used_in_mission": "start_recovery" in tuple(getattr(result, "interval_labels", ())),
        },
        # Failed staged attempt after the coupled policy (stages.parallel_policy).
        "parallel_staged_attempt": None if getattr(result, "parallel_staged", None) is None else {
            "success": result.parallel_staged.success,
            "failure_reason": result.parallel_staged.failure_reason,
            "solved_by": result.parallel_staged.solved_by,
            "runtime_seconds": result.parallel_staged.runtime_seconds,
            "stage_seconds": dict(result.parallel_staged.stage_seconds),
        },
        "direct": None if result.direct is None else {
            **result.direct.summary(),
            "attempts": [
                {"family": a.family, "source": a.source, "seed_id": a.seed_id, "evaluations": a.evaluations,
                 "seconds": a.seconds, "cost": a.cost if math.isfinite(a.cost) else None,
                 "seam_position_error_m": a.seam_position_error if math.isfinite(a.seam_position_error) else None,
                 "seam_yaw_error_deg": math.degrees(a.seam_yaw_error) if math.isfinite(a.seam_yaw_error) else None,
                 "accepted": a.accepted, "rejection": a.rejection}
                for a in result.direct.attempts
            ],
            "accepted_parameters": None if result.direct.accepted is None else list(
                result.direct.accepted.manoeuvre.parameters
            ),
        },
        "fallback_required": result.fallback is not None,
        "fallback": None if result.fallback is None else {
            "success": result.fallback.success,
            "failure_reason": result.fallback.failure_reason,
            "expansions": result.fallback.expansions,
            "generated": result.fallback.generated,
            "runtime_seconds": result.fallback.runtime_seconds,
            "termination_kind": result.fallback.termination_kind,
            "straightshot_attempts": result.fallback.straightshot_attempts,
            "straightshot_successes": result.fallback.straightshot_successes,
            "analytic_shots_attempted": result.fallback.analytic_shots_attempted,
            "analytic_direct_goal_shots": result.fallback.analytic_direct_goal_shots,
            "restart_attempted": result.fallback.restart_attempted,
            "restart_success": result.fallback.restart_success,
        },
        "parking_refinement": None if result.parking_refinement is None else result.parking_refinement.to_dict(),
        "mission": mission_metrics(result, geometry),
        "final_replay": None if result.final_replay is None else result.final_replay.to_dict(),
        "timing": None if result.timed_reference is None else result.timed_reference.summary(),
    }
    return report


__all__ = ["mission_metrics", "mission_report"]
