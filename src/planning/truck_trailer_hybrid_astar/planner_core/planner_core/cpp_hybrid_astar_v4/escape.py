"""Goal-side escape planning and tail-latch connectors for V4.

The articulated model is geometrically reversible, so a collision-free escape
from the parked pose, reversed, is a parking manoeuvre into it. Native search
out of a bay (towards a staging pose in open space) is fast and reliable,
including bays that need in-bay shuffles, so V4 plans a few escapes before its
main search. Points on each escape's final forward leg become *latch points*:
exact entry states whose tail (the reversed escape into the bay) is validated
once against the real goal.

During the main search, a candidate behind a latch point is joined to it by a
small forward-only boundary-value problem (three forward sections arriving
exactly at the latch pose and steering). Forward trailer dynamics are stable
and the tail is fixed, so this is far better conditioned than solving the
reverse leg and the approach together.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

from planner_core.common import PlannerState, wrap_to_pi
from planner_core.cpp_hybrid_astar_v2.cascade import (
    ShootingDeadline,
    rollout,
    validate_controls,
)
from planner_core.cpp_hybrid_astar_v2.cascade_solver import _fixed_rollout
from planner_core.v4.mission import DirectedParkingGoalRegion

from .fast_solver import averaged_curvature_rollout, batch_body_clearances, steering_schedule


@dataclass(frozen=True)
class LatchPoint:
    latch_id: int
    escape_id: int
    polarity: int
    state: PlannerState            # rig at rest here; the tail reverses away
    steering: float                # applied steering at the start of the tail
    tail_controls: tuple[tuple[float, float], ...]  # applied, validated into the goal
    tail_length_m: float


@dataclass(frozen=True)
class EscapeRecord:
    escape_id: int
    polarity: int
    target: tuple[float, float, float]
    success: bool
    message: str
    seconds: float
    length_m: float
    latch_points: int


def _aligned(x, y, yaw, reverse=False) -> PlannerState:
    return PlannerState(x, y, yaw, yaw, reverse)


def _rate_limited_reverse(dense, rate):
    """Reverse dense held controls, following the retrace with a rate limit."""
    exact = [(-distance, steering) for distance, steering in reversed(dense)]
    if not exact:
        return (), 0.0
    initial = dense[-1][1]
    current, output = initial, []
    for distance, target in exact:
        change = rate * abs(distance)
        current += max(-change, min(change, target - current))
        output.append((distance, current))
    return tuple(output), initial


def escape_targets(guidance, library, gate) -> list[tuple[float, float, float, int]]:
    """Up to ``gate.escape_targets`` staging poses: the cheapest guidance pose
    per 45 deg heading bin (and facing), cheapest bins first."""

    polarity_by_exit = {
        item.exit_id: item.polarity for items in library.exits.values() for item in items
    }
    best: dict[tuple[int, int], object] = {}
    for pose in guidance:
        polarity = polarity_by_exit.get(pose.exit_id, 1)
        key = (int(round(math.remainder(pose.yaw, 2.0 * math.pi) / (math.pi / 4.0))) % 8, polarity)
        if key not in best or pose.cost_to_goal_m < best[key].cost_to_goal_m:
            best[key] = pose
    ranked = sorted(best.items(), key=lambda item: item[1].cost_to_goal_m)
    return [(pose.x, pose.y, pose.yaw, key[1]) for key, pose in ranked[: gate.escape_targets]]


def plan_escapes(native, goal, geometry, checker, config, library, targets, *, first_motion,
                 traversal_cost=None, deadline=None):
    """Plan escapes to ``targets``; return (latch points, escape records)."""

    gate = config.entry_gate
    rate = config.steering_dynamics.maximum_steering_change_per_metre
    latches: list[LatchPoint] = []
    records: list[EscapeRecord] = []
    begun_all = time.perf_counter()
    for escape_id, (x, y, yaw, polarity) in enumerate(targets):
        remaining = gate.escape_total_seconds - (time.perf_counter() - begun_all)
        if deadline is not None:
            remaining = min(remaining, deadline - time.perf_counter())
        if remaining <= 0.2:
            break
        band = _escape_band(x, y, yaw, geometry, checker, gate)
        if band is None:
            continue
        target_goal, lane = band
        parked = library.parked[polarity]
        limit = min(gate.escape_seconds, remaining)
        native_config = replace(
            config,
            terminal=replace(config.terminal, final_direction=1),
            fallback=replace(
                config.fallback,
                budgets=replace(config.fallback.budgets, wall_time_seconds=limit),
            ),
        )
        options = dict(
            first_motion_direction=first_motion,
            guidance_poses=lane,
            guidance_yaw_weight_m=gate.guidance_yaw_weight_m,
            guidance_heuristic_weight=gate.guidance_heuristic_weight,
        )
        if traversal_cost is not None and gate.empty_spot_cost_per_metre > 0.0:
            options["traversal_cost"] = traversal_cost
        if gate.clearance_gap_m > 0.0 and gate.clearance_gap_weight > 0.0:
            options.update(clearance_gap_m=gate.clearance_gap_m, clearance_gap_weight=gate.clearance_gap_weight)
        begun = time.perf_counter()
        request = SimpleNamespace(start=replace(parked, reverse=False), geometry=geometry, collision_checker=checker)
        try:
            plan = native.plan(request, target_goal, native_config, 0.0, **options)
        except (RuntimeError, ValueError) as error:
            records.append(EscapeRecord(escape_id, polarity, (x, y, yaw), False, str(error), time.perf_counter() - begun, 0.0, 0))
            continue
        seconds = time.perf_counter() - begun
        if not (plan.success and plan.controls):
            records.append(EscapeRecord(escape_id, polarity, (x, y, yaw), False, plan.message, seconds, 0.0, 0))
            continue
        # Work at native control resolution: reversing each native control
        # with its own held steering retraces the escape exactly, and the
        # steering-rate audit of the reversed sequence only differs where
        # native interval lengths change (densifying first turned every native
        # ramp step into a rate-limit violation once reversed).
        controls = tuple((float(d), float(s)) for d, s in plan.controls)
        resolution = max(abs(d) for d, _ in controls)
        states = rollout(parked, controls, geometry, resolution + 1.0e-9)
        found = _latch_points(
            escape_id, polarity, controls, states, goal, geometry, checker, config, rate, len(latches)
        )
        latches.extend(found)
        records.append(EscapeRecord(
            escape_id, polarity, (x, y, yaw), True, "", seconds,
            float(sum(abs(d) for d, _ in controls)), len(found),
        ))
    return latches, records


def _escape_band(x, y, yaw, geometry, checker, gate):
    """Band goal along the staging heading plus zero-cost lane guidance."""

    unit = geometry.trailer_wheelbase
    cosine, sine = math.cos(yaw), math.sin(yaw)
    behind = gate.escape_band_behind_wheelbases * unit
    ahead = gate.escape_band_ahead_wheelbases * unit
    nominal = None
    while ahead >= -behind:
        candidate = _aligned(x + ahead * cosine, y + ahead * sine, yaw)
        if not checker.state_invalid_reason(candidate, geometry):
            nominal = candidate
            break
        ahead -= 1.0
    if nominal is None:
        return None
    goal = DirectedParkingGoalRegion(
        nominal, geometry, 1,
        front_margin=gate.escape_target_longitudinal_m,
        rear_margin=ahead + behind,
        left_margin=gate.escape_target_lateral_m,
        right_margin=gate.escape_target_lateral_m,
        maximum_abs_articulation=math.radians(gate.escape_target_alignment_deg),
        maximum_abs_trailer_yaw_error=math.radians(gate.escape_target_alignment_deg),
        parking_orientation_policy="nominal_polarity",
    )
    lane = []
    distance = -behind
    while distance <= ahead + 1.0e-9:
        pose = _aligned(x + distance * cosine, y + distance * sine, yaw)
        if not checker.state_invalid_reason(pose, geometry):
            lane.append((pose.x1, pose.y1, yaw, 0.0))
        distance += gate.escape_guidance_spacing_m
    return goal, tuple(lane) or ((nominal.x1, nominal.y1, yaw, 0.0),)


def _latch_points(escape_id, polarity, dense, states, goal, geometry, checker, config, rate, first_id):
    """Validated latch points on the escape's final forward leg."""

    gate = config.entry_gate
    count = len(dense)
    if count == 0 or dense[-1][0] <= 0.0 or len(states) != count + 1:
        return []
    begin = count - 1
    while begin > 0 and dense[begin - 1][0] > 0.0:
        begin -= 1
    step = sum(abs(d) for d, _ in dense[begin:]) / max(1, count - begin)
    spacing = max(1, int(round(gate.latch_spacing_m / step)))
    minimum = max(1, int(round(gate.latch_minimum_leg_m / step)))
    indices = list(range(count, begin + minimum - 1, -spacing))[: gate.latch_points_per_escape]
    latches = []
    for index in indices:
        tail, initial = _rate_limited_reverse(dense[:index], rate)
        if not tail:
            continue
        start = replace(states[index], reverse=True)
        validation = validate_controls(
            start, goal, tail, geometry, checker, config,
            initial_steering=initial, controls_are_applied=True,
        )
        if not validation.valid:
            continue
        terminal = goal.evaluate(
            validation.states[-1], steering=tail[-1][1],
            arrival_direction=validation.final_direction, stopped=True,
            collision_checker=checker,
        )
        if not terminal.parking_region_reached:
            continue
        latches.append(LatchPoint(
            first_id + len(latches), escape_id, polarity, replace(states[index], reverse=False),
            initial, tail, float(sum(abs(d) for d, _ in tail)),
        ))
    return latches


def latch_matches(state, latches, geometry, gate):
    """Latch points the candidate is behind, on their line, best first."""
    unit = geometry.trailer_wheelbase
    scored = []
    for latch in latches:
        target = latch.state
        dx, dy = state.x1 - target.x1, state.y1 - target.y1
        cosine, sine = math.cos(target.psi1), math.sin(target.psi1)
        along = cosine * dx + sine * dy
        lateral = -sine * dx + cosine * dy
        yaw = wrap_to_pi(state.psi1 - target.psi1)
        if not (-gate.latch_maximum_behind_wheelbases * unit <= along <= -gate.latch_minimum_behind_wheelbases * unit):
            continue
        if abs(lateral) > gate.latch_lateral_m + gate.latch_lateral_per_along * abs(along):
            continue
        if abs(yaw) > math.radians(gate.latch_yaw_deg) or abs(state.gamma) > math.radians(gate.latch_articulation_deg):
            continue
        scored.append(((lateral / 3.0) ** 2 + (yaw / 0.3) ** 2, latch))
    scored.sort(key=lambda item: item[0])
    return [latch for _, latch in scored]


def solve_latch(state, latch, goal, geometry, checker, config, deadline, *, initial_steering):
    """Join ``state`` to ``latch`` with three forward sections; return
    (suffix controls, diagnostics) with suffix None on failure."""

    gate = config.entry_gate
    shooting = config.shooting
    rate = config.steering_dynamics.maximum_steering_change_per_metre
    fine = config.validation_step_m
    samples = shooting.samples_per_segment
    maximum_steering = config.fallback.maximum_steering_rad
    cap = gate.maximum_section_wheelbases * geometry.trailer_wheelbase
    lower = np.array([shooting.minimum_segment_length_m] * 3 + [-maximum_steering] * 3)
    upper = np.array([cap] * 3 + [maximum_steering] * 3)
    target = latch.state
    soft_limit = config.fallback.maximum_articulation_rad - shooting.articulation_soft_margin_rad
    evaluations = 0

    def residual(z):
        nonlocal evaluations
        if time.perf_counter() >= deadline:
            raise ShootingDeadline
        evaluations += 1
        controls = tuple((float(z[i]), float(z[3 + i])) for i in range(3))
        schedule, final_steering = steering_schedule(
            controls, samples, initial_steering=initial_steering,
            maximum_steering_change_per_metre=rate, maximum_integration_step_m=fine,
        )
        sampled = averaged_curvature_rollout(state, schedule, geometry, gate.residual_integration_step_m)
        end = sampled[-1]
        seam = np.array([
            shooting.position_residual_scale * (end[0] - target.x1),
            shooting.position_residual_scale * (end[1] - target.y1),
            shooting.yaw_residual_scale * math.atan2(math.sin(end[2] - target.psi1), math.cos(end[2] - target.psi1)),
            shooting.yaw_residual_scale * math.atan2(math.sin(end[3] - target.psi2), math.cos(end[3] - target.psi2)),
            shooting.steering_residual_scale * (final_steering - latch.steering),
        ])
        clearance = shooting.clearance_residual_scale * np.maximum(
            0.0, shooting.desired_clearance_m - batch_body_clearances(sampled[1:], geometry, checker)
        )
        gamma = np.arctan2(np.sin(sampled[1:, 2] - sampled[1:, 3]), np.cos(sampled[1:, 2] - sampled[1:, 3]))
        articulation = shooting.articulation_residual_scale * np.maximum(0.0, np.abs(gamma) - soft_limit)
        return np.concatenate((seam, clearance.ravel(), articulation))

    distance = max(math.hypot(target.x1 - state.x1, target.y1 - state.y1), 0.5)
    turn = wrap_to_pi(target.psi1 - state.psi1)
    steer = math.atan(turn * geometry.truck_wheelbase / distance)
    seeds = [
        np.array([distance / 3.0] * 3 + [steer] * 3),
        np.array([distance / 3.0] * 3 + [steer, -0.5 * steer, latch.steering]),
        np.array([distance / 3.0] * 3 + [0.5 * steer, steer, latch.steering]),
    ]
    diagnostics = []
    for seed in seeds:
        try:
            solved = least_squares(
                residual, np.clip(seed, lower + 1.0e-6, upper - 1.0e-6), bounds=(lower, upper),
                method="trf", jac="2-point", diff_step=shooting.relative_difference_step,
                max_nfev=shooting.maximum_function_evaluations, ftol=shooting.function_tolerance,
                xtol=1.0e-8, gtol=1.0e-8,
            )
        except ShootingDeadline:
            diagnostics.append("deadline_exceeded")
            return None, diagnostics, evaluations
        seam = float(np.max(np.abs(solved.fun[:5])))
        if seam > gate.latch_seam_tolerance:
            diagnostics.append(f"seam_not_converged:{seam:.3g}")
            continue
        targets = tuple((float(solved.x[i]), float(solved.x[3 + i])) for i in range(3))
        _, prefix, _ = _fixed_rollout(
            state, targets, geometry, samples, initial_steering=initial_steering,
            maximum_steering_change_per_metre=rate, maximum_integration_step_m=fine,
        )
        suffix = tuple(prefix) + tuple(latch.tail_controls)
        validation = validate_controls(
            state, goal, suffix, geometry, checker, config,
            initial_steering=initial_steering, controls_are_applied=True,
        )
        if not validation.valid:
            diagnostics.append(validation.reason)
            continue
        terminal = goal.evaluate(
            validation.states[-1], steering=suffix[-1][1],
            arrival_direction=validation.final_direction, stopped=True,
            collision_checker=checker,
        )
        if not terminal.parking_region_reached:
            diagnostics.append("terminal_miss:" + ",".join(terminal.rejection_reasons))
            continue
        diagnostics.append("ok")
        return suffix, diagnostics, evaluations
    return None, diagnostics, evaluations


__all__ = [
    "EscapeRecord", "LatchPoint", "escape_targets", "latch_matches", "plan_escapes", "solve_latch",
]
