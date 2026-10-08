"""Fast meet-in-the-middle manoeuvre solver for V4.

Same parameterisation, bounds, reconstruction and authoritative validation as
``cpp_hybrid_astar_v2.cascade_solver.optimize_maneuver``; only the residual is
cheaper:

* the steering schedule is the exact rate-limited ``_fixed_rollout`` schedule
  at ``config.validation_step_m``, but it is integrated with coarse RK4 steps
  of averaged curvature. Truck heading is linear in curvature, so it stays
  exact; position and trailer yaw keep millimetre-level error. This matters
  because the reversed goal-out leg is replayed open loop, and trailer
  articulation is unstable in reverse, amplifying any seam mismatch.
* body clearances for every sampled state are looked up in one vectorised
  bilinear interpolation of the same signed clearance field.

A solution is accepted only when its validation-step replay is valid and ends
in the report terminal tolerances and the authoritative parking goal.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares

from planner_core.cpp_hybrid_astar_v2.cascade import (
    SeedAttemptDiagnostic,
    ShootingAttempt,
    ShootingDeadline,
    _parked_seed_state,
    maneuver_bounds,
    reverse_goal_out_controls,
    validate_controls,
)
from planner_core.cpp_hybrid_astar_v2.cascade_solver import _fixed_rollout

from .variants import V4_MANEUVER_VARIANTS


def _section_steering(current, target, length, count, first_rate_distance, rate):
    """Exact rate-limited steering values for ``count`` equal steps.

    Bit-for-bit the ``_fixed_rollout`` recurrence ``current += clamp(target -
    current, +-rate * distance)``: while the target is out of reach every step
    adds the full change, which ``np.cumsum`` reproduces with the same
    sequential additions; the few steps from the one that reaches the target
    are replayed with the scalar recurrence.
    """

    increments = np.full(count, rate * length)
    increments[0] = rate * first_rate_distance
    gap = target - current
    sign = 1.0 if gap > 0.0 else -1.0
    ramp = np.cumsum(np.concatenate(((current,), sign * increments)))
    # previous[k] is the value before step k; the ramp holds while the target
    # stays beyond that step's change.
    beyond = sign * (target - ramp[:-1]) > increments
    reached = count if bool(beyond.all()) else int(np.argmin(beyond))
    values = np.empty(count)
    values[:reached] = ramp[1:reached + 1]
    value = float(ramp[reached])
    for index in range(reached, count):
        change = float(increments[index])
        updated = value + max(-change, min(change, target - value))
        values[index] = updated
        if updated == value:
            values[index:] = value
            break
        value = updated
    return values


def steering_schedule(
    controls,
    count,
    *,
    initial_steering,
    maximum_steering_change_per_metre,
    maximum_integration_step_m,
    reversible_steering_rate=False,
):
    """Return the exact ``_fixed_rollout`` steering schedule per outer sample.

    Each outer sample is ``(integration_step, steering_values)``; the final
    applied steering is returned alongside.
    """

    outer = []
    current = float(initial_steering)
    previous_length = None
    rate = maximum_steering_change_per_metre
    for distance, target in controls:
        outer_step = distance / count
        substeps = max(1, math.ceil(abs(outer_step) / maximum_integration_step_m))
        step = outer_step / substeps
        length = abs(step)
        first = length
        if reversible_steering_rate and previous_length is not None:
            first = min(length, previous_length)
        values = _section_steering(current, float(target), length, count * substeps, first, rate)
        current = float(values[-1])
        previous_length = length
        for index in range(count):
            outer.append((step, values[index * substeps:(index + 1) * substeps]))
    return outer, current


def _rk4(x, y, psi1, psi2, curvature, distance, hitch, trailer_wheelbase):
    def derivative(p1, p2):
        gamma = p1 - p2
        return (
            math.cos(p1),
            math.sin(p1),
            (math.sin(gamma) + hitch * curvature * math.cos(gamma)) / trailer_wheelbase,
        )

    a1, b1, d1 = derivative(psi1, psi2)
    h = 0.5 * distance
    a2, b2, d2 = derivative(psi1 + h * curvature, psi2 + h * d1)
    a3, b3, d3 = derivative(psi1 + h * curvature, psi2 + h * d2)
    a4, b4, d4 = derivative(psi1 + distance * curvature, psi2 + distance * d3)
    sixth = distance / 6.0
    return (
        x + sixth * (a1 + 2.0 * a2 + 2.0 * a3 + a4),
        y + sixth * (b1 + 2.0 * b2 + 2.0 * b3 + b4),
        psi1 + distance * curvature,
        psi2 + sixth * (d1 + 2.0 * d2 + 2.0 * d3 + d4),
    )


def averaged_curvature_rollout(start, schedule, geometry, coarse_step_m):
    """Integrate a steering schedule; return (x, y, psi1, psi2) per outer sample.

    Each outer sample is split into chunks of about ``coarse_step_m``; a chunk
    is one RK4 step with the chunk's mean curvature. Curvatures are computed
    in one vectorised pass; the RK4 recurrence is inlined.
    """

    wheelbase = geometry.truck_wheelbase
    hitch, trailer = geometry.hitch_offset, geometry.trailer_wheelbase
    starts, sizes, steps, ends = [], [], [], []
    offset = 0
    for step, values in schedule:
        total = len(values)
        chunk = max(1, int(round(coarse_step_m / max(abs(step), 1.0e-12))))
        for index in range(0, total, chunk):
            starts.append(offset + index)
            sizes.append(min(chunk, total - index))
            steps.append(step)
        offset += total
        ends.append(len(starts))
    x, y, psi1, psi2 = start.x1, start.y1, start.psi1, start.psi2
    states = np.empty((len(schedule) + 1, 4))
    states[0] = (x, y, psi1, psi2)
    if not starts:
        return states
    tangent = np.tan(np.concatenate([values for _, values in schedule]))
    size_array = np.asarray(sizes, dtype=float)
    curvatures = (np.add.reduceat(tangent, starts) / (size_array * wheelbase)).tolist()
    distances = (np.asarray(steps) * size_array).tolist()
    cos, sin = math.cos, math.sin
    row = 1
    boundary = ends[0]
    for index, (curvature, distance) in enumerate(zip(curvatures, distances)):
        h = 0.5 * distance
        coupling = hitch * curvature
        mid = psi1 + h * curvature
        gamma = psi1 - psi2
        d1 = (sin(gamma) + coupling * cos(gamma)) / trailer
        c1, s1 = cos(psi1), sin(psi1)
        cm, sm = cos(mid), sin(mid)
        gamma = mid - (psi2 + h * d1)
        d2 = (sin(gamma) + coupling * cos(gamma)) / trailer
        gamma = mid - (psi2 + h * d2)
        d3 = (sin(gamma) + coupling * cos(gamma)) / trailer
        end = psi1 + distance * curvature
        gamma = end - (psi2 + distance * d3)
        d4 = (sin(gamma) + coupling * cos(gamma)) / trailer
        sixth = distance / 6.0
        x += sixth * (c1 + 4.0 * cm + cos(end))
        y += sixth * (s1 + 4.0 * sm + sin(end))
        psi1 = end
        psi2 += sixth * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
        if index + 1 == boundary:
            states[row] = (x, y, psi1, psi2)
            row += 1
            if row <= len(schedule):
                boundary = ends[row - 1]
    return states


def signed_clearance_field(collision_checker):
    """Signed Euclidean clearance field shared with the V2 16-point sampler."""

    field = getattr(collision_checker, "_v2_signed_clearance_array", None)
    if field is None:
        grid = collision_checker.grid
        occupied = collision_checker.occupied_array
        field = distance_transform_edt(
            ~occupied, sampling=grid.resolution
        ) - distance_transform_edt(occupied, sampling=grid.resolution)
        field = np.asarray(field, dtype=float)
        collision_checker._v2_signed_clearance_array = field
    return field


def _rectangle_points(origin_x, origin_y, yaw, front, rear, width):
    """Corners then edge midpoints, matching the V2 sampler ordering."""
    half = 0.5 * width
    local = np.array(
        [(front, half), (front, -half), (-rear, -half), (-rear, half)], dtype=float
    )
    local = np.concatenate((local, 0.5 * (local + np.roll(local, -1, axis=0))))
    cosine, sine = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    world_x = origin_x[:, None] + local[:, 0] * cosine - local[:, 1] * sine
    world_y = origin_y[:, None] + local[:, 0] * sine + local[:, 1] * cosine
    return world_x, world_y


def batch_body_clearances(states, geometry, collision_checker):
    """Vectorised equivalent of ``sampled_body_clearances`` for many states.

    ``states`` has rows ``(x1, y1, psi1, psi2)``; returns ``(len(states), 16)``.
    """

    states = np.asarray(states, dtype=float).reshape(-1, 4)
    margin = geometry.collision_margin
    x1, y1, psi1, psi2 = states.T
    hitch_x = x1 + geometry.hitch_offset * np.cos(psi1)
    hitch_y = y1 + geometry.hitch_offset * np.sin(psi1)
    x2 = hitch_x - geometry.trailer_wheelbase * np.cos(psi2)
    y2 = hitch_y - geometry.trailer_wheelbase * np.sin(psi2)
    truck_x, truck_y = _rectangle_points(
        x1, y1, psi1,
        geometry.truck_wheelbase + geometry.truck_front_overhang + margin,
        geometry.truck_rear_overhang + margin,
        geometry.truck_width + 2.0 * margin,
    )
    trailer_x, trailer_y = _rectangle_points(
        x2, y2, psi2,
        geometry.trailer_wheelbase + geometry.trailer_front_overhang + margin,
        geometry.trailer_rear_overhang + margin,
        geometry.trailer_width + 2.0 * margin,
    )
    world_x = np.concatenate((truck_x, trailer_x), axis=1)
    world_y = np.concatenate((truck_y, trailer_y), axis=1)
    grid = collision_checker.grid
    field = signed_clearance_field(collision_checker)
    cosine, sine = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
    dx, dy = world_x - grid.origin_x, world_y - grid.origin_y
    gx = (cosine * dx + sine * dy) / grid.resolution - 0.5
    gy = (-sine * dx + cosine * dy) / grid.resolution - 0.5
    outside = (gx < 0.0) | (gy < 0.0) | (gx > grid.width - 1) | (gy > grid.height - 1)
    gx = np.clip(gx, 0.0, grid.width - 1)
    gy = np.clip(gy, 0.0, grid.height - 1)
    x0 = np.floor(gx).astype(int)
    y0 = np.floor(gy).astype(int)
    x1i = np.minimum(x0 + 1, grid.width - 1)
    y1i = np.minimum(y0 + 1, grid.height - 1)
    tx, ty = gx - x0, gy - y0
    value = (
        (1.0 - tx) * (1.0 - ty) * field[y0, x0]
        + tx * (1.0 - ty) * field[y0, x1i]
        + (1.0 - tx) * ty * field[y1i, x0]
        + tx * ty * field[y1i, x1i]
    )
    return np.where(outside, -10.0, value)


def _wrap(values):
    return np.arctan2(np.sin(values), np.cos(values))


def _split(variant, z):
    count = variant.section_count
    lengths, steering = z[:count], z[count:]
    prefix = []
    offset = 0
    for gear, section_count in zip(variant.gear_order[:-1], variant.sections_per_leg[:-1]):
        prefix.extend(
            (gear * float(lengths[index]), float(steering[index]))
            for index in range(offset, offset + section_count)
        )
        offset += section_count
    goal_out = tuple(
        (float(lengths[index]), float(steering[index]))
        for index in range(offset, count)
    )
    return tuple(prefix), goal_out


def v4_maneuver_bounds(variant, collision_checker, geometry, config):
    """V2 maneuver bounds with section lengths capped for local manoeuvres."""

    lower, upper = maneuver_bounds(variant, collision_checker, geometry, config)
    gate = getattr(config, "entry_gate", None)
    if gate is not None:
        count = variant.section_count
        cap = gate.maximum_section_wheelbases * geometry.trailer_wheelbase
        upper = upper.copy()
        upper[:count] = np.minimum(upper[:count], np.maximum(cap, lower[:count] + 1.0e-3))
    return lower, upper


def reconstruct_controls(start, parked, variant, z, geometry, config, initial_steering):
    """Authoritative applied controls at ``config.validation_step_m``."""

    prefix, goal_out = _split(variant, z)
    rate = config.steering_dynamics.maximum_steering_change_per_metre
    forward_controls = ()
    if prefix:
        _, forward_controls, _ = _fixed_rollout(
            start, prefix, geometry, config.shooting.samples_per_segment,
            initial_steering=initial_steering,
            maximum_steering_change_per_metre=rate,
            maximum_integration_step_m=config.validation_step_m,
        )
    _, escape_controls, _ = _fixed_rollout(
        parked, goal_out, geometry, config.shooting.samples_per_segment,
        initial_steering=0.0,
        maximum_steering_change_per_metre=rate,
        maximum_integration_step_m=config.validation_step_m,
        reversible_steering_rate=True,
    )
    return tuple(forward_controls) + reverse_goal_out_controls(escape_controls)


def optimize_maneuver_fast(
    start,
    goal,
    geometry,
    collision_checker,
    config,
    deadline,
    *,
    initial_steering=0.0,
    variant_id,
    seeds,
    coarse_step_m=0.25,
    seam_tolerance=1.0,
    prescreen_seeds=True,
    require_terminal_goal=True,
    parked=None,
):
    """Solve one variant; ``parked`` overrides the goal-out start (e.g. the
    mirrored parked pose of a goal accepting either facing)."""
    variant = V4_MANEUVER_VARIANTS[variant_id]
    if parked is None:
        parked = _parked_seed_state(goal, geometry, config)
    lower, upper = v4_maneuver_bounds(variant, collision_checker, geometry, config)
    shooting = config.shooting
    rate = config.steering_dynamics.maximum_steering_change_per_metre
    soft_limit = config.fallback.maximum_articulation_rad - shooting.articulation_soft_margin_rad
    samples = shooting.samples_per_segment
    fine = config.validation_step_m
    signed_clearance_field(collision_checker)
    evaluations = 0
    diagnostics = []

    def residual(z):
        nonlocal evaluations
        if time.perf_counter() >= deadline:
            raise ShootingDeadline
        evaluations += 1
        prefix, goal_out = _split(variant, z)
        if prefix:
            schedule, forward_steering = steering_schedule(
                prefix, samples, initial_steering=initial_steering,
                maximum_steering_change_per_metre=rate,
                maximum_integration_step_m=fine,
            )
            forward = averaged_curvature_rollout(start, schedule, geometry, coarse_step_m)
        else:
            forward = np.array([(start.x1, start.y1, start.psi1, start.psi2)], dtype=float)
            forward_steering = float(initial_steering)
        schedule, escape_steering = steering_schedule(
            goal_out, samples, initial_steering=0.0,
            maximum_steering_change_per_metre=rate,
            maximum_integration_step_m=fine,
            reversible_steering_rate=True,
        )
        escape = averaged_curvature_rollout(parked, schedule, geometry, coarse_step_m)
        a, b = forward[-1], escape[-1]
        seam = np.array([
            shooting.position_residual_scale * (a[0] - b[0]),
            shooting.position_residual_scale * (a[1] - b[1]),
            shooting.yaw_residual_scale * math.atan2(math.sin(a[2] - b[2]), math.cos(a[2] - b[2])),
            shooting.yaw_residual_scale * math.atan2(math.sin(a[3] - b[3]), math.cos(a[3] - b[3])),
            shooting.steering_residual_scale * (forward_steering - escape_steering),
        ])
        sampled = np.concatenate((forward[1:], escape[1:]))
        clearance = shooting.clearance_residual_scale * np.maximum(
            0.0,
            shooting.desired_clearance_m
            - batch_body_clearances(sampled, geometry, collision_checker),
        )
        articulation = shooting.articulation_residual_scale * np.maximum(
            0.0, np.abs(_wrap(sampled[:, 2] - sampled[:, 3])) - soft_limit
        )
        return np.concatenate((seam, clearance.ravel(), articulation))

    def record(seed, before, begun, objective, accepted, reason):
        diagnostics.append(
            SeedAttemptDiagnostic(
                variant.family, variant.variant_id, seed.seed_id, seed.turn_side,
                seed.deterministic, tuple(float(value) for value in seed.vector),
                evaluations - before, time.perf_counter() - begun,
                objective, accepted, reason,
            )
        )

    def timed_out():
        return ShootingAttempt(
            None, None, evaluations, True, family=variant.family,
            variant_id=variant.variant_id, diagnostics=tuple(diagnostics),
        )

    seeds = list(seeds)
    if prescreen_seeds and len(seeds) > 1:
        costs = []
        for seed in seeds:
            try:
                values = residual(np.clip(seed.vector, lower, upper))
            except ShootingDeadline:
                return timed_out()
            costs.append(float(np.dot(values, values)))
        order = sorted(range(len(seeds)), key=lambda index: (costs[index], index))
        seeds = [seeds[index] for index in order]

    for seed in seeds:
        begun = time.perf_counter()
        before = evaluations
        try:
            solved = least_squares(
                residual,
                np.clip(seed.vector, lower, upper),
                bounds=(lower, upper),
                method="trf",
                jac="2-point",
                diff_step=shooting.relative_difference_step,
                max_nfev=shooting.maximum_function_evaluations,
                ftol=shooting.function_tolerance,
                xtol=1.0e-8,
                gtol=1.0e-8,
                x_scale=1.0,
                loss="linear",
                f_scale=1.0,
            )
        except ShootingDeadline:
            record(seed, before, begun, None, False, "deadline_exceeded")
            return timed_out()
        objective = 0.5 * float(np.dot(solved.fun, solved.fun))
        seam = float(np.max(np.abs(solved.fun[:5])))
        if seam > seam_tolerance:
            record(seed, before, begun, objective, False, f"seam_not_converged:{seam:.3g}")
            continue
        controls = reconstruct_controls(
            start, parked, variant, solved.x, geometry, config, initial_steering
        )
        validation = validate_controls(
            start, goal, controls, geometry, collision_checker, config,
            initial_steering=initial_steering, controls_are_applied=True,
        )
        accepted, reason = validation.valid, getattr(validation, "reason", "")
        if accepted and require_terminal_goal:
            # Flexible goals (either facing) are judged by evaluate() only;
            # report-style checks measure against the nominal facing.
            failures = (
                tuple(validation.report_terminal_failures)
                if getattr(goal, "report_terminal_checks", True)
                else ()
            )
            if not failures:
                terminal = goal.evaluate(
                    validation.states[-1],
                    steering=controls[-1][1] if controls else float(initial_steering),
                    arrival_direction=validation.final_direction,
                    stopped=True,
                    collision_checker=collision_checker,
                )
                if not bool(getattr(terminal, "parking_region_reached", False)):
                    failures = tuple(getattr(terminal, "rejection_reasons", ())) or (
                        "authoritative_goal_rejected",
                    )
            if failures:
                accepted, reason = False, "terminal_miss:" + ",".join(failures)
        record(seed, before, begun, objective, accepted, reason)
        if accepted:
            return ShootingAttempt(
                controls, objective, evaluations, False, controls_are_applied=True,
                family=variant.family, variant_id=variant.variant_id,
                seed_id=seed.seed_id,
                seed_vector=tuple(float(value) for value in seed.vector),
                diagnostics=tuple(diagnostics),
            )
    return ShootingAttempt(
        None, None, evaluations, False, family=variant.family,
        variant_id=variant.variant_id, diagnostics=tuple(diagnostics),
    )


__all__ = [
    "averaged_curvature_rollout", "batch_body_clearances",
    "optimize_maneuver_fast", "reconstruct_controls", "steering_schedule",
]
