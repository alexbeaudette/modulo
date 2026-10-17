"""Fixed-size residual wrapper for the six-segment shooting stage."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import least_squares

from .cascade import (
    MANEUVER_VARIANTS,
    SeedAttemptDiagnostic,
    ShootingAttempt,
    ShootingDeadline,
    _parked_seed_state,
    maneuver_bounds,
    maneuver_seeds,
    reverse_goal_out_controls,
    rk4_step,
    validate_controls,
)
from planner_core.common import wrap_to_pi
from .clearance import sampled_body_clearances


def _fixed_rollout(
    start,
    controls,
    geometry,
    count,
    *,
    initial_steering,
    maximum_steering_change_per_metre,
    maximum_integration_step_m,
    reversible_steering_rate=False,
):
    """Roll out fixed outer samples using rate-safe dense integration steps.

    ``count`` controls the number of states returned per optimization segment,
    keeping the least-squares residual dimension fixed.  Applied controls are
    instead emitted at ``maximum_integration_step_m`` resolution so a long
    outer sample cannot hide an instantaneous steering change.
    """

    states = [start]
    applied_controls = []
    current_steering = float(initial_steering)
    previous_step_length = None
    for distance, steering in controls:
        outer_step = distance / count
        for _ in range(count):
            state = states[-1]
            integration_count = max(
                1, math.ceil(abs(outer_step) / maximum_integration_step_m)
            )
            integration_step = outer_step / integration_count
            for _ in range(integration_count):
                step_length = abs(integration_step)
                rate_distance = step_length
                if reversible_steering_rate and previous_step_length is not None:
                    rate_distance = min(step_length, previous_step_length)
                maximum_change = maximum_steering_change_per_metre * rate_distance
                difference = steering - current_steering
                current_steering += max(
                    -maximum_change, min(maximum_change, difference)
                )
                applied_controls.append((integration_step, current_steering))
                state = rk4_step(state, current_steering, integration_step, geometry)
                previous_step_length = step_length
            states.append(state)
    return tuple(states), tuple(applied_controls), current_steering


def optimize_maneuver(
    start,
    goal,
    geometry,
    collision_checker,
    config,
    deadline,
    *,
    initial_steering=0.0,
    variant_id=None,
):
    if variant_id is None:
        variant_id = config.shooting.maneuver_variant_ids[0]
    variant = MANEUVER_VARIANTS[variant_id]
    parked = _parked_seed_state(goal, geometry, config)
    lower, upper = maneuver_bounds(variant, collision_checker, geometry, config)
    evaluations = 0
    diagnostics = []

    def residual(z):
        nonlocal evaluations
        if time.perf_counter() >= deadline:
            raise ShootingDeadline
        evaluations += 1
        count = variant.section_count
        lengths, steering = z[:count], z[count:]
        prefix_controls = []
        offset = 0
        for gear, section_count in zip(
            variant.gear_order[:-1], variant.sections_per_leg[:-1]
        ):
            prefix_controls.extend(
                (gear * float(lengths[index]), float(steering[index]))
                for index in range(offset, offset + section_count)
            )
            offset += section_count
        if prefix_controls:
            forward, _, forward_steering = _fixed_rollout(
                start,
                tuple(prefix_controls),
                geometry,
                config.shooting.samples_per_segment,
                initial_steering=initial_steering,
                maximum_steering_change_per_metre=(
                    config.steering_dynamics.maximum_steering_change_per_metre
                ),
                maximum_integration_step_m=config.validation_step_m,
            )
        else:
            forward = (start,)
            forward_steering = float(initial_steering)
        goal_out_count = variant.sections_per_leg[-1]
        escape, _, escape_steering = _fixed_rollout(
            parked,
            tuple(
                (float(lengths[index]), float(steering[index]))
                for index in range(offset, offset + goal_out_count)
            ),
            geometry,
            config.shooting.samples_per_segment,
            initial_steering=0.0,
            maximum_steering_change_per_metre=(
                config.steering_dynamics.maximum_steering_change_per_metre
            ),
            maximum_integration_step_m=config.validation_step_m,
            reversible_steering_rate=True,
        )
        a, b = forward[-1], escape[-1]
        values = [
            config.shooting.position_residual_scale * (a.x1-b.x1),
            config.shooting.position_residual_scale * (a.y1-b.y1),
            config.shooting.yaw_residual_scale * wrap_to_pi(a.psi1-b.psi1),
            config.shooting.yaw_residual_scale * wrap_to_pi(a.psi2-b.psi2),
            config.shooting.steering_residual_scale
            * (forward_steering-escape_steering),
        ]
        soft_limit = (
            config.fallback.maximum_articulation_rad
            - config.shooting.articulation_soft_margin_rad
        )
        for state in (*forward[1:], *escape[1:]):
            for clearance in sampled_body_clearances(
                state, geometry, collision_checker
            ):
                values.append(
                    config.shooting.clearance_residual_scale
                    * max(0.0, config.shooting.desired_clearance_m-clearance)
                )
            values.append(
                config.shooting.articulation_residual_scale
                * max(0.0, abs(state.gamma)-soft_limit)
            )
        return np.asarray(values, dtype=float)

    for seed in maneuver_seeds(
        start, parked, geometry, collision_checker, config, variant
    ):
        begun = time.perf_counter()
        evaluations_before = evaluations
        try:
            solved = least_squares(
                residual,
                seed.vector,
                bounds=(lower, upper),
                method="trf",
                jac="2-point",
                diff_step=config.shooting.relative_difference_step,
                max_nfev=config.shooting.maximum_function_evaluations,
                ftol=config.shooting.function_tolerance,
                xtol=1.0e-8,
                gtol=1.0e-8,
                x_scale=1.0,
                loss="linear",
                f_scale=1.0,
            )
        except ShootingDeadline:
            diagnostics.append(
                SeedAttemptDiagnostic(
                    variant.family, variant.variant_id, seed.seed_id, seed.turn_side,
                    seed.deterministic, tuple(float(value) for value in seed.vector),
                    evaluations-evaluations_before, time.perf_counter()-begun,
                    None, False, "deadline_exceeded",
                )
            )
            return ShootingAttempt(
                None, None, evaluations, True, family=variant.family,
                variant_id=variant.variant_id, diagnostics=tuple(diagnostics),
            )
        count = variant.section_count
        lengths, steering = solved.x[:count], solved.x[count:]
        prefix_targets = []
        offset = 0
        for gear, section_count in zip(
            variant.gear_order[:-1], variant.sections_per_leg[:-1]
        ):
            prefix_targets.extend(
                (gear * float(lengths[index]), float(steering[index]))
                for index in range(offset, offset + section_count)
            )
            offset += section_count
        if prefix_targets:
            _, forward_controls, _ = _fixed_rollout(
                start,
                tuple(prefix_targets),
                geometry,
                config.shooting.samples_per_segment,
                initial_steering=initial_steering,
                maximum_steering_change_per_metre=(
                    config.steering_dynamics.maximum_steering_change_per_metre
                ),
                maximum_integration_step_m=config.validation_step_m,
            )
        else:
            forward_controls = ()
        goal_out_count = variant.sections_per_leg[-1]
        _, escape_controls, _ = _fixed_rollout(
            parked,
            tuple(
                (float(lengths[index]), float(steering[index]))
                for index in range(offset, offset + goal_out_count)
            ),
            geometry,
            config.shooting.samples_per_segment,
            initial_steering=0.0,
            maximum_steering_change_per_metre=(
                config.steering_dynamics.maximum_steering_change_per_metre
            ),
            maximum_integration_step_m=config.validation_step_m,
            reversible_steering_rate=True,
        )
        controls = forward_controls + reverse_goal_out_controls(escape_controls)
        validation = validate_controls(
            start, goal, controls, geometry, collision_checker, config,
            initial_steering=initial_steering,
            controls_are_applied=True,
        )
        objective = 0.5 * float(np.dot(solved.fun, solved.fun))
        diagnostics.append(
            SeedAttemptDiagnostic(
                variant.family, variant.variant_id, seed.seed_id, seed.turn_side,
                seed.deterministic, tuple(float(value) for value in seed.vector),
                evaluations-evaluations_before, time.perf_counter()-begun,
                objective, validation.valid, getattr(validation, "reason", ""),
            )
        )
        if validation.valid:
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


__all__ = ["optimize_maneuver"]
