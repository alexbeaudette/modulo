"""Six-segment shooting, RK4 replay, and report-style validation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from planner_core.common import PlannerGeometry, PlannerState, trailer_rear_axle_position, wrap_to_pi

from .config import CppHybridAStarV2Config


Segment = tuple[float, float]


@dataclass(frozen=True)
class ManeuverVariant:
    """An explicit gear-leg/steering-section parameterisation."""

    family: str
    variant_id: str
    gear_order: tuple[int, ...]
    sections_per_leg: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.gear_order) != len(self.sections_per_leg):
            raise ValueError("gear_order and sections_per_leg must have equal length")
        if not self.gear_order or any(gear not in (-1, 1) for gear in self.gear_order):
            raise ValueError("gear_order entries must be -1 or +1")
        if any(count < 1 for count in self.sections_per_leg):
            raise ValueError("each gear leg must contain at least one section")
        if self.gear_order[-1] != -1:
            raise ValueError("parking maneuver variants must end in reverse")

    @property
    def section_count(self) -> int:
        return sum(self.sections_per_leg)

    @property
    def prefix_section_count(self) -> int:
        return self.section_count - self.sections_per_leg[-1]


MANEUVER_VARIANTS = {
    variant.variant_id: variant
    for variant in (
        ManeuverVariant("R-straight", "r_straight_1", (-1,), (1,)),
        ManeuverVariant("FR", "fr_3x3", (1, -1), (3, 3)),
        ManeuverVariant("RFR", "rfr_2x2x3", (-1, 1, -1), (2, 2, 3)),
        ManeuverVariant("FRFR", "frfr_2x2x2x3", (1, -1, 1, -1), (2, 2, 2, 3)),
    )
}


@dataclass(frozen=True)
class ManeuverSeed:
    variant_id: str
    seed_id: str
    turn_side: int
    vector: np.ndarray
    deterministic: bool = True


@dataclass(frozen=True)
class SeedAttemptDiagnostic:
    family: str
    variant_id: str
    seed_id: str
    turn_side: int
    deterministic: bool
    seed_vector: tuple[float, ...]
    residual_evaluations: int
    wall_time_seconds: float
    objective: float | None
    accepted: bool
    rejection_reason: str


class ShootingDeadline(RuntimeError):
    pass


@dataclass(frozen=True)
class CascadeValidation:
    valid: bool
    reason: str
    states: tuple[PlannerState, ...]
    terminal_longitudinal_error_m: float
    terminal_lateral_error_m: float
    terminal_trailer_yaw_error_rad: float
    terminal_articulation_rad: float
    maximum_articulation_rad: float
    minimum_clearance_m: float | None
    final_direction: int
    report_terminal_failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShootingAttempt:
    controls: tuple[Segment, ...] | None
    objective: float | None
    evaluations: int
    timed_out: bool
    controls_are_applied: bool = False
    family: str | None = None
    variant_id: str | None = None
    seed_id: str | None = None
    seed_vector: tuple[float, ...] | None = None
    diagnostics: tuple[SeedAttemptDiagnostic, ...] = ()


def rk4_step(
    state: PlannerState,
    steering: float,
    signed_distance: float,
    geometry: PlannerGeometry,
) -> PlannerState:
    """Classical RK4 in signed tractor-distance coordinates."""

    curvature = math.tan(steering) / geometry.truck_wheelbase

    def derivative(q: tuple[float, float, float, float]):
        _, _, truck_yaw, trailer_yaw = q
        gamma = truck_yaw - trailer_yaw
        return (
            math.cos(truck_yaw),
            math.sin(truck_yaw),
            curvature,
            (
                math.sin(gamma)
                + geometry.hitch_offset * curvature * math.cos(gamma)
            ) / geometry.trailer_wheelbase,
        )

    q = (state.x1, state.y1, state.psi1, state.psi2)
    k1 = derivative(q)
    q2 = tuple(q[i] + 0.5 * signed_distance * k1[i] for i in range(4))
    k2 = derivative(q2)
    q3 = tuple(q[i] + 0.5 * signed_distance * k2[i] for i in range(4))
    k3 = derivative(q3)
    q4 = tuple(q[i] + signed_distance * k3[i] for i in range(4))
    k4 = derivative(q4)
    out = tuple(
        q[i] + signed_distance * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0
        for i in range(4)
    )
    return PlannerState(out[0], out[1], wrap_to_pi(out[2]), wrap_to_pi(out[3]), signed_distance < 0.0)


def rollout(
    start: PlannerState,
    controls: tuple[Segment, ...] | list[Segment],
    geometry: PlannerGeometry,
    maximum_step_m: float,
    *,
    initial_steering: float | None = None,
    maximum_steering_change_per_metre: float | None = None,
) -> tuple[PlannerState, ...]:
    states = [start]
    intervals = expanded_controls(
        controls,
        maximum_step_m,
        initial_steering=initial_steering,
        maximum_steering_change_per_metre=maximum_steering_change_per_metre,
    )
    for distance, steering in intervals:
        states.append(rk4_step(states[-1], steering, distance, geometry))
    return tuple(states)


def expanded_controls(
    controls: tuple[Segment, ...] | list[Segment],
    maximum_step_m: float,
    *,
    initial_steering: float | None = None,
    maximum_steering_change_per_metre: float | None = None,
) -> tuple[Segment, ...]:
    """Split targets into replay intervals and apply steering slew if requested.

    Omitting the two steering-dynamics arguments retains the archived low-level
    constant-steering fixture contract. Production V2 callers always provide
    both arguments.
    """

    intervals: list[Segment] = []
    rate_limited = maximum_steering_change_per_metre is not None
    if rate_limited != (initial_steering is not None):
        raise ValueError(
            "initial_steering and maximum_steering_change_per_metre must be provided together"
        )
    current_steering = float(initial_steering or 0.0)
    for distance, steering in controls:
        count = max(1, math.ceil(abs(distance) / maximum_step_m))
        step = distance / count
        for _ in range(count):
            applied = float(steering)
            if rate_limited:
                maximum_change = maximum_steering_change_per_metre * abs(step)
                difference = float(steering) - current_steering
                applied = current_steering + max(
                    -maximum_change, min(maximum_change, difference)
                )
                current_steering = applied
            intervals.append((step, applied))
    return tuple(intervals)


def steering_rate_feasible(
    controls: tuple[Segment, ...] | list[Segment],
    initial_steering: float,
    maximum_steering_change_per_metre: float,
    *,
    tolerance: float = 1.0e-10,
) -> bool:
    """Independently audit an applied interval-level steering profile."""

    previous = float(initial_steering)
    for distance, steering in controls:
        allowed = maximum_steering_change_per_metre * abs(distance)
        if abs(float(steering) - previous) > allowed + tolerance:
            return False
        previous = float(steering)
    return True


def dense_applied_steering_profile(
    controls: tuple[Segment, ...] | list[Segment],
    maximum_step_m: float,
    *,
    initial_steering: float,
) -> tuple[Segment, ...]:
    """Refine endpoint-applied controls without changing the physical ramp.

    Each input steering value is the steering at the end of its distance
    interval.  Refinement linearly interpolates from the preceding endpoint,
    so a rate-feasible interval remains rate-feasible after subdivision.
    """

    _positive_step(maximum_step_m)
    dense: list[Segment] = []
    previous = float(initial_steering)
    for distance, endpoint in controls:
        count = max(1, math.ceil(abs(float(distance)) / maximum_step_m))
        step = float(distance) / count
        target = float(endpoint)
        for index in range(1, count + 1):
            fraction = index / count
            dense.append((step, previous + fraction * (target - previous)))
        previous = target
    return tuple(dense)


def dense_held_steering_profile(
    controls: tuple[Segment, ...] | list[Segment],
    maximum_step_m: float,
    *,
    initial_steering: float,
) -> tuple[Segment, ...]:
    """Refine applied controls holding each interval's endpoint steering.

    This is the motion the native search propagates and validates (constant
    steering per applied control), refined for denser checking. The raw
    control sequence is still audited separately for steering rate.
    """

    del initial_steering
    _positive_step(maximum_step_m)
    dense: list[Segment] = []
    for distance, endpoint in controls:
        count = max(1, math.ceil(abs(float(distance)) / maximum_step_m - 1.0e-9))
        step = float(distance) / count
        dense.extend((step, float(endpoint)) for _ in range(count))
    return tuple(dense)


def _positive_step(value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("maximum_step_m must be finite and positive")


def reverse_goal_out_controls(
    goal_out_controls: tuple[Segment, ...] | list[Segment],
) -> tuple[Segment, ...]:
    """Convert goal-out forward controls into executable reverse controls."""

    return tuple(
        (-abs(float(distance)), float(steering))
        for distance, steering in reversed(goal_out_controls)
    )


def maneuver_execution_controls(
    z: np.ndarray, variant: ManeuverVariant | str
) -> tuple[Segment, ...]:
    """Map positive lengths/targets to a variant's executable gear order."""

    if isinstance(variant, str):
        variant = MANEUVER_VARIANTS[variant]
    count = variant.section_count
    if len(z) != 2 * count:
        raise ValueError(f"{variant.variant_id} expects {2 * count} parameters")
    lengths = z[:count]
    steering = z[count:]
    controls: list[Segment] = []
    offset = 0
    for leg_index, (gear, section_count) in enumerate(
        zip(variant.gear_order, variant.sections_per_leg)
    ):
        indices = tuple(range(offset, offset + section_count))
        if leg_index == len(variant.gear_order) - 1:
            goal_out = tuple(
                (float(lengths[index]), float(steering[index])) for index in indices
            )
            controls.extend(reverse_goal_out_controls(goal_out))
        else:
            controls.extend(
                (gear * float(lengths[index]), float(steering[index]))
                for index in indices
            )
        offset += section_count
    return tuple(controls)


def control_gear_order(
    controls: tuple[Segment, ...] | list[Segment], *, zero_tolerance: float = 1.0e-12
) -> tuple[int, ...]:
    """Return actual gear legs, removing only genuinely zero-length sections."""

    gears: list[int] = []
    for distance, _ in controls:
        if abs(distance) <= zero_tolerance:
            continue
        gear = 1 if distance > 0.0 else -1
        if not gears or gears[-1] != gear:
            gears.append(gear)
    return tuple(gears)


def steering_seam_continuous(
    prefix_controls: tuple[Segment, ...] | list[Segment],
    reverse_suffix_controls: tuple[Segment, ...] | list[Segment],
    maximum_steering_change_per_metre: float,
    *,
    tolerance: float = 1.0e-10,
) -> bool:
    """Audit the steering transition at a prefix/goal-out reconstruction seam."""

    if not prefix_controls or not reverse_suffix_controls:
        return True
    previous = float(prefix_controls[-1][1])
    distance, steering = reverse_suffix_controls[0]
    return abs(float(steering) - previous) <= (
        maximum_steering_change_per_metre * abs(float(distance)) + tolerance
    )


def segment_endpoints(
    start: PlannerState,
    controls: tuple[Segment, ...],
    geometry: PlannerGeometry,
) -> tuple[PlannerState, ...]:
    states = [start]
    for distance, steering in controls:
        states.append(rk4_step(states[-1], steering, distance, geometry))
    return tuple(states)


def execution_controls(z: np.ndarray) -> tuple[Segment, ...]:
    """Backward-compatible execution mapping for the legacy FR 3+3 variant."""

    return maneuver_execution_controls(z, "fr_3x3")


def validate_controls(
    start: PlannerState,
    goal,
    controls: tuple[Segment, ...],
    geometry: PlannerGeometry,
    collision_checker,
    config: CppHybridAStarV2Config,
    *,
    initial_steering: float = 0.0,
    controls_are_applied: bool = False,
) -> CascadeValidation:
    if not all(math.isfinite(value) for control in controls for value in control):
        raise ValueError("controls must be finite")
    dynamics = config.steering_dynamics
    raw_rate_feasible = steering_rate_feasible(
        controls,
        initial_steering,
        dynamics.maximum_steering_change_per_metre,
    )
    if controls_are_applied:
        # Opt-in (V4): replay applied controls exactly as the native search
        # propagated them, instead of ramping between interval endpoints.
        profile = (
            dense_held_steering_profile
            if getattr(config, "applied_controls_hold", False)
            else dense_applied_steering_profile
        )
        applied_controls = profile(
            controls,
            config.validation_step_m,
            initial_steering=initial_steering,
        )
    else:
        applied_controls = expanded_controls(
            controls,
            config.validation_step_m,
            initial_steering=initial_steering,
            maximum_steering_change_per_metre=(
                dynamics.maximum_steering_change_per_metre
            ),
        )
    states = rollout(start, applied_controls, geometry, config.validation_step_m)
    maximum_gamma = max(abs(state.gamma) for state in states)
    minimum_clearance = None
    reason = ""
    if any(distance > 1.0e-12 for distance, _ in controls) and not (
        config.fallback.primitives.enable_forward
    ):
        reason = "forward_motion_disabled"
    if any(distance < -1.0e-12 for distance, _ in controls) and not (
        config.fallback.primitives.enable_reverse
    ):
        reason = reason or "reverse_motion_disabled"
    for state in states:
        if abs(state.gamma) > config.fallback.maximum_articulation_rad + 1.0e-9:
            reason = "articulation_limit_exceeded"
            break
        collision = collision_checker.state_map_collision_reason(state, geometry)
        if collision:
            reason = collision
            break
        clearance = collision_checker.state_occupancy_clearance(state, geometry)
        if clearance is not None:
            minimum_clearance = clearance if minimum_clearance is None else min(minimum_clearance, clearance)
    for _, steering in controls:
        if abs(steering) > config.fallback.maximum_steering_rad + 1.0e-8:
            reason = reason or "steering_limit_exceeded"
    if controls_are_applied and not raw_rate_feasible:
        reason = reason or "steering_rate_limit_exceeded"

    terminal = states[-1]
    target_x, target_y = trailer_rear_axle_position(goal.nominal_state, geometry)
    actual_x, actual_y = trailer_rear_axle_position(terminal, geometry)
    dx, dy = actual_x - target_x, actual_y - target_y
    cosine, sine = math.cos(goal.parking_yaw), math.sin(goal.parking_yaw)
    longitudinal = cosine * dx + sine * dy
    lateral = -sine * dx + cosine * dy
    yaw_error = wrap_to_pi(terminal.psi2 - goal.parking_yaw)
    final_direction = 0
    for distance, _ in reversed(controls):
        if abs(distance) > 1.0e-8:
            final_direction = -1 if distance < 0.0 else 1
            break
    terminal_config = config.terminal
    terminal_failures = []
    if abs(longitudinal) > terminal_config.longitudinal_tolerance_m:
        terminal_failures.append("terminal_longitudinal_error")
    if abs(lateral) > terminal_config.lateral_tolerance_m:
        terminal_failures.append("terminal_lateral_error")
    if abs(yaw_error) > terminal_config.trailer_yaw_tolerance_rad:
        terminal_failures.append("terminal_trailer_yaw_error")
    if abs(terminal.gamma) > terminal_config.articulation_tolerance_rad:
        terminal_failures.append("terminal_articulation_error")
    if final_direction != terminal_config.final_direction:
        terminal_failures.append("terminal_direction_mismatch")
    return CascadeValidation(
        not reason,
        reason,
        states,
        longitudinal,
        lateral,
        yaw_error,
        terminal.gamma,
        maximum_gamma,
        minimum_clearance,
        final_direction,
        tuple(terminal_failures),
    )


def _parked_seed_state(goal, geometry: PlannerGeometry, config: CppHybridAStarV2Config):
    epsilon = min(0.05, 0.5 * config.terminal.longitudinal_tolerance_m)
    nominal = goal.nominal_state
    return PlannerState(
        nominal.x1 + epsilon * math.cos(goal.parking_yaw),
        nominal.y1 + epsilon * math.sin(goal.parking_yaw),
        nominal.psi1,
        nominal.psi2,
        False,
    )


def _bounds(collision_checker, geometry: PlannerGeometry, config: CppHybridAStarV2Config):
    grid = collision_checker.grid
    extent = max(grid.width * grid.resolution, grid.height * grid.resolution)
    distance = geometry.trailer_wheelbase
    lower = np.array([config.shooting.minimum_segment_length_m] * 6 + [-config.fallback.maximum_steering_rad] * 6)
    upper = np.array([extent, 3*distance, 3*distance, 3*distance, 3*distance, 5*distance] + [config.fallback.maximum_steering_rad] * 6)
    return lower, upper


def maneuver_bounds(
    variant: ManeuverVariant | str,
    collision_checker,
    geometry: PlannerGeometry,
    config: CppHybridAStarV2Config,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(variant, str):
        variant = MANEUVER_VARIANTS[variant]
    grid = collision_checker.grid
    extent = max(grid.width * grid.resolution, grid.height * grid.resolution)
    count = variant.section_count
    lower = np.array(
        [config.shooting.minimum_segment_length_m] * count
        + [-config.fallback.maximum_steering_rad] * count,
        dtype=float,
    )
    upper = np.array(
        [extent] * count + [config.fallback.maximum_steering_rad] * count,
        dtype=float,
    )
    return lower, upper


def geometry_seeds(start, parked, geometry, collision_checker, config):
    lower, upper = _bounds(collision_checker, geometry, config)
    delta = wrap_to_pi(start.psi1 - parked.psi1)
    primary = 1.0 if delta >= 0.0 else -1.0
    distance = geometry.trailer_wheelbase
    direct_distance = math.hypot(start.x1-parked.x1, start.y1-parked.y1)
    approach = min(direct_distance + 0.8*distance, upper[0])
    minimum_radius = geometry.truck_wheelbase / math.tan(config.fallback.maximum_steering_rad)
    dx, dy = start.x1-parked.x1, start.y1-parked.y1
    longitudinal = dx*math.cos(parked.psi1) + dy*math.sin(parked.psi1)
    lateral = dx*-math.sin(parked.psi1) + dy*math.cos(parked.psi1)
    seeds = []
    for side in (primary, -primary):
        for escape in (0.6*distance, 0.9*distance, 1.2*distance):
            lengths = [approach, distance, 0.75*distance, escape, 0.72*distance, 2.2*distance]
            steering = [0.0, 0.0, 0.0, 0.0, side*min(math.radians(25.0), config.fallback.maximum_steering_rad), 0.0]
            if abs(delta) < math.radians(15.0):
                radius = max(0.75*distance, 1.5*minimum_radius)
                psi = math.acos(np.clip(1.0-abs(lateral)/(2.0*radius), -0.5, 0.999))
                sign = 1.0 if lateral >= 0.0 else -1.0
                alpha = math.atan(geometry.truck_wheelbase/radius) * sign * side
                lengths[3:] = [radius*psi, radius*psi, 2.0*escape]
                steering[3:] = [alpha, -alpha, 0.0]
            elif abs(delta) < math.radians(75.0):
                steering_value = max(abs(steering[4]), 1.0e-6)
                lengths[4] = abs(delta)*geometry.truck_wheelbase/math.tan(steering_value)
            seed = np.array(lengths + steering, dtype=float)
            seeds.append(np.clip(seed, lower+1.0e-6, upper-1.0e-6))
    if config.shooting.seed_policy == "gaussian":
        generator = np.random.default_rng(config.shooting.random_seed)
        perturbed = list(seeds)
        for seed in seeds:
            sigma = np.concatenate((np.maximum(0.2*seed[:6], 0.5), np.full(6, math.radians(4.0))))
            for _ in range(config.shooting.gaussian_samples_per_seed):
                perturbed.append(np.clip(generator.normal(seed, sigma), lower+1.0e-6, upper-1.0e-6))
        return tuple(perturbed)
    return tuple(seeds)


def maneuver_seeds(
    start,
    parked,
    geometry,
    collision_checker,
    config,
    variant: ManeuverVariant | str,
) -> tuple[ManeuverSeed, ...]:
    """Build deterministic left/right geometry seeds plus optional perturbations."""

    if isinstance(variant, str):
        variant = MANEUVER_VARIANTS[variant]
    lower, upper = maneuver_bounds(variant, collision_checker, geometry, config)
    count = variant.section_count
    direct = max(
        config.shooting.minimum_segment_length_m,
        math.hypot(start.x1 - parked.x1, start.y1 - parked.y1),
    )
    deterministic: list[ManeuverSeed] = []
    if variant.variant_id == "fr_3x3":
        # Generate without perturbations so metadata remains unambiguous.
        geometry_config = config
        if config.shooting.seed_policy == "gaussian":
            from dataclasses import replace

            geometry_config = replace(
                config,
                shooting=replace(config.shooting, seed_policy="geometry"),
            )
        vectors = geometry_seeds(
            start, parked, geometry, collision_checker, geometry_config
        )
        primary_side = 1 if wrap_to_pi(start.psi1 - parked.psi1) >= 0.0 else -1
        for index, vector in enumerate(vectors):
            side = primary_side if index < len(vectors) / 2 else -primary_side
            deterministic.append(
                ManeuverSeed(variant.variant_id, f"geometry_{index}", side, vector)
            )
    else:
        max_steering = min(math.radians(25.0), config.fallback.maximum_steering_rad)
        base_length = max(
            config.shooting.minimum_segment_length_m + 1.0e-6,
            min(direct / max(len(variant.gear_order), 1), geometry.trailer_wheelbase),
        )
        for side in (1, -1):
            lengths: list[float] = []
            steering: list[float] = []
            section = 0
            for leg_index, section_count in enumerate(variant.sections_per_leg):
                for local_index in range(section_count):
                    scale = 1.0 + 0.2 * local_index
                    if leg_index == len(variant.sections_per_leg) - 1:
                        scale += 0.5
                    lengths.append(base_length * scale)
                    # Include straight entry/exit and mirrored turn seeds.
                    phase = (section + leg_index) % 3
                    steering.append(
                        0.0 if phase == 0 else side * max_steering * (1 if phase == 1 else -1)
                    )
                    section += 1
            vector = np.clip(
                np.asarray(lengths + steering, dtype=float),
                lower + 1.0e-6,
                upper - 1.0e-6,
            )
            deterministic.append(
                ManeuverSeed(
                    variant.variant_id,
                    "geometry_left" if side > 0 else "geometry_right",
                    side,
                    vector,
                )
            )
    seeds = list(deterministic)
    if config.shooting.seed_policy == "gaussian":
        generator = np.random.default_rng(config.shooting.random_seed)
        for base in deterministic:
            sigma = np.concatenate(
                (
                    np.maximum(0.2 * base.vector[:count], 0.5),
                    np.full(count, math.radians(4.0)),
                )
            )
            for sample_index in range(config.shooting.gaussian_samples_per_seed):
                vector = np.clip(
                    generator.normal(base.vector, sigma),
                    lower + 1.0e-6,
                    upper - 1.0e-6,
                )
                seeds.append(
                    ManeuverSeed(
                        variant.variant_id,
                        f"{base.seed_id}_gaussian_{sample_index}",
                        base.turn_side,
                        vector,
                        False,
                    )
                )
    return tuple(seeds)


def _prototype_optimize_maneuver(
    start, goal, geometry, collision_checker, config, deadline, *, initial_steering=0.0
) -> ShootingAttempt:
    parked = _parked_seed_state(goal, geometry, config)
    lower, upper = _bounds(collision_checker, geometry, config)
    evaluations = 0

    def residual(z):
        nonlocal evaluations
        if time.perf_counter() >= deadline:
            raise ShootingDeadline
        evaluations += 1
        lengths, steering = z[:6], z[6:]
        rate = config.steering_dynamics.maximum_steering_change_per_metre
        forward = rollout(start, tuple((float(lengths[i]), float(steering[i])) for i in range(3)), geometry, max(float(max(lengths[:3]))/config.shooting.samples_per_segment, 1.0e-9), initial_steering=initial_steering, maximum_steering_change_per_metre=rate)
        escape = rollout(parked, tuple((float(lengths[i]), float(steering[i])) for i in range(3, 6)), geometry, max(float(max(lengths[3:]))/config.shooting.samples_per_segment, 1.0e-9), initial_steering=0.0, maximum_steering_change_per_metre=rate)
        a, b = forward[-1], escape[-1]
        values = [
            config.shooting.position_residual_scale*(a.x1-b.x1),
            config.shooting.position_residual_scale*(a.y1-b.y1),
            config.shooting.yaw_residual_scale*wrap_to_pi(a.psi1-b.psi1),
            config.shooting.yaw_residual_scale*wrap_to_pi(a.psi2-b.psi2),
        ]
        for state in (*forward[1:], *escape[1:]):
            clearance = collision_checker.state_occupancy_clearance(state, geometry)
            values.append(config.shooting.clearance_residual_scale * max(0.0, config.shooting.desired_clearance_m-clearance))
            soft_limit = config.fallback.maximum_articulation_rad-config.shooting.articulation_soft_margin_rad
            values.append(config.shooting.articulation_residual_scale * max(0.0, abs(state.gamma)-soft_limit))
        return np.asarray(values, dtype=float)

    timed_out = False
    for seed in geometry_seeds(start, parked, geometry, collision_checker, config):
        try:
            solved = least_squares(
                residual, seed, bounds=(lower, upper), method="trf", jac="2-point",
                diff_step=config.shooting.relative_difference_step,
                max_nfev=config.shooting.maximum_function_evaluations,
                ftol=config.shooting.function_tolerance, xtol=1.0e-8, gtol=1.0e-8,
                x_scale=1.0, loss="linear", f_scale=1.0,
            )
        except ShootingDeadline:
            timed_out = True
            break
        controls = execution_controls(solved.x)
        validation = validate_controls(
            start, goal, controls, geometry, collision_checker, config,
            initial_steering=initial_steering,
        )
        if validation.valid:
            return ShootingAttempt(controls, 0.5*float(np.dot(solved.fun, solved.fun)), evaluations, False)
    return ShootingAttempt(None, None, evaluations, timed_out)


def optimize_maneuver(
    start, goal, geometry, collision_checker, config, deadline, *,
    initial_steering=0.0, variant_id=None,
):
    """Dispatch to the explicit manoeuvre-variant shooting solver."""
    from .cascade_solver import optimize_maneuver as solve

    return solve(
        start, goal, geometry, collision_checker, config, deadline,
        initial_steering=initial_steering, variant_id=variant_id,
    )


__all__ = [
    "CascadeValidation", "MANEUVER_VARIANTS", "ManeuverSeed", "ManeuverVariant",
    "SeedAttemptDiagnostic", "Segment", "ShootingAttempt", "control_gear_order",
    "dense_applied_steering_profile", "dense_held_steering_profile",
    "execution_controls", "expanded_controls",
    "geometry_seeds", "maneuver_bounds", "maneuver_execution_controls",
    "maneuver_seeds", "optimize_maneuver", "reverse_goal_out_controls",
    "rk4_step", "rollout", "segment_endpoints", "steering_rate_feasible",
    "steering_seam_continuous", "validate_controls",
]
