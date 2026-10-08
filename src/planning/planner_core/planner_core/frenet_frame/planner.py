"""Direction-aware geometric Frenet prototype planner."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..common import (
    PlannerGeometry,
    PlannerState,
    trailer_rear_axle_position,
    wrap_to_pi,
)
from ..common.baseline_authority import HARD_ARTICULATION_LIMIT_RAD
from .articulated_reconstruction import reconstruct_articulated_candidate
from .candidate import FrenetCandidate
from .candidate_generator import generate_candidate_set
from .coordinate_transform import cartesian_to_frenet
from .costs import (
    calculate_candidate_cost,
    check_candidate_circle_collision,
    select_best_candidate,
)
from .reference import (
    REVERSE,
    FrenetReference,
    build_frenet_reference,
    sample_reference_at_station,
)

_HEADING_SINGULARITY_COSINE = 1.0e-6
_CURVATURE_OFFSET_SINGULARITY = 1.0e-9


@dataclass(frozen=True)
class FrenetParameters:
    """Prototype sampling, hard kinematic limits, and geometric costs."""

    planning_horizon: float = 25.0
    terminal_offsets: tuple[float, ...] = tuple(np.arange(-3.0, 3.01, 0.5))
    num_points: int = 251
    offset_weight: float = 1.0
    smoothness_weight: float = 10.0
    terminal_weight: float = 5.0
    maximum_steering_angle: float = 0.523599
    max_abs_gamma: float = HARD_ARTICULATION_LIMIT_RAD
    x2_position_residual_tolerance: float = 0.01
    psi2_residual_tolerance: float = 0.01
    kinematic_replay_tolerance: float = 1.0e-10
    minimum_candidate_interval_length: float = 1.0e-6
    propagation_distance_tolerance: float = 1.0e-9
    max_x1_travel_per_interval: float = 1.0
    reconstruction_iteration_limit: int = 30
    reconstruction_convergence_tolerance: float = 1.0e-10

    def __post_init__(self) -> None:
        positive = {
            "maximum_steering_angle": self.maximum_steering_angle,
            "max_abs_gamma": self.max_abs_gamma,
            "x2_position_residual_tolerance": (
                self.x2_position_residual_tolerance
            ),
            "psi2_residual_tolerance": (
                self.psi2_residual_tolerance
            ),
            "kinematic_replay_tolerance": self.kinematic_replay_tolerance,
            "minimum_candidate_interval_length": (
                self.minimum_candidate_interval_length
            ),
            "propagation_distance_tolerance": (
                self.propagation_distance_tolerance
            ),
            "max_x1_travel_per_interval": (
                self.max_x1_travel_per_interval
            ),
            "reconstruction_convergence_tolerance": (
                self.reconstruction_convergence_tolerance
            ),
        }
        for name, value in positive.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if self.maximum_steering_angle >= 0.5 * math.pi:
            raise ValueError("maximum_steering_angle must be less than pi/2")
        if self.max_abs_gamma > math.pi:
            raise ValueError("max_abs_gamma must not exceed pi")
        if (
            self.propagation_distance_tolerance
            > self.max_x1_travel_per_interval
        ):
            raise ValueError(
                "propagation_distance_tolerance must not exceed maximum travel"
            )
        if (
            isinstance(self.reconstruction_iteration_limit, bool)
            or not isinstance(self.reconstruction_iteration_limit, int)
            or self.reconstruction_iteration_limit <= 0
        ):
            raise ValueError(
                "reconstruction_iteration_limit must be a positive integer"
            )


@dataclass(frozen=True)
class _InitialFrenetState:
    station: float
    lateral_offset: float
    d_prime: float
    heading_error: float


def _calculate_initial_frenet_state(
    state: PlannerState,
    geometry: PlannerGeometry,
    reference: FrenetReference,
) -> _InitialFrenetState:
    """Project an authoritative truck-origin state into direction-aware Frenet."""

    if not isinstance(state, PlannerState):
        raise ValueError("invalid current-state geometry: PlannerState is required")
    if not isinstance(geometry, PlannerGeometry):
        raise ValueError("invalid current-state geometry: PlannerGeometry is required")
    state_values = (state.x1, state.y1, state.psi1, state.psi2)
    if not all(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        for value in state_values
    ):
        raise ValueError(
            "invalid current-state geometry: all state values must be finite"
        )
    state_direction = REVERSE if state.reverse else 1.0
    if state_direction != reference.direction:
        raise ValueError(
            "invalid current-state geometry: state direction does not match "
            "the global reference"
        )

    x2, y2 = trailer_rear_axle_position(state, geometry)
    if not math.isfinite(x2) or not math.isfinite(y2):
        raise ValueError(
            "invalid current-state geometry: trailer rear axle is not finite"
        )
    start_s, start_d = cartesian_to_frenet(x2, y2, reference)
    sample = sample_reference_at_station(start_s, reference)
    current_motion_yaw = wrap_to_pi(
        state.psi2
        + (math.pi if reference.direction == REVERSE else 0.0)
    )
    heading_error = wrap_to_pi(current_motion_yaw - sample.motion_yaw)
    if abs(math.cos(heading_error)) <= _HEADING_SINGULARITY_COSINE:
        raise ValueError(
            "Frenet heading singularity: motion heading is near plus or minus pi/2"
        )
    curvature_offset_factor = 1.0 - sample.curvature * start_d
    if abs(curvature_offset_factor) <= _CURVATURE_OFFSET_SINGULARITY:
        raise ValueError(
            "Frenet curvature-offset singularity: 1 - curvature * offset is zero"
        )
    return _InitialFrenetState(
        station=start_s,
        lateral_offset=start_d,
        d_prime=curvature_offset_factor * math.tan(heading_error),
        heading_error=heading_error,
    )


class FrenetPlanner:
    """Generate and rank geometric trailer-rear-axle candidates."""

    supports_articulated_trajectory = False

    def __init__(self, parameters: FrenetParameters | None = None):
        self.params = parameters or FrenetParameters()
        self.last_error = ""
        self.last_candidates: tuple[FrenetCandidate, ...] = ()

    def plan(
        self,
        current_state: PlannerState,
        geometry: PlannerGeometry,
        global_path,
        *,
        circular_obstacles: tuple[tuple[float, float, float, float], ...] = (),
    ) -> FrenetCandidate | None:
        """Run one prototype cycle using authoritative state and geometry."""

        self.last_error = ""
        self.last_candidates = ()
        try:
            reference = build_frenet_reference(global_path)
            initial = _calculate_initial_frenet_state(
                current_state, geometry, reference
            )
            candidates = generate_candidate_set(
                start_s=initial.station,
                start_d=initial.lateral_offset,
                start_d_prime=initial.d_prime,
                planning_horizon=self.params.planning_horizon,
                terminal_offsets=self.params.terminal_offsets,
                reference=reference,
                num_points=self.params.num_points,
            )
        except (TypeError, ValueError) as exc:
            self.last_error = str(exc)
            return None

        if not candidates:
            self.last_error = "no generated candidates"
            return None
        for candidate in candidates:
            if candidate.feasible:
                reconstruction = reconstruct_articulated_candidate(
                    current_state,
                    geometry,
                    candidate,
                    maximum_steering=self.params.maximum_steering_angle,
                    max_abs_gamma=self.params.max_abs_gamma,
                    x2_position_tolerance=(
                        self.params.x2_position_residual_tolerance
                    ),
                    psi2_tolerance=(
                        self.params.psi2_residual_tolerance
                    ),
                    replay_tolerance=self.params.kinematic_replay_tolerance,
                    minimum_interval_length=(
                        self.params.minimum_candidate_interval_length
                    ),
                    propagation_distance_tolerance=(
                        self.params.propagation_distance_tolerance
                    ),
                    max_x1_travel_per_interval=(
                        self.params.max_x1_travel_per_interval
                    ),
                    solver_iteration_limit=(
                        self.params.reconstruction_iteration_limit
                    ),
                    solver_convergence_tolerance=(
                        self.params.reconstruction_convergence_tolerance
                    ),
                )
                candidate.reconstruction = reconstruction
                if not reconstruction.success:
                    candidate.feasible = False
                    candidate.cost = float("inf")
                    candidate.invalid_reason = reconstruction.failure_reason
            if candidate.feasible:
                for obstacle_x, obstacle_y, radius, margin in circular_obstacles:
                    check_candidate_circle_collision(
                        candidate, obstacle_x, obstacle_y, radius, margin
                    )
                    if candidate.collision:
                        break
            calculate_candidate_cost(
                candidate,
                offset_weight=self.params.offset_weight,
                smoothness_weight=self.params.smoothness_weight,
                terminal_weight=self.params.terminal_weight,
            )
        self.last_candidates = tuple(candidates)
        try:
            return select_best_candidate(candidates)
        except RuntimeError:
            invalid_reason = next(
                (
                    candidate.invalid_reason
                    for candidate in candidates
                    if candidate.invalid_reason
                ),
                "",
            )
            self.last_error = invalid_reason or "no valid candidate"
            return None
