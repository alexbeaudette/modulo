"""Gaussian maneuver shooting followed by the shared Python Hybrid A*.

The source maneuver has three forward constant-steering segments followed by
three reverse segments. Steering changes are explicit stopped intervals, as in
the standalone package's stop-and-steer execution policy. Accepted missions use
the repository's shared propagation, footprint checks, and parking contract.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

from planner_core.common import (
    OccupancyGridCollisionChecker, ParkingGoalEvaluation, ParkingGoalRegion,
    PlannerGeometry, PlannerState, propagate_steering,
)
from planner_core.full_mission_repair.types import MissionTrajectory, MissionValidationResult
from planner_core.full_mission_repair.validation import validate_control_mission
from planner_core.v4.planner import V4MissionPlanner, V4PlanResult, V4ReplayParameters

from .config import V5GaussianConfig
from .shooting import ShootingResult, solve_gaussian


@dataclass(frozen=True)
class V5GaussianPlanResult:
    success: bool
    stage: str
    trajectory: MissionTrajectory | None
    validation: MissionValidationResult | None
    terminal: ParkingGoalEvaluation | None
    failure_reason: str
    runtime_seconds: float
    random_seed: int
    shooting: ShootingResult | None = None
    fallback_result: V4PlanResult | None = None
    planner_version: str = "v5-gaussian"


def build_stop_and_steer_trajectory(
    start: PlannerState,
    controls,
    geometry: PlannerGeometry,
    replay: V4ReplayParameters,
    initial_steering: float = 0.0,
) -> MissionTrajectory:
    """Convert signed truck-distance controls without inventing steering jumps.

    A zero-distance interval records the physical time needed to steer while
    stopped. Direction changes require a stop in any subsequent time profile.
    This trajectory is geometric/control evidence, not a timed MPC reference.
    """

    states = [start]
    steering, distances, directions, durations = [], [], [], []
    previous = float(initial_steering)
    for signed_distance, target in controls:
        if not math.isfinite(signed_distance) or not math.isfinite(target):
            raise ValueError("shooting controls must be finite")
        if abs(target) > replay.maximum_steering + replay.steering_limit_comparison_tolerance:
            raise ValueError("shooting steering exceeds configured limit")
        if signed_distance == 0.0:
            continue
        if target != previous:
            steering.append(float(target))
            distances.append(0.0)
            directions.append(-1 if states[-1].reverse else 1)
            durations.append(abs(target - previous) / replay.stationary_steering_rate)
            states.append(states[-1])
        count = max(1, math.ceil(abs(signed_distance) / replay.dense_replay_resolution))
        step = signed_distance / count
        for _ in range(count):
            states.append(propagate_steering(states[-1], target, step, geometry))
            steering.append(float(target))
            distances.append(abs(step))
            directions.append(-1 if step < 0 else 1)
            durations.append(0.0)
        previous = float(target)
    return MissionTrajectory(
        tuple(states), tuple(steering), tuple(distances), tuple(directions),
        float(initial_steering), tuple(durations),
    )


def _switch_history_valid(trajectory, start, initial_distance, minimum_distance):
    """Audit the supplied pre-mission history as well as every internal cusp."""

    distance_since_switch = minimum_distance if initial_distance is None else initial_distance
    previous = -1 if start.reverse else 1
    for distance, direction in zip(trajectory.travel_increments, trajectory.directions):
        if direction != previous:
            if distance_since_switch + 1e-12 < minimum_distance:
                return False
            distance_since_switch = 0.0
        distance_since_switch += distance
        previous = direction
    return True


class V5GaussianMissionPlanner:
    """Opt-in standalone-style Gaussian cascade with native mission contracts."""

    def __init__(self, geometry, collision_checker, *, configuration=None):
        if not isinstance(geometry, PlannerGeometry):
            raise TypeError("geometry must be PlannerGeometry")
        if not isinstance(collision_checker, OccupancyGridCollisionChecker):
            raise TypeError("collision_checker must be OccupancyGridCollisionChecker")
        if configuration is None:
            defaults = V5GaussianConfig()
            limit = collision_checker.config.max_abs_gamma
            configuration = replace(
                defaults,
                replay=replace(defaults.replay, maximum_articulation=limit),
                fallback=replace(defaults.fallback, maximum_articulation=limit),
            )
        if not isinstance(configuration, V5GaussianConfig):
            raise TypeError("configuration must be V5GaussianConfig")
        if not math.isclose(
            collision_checker.config.max_abs_gamma,
            configuration.replay.maximum_articulation, rel_tol=0, abs_tol=1e-12,
        ):
            raise ValueError("collision checker articulation limit must match V5 configuration")
        self.geometry = geometry
        self.collision_checker = collision_checker
        self.configuration = configuration

    def plan(
        self, start, goal, *, initial_steering=0.0, initial_distance_since_switch=None,
        profiling_enabled=False, cancel_requested=None, progress_callback=None,
    ) -> V5GaussianPlanResult:
        begun = time.perf_counter()
        config = self.configuration
        limits = config.replay
        if not isinstance(start, PlannerState):
            raise TypeError("start must be PlannerState")
        if not isinstance(goal, ParkingGoalRegion):
            raise TypeError("goal must be ParkingGoalRegion")
        if goal.geometry != self.geometry:
            raise ValueError("parking goal geometry must match planner geometry")
        for state in (start, goal.nominal_state):
            if not all(math.isfinite(value) for value in (state.x1, state.y1, state.psi1, state.psi2)):
                raise ValueError("start and nominal goal must be finite")
        if not math.isfinite(initial_steering) or abs(initial_steering) > limits.maximum_steering:
            raise ValueError("initial steering exceeds configured limit")
        if initial_distance_since_switch is not None and (
            not math.isfinite(initial_distance_since_switch) or initial_distance_since_switch < 0
        ):
            raise ValueError("initial distance since switch must be finite and nonnegative")

        def cancelled():
            return cancel_requested is not None and cancel_requested()

        def result(stage, *, trajectory=None, validation=None, terminal=None,
                   reason="", shooting=None, fallback=None):
            return V5GaussianPlanResult(
                success=trajectory is not None, stage=stage, trajectory=trajectory,
                validation=validation, terminal=terminal, failure_reason=reason,
                runtime_seconds=time.perf_counter() - begun, random_seed=config.random_seed,
                shooting=shooting, fallback_result=fallback,
            )

        if cancelled():
            return result("preflight", reason="cancelled_before_planning")
        invalid = self.collision_checker.state_invalid_reason(start, self.geometry)
        if invalid:
            return result("preflight", reason=invalid)

        accepted = None
        last_validation = None
        last_terminal = None
        last_rejection = ""

        def accept_candidate(controls):
            nonlocal accepted, last_validation, last_terminal, last_rejection
            last_validation = None
            last_terminal = None
            if cancelled():
                last_rejection = "cancelled"
                return False
            trajectory = build_stop_and_steer_trajectory(
                start, controls, self.geometry, limits, initial_steering,
            )
            if not _switch_history_valid(
                trajectory, start, initial_distance_since_switch, limits.minimum_direction_switch_distance,
            ):
                last_rejection = "minimum_switch_distance_not_met"
                return False
            last_validation = validate_control_mission(
                start, trajectory.steering, trajectory.travel_increments,
                trajectory.directions, self.geometry, self.collision_checker,
                initial_steering=initial_steering,
                stationary_steering_durations=trajectory.stationary_steering_durations,
                stationary_steering_rate=limits.stationary_steering_rate,
                maximum_steering=limits.maximum_steering,
                steering_limit_comparison_tolerance=limits.steering_limit_comparison_tolerance,
                maximum_steering_change_per_metre=limits.maximum_steering_change_per_metre,
                maximum_articulation=limits.maximum_articulation,
                minimum_direction_switch_distance=limits.minimum_direction_switch_distance,
                expected_states=trajectory.states,
                replay_tolerance=limits.replay_tolerance,
                propagation_resolution=limits.dense_replay_resolution,
            )
            if not last_validation.valid:
                last_rejection = last_validation.conflict.reason
                return False
            last_terminal = goal.evaluate(
                last_validation.states[-1],
                steering=trajectory.steering[-1] if trajectory.steering else initial_steering,
                arrival_direction=trajectory.directions[-1] if trajectory.directions else (-1 if start.reverse else 1),
                stopped=True, collision_checker=self.collision_checker,
            )
            if not last_terminal.parking_region_reached:
                last_rejection = last_terminal.rejection_reason
                return False
            if cancelled():
                last_rejection = "cancelled"
                return False
            accepted = trajectory
            last_rejection = ""
            return True

        # An already parked request needs no direction change or optimizer.
        if goal.evaluate(
            start, steering=initial_steering, arrival_direction=-1 if start.reverse else 1,
            stopped=True, collision_checker=self.collision_checker,
        ).parking_region_reached and accept_candidate(()):
            return result("preflight", trajectory=accepted, validation=last_validation, terminal=last_terminal)

        shooting = None
        if config.shooting_seconds > 0 and goal.requested_arrival_direction == -1:
            shooting = solve_gaussian(
                start, goal, self.geometry, self.collision_checker, config,
                deadline=begun + min(config.shooting_seconds, config.total_seconds),
                accept_candidate=accept_candidate, cancel_requested=cancel_requested,
            )
            if last_rejection:
                shooting = replace(shooting, last_rejection=last_rejection)
            if cancelled() or shooting.cancelled:
                return result("gaussian_shooting", reason="cancelled", shooting=shooting)
            if accepted is not None:
                return result(
                    "gaussian_shooting", trajectory=accepted, validation=last_validation,
                    terminal=last_terminal, shooting=shooting,
                )

        if cancelled():
            return result("hybrid_astar", reason="cancelled", shooting=shooting)
        remaining = config.total_seconds - (time.perf_counter() - begun)
        if remaining <= 0:
            return result(
                "gaussian_shooting" if shooting is not None else "hybrid_astar",
                reason="cascade_budget_exhausted", shooting=shooting,
                validation=last_validation, terminal=last_terminal,
            )
        fallback = V4MissionPlanner(
            self.geometry, self.collision_checker,
            search_parameters=replace(
                config.fallback,
                time_limit_seconds=min(remaining, config.fallback.time_limit_seconds),
            ),
            replay_parameters=limits,
        ).plan(
            start, goal, initial_steering=initial_steering,
            initial_distance_since_switch=initial_distance_since_switch,
            profiling_enabled=profiling_enabled, cancel_requested=cancel_requested,
            progress_callback=progress_callback,
        )
        if cancelled():
            return result("hybrid_astar", reason="cancelled", shooting=shooting, fallback=fallback)
        if fallback.success and not _switch_history_valid(
            fallback.trajectory, start, initial_distance_since_switch, limits.minimum_direction_switch_distance,
        ):
            return result(
                "hybrid_astar", reason="minimum_switch_distance_not_met",
                shooting=shooting, fallback=fallback,
            )
        return result(
            "hybrid_astar", trajectory=fallback.trajectory if fallback.success else None,
            validation=fallback.validation, terminal=fallback.terminal,
            reason=fallback.failure_reason, shooting=shooting, fallback=fallback,
        )


__all__ = ["V5GaussianMissionPlanner", "V5GaussianPlanResult", "build_stop_and_steer_trajectory"]
