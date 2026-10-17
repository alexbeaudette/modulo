"""Report-driven cascade around the native C++ Hybrid A* fallback."""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from planner_core.common import PlannerGeometry, PlannerState
from planner_core.full_mission_repair.types import MissionTrajectory

from .cascade import (
    CascadeValidation,
    Segment,
    dense_applied_steering_profile,
    expanded_controls,
    rollout,
    steering_rate_feasible,
    validate_controls,
)
from .cascade_solver import optimize_maneuver
from .config import CppHybridAStarV2Config
from .native import NativePlanner
from .local_connectors import LocalConnectorScheduler
from .timing import TimedReferencePoint, time_parameterize


@dataclass(frozen=True)
class CppHybridAStarV2PlanResult:
    success: bool
    stage: str
    trajectory: MissionTrajectory | None
    validation: CascadeValidation | None
    terminal: object | None
    physical_segments: tuple[Segment, ...]
    timed_reference: tuple[TimedReferencePoint, ...]
    path_length_m: float
    shooting_objective: float | None
    search_cost: float | None
    search_counters: dict[str, int]
    shooting_evaluations: int
    failure_reason: str
    runtime_seconds: float
    retained_branch: object | None = None
    connector_attempts: tuple[object, ...] = ()


def _collapse(controls: tuple[Segment, ...]) -> tuple[Segment, ...]:
    merged: list[Segment] = []
    for distance, steering in controls:
        if abs(distance) <= 1.0e-12:
            continue
        if (
            merged
            and (merged[-1][0] < 0.0) == (distance < 0.0)
            and abs(merged[-1][1]-steering) < 1.0e-7
        ):
            merged[-1] = (merged[-1][0]+distance, steering)
        else:
            merged.append((distance, steering))
    return tuple(merged)


class CppHybridAStarV2MissionPlanner:
    """Try six-segment shooting, then spend the remaining budget in C++."""

    def __init__(self, geometry, collision_checker, *, configuration=None, library_path=None):
        if not isinstance(geometry, PlannerGeometry):
            raise TypeError("geometry must be PlannerGeometry")
        self.geometry = geometry
        self.collision_checker = collision_checker
        self.configuration = configuration or CppHybridAStarV2Config()
        if not isinstance(self.configuration, CppHybridAStarV2Config):
            raise TypeError("configuration must be CppHybridAStarV2Config")
        if not math.isclose(
            collision_checker.config.max_abs_gamma,
            self.configuration.fallback.maximum_articulation_rad,
            abs_tol=1.0e-12,
        ):
            raise ValueError("collision checker articulation limit differs from V2 configuration")
        self._library_path = library_path
        self._native = None

    @property
    def native(self):
        if self._native is None:
            self._native = NativePlanner(self._library_path)
        return self._native

    def plan(
        self,
        start,
        goal,
        *,
        initial_steering=0.0,
        initial_distance_since_switch=None,
        profiling_enabled=False,
        cancel_requested=None,
        progress_callback=None,
    ):
        del initial_distance_since_switch, profiling_enabled
        begun = time.perf_counter()
        config = self.configuration
        if not isinstance(start, PlannerState):
            raise TypeError("start must be PlannerState")
        if not math.isfinite(initial_steering) or abs(initial_steering) > config.fallback.maximum_steering_rad+1.0e-12:
            raise ValueError("initial steering exceeds configured steering limit")
        invalid = self.collision_checker.state_invalid_reason(start, self.geometry)
        if invalid:
            return self._failure("preflight", invalid, begun)
        if cancel_requested is not None and cancel_requested():
            return self._failure("preflight", "cancelled_before_planning", begun)

        shooting = None
        controls: tuple[Segment, ...] | None = None
        stage = "shooting"
        local_scheduler = None
        if config.local_connectors.enabled:
            local_scheduler = self._create_local_scheduler(goal)
        if (
            config.shooting.enabled
            and not config.local_connectors.enabled
            and goal.requested_arrival_direction == -1
        ):
            shooting_deadline = begun + min(
                config.budgets.total_seconds, config.budgets.shooting_seconds
            )
            shooting = optimize_maneuver(
                start,
                goal,
                self.geometry,
                self.collision_checker,
                config,
                shooting_deadline,
                initial_steering=float(initial_steering),
            )
            controls = shooting.controls

        counters: dict[str, int] = {}
        search_cost = None
        native_message = ""
        if controls is None:
            stage = "hybrid_astar"
            remaining = config.budgets.total_seconds - (time.perf_counter()-begun)
            if remaining <= 0.0:
                return self._failure(
                    stage,
                    "no validated complete parking path: cascade budget exhausted",
                    begun,
                    shooting=shooting,
                )
            fallback = replace(
                config.fallback,
                budgets=replace(config.fallback.budgets, wall_time_seconds=remaining),
            )
            request = SimpleNamespace(
                start=start,
                geometry=self.geometry,
                collision_checker=self.collision_checker,
            )
            native_config = replace(config, fallback=fallback)
            native = self.native.plan(
                request,
                goal,
                native_config,
                float(initial_steering),
                candidate_callback=local_scheduler,
                **self._native_plan_options(local_scheduler),
            )
            counters = native.counters
            native_message = native.message
            if progress_callback is not None:
                progress_callback(
                    counters.get("processed_expansions", 0),
                    fallback.budgets.maximum_expansions,
                )
            if (
                native.success
                and native.final_replay_valid
                and native.steering_rate_evaluated
            ):
                # Native controls are the dense applied steering history. Keep
                # every interval: collapsing can make an early slew violation
                # appear feasible by assigning it a longer combined distance.
                controls = tuple(native.controls)
            else:
                retained_branch = None
                if (
                    native.controls
                    and len(native.states) == len(native.controls) + 1
                ):
                    retained_branch = SimpleNamespace(
                        states=tuple(PlannerState(*state) for state in native.states),
                        steering_profile=tuple(
                            steering for _, steering in native.controls
                        ),
                        travel_increments=tuple(
                            abs(distance) for distance, _ in native.controls
                        ),
                        directions=tuple(
                            -1 if distance < 0.0 else 1
                            for distance, _ in native.controls
                        ),
                        stationary_steering_durations=(0.0,) * len(native.controls),
                        initial_steering=float(initial_steering),
                        label=(
                            native.retained_branch_label
                            or "best_overall_explored"
                        ),
                        terminal_status="retained_native_branch",
                        depth=len(native.controls),
                        terminal_direction=(
                            -1 if native.controls[-1][0] < 0.0 else 1
                        ),
                    )
                return self._failure(
                    stage,
                    native_message or "no validated complete parking path",
                    begun,
                    shooting=shooting,
                    counters=counters,
                    controls=native.controls,
                    retained_branch=retained_branch,
                    connector_attempts=(
                        () if local_scheduler is None else tuple(local_scheduler.attempts)
                    ),
                )

        controls_are_applied = stage == "hybrid_astar" or bool(
            shooting is not None and shooting.controls_are_applied
        )
        if not controls_are_applied:
            controls = _collapse(tuple(controls))
        validation = validate_controls(
            start, goal, controls, self.geometry, self.collision_checker, config,
            initial_steering=float(initial_steering),
            controls_are_applied=controls_are_applied,
        )
        if not validation.valid:
            return self._failure(
                stage,
                f"no validated complete parking path: {validation.reason}",
                begun,
                shooting=shooting,
                counters=counters,
                controls=controls,
                validation=validation,
                connector_attempts=(
                    () if local_scheduler is None else tuple(local_scheduler.attempts)
                ),
            )
        mission_step = config.fallback.propagation.resolution_m
        if controls_are_applied:
            mission_controls = dense_applied_steering_profile(
                controls,
                mission_step,
                initial_steering=float(initial_steering),
            )
        else:
            mission_controls = expanded_controls(
                controls,
                mission_step,
                initial_steering=float(initial_steering),
                maximum_steering_change_per_metre=(
                    config.steering_dynamics.maximum_steering_change_per_metre
                ),
            )
        if not steering_rate_feasible(
            mission_controls,
            float(initial_steering),
            config.steering_dynamics.maximum_steering_change_per_metre,
        ):
            return self._failure(
                stage,
                "no validated complete parking path: exported_steering_rate_limit_exceeded",
                begun,
                shooting=shooting,
                counters=counters,
                controls=mission_controls,
                validation=validation,
                connector_attempts=(
                    () if local_scheduler is None else tuple(local_scheduler.attempts)
                ),
            )
        mission_states = rollout(
            start, mission_controls, self.geometry, mission_step
        )
        steering = tuple(value[1] for value in mission_controls)
        travel = tuple(abs(value[0]) for value in mission_controls)
        directions = tuple(
            -1 if value[0] < 0.0 else 1 for value in mission_controls
        )
        trajectory = MissionTrajectory(
            mission_states, steering, travel, directions, float(initial_steering)
        )
        timed = time_parameterize(
            start, controls, self.geometry, config.timing,
            initial_steering=float(initial_steering),
            controls_are_applied=controls_are_applied,
        )
        terminal = goal.evaluate(
            validation.states[-1],
            steering=steering[-1] if steering else float(initial_steering),
            arrival_direction=validation.final_direction,
            stopped=True,
            collision_checker=self.collision_checker,
        )
        if not bool(getattr(terminal, "parking_region_reached", False)):
            return self._failure(
                stage,
                "no validated complete parking path: authoritative_goal_rejected",
                begun,
                shooting=shooting,
                counters=counters,
                controls=controls,
                validation=validation,
                connector_attempts=(
                    () if local_scheduler is None else tuple(local_scheduler.attempts)
                ),
            )
        return CppHybridAStarV2PlanResult(
            True,
            stage,
            trajectory,
            validation,
            terminal,
            controls,
            timed,
            sum(abs(value[0]) for value in controls),
            shooting.objective if shooting else None,
            search_cost,
            counters,
            shooting.evaluations if shooting else 0,
            "",
            time.perf_counter()-begun,
            None,
            () if local_scheduler is None else tuple(local_scheduler.attempts),
        )

    def _create_local_scheduler(self, goal):
        """Build the native-callback connector scheduler for one plan call."""
        return LocalConnectorScheduler(
            goal, self.geometry, self.collision_checker, self.configuration
        )

    def _native_plan_options(self, local_scheduler):
        """Extra native planning options; V2/V3 add none."""
        del local_scheduler
        return {}

    def _failure(
        self,
        stage,
        reason,
        begun,
        *,
        shooting=None,
        counters=None,
        controls=(),
        validation=None,
        retained_branch=None,
        connector_attempts=(),
    ):
        return CppHybridAStarV2PlanResult(
            False,
            stage,
            None,
            validation,
            None,
            tuple(controls),
            (),
            sum(abs(value[0]) for value in controls),
            shooting.objective if shooting else None,
            None,
            dict(counters or {}),
            shooting.evaluations if shooting else 0,
            reason,
            time.perf_counter()-begun,
            retained_branch,
            tuple(connector_attempts),
        )


def write_timed_reference_csv(path, reference):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("t", "x_r", "y_r", "theta_t", "theta_l", "v", "alpha"))
        for row in reference:
            writer.writerow((
                row.time_s, row.state.x1, row.state.y1, row.state.psi1,
                row.state.psi2, row.velocity_mps, row.steering_rad,
            ))


__all__ = [
    "CppHybridAStarV2MissionPlanner", "CppHybridAStarV2PlanResult",
    "write_timed_reference_csv",
]
