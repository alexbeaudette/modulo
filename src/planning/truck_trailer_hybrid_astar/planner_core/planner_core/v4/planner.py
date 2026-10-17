"""Direct articulated Hybrid A* mission planning for planner V4.

V4 has no Frenet prefix, repair boundary, suffix, or recovery stage. One
physical search starts at the requested articulated state and ends at the
requested parking region; its controls are densely replayed before acceptance.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

from ..articulated_state_space import (
    ArticulatedPlanResult,
    ArticulatedSearchRoot,
    ArticulatedStateSpaceParameters,
    ArticulatedStateSpacePlanner,
)
from ..common import OccupancyGridCollisionChecker, PlannerGeometry, PlannerState
from ..common.parking_goal import ParkingGoalEvaluation, ParkingGoalRegion
from ..full_mission_repair.types import MissionTrajectory, MissionValidationResult
from ..full_mission_repair.validation import validate_control_mission
from .semantic_parking_cost import SemanticParkingCostMap


@dataclass(frozen=True)
class V4ReplayParameters:
    """Hard complete-mission replay limits used after V4 search."""

    maximum_steering: float = math.radians(30.0)
    steering_limit_comparison_tolerance: float = 1.0e-6
    maximum_steering_change_per_metre: float = 0.35
    stationary_steering_rate: float = math.radians(20.0)
    maximum_articulation: float = math.radians(68.75)
    minimum_direction_switch_distance: float = 0.5
    dense_replay_resolution: float = 0.15
    replay_tolerance: float = 1.0e-9


@dataclass(frozen=True)
class V4PlanResult:
    """Search evidence and the only trajectory V4 is allowed to publish."""

    search: ArticulatedPlanResult
    trajectory: MissionTrajectory | None
    validation: MissionValidationResult | None
    terminal: ParkingGoalEvaluation | None
    success: bool
    failure_reason: str
    runtime_seconds: float


class _DirectArticulatedStateSpacePlanner(ArticulatedStateSpacePlanner):
    """Require the V4 set-valued parking goal contract."""

    def _validate_common_inputs(self, goal, checker) -> None:
        if not isinstance(goal, ParkingGoalRegion):
            raise TypeError("V4 goal must be ParkingGoalRegion")
        if not isinstance(checker, OccupancyGridCollisionChecker):
            raise TypeError("collision_checker must be OccupancyGridCollisionChecker")
        if abs(goal.terminal_steering) > self.parameters.maximum_steering:
            raise ValueError("terminal steering exceeds the steering limit")


class V4MissionPlanner:
    """Plan and validate a complete mission using articulated Hybrid A* only."""

    def __init__(
        self,
        geometry: PlannerGeometry,
        collision_checker: OccupancyGridCollisionChecker,
        *,
        search_parameters: ArticulatedStateSpaceParameters | None = None,
        replay_parameters: V4ReplayParameters | object | None = None,
        semantic_cost_evaluator: SemanticParkingCostMap | None = None,
    ) -> None:
        if not isinstance(geometry, PlannerGeometry):
            raise TypeError("geometry must be PlannerGeometry")
        if not isinstance(collision_checker, OccupancyGridCollisionChecker):
            raise TypeError("collision_checker must be OccupancyGridCollisionChecker")
        self.geometry = geometry
        self.collision_checker = collision_checker
        self.search_parameters = search_parameters or ArticulatedStateSpaceParameters()
        self.replay_parameters = replay_parameters or V4ReplayParameters()
        if semantic_cost_evaluator is not None and not isinstance(semantic_cost_evaluator, SemanticParkingCostMap):
            raise TypeError("semantic_cost_evaluator must be SemanticParkingCostMap")
        if semantic_cost_evaluator is not None:
            if semantic_cost_evaluator.geometry != geometry:
                raise ValueError("semantic cost geometry must match planner geometry")
            if semantic_cost_evaluator.grid != collision_checker.grid:
                raise ValueError("semantic cost grid must match collision grid")
        self.semantic_cost_evaluator = semantic_cost_evaluator

    def plan(
        self,
        start: PlannerState,
        goal: ParkingGoalRegion,
        *,
        initial_steering: float = 0.0,
        initial_distance_since_switch: float | None = None,
        profiling_enabled: bool = False,
        cancel_requested: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> V4PlanResult:
        """Run one start-to-parking search and accept only a valid dense replay."""

        started = time.perf_counter()
        if not isinstance(start, PlannerState):
            raise TypeError("start must be PlannerState")
        if not isinstance(goal, ParkingGoalRegion):
            raise TypeError("goal must be ParkingGoalRegion")
        if goal.geometry != self.geometry:
            raise ValueError("parking goal geometry must match planner geometry")

        planner = _DirectArticulatedStateSpacePlanner(
            self.geometry,
            self.search_parameters,
            semantic_cost_evaluator=self.semantic_cost_evaluator,
        )
        search = planner.plan_multi(
            (
                ArticulatedSearchRoot(
                    start,
                    initial_steering,
                    initial_distance_since_switch=initial_distance_since_switch,
                ),
            ),
            goal,
            collision_checker=self.collision_checker,
            profiling_enabled=profiling_enabled,
            cancel_requested=cancel_requested,
            progress_callback=progress_callback,
        )
        if not search.diagnostics.goal_reached:
            return V4PlanResult(
                search,
                None,
                None,
                None,
                False,
                search.diagnostics.failure_reason or "state_space_search_failed",
                time.perf_counter() - started,
            )

        trajectory = MissionTrajectory(
            tuple(search.states),
            tuple(search.steering_profile),
            tuple(search.travel_increments),
            tuple(search.directions),
            float(initial_steering),
            tuple(search.stationary_steering_durations),
        )
        p = self.replay_parameters
        validation = validate_control_mission(
            start,
            trajectory.steering,
            trajectory.travel_increments,
            trajectory.directions,
            self.geometry,
            self.collision_checker,
            initial_steering=trajectory.initial_steering,
            stationary_steering_durations=trajectory.stationary_steering_durations,
            stationary_steering_rate=p.stationary_steering_rate,
            maximum_steering=p.maximum_steering,
            steering_limit_comparison_tolerance=p.steering_limit_comparison_tolerance,
            maximum_steering_change_per_metre=p.maximum_steering_change_per_metre,
            maximum_articulation=p.maximum_articulation,
            minimum_direction_switch_distance=p.minimum_direction_switch_distance,
            expected_states=trajectory.states,
            replay_tolerance=p.replay_tolerance,
            propagation_resolution=p.dense_replay_resolution,
        )
        terminal_steering = trajectory.steering[-1] if trajectory.steering else trajectory.initial_steering
        arrival_direction = trajectory.directions[-1] if trajectory.directions else (-1 if start.reverse else 1)
        terminal = goal.evaluate(
            validation.states[-1],
            steering=terminal_steering,
            arrival_direction=arrival_direction,
            stopped=True,
            collision_checker=self.collision_checker,
        )
        accepted = bool(validation.valid and terminal.parking_region_reached)
        if not validation.valid:
            reason = validation.conflict.reason if validation.conflict is not None else "dense_replay_failed"
        elif not terminal.parking_region_reached:
            reason = "parking_region_terminal_contract_failed"
        else:
            reason = ""
        return V4PlanResult(
            search,
            trajectory if accepted else None,
            validation,
            terminal,
            accepted,
            reason,
            time.perf_counter() - started,
        )


__all__ = ["V4MissionPlanner", "V4PlanResult", "V4ReplayParameters"]
