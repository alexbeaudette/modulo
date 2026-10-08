"""Articulated Hybrid A* parking fallback (shared search, no new planner).

This is the repository's ``ArticulatedStateSpacePlanner`` with the V4 parking
region contract, used when no direct manoeuvre is valid. It keeps the shared
features: exact front-hitch propagation, adaptive 2/1/0.5 m primitives,
steering-rate-limited actions with duplicate saturated targets removed,
direction- and steering-aware closed-set dominance, the Reeds-Shepp analytic
connector (replayed with the articulated model) and parking-region acceptance.

V5 adds, in this subclass only:

- a straightshot connector: from an aligned node, one straight segment in the
  requested arrival gear, replayed by the shared analytic replay (steer in
  place to zero, full rollout checks, parking goal evaluation);
- an 8-connected obstacle heuristic computed with SciPy's C Dijkstra (same
  graph and weights as the default pure-Python field, which remains the
  default for every other caller);
- one restart from the replay-valid best retained branch (as in the V1 native
  wrapper) when the first search ends without a solution.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from planner_core.articulated_state_space import ArticulatedSearchRoot, ArticulatedStateSpacePlanner
from planner_core.common import OccupancyGridCollisionChecker, ParkingGoalRegion, wrap_to_pi
from planner_core.common.occupancy import world_to_grid
from planner_core.full_mission_repair.types import MissionTrajectory
from planner_core.full_mission_repair.validation import validate_control_mission
from planner_core.hybrid_astar.reeds_shepp import ReedsSheppPath

from .goals import parking_targets


class ScipyObstacleCostField:
    """Eight-connected grid distance to the goal cell (C Dijkstra)."""

    def __init__(self, grid, costs):
        self.grid = grid
        self.costs = costs

    @classmethod
    def build(cls, grid, occupied: np.ndarray, goal_x: float, goal_y: float) -> "ScipyObstacleCostField":
        cell = world_to_grid(grid, goal_x, goal_y)
        if cell is None:
            raise ValueError("goal tractor rear axle is outside the occupancy grid")
        column, row = cell
        height, width = occupied.shape
        free = ~occupied
        index = np.arange(height * width).reshape(height, width)
        rows, cols, weights = [], [], []
        straight = grid.resolution
        diagonal = math.sqrt(2.0) * straight
        for dr, dc, weight in (
            (-1, -1, diagonal), (-1, 0, straight), (-1, 1, diagonal), (0, -1, straight),
            (0, 1, straight), (1, -1, diagonal), (1, 0, straight), (1, 1, diagonal),
        ):
            r0, r1 = max(0, -dr), height - max(0, dr)
            c0, c1 = max(0, -dc), width - max(0, dc)
            source = index[r0:r1, c0:c1]
            target = index[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            valid = free[r0:r1, c0:c1] & free[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            # Reversed edges: distance from each cell to the goal.
            rows.append(target[valid])
            cols.append(source[valid])
            weights.append(np.full(int(valid.sum()), weight))
        graph = csr_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(height * width, height * width),
        )
        if occupied[row, column]:
            raise ValueError("goal tractor rear axle lies in an occupied cell")
        costs = dijkstra(graph, directed=True, indices=int(index[row, column])).reshape(height, width)
        costs.setflags(write=False)
        return cls(grid, costs)

    def query(self, x: float, y: float) -> float:
        cell = world_to_grid(self.grid, x, y)
        if cell is None:
            return math.inf
        column, row = cell
        return float(self.costs[row, column])


class FallbackPlanner(ArticulatedStateSpacePlanner):
    """Shared Hybrid A* with the V4 parking contract and a straightshot."""

    def __init__(self, geometry, parameters, *, fallback_config):
        super().__init__(geometry, parameters)
        self.fallback_config = fallback_config
        self.straightshot_attempts = 0
        self.straightshot_successes = 0

    def _validate_common_inputs(self, goal, checker) -> None:
        if not isinstance(goal, ParkingGoalRegion):
            raise TypeError("fallback goal must be ParkingGoalRegion")
        if not isinstance(checker, OccupancyGridCollisionChecker):
            raise TypeError("collision_checker must be OccupancyGridCollisionChecker")

    def _build_obstacle_cost_field(self, collision_checker, goal):
        return ScipyObstacleCostField.build(
            collision_checker.grid, collision_checker.occupied_array, goal.state.x1, goal.state.y1
        )

    def _straightshot_path(self, node, goal):
        for target in parking_targets(goal):
            path = self._straightshot_to_target(node, goal, target.state, target.arrival_direction)
            if path is not None:
                return path
        return None

    def _straightshot_to_target(self, node, goal, target, arrival_direction):
        config = self.fallback_config
        tolerance = config.straightshot_maximum_heading_error_rad
        if abs(wrap_to_pi(node.state.psi1 - target.psi1)) > tolerance:
            return None
        if abs(wrap_to_pi(node.state.psi2 - target.psi2)) > tolerance:
            return None
        cosine, sine = math.cos(target.psi1), math.sin(target.psi1)
        dx, dy = target.x1 - node.state.x1, target.y1 - node.state.y1
        along = cosine * dx + sine * dy
        lateral = -sine * dx + cosine * dy
        if abs(lateral) > min(goal.left_margin, goal.right_margin):
            return None
        if along * arrival_direction <= 0.0 or abs(along) > config.straightshot_maximum_distance_m:
            return None
        radius = self.geometry.truck_wheelbase / math.tan(self.parameters.maximum_steering)
        return ReedsSheppPath(("S",), (along / radius,), radius)

    def _attempt_direct_goal_analytic(self, node, goal, checker, reeds_shepp, node_id, stats,
                                      stop_requested=None):
        if self.fallback_config.enable_straightshot:
            path = self._straightshot_path(node, goal)
            if path is not None:
                self.straightshot_attempts += 1
                terminal, _ = self._replay_direct_goal_analytic_candidate(node, goal, checker, path, node_id, stats)
                if terminal is not None:
                    self.straightshot_successes += 1
                    return terminal
        return super()._attempt_direct_goal_analytic(
            node, goal, checker, reeds_shepp, node_id, stats, stop_requested
        )


@dataclass(frozen=True)
class FallbackResult:
    success: bool
    failure_reason: str
    trajectory: MissionTrajectory | None
    expansions: int
    generated: int
    runtime_seconds: float
    termination_kind: str
    straightshot_attempts: int
    straightshot_successes: int
    analytic_shots_attempted: int
    analytic_direct_goal_shots: int
    restart_attempted: bool = False
    restart_success: bool = False
    first_failure_reason: str = ""


def _trajectory(result, initial_steering) -> MissionTrajectory:
    return MissionTrajectory(
        tuple(result.states), tuple(result.steering_profile), tuple(result.travel_increments),
        tuple(result.directions), float(initial_steering), tuple(result.stationary_steering_durations),
    )


def _concatenate(first: MissionTrajectory, second: MissionTrajectory) -> MissionTrajectory:
    return MissionTrajectory(
        first.states + second.states[1:], first.steering + second.steering,
        first.travel_increments + second.travel_increments, first.directions + second.directions,
        first.initial_steering, first.stationary_steering_durations + second.stationary_steering_durations,
    )


def _distance_since_switch(start_direction, start_distance, trajectory, minimum):
    distance = minimum if start_distance is None else start_distance
    previous = start_direction
    for travel, direction in zip(trajectory.travel_increments, trajectory.directions):
        if direction != previous:
            distance = 0.0
            previous = direction
        distance += travel
    return distance


def run_fallback(start, initial_steering, initial_distance_since_switch, goal, geometry, checker, config, limits,
                 *, deadline, cancel_requested=None, progress_callback=None) -> FallbackResult:
    """Hybrid A* from ``start`` to the parking region; optional single restart."""

    begun = time.perf_counter()
    fallback = config
    remaining = deadline - begun
    if remaining <= 0.0:
        return FallbackResult(False, "fallback_budget_exhausted", None, 0, 0, 0.0, "not_run", 0, 0, 0, 0)
    parameters = replace(fallback.search, time_limit_seconds=min(fallback.search.time_limit_seconds, remaining))
    planner = FallbackPlanner(geometry, parameters, fallback_config=fallback)
    root = ArticulatedSearchRoot(start, float(initial_steering), initial_distance_since_switch=initial_distance_since_switch)
    first = planner.plan_multi((root,), goal, collision_checker=checker, cancel_requested=cancel_requested,
                               progress_callback=progress_callback)
    d = first.diagnostics
    expansions, generated = d.expanded_states, d.generated_states
    analytic_attempted, analytic_success = d.analytic_shots_attempted, d.analytic_direct_goal_shots
    if d.goal_reached:
        return FallbackResult(True, "", _trajectory(first, initial_steering), expansions, generated,
                              time.perf_counter() - begun, first.termination_kind, planner.straightshot_attempts,
                              planner.straightshot_successes, analytic_attempted, analytic_success)
    reason = d.failure_reason or "fallback_search_failed"
    restartable = reason in {"maximum_expansions_exceeded", "open_list_exhausted", "time_limit_exceeded"}
    remaining = deadline - time.perf_counter()
    remaining_expansions = parameters.maximum_expansions - expansions
    if (
        not fallback.restart_enabled or not restartable or remaining < fallback.minimum_restart_seconds
        or remaining_expansions <= 0 or not first.steering_profile
        or (cancel_requested is not None and cancel_requested())
    ):
        return FallbackResult(False, reason, None, expansions, generated, time.perf_counter() - begun,
                              first.termination_kind, planner.straightshot_attempts, planner.straightshot_successes,
                              analytic_attempted, analytic_success, first_failure_reason=reason)
    # Restart from the end of the best retained branch after replaying it.
    prefix = _trajectory(first, initial_steering)
    replay = validate_control_mission(
        start, prefix.steering, prefix.travel_increments, prefix.directions, geometry, checker,
        initial_steering=prefix.initial_steering,
        stationary_steering_durations=prefix.stationary_steering_durations,
        stationary_steering_rate=limits.stationary_steering_rate,
        maximum_steering=limits.maximum_steering,
        steering_limit_comparison_tolerance=limits.steering_limit_comparison_tolerance,
        maximum_steering_change_per_metre=limits.maximum_steering_change_per_metre,
        maximum_articulation=limits.maximum_articulation,
        minimum_direction_switch_distance=limits.minimum_direction_switch_distance,
        expected_states=prefix.states, replay_tolerance=limits.replay_tolerance,
        propagation_resolution=limits.dense_replay_resolution,
    )
    if not replay.valid or replay.total_travel <= 1e-9:
        return FallbackResult(False, reason, None, expansions, generated, time.perf_counter() - begun,
                              first.termination_kind, planner.straightshot_attempts, planner.straightshot_successes,
                              analytic_attempted, analytic_success, True, False, reason)
    restart_state = prefix.states[-1]
    restart_steering = prefix.steering[-1]
    restart_distance = _distance_since_switch(
        -1 if start.reverse else 1, initial_distance_since_switch, prefix, limits.minimum_direction_switch_distance,
    )
    second_parameters = replace(parameters, time_limit_seconds=remaining, maximum_expansions=remaining_expansions)
    second_planner = FallbackPlanner(geometry, second_parameters, fallback_config=fallback)
    second = second_planner.plan_multi(
        (ArticulatedSearchRoot(restart_state, float(restart_steering), initial_distance_since_switch=restart_distance),),
        goal, collision_checker=checker, cancel_requested=cancel_requested, progress_callback=progress_callback,
    )
    d2 = second.diagnostics
    expansions += d2.expanded_states
    generated += d2.generated_states
    shots = planner.straightshot_attempts + second_planner.straightshot_attempts
    hits = planner.straightshot_successes + second_planner.straightshot_successes
    analytic_attempted += d2.analytic_shots_attempted
    analytic_success += d2.analytic_direct_goal_shots
    if not d2.goal_reached:
        return FallbackResult(False, d2.failure_reason or reason, None, expansions, generated,
                              time.perf_counter() - begun, second.termination_kind, shots, hits,
                              analytic_attempted, analytic_success, True, False, reason)
    combined = _concatenate(prefix, _trajectory(second, restart_steering))
    return FallbackResult(True, "", combined, expansions, generated, time.perf_counter() - begun,
                          second.termination_kind, shots, hits, analytic_attempted, analytic_success, True, True, reason)


__all__ = ["FallbackPlanner", "FallbackResult", "ScipyObstacleCostField", "run_fallback"]
