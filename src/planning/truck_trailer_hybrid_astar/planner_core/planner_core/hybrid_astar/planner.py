"""Hybrid A* search for a front-hitch truck-trailer system."""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, replace
from typing import Sequence

from ..common import (
    CollisionConfig,
    GridMap,
    OccupancyGridCollisionChecker,
    PlannerGeometry,
    PlannerState,
    angle_difference,
    propagate_curvature,
    propagate_steering,
    trailer_rear_axle_position,
    world_to_grid,
    wrap_to_pi,
)
from ..common.baseline_authority import HARD_ARTICULATION_LIMIT_RAD
from .reeds_shepp import ReedsSheppPath, ReedsSheppStateSpace


@dataclass(frozen=True)
class HybridAStarParameters:
    """Search parameters adapted from the quarantined legacy planner."""

    xy_resolution: float = 0.25
    psi1_size: int = 72
    psi2_size: int = 72
    time_limit_ms: float = 15000.0
    step_length: float = 0.25
    turning_steps: int = 1
    max_steering_angle: float = 0.523599
    allow_reverse: bool = True
    max_abs_gamma: float = HARD_ARTICULATION_LIMIT_RAD
    body_sample_resolution: float = 0.15
    obstacle_threshold: int = 100
    only_behind_solutions: bool = False
    use_constrained_heuristic: bool = True
    use_unconstrained_heuristic: bool = True
    use_reeds_shepp_shot: bool = True
    use_hybrid_astar_fallback: bool = True
    require_reverse_rs_when_goal_behind: bool = True
    min_reverse_ratio_for_rs_shot: float = 0.6
    reeds_shepp_shot_distance: float = 15.0
    reeds_shepp_shot_step: float = 0.20
    reeds_shepp_shot_interval: int = 1
    reeds_shepp_station_goal_candidate_limit: int = 4
    lateral_goal_range: float = 0.5
    longitudinal_goal_range: float = 1.0
    psi1_goal_range: float = 0.0872665
    psi2_goal_range: float = 0.0872665
    gamma_goal_range: float = 0.0872665
    station_goal_lateral_range: float = 0.5
    station_goal_heading_range: float = 0.0872665
    distance_heuristic_weight: float = 1.0
    curve_weight: float = 0.0
    reverse_weight: float = 0.0
    prefer_reverse_when_goal_behind: bool = True
    forward_penalty_when_goal_behind: float = 5.0
    steering_change_weight: float = 0.0
    direction_change_weight: float = 0.0
    gamma_weight: float = 0.0
    global_path_cross_track_weight: float = 0.0
    global_path_heading_weight: float = 0.0
    global_path_station_regression_weight: float = 0.0
    global_path_progress_weight: float = 0.0
    global_path_projection_window: float = 5.0

    def __post_init__(self) -> None:
        positive_values = {
            "xy_resolution": self.xy_resolution,
            "time_limit_ms": self.time_limit_ms,
            "step_length": self.step_length,
            "body_sample_resolution": self.body_sample_resolution,
            "reeds_shepp_shot_distance": self.reeds_shepp_shot_distance,
            "reeds_shepp_shot_step": self.reeds_shepp_shot_step,
            "lateral_goal_range": self.lateral_goal_range,
            "longitudinal_goal_range": self.longitudinal_goal_range,
            "psi1_goal_range": self.psi1_goal_range,
            "psi2_goal_range": self.psi2_goal_range,
            "gamma_goal_range": self.gamma_goal_range,
            "station_goal_lateral_range": self.station_goal_lateral_range,
            "station_goal_heading_range": self.station_goal_heading_range,
            "global_path_projection_window": self.global_path_projection_window,
        }
        for name, value in positive_values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite positive number")
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "psi1_goal_range",
            "psi2_goal_range",
            "gamma_goal_range",
            "station_goal_heading_range",
        ):
            if getattr(self, name) > math.pi:
                raise ValueError(f"{name} must not exceed pi")
        for name, value in {
            "psi1_size": self.psi1_size,
            "psi2_size": self.psi2_size,
            "turning_steps": self.turning_steps,
            "reeds_shepp_shot_interval": self.reeds_shepp_shot_interval,
            "reeds_shepp_station_goal_candidate_limit": (
                self.reeds_shepp_station_goal_candidate_limit
            ),
        }.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.max_steering_angle, bool)
            or not isinstance(self.max_steering_angle, (int, float))
            or not math.isfinite(self.max_steering_angle)
            or self.max_steering_angle <= 0.0
            or self.max_steering_angle >= 0.5 * math.pi
        ):
            raise ValueError("max_steering_angle must be finite and in (0, pi/2)")
        if (
            isinstance(self.max_abs_gamma, bool)
            or not isinstance(self.max_abs_gamma, (int, float))
            or not math.isfinite(self.max_abs_gamma)
            or self.max_abs_gamma <= 0.0
            or self.max_abs_gamma > math.pi
        ):
            raise ValueError("max_abs_gamma must be finite and in (0, pi]")
        if isinstance(self.obstacle_threshold, bool) or not isinstance(
            self.obstacle_threshold, int
        ) or not 1 <= self.obstacle_threshold <= 100:
            raise ValueError("obstacle_threshold must be an integer in [1, 100]")
        boolean_values = {
            "allow_reverse": self.allow_reverse,
            "only_behind_solutions": self.only_behind_solutions,
            "use_constrained_heuristic": self.use_constrained_heuristic,
            "use_unconstrained_heuristic": self.use_unconstrained_heuristic,
            "use_reeds_shepp_shot": self.use_reeds_shepp_shot,
            "use_hybrid_astar_fallback": self.use_hybrid_astar_fallback,
            "require_reverse_rs_when_goal_behind": self.require_reverse_rs_when_goal_behind,
            "prefer_reverse_when_goal_behind": self.prefer_reverse_when_goal_behind,
        }
        for name, value in boolean_values.items():
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean")
        if (
            isinstance(self.min_reverse_ratio_for_rs_shot, bool)
            or not isinstance(self.min_reverse_ratio_for_rs_shot, (int, float))
            or not math.isfinite(self.min_reverse_ratio_for_rs_shot)
            or not 0.0 <= self.min_reverse_ratio_for_rs_shot <= 1.0
        ):
            raise ValueError("min_reverse_ratio_for_rs_shot must be finite and in [0, 1]")
        cost_weights = {
            "distance_heuristic_weight": self.distance_heuristic_weight,
            "curve_weight": self.curve_weight,
            "reverse_weight": self.reverse_weight,
            "forward_penalty_when_goal_behind": self.forward_penalty_when_goal_behind,
            "steering_change_weight": self.steering_change_weight,
            "direction_change_weight": self.direction_change_weight,
            "gamma_weight": self.gamma_weight,
            "global_path_cross_track_weight": self.global_path_cross_track_weight,
            "global_path_heading_weight": self.global_path_heading_weight,
            "global_path_station_regression_weight": self.global_path_station_regression_weight,
            "global_path_progress_weight": self.global_path_progress_weight,
        }
        for name, value in cost_weights.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite nonnegative number")
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class ReferencePathDiagnostic:
    """Immutable global-reference measurements for one returned path state."""

    cross_track_error: float
    heading_error: float
    projected_station: float
    station_regression: float
    accumulated_reference_cost: float


@dataclass(frozen=True)
class SearchDiagnostics:
    """Read-only summary of the most recently completed planning request."""

    expanded_node_count: int = 0
    generated_node_count: int = 0
    closest_goal_distance: float = math.inf
    elapsed_planning_time: float = 0.0
    final_path_length: float = 0.0
    forward_length: float = 0.0
    reverse_length: float = 0.0
    direction_switch_count: int = 0
    maximum_abs_gamma: float = 0.0
    analytic_shot_attempt_count: int = 0
    analytic_shot_succeeded: bool = False
    reference_path: tuple[ReferencePathDiagnostic, ...] = ()
    accumulated_reference_cost: float = 0.0
    connector_reference_cost: float = 0.0
    maximum_reference_cross_track_error: float = 0.0
    failure_reason: str = "planner has not run"


@dataclass(frozen=True)
class _ReferencePoint:
    x2: float
    y2: float
    psi2: float
    station: float
    direction: float


@dataclass(frozen=True)
class _ReferenceProjection:
    reference_x2: float
    reference_y2: float
    x2: float
    y2: float
    tangent: float
    cross_track_error: float
    heading_error: float
    station: float
    station_regression: float = 0.0
    accumulated_cost: float = 0.0


@dataclass(frozen=True)
class PathValidationResult:
    """Result of checking an existing path against the planner's current map."""

    valid: bool
    invalid_state_index: int | None = None
    reason: str = ""

    def __bool__(self) -> bool:
        return self.valid


@dataclass
class _SearchNode:
    state: PlannerState
    parent: int | None
    g: float
    steering: float
    direction_distance: float
    rollout: tuple[PlannerState, ...] = ()
    reference: _ReferenceProjection | None = None
    analytic_connector: bool = False
    connector_reference_cost: float = 0.0
    connector_maximum_cross_track_error: float = 0.0


class HybridAStar:
    """Plan collision-free truck-trailer states on an occupancy grid."""

    def __init__(self, parameters: HybridAStarParameters, geometry: PlannerGeometry):
        self.params = parameters
        self.geometry = geometry
        self.last_error = ""
        self._grid: GridMap | None = None
        self._occupied: tuple[bool, ...] = ()
        self._collision_checker: OccupancyGridCollisionChecker | None = None
        self._goal: PlannerState | None = None
        self._reference_goal_station: float | None = None
        self._reference_goal_xy: tuple[float, float] | None = None
        self._reference_goal_psi2: float | None = None
        self._obstacle_cost: list[float] = []
        self._goal_behind = False
        self._global_path: tuple[_ReferencePoint, ...] = ()
        self._diagnostics = SearchDiagnostics()

    @property
    def diagnostics(self) -> SearchDiagnostics:
        """Return the immutable diagnostics for the most recent call to :meth:`plan`."""

        return self._diagnostics

    def set_map(self, grid: GridMap) -> None:
        """Set the occupancy grid used by subsequent searches."""

        self._grid = grid
        self._occupied = tuple(
            value < 0 or value >= self.params.obstacle_threshold for value in grid.data
        )
        self._collision_checker = OccupancyGridCollisionChecker(
            grid,
            CollisionConfig(
                body_sample_resolution=self.params.body_sample_resolution,
                obstacle_threshold=self.params.obstacle_threshold,
                max_abs_gamma=self.params.max_abs_gamma,
            ),
        )

    def plan(
        self,
        start: PlannerState,
        goal: PlannerState,
        global_path: Sequence[object] | None = None,
        *,
        target_global_path_station: float | None = None,
    ) -> list[PlannerState] | None:
        """Return an ordered path, or ``None`` with ``last_error`` populated."""

        started = time.monotonic()
        self.last_error = ""
        expanded = 0
        generated = 0
        shot_attempts = 0
        closest = math.hypot(goal.x1 - start.x1, goal.y1 - start.y1)
        maximum_abs_gamma = abs(start.gamma)
        try:
            self._global_path = self._validated_global_path(global_path)
        except (TypeError, ValueError) as exc:
            return self._plan_failure(
                f"invalid global path: {exc}", started, expanded, generated, closest
            )
        try:
            self._set_reference_goal(target_global_path_station)
        except ValueError as exc:
            return self._plan_failure(
                f"invalid global path station goal: {exc}",
                started,
                expanded,
                generated,
                closest,
            )
        if self._reference_weights_enabled and not self._global_path:
            return self._plan_failure(
                "global path is required when global-path guidance weights are nonzero",
                started,
                expanded,
                generated,
                closest,
            )
        if self._grid is None:
            return self._plan_failure(
                "occupancy grid is not set", started, expanded, generated, closest
            )
        self._goal = replace(goal, reverse=False)
        self._goal_behind = (
            False
            if self._reference_goal_station is not None
            else self._longitudinal_offset(start, goal) < 0.0
        )
        start_error = self._state_invalid_reason(start)
        if start_error is not None:
            return self._plan_failure(
                f"start state is invalid: {start_error}",
                started,
                expanded,
                generated,
                closest,
                maximum_abs_gamma,
            )
        goal_error = (
            None
            if self._reference_goal_station is not None
            else self._state_invalid_reason(goal)
        )
        if goal_error is not None:
            return self._plan_failure(
                f"goal state is invalid: {goal_error}",
                started,
                expanded,
                generated,
                closest,
                maximum_abs_gamma,
            )
        if self.params.use_unconstrained_heuristic and self._reference_goal_station is None:
            self._compute_obstacle_heuristic()
        else:
            self._obstacle_cost = []

        # The immediate start-to-goal connector bypasses A* cost comparison. Keep
        # that legacy fast path exactly when guidance is disabled, but still allow
        # periodic connectors from expanded weighted-search nodes.
        use_analytic_shots = self.params.use_reeds_shepp_shot
        use_initial_analytic_shot = (
            use_analytic_shots
            and not self._reference_weights_enabled
            and self._reference_goal_station is None
        )
        if use_initial_analytic_shot:
            shot_attempts += 1
            connector = self._reeds_shepp_shot(start, goal)
            if connector is not None:
                return self._plan_success(
                    connector,
                    started,
                    expanded,
                    generated,
                    closest,
                    shot_attempts=shot_attempts,
                    analytic_shot_succeeded=True,
                )
        if not self.params.use_hybrid_astar_fallback:
            if self._reference_weights_enabled:
                reason = (
                    "global-path guidance requires hybrid astar fallback because "
                    "the initial analytic shot bypasses weighted reference costs"
                )
            elif self.params.use_reeds_shepp_shot:
                reason = "reeds-shepp shot failed and hybrid astar fallback is disabled"
            else:
                reason = "reeds-shepp shot is disabled and hybrid astar fallback is disabled"
            return self._plan_failure(
                reason,
                started,
                expanded,
                generated,
                closest,
                maximum_abs_gamma,
                shot_attempts=shot_attempts,
            )

        steering_values = [
            self.params.max_steering_angle * index / max(self.params.turning_steps, 1)
            for index in range(-max(self.params.turning_steps, 1), max(self.params.turning_steps, 1) + 1)
        ]
        required_direction = self._required_global_direction()
        if required_direction is not None:
            if required_direction < 0.0 and not self.params.allow_reverse:
                return self._plan_failure(
                    "global path requires reverse motion but reverse search is disabled",
                    started,
                    expanded,
                    generated,
                    closest,
                    maximum_abs_gamma,
                    shot_attempts=shot_attempts,
                )
            directions = [required_direction]
        else:
            directions = [-1.0, 1.0] if self._goal_behind and self.params.allow_reverse else [1.0]
            if self.params.allow_reverse and -1.0 not in directions:
                directions.append(-1.0)

        start_reference = self._project_reference(start, None) if self._global_path else None
        if use_analytic_shots and self._reference_goal_station is not None:
            station_candidates = self._reference_goal_candidate_states()
            connector_goals = tuple(
                sorted(station_candidates, key=self._reference_goal_candidate_rank)[
                    : self.params.reeds_shepp_station_goal_candidate_limit
                ]
            )
        else:
            connector_goals = (self._goal,)
        nodes = [_SearchNode(start, None, 0.0, 0.0, 0.0, reference=start_reference)]
        best_cost = {self._state_key(start, start_reference): 0.0}
        queue: list[tuple[float, int, int]] = [(self._heuristic(start), 0, 0)]
        serial = 1
        while queue:
            elapsed_ms = (time.monotonic() - started) * 1000.0
            if elapsed_ms > self.params.time_limit_ms:
                return self._plan_failure(
                    f"search timed out: expanded={expanded} generated={generated} "
                    f"closest_goal_distance={closest:.3f}",
                    started,
                    expanded,
                    generated,
                    closest,
                    maximum_abs_gamma,
                    shot_attempts=shot_attempts,
                )
            _, _, node_index = heapq.heappop(queue)
            current = nodes[node_index]
            key = self._state_key(current.state, current.reference)
            if current.g > best_cost.get(key, math.inf) + 1.0e-9:
                continue
            expanded += 1
            closest = min(
                closest,
                math.hypot(
                    goal.x1 - current.state.x1, goal.y1 - current.state.y1
                ),
            )
            maximum_abs_gamma = max(
                maximum_abs_gamma,
                abs(current.state.gamma),
            )
            if self._is_goal(current.state, current.reference):
                path = self._reconstruct(nodes, node_index)
                return self._plan_success(
                    path,
                    started,
                    expanded,
                    generated,
                    closest,
                    shot_attempts=shot_attempts,
                    analytic_shot_succeeded=current.analytic_connector,
                    connector_reference_cost=current.connector_reference_cost,
                )

            if (
                use_analytic_shots
                and expanded % self.params.reeds_shepp_shot_interval == 0
            ):
                shot_attempts += 1
                for connector_goal in connector_goals:
                    # Computing a Reeds-Shepp solution for every articulated
                    # station-goal candidate is comparatively expensive.  The
                    # path length cannot be shorter than the endpoint chord, so
                    # reject candidates outside the configured shot range
                    # before constructing the state-space path.
                    if (
                        math.hypot(
                            connector_goal.x1 - current.state.x1,
                            connector_goal.y1 - current.state.y1,
                        )
                        > self.params.reeds_shepp_shot_distance
                    ):
                        continue
                    connector = self._reeds_shepp_shot(current.state, connector_goal)
                    if connector is None:
                        continue
                    if not self._global_path:
                        path = self._reconstruct(nodes, node_index)
                        path.extend(connector[1:])
                        return self._plan_success(
                            path,
                            started,
                            expanded,
                            generated,
                            closest,
                            shot_attempts=shot_attempts,
                            analytic_shot_succeeded=True,
                        )
                    analytic_node = self._costed_analytic_connector(
                        current, node_index, connector
                    )
                    if analytic_node is None:
                        continue
                    next_key = self._state_key(
                        analytic_node.state, analytic_node.reference
                    )
                    if analytic_node.g >= best_cost.get(next_key, math.inf):
                        continue
                    best_cost[next_key] = analytic_node.g
                    nodes.append(analytic_node)
                    heapq.heappush(
                        queue,
                        (
                            analytic_node.g + self._heuristic(analytic_node.state),
                            serial,
                            len(nodes) - 1,
                        ),
                    )
                    serial += 1
                    generated += 1

            for direction in directions:
                for steering in steering_values:
                    primitive = self._rollout(
                        current.state, steering, direction * self.params.step_length
                    )
                    if primitive is None:
                        continue
                    generated += 1
                    next_state = primitive[-1]
                    closest = min(
                        closest,
                        math.hypot(
                            goal.x1 - next_state.x1, goal.y1 - next_state.y1
                        ),
                    )
                    maximum_abs_gamma = max(
                        maximum_abs_gamma,
                        *(abs(sample.gamma) for sample in primitive),
                    )
                    direction_switch = current.parent is not None and (
                        next_state.reverse != current.state.reverse
                    )
                    next_reference = self._project_reference(next_state, current.reference)
                    if next_reference is not None:
                        accumulated = (
                            current.reference.accumulated_cost
                            if current.reference is not None
                            else 0.0
                        ) + self._reference_cost_increment(current.reference, next_reference)
                        next_reference = replace(
                            next_reference, accumulated_cost=accumulated
                        )
                    new_cost = self._transition_cost(
                        current,
                        next_state,
                        steering,
                        direction_switch,
                        next_reference,
                    )
                    next_key = self._state_key(next_state, next_reference)
                    if new_cost >= best_cost.get(next_key, math.inf):
                        continue
                    best_cost[next_key] = new_cost
                    direction_distance = self.params.step_length + (
                        0.0 if direction_switch else current.direction_distance
                    )
                    nodes.append(
                        _SearchNode(
                            next_state,
                            node_index,
                            new_cost,
                            steering,
                            direction_distance,
                            tuple(primitive),
                            next_reference,
                        )
                    )
                    heapq.heappush(
                        queue,
                        (new_cost + self._heuristic(next_state), serial, len(nodes) - 1),
                    )
                    serial += 1

        return self._plan_failure(
            "open list is empty; no collision-free route was found with the "
            "current vehicle geometry and motion primitives",
            started,
            expanded,
            generated,
            closest,
            maximum_abs_gamma,
            shot_attempts=shot_attempts,
        )

    def trailer_rear_axle(self, state: PlannerState) -> tuple[float, float]:
        """Recover trailer rear-axle position from a planner state."""

        return trailer_rear_axle_position(state, self.geometry)

    def validate_path(self, path: Sequence[PlannerState]) -> PathValidationResult:
        """Check all path samples against the current map and vehicle limits.

        This intentionally does not alter planning diagnostics or search state.
        """

        if self._grid is None:
            return PathValidationResult(False, None, "occupancy grid is not set")
        if not path:
            return PathValidationResult(False, None, "path is empty")
        for index, state in enumerate(path):
            reason = self._state_invalid_reason(state)
            if reason is not None:
                return PathValidationResult(False, index, reason)
        return PathValidationResult(True)

    @property
    def _reference_weights_enabled(self) -> bool:
        return any(
            value > 0.0
            for value in (
                self.params.global_path_cross_track_weight,
                self.params.global_path_heading_weight,
                self.params.global_path_station_regression_weight,
                self.params.global_path_progress_weight,
            )
        )

    def _set_reference_goal(self, station: float | None) -> None:
        self._reference_goal_station = None
        self._reference_goal_xy = None
        self._reference_goal_psi2 = None
        if station is None:
            return
        if not self._global_path:
            raise ValueError("station goals require a global path")
        value = float(station)
        if not math.isfinite(value):
            raise ValueError("target station must be finite")
        first = self._global_path[0].station
        last = self._global_path[-1].station
        if value < first or value > last:
            raise ValueError("target station must lie on the global path")
        self._reference_goal_station = value
        x2, y2, psi2 = self._reference_sample_at_station(value)
        self._reference_goal_xy = (x2, y2)
        self._reference_goal_psi2 = psi2

    @staticmethod
    def _validated_global_path(
        global_path: Sequence[object] | None,
    ) -> tuple[_ReferencePoint, ...]:
        if global_path is None:
            return ()
        try:
            supplied = tuple(global_path)
        except TypeError as exc:
            raise TypeError("global path must be a sequence") from exc
        if len(supplied) < 2:
            raise ValueError("global path must contain at least two points")
        points: list[_ReferencePoint] = []
        direction: float | None = None
        previous_station = -math.inf
        for item in supplied:
            try:
                point = _ReferencePoint(
                    float(getattr(item, "x2")),
                    float(getattr(item, "y2")),
                    float(getattr(item, "psi2")),
                    float(getattr(item, "station")),
                    float(getattr(item, "direction")),
                )
            except (AttributeError, TypeError, ValueError) as exc:
                raise TypeError(
                    "each global-path point must provide finite x2, y2, psi2, "
                    "station and direction values"
                ) from exc
            if not all(
                math.isfinite(value)
                for value in (
                    point.x2,
                    point.y2,
                    point.psi2,
                    point.station,
                    point.direction,
                )
            ):
                raise ValueError("global path contains non-finite values")
            if point.station <= previous_station:
                raise ValueError("global path station must be strictly increasing")
            if point.direction not in (-1.0, 1.0):
                raise ValueError("global path direction must be +1 or -1")
            if direction is None:
                direction = point.direction
            elif point.direction != direction:
                raise ValueError("global path direction must be constant")
            if (
                points
                and math.hypot(
                    point.x2 - points[-1].x2, point.y2 - points[-1].y2
                )
                <= 1.0e-9
            ):
                raise ValueError("global path contains a zero-length segment")
            points.append(point)
            previous_station = point.station
        return tuple(points)

    def _project_reference(
        self,
        state: PlannerState,
        parent: _ReferenceProjection | None,
    ) -> _ReferenceProjection | None:
        if not self._global_path:
            return None
        x2, y2 = self.trailer_rear_axle(state)
        first_station = self._global_path[0].station
        last_station = self._global_path[-1].station
        minimum_station = first_station if parent is None else parent.station
        maximum_station = min(
            last_station, minimum_station + self.params.global_path_projection_window
        )
        if self._reference_goal_station is not None:
            maximum_station = min(
                maximum_station,
                self._reference_goal_station + self.params.longitudinal_goal_range,
            )
        candidates: list[tuple[float, float, float, float, float]] = []
        for left, right in zip(self._global_path, self._global_path[1:]):
            if right.station < minimum_station or left.station > maximum_station:
                continue
            dx = right.x2 - left.x2
            dy = right.y2 - left.y2
            length_squared = dx * dx + dy * dy
            segment_station = right.station - left.station
            lower = max(0.0, (minimum_station - left.station) / segment_station)
            upper = min(1.0, (maximum_station - left.station) / segment_station)
            unconstrained = (
                (x2 - left.x2) * dx + (y2 - left.y2) * dy
            ) / length_squared
            fraction = min(upper, max(lower, unconstrained))
            reference_x2 = left.x2 + fraction * dx
            reference_y2 = left.y2 + fraction * dy
            station = left.station + fraction * segment_station
            distance = math.hypot(x2 - reference_x2, y2 - reference_y2)
            tangent = math.atan2(dy, dx)
            candidates.append(
                (distance, station, reference_x2, reference_y2, tangent)
            )
        if not candidates:
            # This can only occur at the terminal point after a valid parent projection.
            left, right = self._global_path[-2:]
            tangent = math.atan2(right.y2 - left.y2, right.x2 - left.x2)
            candidates.append(
                (
                    math.hypot(x2 - right.x2, y2 - right.y2),
                    right.station,
                    right.x2,
                    right.y2,
                    tangent,
                )
            )
        distance, station, reference_x2, reference_y2, tangent = min(
            candidates, key=lambda candidate: (candidate[0], candidate[1])
        )
        direction = self._global_path[0].direction
        expected_psi2 = (
            tangent if direction > 0.0 else wrap_to_pi(tangent + math.pi)
        )
        regression = 0.0
        if parent is not None:
            displacement_x = x2 - parent.x2
            displacement_y = y2 - parent.y2
            signed_progress = (
                displacement_x * math.cos(parent.tangent)
                + displacement_y * math.sin(parent.tangent)
            )
            regression = max(0.0, -signed_progress)
        return _ReferenceProjection(
            reference_x2=reference_x2,
            reference_y2=reference_y2,
            x2=x2,
            y2=y2,
            tangent=tangent,
            cross_track_error=distance,
            heading_error=angle_difference(state.psi2, expected_psi2),
            station=max(minimum_station, station),
            station_regression=regression,
        )

    def _reference_sample_at_station(self, station: float) -> tuple[float, float, float]:
        assert self._global_path
        for left, right in zip(self._global_path, self._global_path[1:]):
            if right.station >= station:
                span = right.station - left.station
                fraction = 0.0 if span <= 1.0e-12 else (station - left.station) / span
                fraction = min(1.0, max(0.0, fraction))
                psi2 = left.psi2 + wrap_to_pi(
                    right.psi2 - left.psi2
                ) * fraction
                return (
                    left.x2 + fraction * (right.x2 - left.x2),
                    left.y2 + fraction * (right.y2 - left.y2),
                    wrap_to_pi(psi2),
                )
        point = self._global_path[-1]
        return point.x2, point.y2, point.psi2

    def _reference_cost_increment(
        self,
        parent: _ReferenceProjection | None,
        current: _ReferenceProjection | None,
        *,
        arc: float | None = None,
    ) -> float:
        if parent is None or current is None:
            return 0.0
        distance = self.params.step_length if arc is None else max(0.0, float(arc))
        progress = max(0.0, current.station - parent.station)
        insufficient_progress = max(0.0, distance - progress)
        return (
            self.params.global_path_cross_track_weight
            * current.cross_track_error
            * current.cross_track_error
            * distance
            + self.params.global_path_heading_weight
            * current.heading_error
            * current.heading_error
            * distance
            + self.params.global_path_station_regression_weight
            * current.station_regression
            + self.params.global_path_progress_weight * insufficient_progress
        )

    def _required_global_direction(self) -> float | None:
        if not self._global_path:
            return None
        return self._global_path[0].direction

    def _costed_analytic_connector(
        self,
        current: _SearchNode,
        parent_index: int,
        connector: Sequence[PlannerState],
    ) -> _SearchNode | None:
        if len(connector) < 2:
            return None
        required_direction = self._required_global_direction()
        if required_direction is None:
            return None

        previous_state = connector[0]
        previous_reference = current.reference
        previous_steering = current.steering
        direction_distance = current.direction_distance
        cost = current.g
        connector_reference_cost = 0.0
        maximum_cross_track = (
            previous_reference.cross_track_error
            if previous_reference is not None
            else 0.0
        )

        for state in connector[1:]:
            sample_direction = -1.0 if state.reverse else 1.0
            if sample_direction != required_direction:
                return None
            if state.reverse != previous_state.reverse:
                return None
            arc, steering = self._sample_arc_and_steering(previous_state, state)
            if arc <= 1.0e-12:
                previous_state = state
                continue

            next_reference = self._project_reference(state, previous_reference)
            if next_reference is None:
                return None
            reference_increment = self._reference_cost_increment(
                previous_reference, next_reference, arc=arc
            )
            accumulated_reference = (
                previous_reference.accumulated_cost
                if previous_reference is not None
                else 0.0
            ) + reference_increment
            next_reference = replace(
                next_reference, accumulated_cost=accumulated_reference
            )

            temp = _SearchNode(
                previous_state,
                parent_index,
                cost,
                previous_steering,
                direction_distance,
                reference=previous_reference,
            )
            cost = self._transition_cost(
                temp,
                state,
                steering,
                False,
                next_reference,
                arc=arc,
            )
            connector_reference_cost += reference_increment
            maximum_cross_track = max(
                maximum_cross_track, next_reference.cross_track_error
            )
            direction_distance += arc
            previous_state = state
            previous_reference = next_reference
            previous_steering = steering

        return _SearchNode(
            connector[-1],
            parent_index,
            cost,
            previous_steering,
            direction_distance,
            tuple(connector[1:]),
            previous_reference,
            analytic_connector=True,
            connector_reference_cost=connector_reference_cost,
            connector_maximum_cross_track_error=maximum_cross_track,
        )

    def _reference_goal_candidate_states(self) -> tuple[PlannerState, ...]:
        if (
            self._reference_goal_station is None
            or self._reference_goal_xy is None
            or self._reference_goal_psi2 is None
        ):
            return ()
        base_x, base_y = self._reference_goal_xy
        base_psi2 = self._reference_goal_psi2
        lateral = self.params.station_goal_lateral_range
        heading = self.params.station_goal_heading_range
        max_abs_gamma = max(0.0, self.params.max_abs_gamma)
        offsets = (-lateral, -0.5 * lateral, 0.0, 0.5 * lateral, lateral)
        heading_offsets = (-heading, -0.5 * heading, 0.0, 0.5 * heading, heading)
        gamma_offsets = tuple(
            max_abs_gamma * index / 4.0 for index in range(-4, 5)
        )
        candidates: list[PlannerState] = []
        seen: set[tuple[int, int, int, int]] = set()
        normal_x = -math.sin(base_psi2)
        normal_y = math.cos(base_psi2)
        for lateral_offset in offsets:
            x2 = base_x + lateral_offset * normal_x
            y2 = base_y + lateral_offset * normal_y
            for heading_offset in heading_offsets:
                psi2 = wrap_to_pi(base_psi2 + heading_offset)
                for gamma in gamma_offsets:
                    psi1 = wrap_to_pi(psi2 + gamma)
                    x1 = (
                        x2
                        + self.geometry.trailer_wheelbase * math.cos(psi2)
                        - self.geometry.hitch_offset * math.cos(psi1)
                    )
                    y1 = (
                        y2
                        + self.geometry.trailer_wheelbase * math.sin(psi2)
                        - self.geometry.hitch_offset * math.sin(psi1)
                    )
                    state = PlannerState(x1, y1, psi1, psi2)
                    key = (
                        round(x1 / max(0.1, 0.25 * self.params.xy_resolution)),
                        round(y1 / max(0.1, 0.25 * self.params.xy_resolution)),
                        round(psi1 / 0.05),
                        round(psi2 / 0.05),
                    )
                    if key in seen or not self._state_valid(state):
                        continue
                    seen.add(key)
                    candidates.append(state)
        return tuple(candidates)

    def _reference_goal_candidate_rank(
        self, state: PlannerState
    ) -> tuple[float, float, float, float, float]:
        """Prefer station-goal connector endpoints closest to the reference pose."""

        assert self._reference_goal_xy is not None
        assert self._reference_goal_psi2 is not None
        x2, y2 = self.trailer_rear_axle(state)
        return (
            math.hypot(
                x2 - self._reference_goal_xy[0],
                y2 - self._reference_goal_xy[1],
            ),
            angle_difference(state.psi2, self._reference_goal_psi2),
            abs(state.gamma),
            state.psi1,
            state.psi2,
        )

    def _sample_arc_and_steering(
        self, previous: PlannerState, current: PlannerState
    ) -> tuple[float, float]:
        chord = math.hypot(current.x1 - previous.x1, current.y1 - previous.y1)
        if chord <= 1.0e-12:
            return 0.0, 0.0
        yaw_delta = wrap_to_pi(current.psi1 - previous.psi1)
        if abs(yaw_delta) <= 1.0e-10:
            return chord, 0.0
        arc = chord * abs(yaw_delta) / (2.0 * math.sin(0.5 * abs(yaw_delta)))
        direction = -1.0 if current.reverse else 1.0
        curvature = yaw_delta / (direction * arc)
        steering = math.atan(curvature * self.geometry.truck_wheelbase)
        return arc, steering

    def _fail(self, message: str):
        self.last_error = message
        return None

    def _plan_failure(
        self,
        message: str,
        started: float,
        expanded: int,
        generated: int,
        closest: float,
        maximum_abs_gamma: float = 0.0,
        *,
        shot_attempts: int = 0,
    ):
        self._diagnostics = SearchDiagnostics(
            expanded_node_count=expanded,
            generated_node_count=generated,
            closest_goal_distance=closest,
            elapsed_planning_time=max(0.0, time.monotonic() - started),
            maximum_abs_gamma=maximum_abs_gamma,
            analytic_shot_attempt_count=shot_attempts,
            failure_reason=message,
        )
        return self._fail(message)

    def _plan_success(
        self,
        path: list[PlannerState],
        started: float,
        expanded: int,
        generated: int,
        closest: float,
        *,
        shot_attempts: int = 0,
        analytic_shot_succeeded: bool = False,
        connector_reference_cost: float = 0.0,
    ) -> list[PlannerState]:
        assert self._goal is not None
        final_length = 0.0
        forward_length = 0.0
        reverse_length = 0.0
        switches = 0
        maximum_abs_gamma = 0.0
        reference_diagnostics: list[ReferencePathDiagnostic] = []
        previous_reference: _ReferenceProjection | None = None
        for state in path:
            maximum_abs_gamma = max(
                maximum_abs_gamma,
                abs(state.gamma),
            )
        for previous, current in zip(path, path[1:]):
            distance = math.hypot(
                current.x1 - previous.x1, current.y1 - previous.y1
            )
            final_length += distance
            if current.reverse:
                reverse_length += distance
            else:
                forward_length += distance
            if current.reverse != previous.reverse:
                switches += 1
        if self._global_path:
            accumulated_reference_cost = 0.0
            previous_state: PlannerState | None = None
            for state in path:
                projection = self._project_reference(state, previous_reference)
                assert projection is not None
                if previous_state is not None:
                    trailer_previous = self.trailer_rear_axle(previous_state)
                    trailer_current = self.trailer_rear_axle(state)
                    arc = math.hypot(
                        trailer_current[0] - trailer_previous[0],
                        trailer_current[1] - trailer_previous[1],
                    )
                    accumulated_reference_cost += self._reference_cost_increment(
                        previous_reference, projection, arc=arc
                    )
                projection = replace(
                    projection, accumulated_cost=accumulated_reference_cost
                )
                reference_diagnostics.append(
                    ReferencePathDiagnostic(
                        cross_track_error=projection.cross_track_error,
                        heading_error=projection.heading_error,
                        projected_station=projection.station,
                        station_regression=projection.station_regression,
                        accumulated_reference_cost=projection.accumulated_cost,
                    )
                )
                previous_reference = projection
                previous_state = state
        self._diagnostics = SearchDiagnostics(
            expanded_node_count=expanded,
            generated_node_count=generated,
            closest_goal_distance=min(
                closest,
                math.hypot(
                    self._goal.x1 - path[-1].x1,
                    self._goal.y1 - path[-1].y1,
                ),
            ),
            elapsed_planning_time=max(0.0, time.monotonic() - started),
            final_path_length=final_length,
            forward_length=forward_length,
            reverse_length=reverse_length,
            direction_switch_count=switches,
            maximum_abs_gamma=maximum_abs_gamma,
            analytic_shot_attempt_count=shot_attempts,
            analytic_shot_succeeded=analytic_shot_succeeded,
            reference_path=tuple(reference_diagnostics),
            accumulated_reference_cost=(
                reference_diagnostics[-1].accumulated_reference_cost
                if reference_diagnostics
                else 0.0
            ),
            connector_reference_cost=connector_reference_cost,
            maximum_reference_cross_track_error=(
                max(
                    diagnostic.cross_track_error
                    for diagnostic in reference_diagnostics
                )
                if reference_diagnostics
                else 0.0
            ),
            failure_reason="",
        )
        return path

    def _state_key(
        self,
        state: PlannerState,
        reference: _ReferenceProjection | None = None,
    ) -> tuple[int, ...]:
        key = (
            round(state.x1 / self.params.xy_resolution),
            round(state.y1 / self.params.xy_resolution),
            self._angle_bin(state.psi1, self.params.psi1_size),
            self._angle_bin(state.psi2, self.params.psi2_size),
            int(state.reverse),
        )
        if self._reference_weights_enabled and reference is not None:
            return (*key, round(reference.station / self.params.xy_resolution))
        return key

    @staticmethod
    def _angle_bin(angle: float, size: int) -> int:
        normalized = wrap_to_pi(angle) % (2.0 * math.pi)
        return round(normalized * max(size, 1) / (2.0 * math.pi)) % max(size, 1)

    @staticmethod
    def _longitudinal_offset(start: PlannerState, goal: PlannerState) -> float:
        return math.cos(start.psi1) * (goal.x1 - start.x1) + math.sin(
            start.psi1
        ) * (goal.y1 - start.y1)

    @property
    def minimum_turning_radius(self) -> float:
        """Minimum truck turning radius implied by geometry and steering limit."""

        return self.geometry.truck_wheelbase / math.tan(self.params.max_steering_angle)

    def reeds_shepp_distance(self, state: PlannerState, goal: PlannerState) -> float:
        """Return obstacle-free bounded-curvature truck-pose distance."""

        return ReedsSheppStateSpace(self.minimum_turning_radius).distance(
            (state.x1, state.y1, state.psi1),
            (goal.x1, goal.y1, goal.psi1),
        )

    def _propagate_curvature(
        self, state: PlannerState, curvature: float, distance: float
    ) -> PlannerState:
        return propagate_curvature(state, curvature, distance, self.geometry)

    def _propagate(self, state: PlannerState, steering: float, distance: float) -> PlannerState:
        return propagate_steering(state, steering, distance, self.geometry)

    def _rollout(
        self, state: PlannerState, steering: float, distance: float
    ) -> list[PlannerState] | None:
        steps = max(1, math.ceil(abs(distance) / self.params.body_sample_resolution))
        increment = distance / steps
        result = []
        current = state
        for _ in range(steps):
            current = self._propagate(current, steering, increment)
            if not self._state_valid(current):
                return None
            result.append(current)
        return result

    def _straight_shot(
        self, start: PlannerState, goal: PlannerState
    ) -> list[PlannerState] | None:
        if not self._state_valid(start):
            return None
        longitudinal = self._longitudinal_offset(start, goal)
        if longitudinal < 0.0 and not self.params.allow_reverse:
            return None
        reverse = longitudinal < 0.0
        start_sample = replace(start, reverse=reverse)
        if abs(longitudinal) <= 1.0e-12:
            path = [start_sample]
        else:
            rollout = self._rollout(start_sample, 0.0, longitudinal)
            if rollout is None:
                return None
            path = [start_sample, *rollout]
        if not self._goal_tolerances_satisfied(path[-1], goal, scale=1.0):
            return None
        return path

    def _reeds_shepp_shot(
        self, start: PlannerState, goal: PlannerState
    ) -> list[PlannerState] | None:
        """Build and validate one front-hitch Reeds-Shepp connector."""

        if not self.params.use_reeds_shepp_shot or not self._state_valid(start):
            return None
        state_space = ReedsSheppStateSpace(self.minimum_turning_radius)
        path: ReedsSheppPath = state_space.shortest_path(
            (start.x1, start.y1, start.psi1),
            (goal.x1, goal.y1, goal.psi1),
        )
        if not math.isfinite(path.length) or path.length > self.params.reeds_shepp_shot_distance:
            return None
        nonzero_lengths = [
            value for value in path.segment_lengths if abs(value) > 1.0e-12
        ]
        if not self.params.allow_reverse and any(value < 0.0 for value in nonzero_lengths):
            return None
        required_direction = self._required_global_direction()
        if required_direction is not None and any(
            math.copysign(1.0, value) != required_direction
            for value in nonzero_lengths
        ):
            return None
        if (
            self.params.require_reverse_rs_when_goal_behind
            and self._longitudinal_offset(start, goal) < 0.0
            and path.reverse_ratio + 1.0e-12 < self.params.min_reverse_ratio_for_rs_shot
        ):
            return None

        first_reverse = bool(nonzero_lengths and nonzero_lengths[0] < 0.0)
        states = [replace(start, reverse=first_reverse)]
        current = states[0]
        radius = self.minimum_turning_radius
        for segment_type, normalized_length in zip(
            path.segment_types, path.segment_lengths
        ):
            physical_length = radius * normalized_length
            if abs(physical_length) <= 1.0e-12:
                continue
            if segment_type == "L":
                curvature = 1.0 / radius
            elif segment_type == "R":
                curvature = -1.0 / radius
            elif segment_type == "S":
                curvature = 0.0
            else:
                continue
            sample_count = max(
                1,
                math.ceil(
                    abs(physical_length)
                    / min(
                        self.params.reeds_shepp_shot_step,
                        self.params.body_sample_resolution,
                    )
                ),
            )
            increment = physical_length / sample_count
            for _ in range(sample_count):
                current = self._propagate_curvature(current, curvature, increment)
                if not self._state_valid(current):
                    return None
                states.append(current)
        if not self._goal_tolerances_satisfied(states[-1], goal, scale=1.0):
            return None
        return states

    def _is_goal(
        self,
        state: PlannerState,
        reference: _ReferenceProjection | None = None,
    ) -> bool:
        assert self._goal is not None
        if self._reference_goal_station is not None:
            if reference is None:
                reference = self._project_reference(state, None)
            return (
                reference is not None
                and reference.station + 1.0e-9 >= self._reference_goal_station
                and reference.cross_track_error
                <= self.params.station_goal_lateral_range
                and reference.heading_error <= self.params.station_goal_heading_range
                and self._state_valid(state)
            )
        return self._goal_tolerances_satisfied(state, self._goal, scale=0.5)

    def _goal_tolerances_satisfied(
        self, state: PlannerState, goal: PlannerState, *, scale: float
    ) -> bool:
        longitudinal = math.cos(goal.psi1) * (state.x1 - goal.x1) + math.sin(
            goal.psi1
        ) * (state.y1 - goal.y1)
        lateral = -math.sin(goal.psi1) * (state.x1 - goal.x1) + math.cos(
            goal.psi1
        ) * (state.y1 - goal.y1)
        return (
            (not self.params.only_behind_solutions or longitudinal <= 1.0e-12)
            and abs(longitudinal) <= scale * self.params.longitudinal_goal_range
            and abs(lateral) <= scale * self.params.lateral_goal_range
            and angle_difference(state.psi1, goal.psi1)
            <= scale * self.params.psi1_goal_range
            and angle_difference(state.psi2, goal.psi2)
            <= scale * self.params.psi2_goal_range
            and angle_difference(
                state.gamma,
                goal.gamma,
            )
            <= scale * self.params.gamma_goal_range
            and self._state_valid(state)
        )

    def _transition_cost(
        self,
        current: _SearchNode,
        next_state: PlannerState,
        steering: float,
        direction_switch: bool,
        next_reference: _ReferenceProjection | None = None,
        *,
        arc: float | None = None,
    ) -> float:
        distance = self.params.step_length if arc is None else max(0.0, float(arc))
        primitive_cost = distance
        primitive_cost += self.params.curve_weight * abs(steering) / max(
            self.params.max_steering_angle, 1.0e-6
        ) * distance
        if next_state.reverse:
            primitive_cost *= 1.0 + self.params.reverse_weight
        cost = current.g + primitive_cost
        if self.params.prefer_reverse_when_goal_behind and self._goal_behind and not next_state.reverse:
            cost += self.params.forward_penalty_when_goal_behind * distance
        abs_gamma = abs(next_state.gamma)
        normalized = abs_gamma / max(self.params.max_abs_gamma, 1.0e-6)
        cost += self.params.gamma_weight * normalized * normalized * distance
        cost += self.params.steering_change_weight * abs(steering - current.steering) / max(
            self.params.max_steering_angle, 1.0e-6
        )
        if direction_switch:
            cost += self.params.direction_change_weight * (
                1.0 + 1.0 / (1.0 + current.direction_distance)
            )
        cost += self._reference_cost_increment(
            current.reference, next_reference, arc=distance
        )
        return cost

    def _heuristic(self, state: PlannerState) -> float:
        assert self._goal is not None
        if self._reference_goal_station is not None and self._reference_goal_xy is not None:
            x2, y2 = self.trailer_rear_axle(state)
            x2_y2_distance = math.hypot(
                self._reference_goal_xy[0] - x2,
                self._reference_goal_xy[1] - y2,
            )
            projection = self._project_reference(state, None)
            station_distance = (
                max(0.0, self._reference_goal_station - projection.station)
                if projection is not None
                else 0.0
            )
            return self.params.distance_heuristic_weight * max(
                x2_y2_distance, station_distance
            )
        distance = math.hypot(
            self._goal.x1 - state.x1, self._goal.y1 - state.y1
        )
        if self.params.use_constrained_heuristic:
            distance = max(distance, self.reeds_shepp_distance(state, self._goal))
        if self.params.use_unconstrained_heuristic:
            cell = self._world_to_grid(state.x1, state.y1)
            if cell is not None and self._obstacle_cost:
                grid_x, grid_y = cell
                obstacle_distance = self._obstacle_cost[grid_y * self._grid.width + grid_x]
                if math.isfinite(obstacle_distance):
                    distance = max(distance, obstacle_distance)
        return self.params.distance_heuristic_weight * distance

    def _compute_obstacle_heuristic(self) -> None:
        assert self._grid is not None and self._goal is not None
        self._obstacle_cost = [math.inf] * len(self._grid.data)
        goal_cell = self._world_to_grid(self._goal.x1, self._goal.y1)
        if goal_cell is None:
            return
        goal_x, goal_y = goal_cell
        goal_id = goal_y * self._grid.width + goal_x
        if self._occupied[goal_id]:
            return
        self._obstacle_cost[goal_id] = 0.0
        queue = [(0.0, goal_id)]
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
        while queue:
            cost, cell_id = heapq.heappop(queue)
            if cost > self._obstacle_cost[cell_id] + 1.0e-9:
                continue
            x = cell_id % self._grid.width
            y = cell_id // self._grid.width
            for dx, dy in offsets:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self._grid.width and 0 <= ny < self._grid.height):
                    continue
                next_id = ny * self._grid.width + nx
                if self._occupied[next_id]:
                    continue
                step = self._grid.resolution * (1.0 if dx == 0 or dy == 0 else math.sqrt(2.0))
                next_cost = cost + step
                if next_cost < self._obstacle_cost[next_id]:
                    self._obstacle_cost[next_id] = next_cost
                    heapq.heappush(queue, (next_cost, next_id))

    def _world_to_grid(self, x: float, y: float) -> tuple[int, int] | None:
        assert self._grid is not None
        return world_to_grid(self._grid, x, y)

    def _point_occupied(self, x: float, y: float) -> bool:
        cell = self._world_to_grid(x, y)
        if cell is None:
            return True
        grid_x, grid_y = cell
        return self._occupied[grid_y * self._grid.width + grid_x]

    def _footprint_collides(
        self, origin_x: float, origin_y: float, yaw: float, front: float, rear: float, width: float
    ) -> bool:
        assert self._collision_checker is not None
        return self._collision_checker.footprint_collides(
            origin_x, origin_y, yaw, front, rear, width
        )

    def _state_valid(self, state: PlannerState) -> bool:
        return self._state_invalid_reason(state) is None

    def _state_invalid_reason(self, state: PlannerState) -> str | None:
        assert self._collision_checker is not None
        return self._collision_checker.state_invalid_reason(state, self.geometry)

    @staticmethod
    def _reconstruct(nodes: list[_SearchNode], index: int) -> list[PlannerState]:
        segments: list[tuple[PlannerState, ...]] = []
        while True:
            node = nodes[index]
            if node.parent is None:
                start = node.state
                break
            segments.append(node.rollout)
            index = node.parent
        segments.reverse()
        if not segments:
            return [start]
        path = [replace(start, reverse=segments[0][0].reverse)]
        for segment in segments:
            for state in segment:
                if path and HybridAStar._same_sample(path[-1], state):
                    continue
                path.append(state)
        return path

    @staticmethod
    def _same_sample(left: PlannerState, right: PlannerState) -> bool:
        return (
            math.hypot(left.x1 - right.x1, left.y1 - right.y1) <= 1.0e-12
            and angle_difference(left.psi1, right.psi1) <= 1.0e-12
            and angle_difference(left.psi2, right.psi2) <= 1.0e-12
        )
