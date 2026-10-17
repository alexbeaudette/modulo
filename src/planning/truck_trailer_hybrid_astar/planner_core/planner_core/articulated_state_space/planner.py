"""OPEN-list search over physical articulated states and control history."""

from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field
from collections import Counter
from typing import Callable, Sequence

from ..common import (
    OccupancyGridCollisionChecker,
    PlannerGeometry,
    PlannerState,
    propagate_steering,
    trailer_rear_axle_position,
    wrap_to_pi,
)
from ..common.parking_goal import ParkingGoalRegion
from .edge_rollout import (
    EdgeRolloutProfiler,
    ValidatedEdgeResult,
    rollout_transition_edge,
)
from ..hybrid_astar.reeds_shepp import ReedsSheppPath, ReedsSheppStateSpace
from .types import (
    FORWARD,
    REVERSE,
    ArticulatedPlanResult,
    ArticulatedRejoinGoal,
    ArticulatedRootSearchDiagnostics,
    ArticulatedSearchRoot,
    ArticulatedSearchDiagnostics,
    ArticulatedStateSpaceParameters,
    DirectionSegment,
    NearbyOpenStateAudit,
    OpenPriorityComponents,
    RetainedSearchBranch,
    SearchTraceRecord,
    WinningAncestryNodeAudit,
)
from .obstacle_heuristic import ObstacleCostField
from .profiling import ArticulatedSearchProfiler


@dataclass
class _Node:
    state: PlannerState
    steering: float
    direction: int
    distance_since_switch: float
    cost: float
    parent: "_Node | None"
    edge: ValidatedEdgeResult | None
    node_id: int
    depth: int
    family_stage: int
    has_forward_to_reverse: bool
    direction_switches: int
    forward_setup_distance: float
    root: ArticulatedSearchRoot
    heuristic_components: OpenPriorityComponents | tuple[float, float, float, float] | None = None
    initially_retained: bool = False
    edge_source: str = "physical_search"


@dataclass
class _AnalyticStats:
    attempted: int = 0
    rejected_before_propagation: int = 0
    rejected_truck_collision: int = 0
    rejected_trailer_collision: int = 0
    rejected_articulation: int = 0
    rejected_steering_transition: int = 0
    rejected_terminal_state: int = 0
    valid: int = 0
    direct_goal: int = 0
    recovery: int = 0
    generation_seconds: float = 0.0
    ranking_seconds: float = 0.0
    replay_seconds: float = 0.0
    termination_expansion: int | None = None
    candidates_generated: int = 0
    candidates_evaluated: int = 0
    candidate_families_evaluated: set[tuple[str, ...]] = field(default_factory=set)
    accepted_candidate_rank: int | None = None
    shortest_failed_later_succeeded: int = 0
    candidate_rejections: Counter[tuple[int, str]] = field(default_factory=Counter)


class ArticulatedStateSpacePlanner:
    """Local A-to-B planner; it has no production mission or ROS side effects."""

    def __init__(
        self,
        geometry: PlannerGeometry,
        parameters: ArticulatedStateSpaceParameters | None = None,
        *,
        semantic_cost_evaluator: object | None = None,
    ) -> None:
        if not isinstance(geometry, PlannerGeometry):
            raise TypeError("geometry must be PlannerGeometry")
        self.geometry = geometry
        self.parameters = parameters or ArticulatedStateSpaceParameters()
        if semantic_cost_evaluator is not None and not callable(
            getattr(semantic_cost_evaluator, "trajectory_exposure", None)
        ):
            raise TypeError("semantic_cost_evaluator must provide trajectory_exposure")
        self.semantic_cost_evaluator = semantic_cost_evaluator
        self._steering_actions_generated = 0

    def trajectory_cost(
        self,
        states: Sequence[PlannerState],
        steering_profile: Sequence[float],
        travel_increments: Sequence[float],
        directions: Sequence[int],
        *,
        initial_steering: float,
        initial_direction: int,
    ) -> float:
        """Evaluate a replayed prefix with the search's physical cost terms."""

        states = tuple(states)
        steering_profile = tuple(steering_profile)
        travel_increments = tuple(travel_increments)
        directions = tuple(directions)
        count = len(travel_increments)
        if len(states) != count + 1:
            raise ValueError("states must contain one more value than increments")
        if len(steering_profile) != count or len(directions) != count:
            raise ValueError("control, increment, and direction lengths must match")
        if initial_direction not in (FORWARD, REVERSE):
            raise ValueError("initial_direction must be +1 or -1")
        if any(direction not in (FORWARD, REVERSE) for direction in directions):
            raise ValueError("directions must contain only +1 or -1")
        if any(not math.isfinite(ds) or ds < 0.0 for ds in travel_increments):
            raise ValueError("travel increments must be finite and nonnegative")
        if not math.isfinite(initial_steering):
            raise ValueError("initial_steering must be finite")
        p = self.parameters
        cost = 0.0
        previous_steering = initial_steering
        previous_direction = initial_direction
        for state, steering, distance, direction in zip(states[1:], steering_profile, travel_increments, directions):
            cost += distance * (p.reverse_cost_multiplier if direction == REVERSE else 1.0)
            cost += p.steering_change_weight * abs(steering - previous_steering)
            cost += p.articulation_weight * abs(state.gamma) * distance
            if direction != previous_direction:
                cost += p.direction_switch_penalty
            previous_steering = steering
            previous_direction = direction
        if self.semantic_cost_evaluator is not None:
            cost += self.semantic_cost_evaluator.trajectory_exposure(states, travel_increments).weighted_cost
        return cost

    def plan(
        self,
        start: PlannerState,
        goal: ArticulatedRejoinGoal | ParkingGoalRegion,
        *,
        initial_steering: float,
        collision_checker: OccupancyGridCollisionChecker,
        route_reference: object | None = None,
        profiling_enabled: bool = False,
        cancel_requested: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        expanded_state_callback: Callable[[PlannerState, float, int], object | None] | None = None,
        recovery_callback: Callable[[PlannerState, float, int], object | None] | None = None,
        allowed_directions: Sequence[int] | None = None,
    ) -> ArticulatedPlanResult:
        """Search for a feasible dense physical trajectory from A to B."""

        return self.plan_multi(
            (ArticulatedSearchRoot(start, initial_steering),),
            goal,
            collision_checker=collision_checker,
            route_reference=route_reference,
            profiling_enabled=profiling_enabled,
            cancel_requested=cancel_requested,
            progress_callback=progress_callback,
            expanded_state_callback=expanded_state_callback,
            recovery_callback=recovery_callback,
            allowed_directions=allowed_directions,
        )

    def plan_multi(
        self,
        roots: Sequence[ArticulatedSearchRoot],
        goal: ArticulatedRejoinGoal | ParkingGoalRegion,
        *,
        collision_checker: OccupancyGridCollisionChecker,
        route_reference: object | None = None,
        profiling_enabled: bool = False,
        cancel_requested: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        expanded_state_callback: Callable[[PlannerState, float, int], object | None] | None = None,
        recovery_callback: Callable[[PlannerState, float, int], object | None] | None = None,
        allowed_directions: Sequence[int] | None = None,
    ) -> ArticulatedPlanResult:
        """Search one physical OPEN list seeded from multiple validated roots."""

        started = time.perf_counter()
        self._steering_actions_generated = 0
        analytic_stats = _AnalyticStats()
        profiler = ArticulatedSearchProfiler(profiling_enabled)
        rollout_profiler = EdgeRolloutProfiler(profiling_enabled)
        reeds_shepp_cache: dict[tuple[int, int, int], float] = {}
        roots = tuple(roots)
        if not roots:
            raise ValueError("roots must not be empty")
        if any(not isinstance(root, ArticulatedSearchRoot) for root in roots):
            raise TypeError("roots must contain ArticulatedSearchRoot values")
        root_ids = [root.root_id for root in roots]
        if len(set(root_ids)) != len(root_ids):
            raise ValueError("root_id values must be unique")
        # Retained as an ignored keyword for callers of the former Frenet-coupled API.
        del route_reference
        self._validate_common_inputs(goal, collision_checker)
        if expanded_state_callback is not None and recovery_callback is not None:
            raise ValueError("expanded_state_callback and recovery_callback are mutually exclusive")
        expanded_state_callback = expanded_state_callback or recovery_callback
        expansion_directions = self._expansion_directions(allowed_directions)
        for root in roots:
            self._validate_root(root)
        start = roots[0].state
        goal_reason = collision_checker.state_invalid_reason(goal.state, self.geometry)
        for index, search_root in enumerate(roots):
            start_reason = collision_checker.state_invalid_reason(search_root.state, self.geometry)
            if start_reason or abs(search_root.state.gamma) > self.parameters.maximum_articulation:
                label = "invalid_start" if len(roots) == 1 else f"invalid_root[{index}]"
                return self._failure(
                    search_root.state,
                    goal,
                    started,
                    f"{label}: {start_reason or 'articulation_limit_exceeded'}",
                    profiler=profiler,
                    roots=roots,
                )
        if goal_reason or abs(goal.state.gamma) > self.parameters.maximum_articulation:
            return self._failure(
                start,
                goal,
                started,
                f"invalid_goal: {goal_reason or 'articulation_limit_exceeded'}",
                profiler=profiler,
                roots=roots,
            )

        with profiler.measure("obstacle_heuristic_build"):
            obstacle_cost = self._build_obstacle_cost_field(collision_checker, goal)
        reeds_shepp = ReedsSheppStateSpace(self.geometry.truck_wheelbase / math.tan(self.parameters.maximum_steering))

        counter = itertools.count()
        open_heap: list[tuple[float, float, int, _Node]] = []
        seeded_root_nodes: list[_Node] = []
        best_cost: dict[tuple[int, ...], float] = {}
        best_root_station: dict[tuple[int, ...], float] = {}
        best_node_by_key: dict[tuple[int, ...], _Node] = {}
        search_trace: list[SearchTraceRecord] = []
        for node_id, search_root in enumerate(roots):
            root_node = _Node(
                search_root.state,
                float(search_root.initial_steering),
                REVERSE if search_root.state.reverse else FORWARD,
                self.parameters.minimum_direction_switch_distance
                if search_root.initial_distance_since_switch is None
                else float(search_root.initial_distance_since_switch),
                search_root.initial_cost,
                None,
                None,
                node_id,
                0,
                self._initial_family_stage(search_root.state),
                False,
                0,
                0.0,
                search_root,
            )
            root_components = self._heuristic_components(
                root_node,
                goal,
                obstacle_cost,
                reeds_shepp,
                profiler,
                reeds_shepp_cache,
            )
            root_node.heuristic_components = root_components
            key = self._key(root_node)
            incumbent_cost = best_cost.get(key, math.inf)
            incumbent_station = best_root_station.get(key, -math.inf)
            entered_open = root_node.cost < incumbent_cost - 1.0e-12 or (
                abs(root_node.cost - incumbent_cost) <= 1.0e-12 and search_root.route_station > incumbent_station
            )
            if entered_open:
                best_cost[key] = root_node.cost
                best_root_station[key] = search_root.route_station
                best_node_by_key[key] = root_node
                root_node.initially_retained = True
                seeded_root_nodes.append(root_node)
                priority = root_components.total_priority
                with profiler.measure("open_heap_operations"):
                    heapq.heappush(
                        open_heap,
                        (priority, -search_root.route_station, next(counter), root_node),
                    )
            search_trace.append(
                self._trace_record(
                    "open" if entered_open else "dominated",
                    root_node,
                    root_components,
                    entered_open=entered_open,
                    rejection_reason="" if entered_open else "closed_key_not_improved",
                )
            )
        expanded = generated = 0
        peak_open_size = len(open_heap)
        trace: list[PlannerState] = []
        next_node_id = itertools.count(len(roots))
        live_root_nodes = [
            node
            for node in seeded_root_nodes
            if abs(node.cost - best_cost[self._key(node)]) <= 1.0e-12
            and abs(node.root.route_station - best_root_station[self._key(node)]) <= 1.0e-12
        ]
        best_node = min(
            live_root_nodes,
            key=lambda item: self._partial_rank(
                item,
                goal,
                obstacle_cost,
                reeds_shepp,
                item.heuristic_components,
            ),
        )
        best_rank = self._partial_rank(
            best_node,
            goal,
            obstacle_cost,
            reeds_shepp,
            best_node.heuristic_components,
        )
        retained_nodes: dict[str, _Node] = {"best_overall_explored": best_node}
        retained_ranks: dict[str, tuple[float, ...]] = {"best_overall_explored": best_rank}
        expanded_node_ids: set[int] = set()
        root_pops: Counter[int | str] = Counter()
        root_expansions: Counter[int | str] = Counter()
        reason = "open_list_exhausted"
        if progress_callback is not None:
            progress_callback(0, 0)

        def stop_reason() -> str | None:
            if cancel_requested is not None and cancel_requested():
                return "search_cancelled"
            if time.perf_counter() - started >= self.parameters.time_limit_seconds:
                return "time_limit_exceeded"
            return None

        while open_heap:
            stopped = stop_reason()
            if stopped is not None:
                reason = stopped
                break
            if expanded >= self.parameters.maximum_expansions:
                reason = "maximum_expansions_exceeded"
                break
            with profiler.measure("open_heap_operations"):
                _, _, _, node = heapq.heappop(open_heap)
            root_pops[node.root.root_id] += 1
            with profiler.measure("state_discretization_closed_lookup"):
                node_key = self._key(node)
                incumbent_cost = best_cost.get(node_key, math.inf)
                stale = node.cost > incumbent_cost + 1e-12 or (
                    abs(node.cost - incumbent_cost) <= 1e-12
                    and node.root.route_station < best_root_station.get(node_key, -math.inf) - 1e-12
                )
            if stale:
                profiler.increment("stale_open_pops")
                continue
            expanded += 1
            root_expansions[node.root.root_id] += 1
            profiler.increment("expanded_states")
            if node.edge is not None:
                profiler.increment(f"primitive_{self._primitive_length_tag(self._edge_distance(node.edge))}_expanded")
            profiler.increment(f"ordinary_expanded_{'forward' if node.direction == FORWARD else 'reverse'}")
            expanded_node_ids.add(node.node_id)
            node_components = node.heuristic_components
            if node_components is None:
                node_components = self._heuristic_components(
                    node,
                    goal,
                    obstacle_cost,
                    reeds_shepp,
                    profiler,
                    reeds_shepp_cache,
                )
                node.heuristic_components = node_components
            with profiler.measure("trace_and_retained_diagnostics"):
                if len(search_trace) < self.parameters.maximum_trace_states:
                    search_trace.append(self._trace_record("expanded", node, node_components, expanded=True))
                if len(trace) < self.parameters.maximum_trace_states:
                    trace.append(node.state)
                rank = self._partial_rank(node, goal, obstacle_cost, reeds_shepp, node_components)
            if rank < best_rank:
                best_node, best_rank = node, rank
            with profiler.measure("goal_checks"):
                goal_reached = self._goal_reached(node, goal, collision_checker)
            if goal_reached:
                self._merge_rollout_profile(profiler, rollout_profiler)
                return self._success(
                    node,
                    goal,
                    collision_checker,
                    expanded,
                    generated,
                    trace,
                    search_trace,
                    started,
                    profiler,
                    peak_open_size=peak_open_size,
                    roots=roots,
                    root_pops=root_pops,
                    root_expansions=root_expansions,
                    analytic_stats=analytic_stats,
                    open_heap=open_heap,
                    best_node_by_key=best_node_by_key,
                    expanded_node_ids=expanded_node_ids,
                )
            if len(expansion_directions) == 2 and self._should_attempt_analytic(node, node_components, expanded):
                stopped = stop_reason()
                if stopped is not None:
                    reason = stopped
                    break
                analytic_node = self._attempt_direct_goal_analytic(
                    node,
                    goal,
                    collision_checker,
                    reeds_shepp,
                    next(next_node_id),
                    analytic_stats,
                    lambda: stop_reason() is not None,
                )
                stopped = stop_reason()
                if stopped is not None:
                    if analytic_node is not None:
                        # The candidate was physically valid, but it was not
                        # accepted because the search contract had expired.
                        analytic_stats.direct_goal = max(0, analytic_stats.direct_goal - 1)
                        analytic_stats.accepted_candidate_rank = None
                    reason = stopped
                    break
                if analytic_node is not None:
                    analytic_stats.termination_expansion = expanded
                    self._merge_rollout_profile(profiler, rollout_profiler)
                    return self._success(
                        analytic_node,
                        goal,
                        collision_checker,
                        expanded,
                        generated,
                        trace,
                        search_trace,
                        started,
                        profiler,
                        termination_kind="analytic_direct_goal",
                        peak_open_size=peak_open_size,
                        roots=roots,
                        root_pops=root_pops,
                        root_expansions=root_expansions,
                        analytic_stats=analytic_stats,
                        open_heap=open_heap,
                        best_node_by_key=best_node_by_key,
                        expanded_node_ids=expanded_node_ids,
                    )
            if expanded_state_callback is not None and len(expansion_directions) == 2:
                stopped = stop_reason()
                if stopped is not None:
                    reason = stopped
                    break
                callback_payload = expanded_state_callback(node.state, node.steering, node.direction)
                stopped = stop_reason()
                if stopped is not None:
                    reason = stopped
                    break
                if callback_payload is not None:
                    self._merge_rollout_profile(profiler, rollout_profiler)
                    return self._success(
                        node,
                        goal,
                        collision_checker,
                        expanded,
                        generated,
                        trace,
                        search_trace,
                        started,
                        profiler,
                        termination_kind="frenet_recovery",
                        termination_payload=callback_payload,
                        peak_open_size=peak_open_size,
                        roots=roots,
                        root_pops=root_pops,
                        root_expansions=root_expansions,
                        analytic_stats=analytic_stats,
                        open_heap=open_heap,
                        best_node_by_key=best_node_by_key,
                        expanded_node_ids=expanded_node_ids,
                    )

            cancelled = False
            edge_length = self._primitive_length(node, goal, collision_checker)
            steering_targets = self._steering_targets(node.steering, edge_length)
            primitive_tag = self._primitive_length_tag(edge_length)
            self._steering_actions_generated += len(steering_targets)
            profiler.increment("steering_actions_generated", len(steering_targets))
            for direction in expansion_directions:
                switched = direction != node.direction
                if switched and node.distance_since_switch + 1e-12 < self.parameters.minimum_direction_switch_distance:
                    profiler.increment("switch_policy_skips", len(steering_targets))
                    profiler.reject(
                        "minimum_direction_switch_distance",
                        len(steering_targets),
                    )
                    continue
                profiler.increment("primitive_direction_fans")
                for target in steering_targets:
                    if cancel_requested is not None and cancel_requested():
                        reason = "search_cancelled"
                        cancelled = True
                        break
                    profiler.increment("attempted_children")
                    direction_name = "forward" if direction == FORWARD else "reverse"
                    profiler.increment(f"ordinary_generated_{direction_name}")
                    profiler.increment(f"primitive_{primitive_tag}_generated")
                    if switched:
                        profiler.increment("physical_switches_generated")
                    rollout_started = time.perf_counter() if profiling_enabled else 0.0
                    edge = rollout_transition_edge(
                        node.state,
                        node.steering,
                        target,
                        edge_length,
                        self.geometry,
                        propagation_resolution=self.parameters.propagation_resolution,
                        maximum_steering=self.parameters.maximum_steering,
                        maximum_steering_change_per_metre=self.parameters.maximum_steering_change_per_metre,
                        maximum_articulation=self.parameters.maximum_articulation,
                        collision_checker=collision_checker,
                        direction=float(direction),
                        profiler=rollout_profiler,
                        initial_state_prevalidated=True,
                    )
                    if profiling_enabled:
                        profiler.increment("dense_rollout_calls")
                        profiler.add_time(
                            "other_rollout_overhead",
                            time.perf_counter() - rollout_started,
                        )
                    candidate_state = edge.final_state
                    family_stage = self._family_stage(
                        node.family_stage,
                        candidate_state,
                        direction,
                        node.root.state,
                    )
                    candidate_id = next(next_node_id)
                    with profiler.measure("edge_cost"):
                        candidate_cost = node.cost + self._edge_cost(node, edge, switched, profiler=profiler)
                    edge_distance = sum(abs(value) for value in edge.travel_increments)
                    candidate_distance_since_switch = (
                        edge_distance if switched else node.distance_since_switch + edge_distance
                    )
                    if not edge.valid:
                        profiler.increment(f"primitive_{primitive_tag}_hard_rejected")
                        profiler.increment(f"ordinary_rejected_{direction_name}")
                        if edge_length > 1.0 + 1.0e-12:
                            profiler.increment("long_primitive_hard_rejections")
                            profiler.increment(f"long_primitive_rejection:{edge.invalid_reason}")
                        profiler.reject(edge.invalid_reason)
                        if len(search_trace) < self.parameters.maximum_trace_states:
                            with profiler.measure("node_trajectory_allocation_copying"):
                                candidate = self._make_candidate(
                                    node,
                                    edge,
                                    direction,
                                    switched,
                                    candidate_cost,
                                    candidate_id,
                                    family_stage,
                                    candidate_distance_since_switch,
                                )
                            candidate_components = self._heuristic_components(
                                candidate,
                                goal,
                                obstacle_cost,
                                reeds_shepp,
                                profiler=None,
                                reeds_shepp_cache=None,
                            )
                            with profiler.measure("trace_and_retained_diagnostics"):
                                search_trace.append(
                                    self._trace_record(
                                        "rejected",
                                        candidate,
                                        candidate_components,
                                        rejection_reason=edge.invalid_reason,
                                    )
                                )
                        continue
                    generated += 1
                    profiler.increment("valid_children")
                    with profiler.measure("state_discretization_closed_lookup"):
                        key = self._key_values(
                            candidate_state,
                            edge.final_steering,
                            direction,
                            candidate_distance_since_switch,
                        )
                        incumbent_cost = best_cost.get(key, math.inf)
                        dominated = candidate_cost > incumbent_cost - 1e-12 and not (
                            abs(candidate_cost - incumbent_cost) <= 1e-12
                            and node.root.route_station > best_root_station.get(key, -math.inf) + 1e-12
                        )
                    if dominated:
                        profiler.increment(f"primitive_{primitive_tag}_dominance_rejected")
                        profiler.increment("duplicate_closed_rejections")
                        profiler.increment(f"ordinary_rejected_{direction_name}")
                        if len(search_trace) < self.parameters.maximum_trace_states:
                            with profiler.measure("node_trajectory_allocation_copying"):
                                candidate = self._make_candidate(
                                    node,
                                    edge,
                                    direction,
                                    switched,
                                    candidate_cost,
                                    candidate_id,
                                    family_stage,
                                    candidate_distance_since_switch,
                                )
                            candidate_components = self._heuristic_components(
                                candidate,
                                goal,
                                obstacle_cost,
                                reeds_shepp,
                                profiler=None,
                                reeds_shepp_cache=None,
                            )
                            with profiler.measure("trace_and_retained_diagnostics"):
                                search_trace.append(
                                    self._trace_record(
                                        "dominated",
                                        candidate,
                                        candidate_components,
                                        rejection_reason="closed_key_not_improved",
                                    )
                                )
                        continue
                    best_cost[key] = candidate_cost
                    best_root_station[key] = node.root.route_station
                    with profiler.measure("node_trajectory_allocation_copying"):
                        candidate = self._make_candidate(
                            node,
                            edge,
                            direction,
                            switched,
                            candidate_cost,
                            candidate_id,
                            family_stage,
                            candidate_distance_since_switch,
                        )
                    candidate.initially_retained = True
                    best_node_by_key[key] = candidate
                    candidate_components = self._heuristic_components(
                        candidate,
                        goal,
                        obstacle_cost,
                        reeds_shepp,
                        profiler,
                        reeds_shepp_cache,
                    )
                    candidate.heuristic_components = candidate_components
                    priority = candidate_components.total_priority
                    with profiler.measure("open_heap_operations"):
                        heapq.heappush(
                            open_heap,
                            (
                                priority,
                                -candidate.root.route_station,
                                next(counter),
                                candidate,
                            ),
                        )
                    peak_open_size = max(peak_open_size, len(open_heap))
                    profiler.increment("entered_open_children")
                    profiler.increment(f"ordinary_admitted_{direction_name}")
                    profiler.increment(f"primitive_{primitive_tag}_admitted")
                    if switched:
                        profiler.increment("physical_switches_admitted")
                    with profiler.measure("trace_and_retained_diagnostics"):
                        if len(search_trace) < self.parameters.maximum_trace_states:
                            search_trace.append(
                                self._trace_record(
                                    "open",
                                    candidate,
                                    candidate_components,
                                    entered_open=True,
                                )
                            )
                        self._consider_retained_node(
                            candidate,
                            candidate_components,
                            goal,
                            obstacle_cost,
                            reeds_shepp,
                            retained_nodes,
                            retained_ranks,
                        )
                if cancelled:
                    break
            if progress_callback is not None:
                progress_callback(expanded, generated)
            if cancelled:
                break

        self._merge_rollout_profile(profiler, rollout_profiler)
        if progress_callback is not None:
            progress_callback(expanded, generated)

        retained_nodes = {"ordinary_best_failed": best_node, **retained_nodes}
        with profiler.measure("trace_and_retained_diagnostics"):
            retained_branches = self._build_retained_branches(
                retained_nodes,
                goal,
                obstacle_cost,
                reeds_shepp,
                open_heap,
                best_cost,
                expanded_node_ids,
            )
        return self._failure(
            start,
            goal,
            started,
            reason,
            expanded,
            generated,
            trace,
            search_trace,
            best_node,
            collision_checker,
            retained_branches,
            profiler,
            peak_open_size=peak_open_size,
            roots=roots,
            root_pops=root_pops,
            root_expansions=root_expansions,
            analytic_stats=analytic_stats,
        )

    def _should_attempt_analytic(self, node, components, expanded) -> bool:
        p = self.parameters
        return (
            p.use_reeds_shepp_analytic_expansion
            and (expanded == 1 or expanded % p.reeds_shepp_analytic_interval == 0)
            and components.reeds_shepp_heuristic <= p.reeds_shepp_analytic_max_distance
            and abs(node.state.gamma) <= p.maximum_articulation - p.reeds_shepp_analytic_min_articulation_reserve
        )

    def _attempt_direct_goal_analytic(
        self,
        node,
        goal,
        checker,
        reeds_shepp,
        node_id,
        stats,
        stop_requested: Callable[[], bool] | None = None,
    ) -> _Node | None:
        """Rank bounded tractor RS proposals and replay them authoritatively."""

        stats.attempted += 1
        generated_at = time.perf_counter()
        try:
            paths = reeds_shepp.candidate_paths(
                (node.state.x1, node.state.y1, node.state.psi1),
                (goal.state.x1, goal.state.y1, goal.state.psi1),
            )
        except (RuntimeError, TypeError, ValueError, OverflowError):
            stats.generation_seconds += time.perf_counter() - generated_at
            stats.rejected_before_propagation += 1
            return None
        stats.generation_seconds += time.perf_counter() - generated_at
        stats.candidates_generated += len(paths)

        p = self.parameters
        ranking_at = time.perf_counter()
        eligible = tuple(path for path in paths if path.length <= p.reeds_shepp_analytic_max_distance + 1.0e-12)
        if p.reeds_shepp_analytic_candidate_limit == 1:
            # Preserve the historical one-shortest-path behavior exactly.
            ranked = eligible[:1]
        else:
            ranked = tuple(
                sorted(
                    eligible,
                    key=lambda path: self._analytic_path_rank(node, path),
                )
            )[: p.reeds_shepp_analytic_candidate_limit]
        stats.ranking_seconds += time.perf_counter() - ranking_at
        if not ranked:
            stats.rejected_before_propagation += 1
            return None

        shortest_rejected = False
        for rank, path in enumerate(ranked, start=1):
            if stop_requested is not None and stop_requested():
                return None
            stats.candidates_evaluated += 1
            family = tuple(
                f"{kind}{'F' if length > 0.0 else 'R'}"
                for kind, length in zip(path.segment_types, path.segment_lengths)
                if kind != "N" and abs(length) > 1.0e-10
            )
            stats.candidate_families_evaluated.add(family)
            terminal, rejection = self._replay_direct_goal_analytic_candidate(node, goal, checker, path, node_id, stats)
            if terminal is not None:
                stats.accepted_candidate_rank = rank
                if shortest_rejected:
                    stats.shortest_failed_later_succeeded += 1
                return terminal
            assert rejection is not None
            stats.candidate_rejections[(rank, rejection)] += 1
            if path is paths[0]:
                shortest_rejected = True
        return None

    def _analytic_path_rank(self, node: _Node, path: ReedsSheppPath) -> tuple:
        """Cheap deterministic score using existing physical search costs."""

        p = self.parameters
        cost = 0.0
        previous_steering = node.steering
        previous_direction = node.direction
        for kind, normalized_length in zip(path.segment_types, path.segment_lengths):
            signed_length = normalized_length * path.turning_radius
            if kind == "N" or abs(signed_length) <= 1.0e-10:
                continue
            direction = FORWARD if signed_length > 0.0 else REVERSE
            target = p.maximum_steering if kind == "L" else -p.maximum_steering if kind == "R" else 0.0
            distance = abs(signed_length)
            cost += distance * (p.reverse_cost_multiplier if direction == REVERSE else 1.0)
            steering_change = abs(target - previous_steering)
            cost += p.steering_change_weight * steering_change
            cost += p.stationary_steering_cost_per_second * steering_change / p.stationary_steering_rate
            if direction != previous_direction:
                cost += p.direction_switch_penalty
            previous_steering = target
            previous_direction = direction
        return (
            cost,
            path.normalized_length,
            path.segment_types,
            path.segment_lengths,
        )

    def _replay_direct_goal_analytic_candidate(
        self, node, goal, checker, path, node_id, stats
    ) -> tuple[_Node | None, str | None]:
        segments = tuple(
            (kind, length * path.turning_radius)
            for kind, length in zip(path.segment_types, path.segment_lengths)
            if kind != "N" and abs(length) > 1.0e-10
        )
        if not segments:
            stats.rejected_before_propagation += 1
            return None, "empty_path"

        p = self.parameters
        travelled_since_switch = node.distance_since_switch
        previous_direction = node.direction
        for _, signed_length in segments:
            direction = FORWARD if signed_length > 0.0 else REVERSE
            if (
                direction != previous_direction
                and travelled_since_switch + 1.0e-12 < p.minimum_direction_switch_distance
            ):
                stats.rejected_steering_transition += 1
                return None, "minimum_direction_switch_distance"
            if direction != previous_direction:
                travelled_since_switch = 0.0
            travelled_since_switch += abs(signed_length)
            previous_direction = direction

        replay_at = time.perf_counter()
        states = [node.state]
        steering_profile: list[float] = []
        increments: list[float] = []
        directions: list[int] = []
        stationary_durations: list[float] = []
        current = node.state
        current_steering = node.steering

        def append_dry_steer(target: float, direction: int) -> None:
            nonlocal current_steering
            change = abs(target - current_steering)
            if change <= 1.0e-12:
                return
            states.append(current)
            steering_profile.append(target)
            increments.append(0.0)
            directions.append(direction)
            stationary_durations.append(change / p.stationary_steering_rate)
            current_steering = target

        for kind, signed_length in segments:
            direction = FORWARD if signed_length > 0.0 else REVERSE
            target = p.maximum_steering if kind == "L" else -p.maximum_steering if kind == "R" else 0.0
            append_dry_steer(target, direction)
            edge = rollout_transition_edge(
                current,
                target,
                target,
                abs(signed_length),
                self.geometry,
                propagation_resolution=p.propagation_resolution,
                maximum_steering=p.maximum_steering,
                maximum_steering_change_per_metre=p.maximum_steering_change_per_metre,
                maximum_articulation=p.maximum_articulation,
                collision_checker=checker,
                direction=float(direction),
                initial_state_prevalidated=True,
            )
            states.extend(edge.states[1:])
            steering_profile.extend(edge.steering_profile)
            increments.extend(edge.travel_increments)
            directions.extend([direction] * len(edge.travel_increments))
            stationary_durations.extend([0.0] * len(edge.travel_increments))
            current = edge.final_state
            current_steering = edge.final_steering
            if not edge.valid:
                stats.replay_seconds += time.perf_counter() - replay_at
                rejection = self._record_analytic_rejection(stats, edge.invalid_reason)
                return None, rejection

        if goal.require_terminal_steering:
            append_dry_steer(goal.terminal_steering, previous_direction)
        stats.replay_seconds += time.perf_counter() - replay_at

        composite = ValidatedEdgeResult(
            states=tuple(states),
            steering=current_steering,
            direction=float(previous_direction),
            travel_increments=tuple(increments),
            final_state=current,
            max_articulation=max(abs(state.gamma) for state in states),
            minimum_clearance=None,
            valid=True,
            invalid_reason="",
            failure_substep=None,
            collision_checked=True,
            production_feasible=True,
            steering_profile=tuple(steering_profile),
            target_steering=current_steering,
            final_steering=current_steering,
            maximum_steering_change_per_metre=0.0,
            stationary_steering_durations=tuple(stationary_durations),
            directions=tuple(directions),
        )
        shot_cost = self.trajectory_cost(
            states,
            steering_profile,
            increments,
            directions,
            initial_steering=node.steering,
            initial_direction=node.direction,
        ) + p.stationary_steering_cost_per_second * sum(stationary_durations)
        direction_switches = sum(left != right for left, right in zip((node.direction, *directions[:-1]), directions))
        terminal = _Node(
            current,
            current_steering,
            previous_direction,
            travelled_since_switch,
            node.cost + shot_cost,
            node,
            composite,
            node_id,
            node.depth + 1,
            self._family_stage(node.family_stage, current, previous_direction, node.root.state),
            node.has_forward_to_reverse
            or any(
                left == FORWARD and right == REVERSE
                for left, right in zip((node.direction, *directions[:-1]), directions)
            ),
            node.direction_switches + direction_switches,
            node.forward_setup_distance,
            node.root,
            edge_source="reeds_shepp",
        )
        if not self._goal_reached(terminal, goal, checker):
            stats.rejected_terminal_state += 1
            return None, "terminal_state"
        stats.valid += 1
        stats.direct_goal += 1
        return terminal, None

    @staticmethod
    def _record_analytic_rejection(stats, reason: str) -> str:
        reason = reason.lower()
        if "truck footprint" in reason:
            stats.rejected_truck_collision += 1
            return "truck_collision"
        elif "trailer footprint" in reason:
            stats.rejected_trailer_collision += 1
            return "trailer_collision"
        elif "articulation" in reason or "gamma" in reason:
            stats.rejected_articulation += 1
            return "articulation"
        elif "steering" in reason:
            stats.rejected_steering_transition += 1
            return "steering_transition"
        else:
            stats.rejected_before_propagation += 1
            return "other_replay"

    def _build_obstacle_cost_field(self, collision_checker, goal):
        """Build the heuristic field queried by ``_heuristic_components``.

        Subclasses that replace the heuristic may return any object with a
        ``query(x, y)`` method; the default is the pure-Python Dijkstra field.
        """

        return ObstacleCostField.build(
            collision_checker.grid,
            collision_checker.occupied_array,
            goal.state.x1,
            goal.state.y1,
        )

    def _validate_common_inputs(self, goal, checker) -> None:
        if not isinstance(goal, (ArticulatedRejoinGoal, ParkingGoalRegion)):
            raise TypeError("goal must be ArticulatedRejoinGoal or ParkingGoalRegion")
        if not isinstance(checker, OccupancyGridCollisionChecker):
            raise TypeError("collision_checker must be OccupancyGridCollisionChecker")
        if abs(goal.terminal_steering) > self.parameters.maximum_steering:
            raise ValueError("terminal steering exceeds the steering limit")

    def _validate_root(self, root: ArticulatedSearchRoot) -> None:
        if abs(root.initial_steering) > self.parameters.maximum_steering:
            raise ValueError("initial steering exceeds the steering limit")

    @staticmethod
    def _expansion_directions(
        allowed_directions: Sequence[int] | None,
    ) -> tuple[int, ...]:
        if allowed_directions is None:
            return (FORWARD, REVERSE)
        directions = tuple(allowed_directions)
        if not directions:
            raise ValueError("allowed_directions must not be empty")
        if any(isinstance(direction, bool) or direction not in (FORWARD, REVERSE) for direction in directions):
            raise ValueError("allowed_directions values must be +1 or -1")
        if len(set(directions)) != len(directions):
            raise ValueError("allowed_directions values must be unique")
        return tuple(int(direction) for direction in directions)

    def _key(self, node: _Node) -> tuple[int, ...]:
        return self._key_values(
            node.state,
            node.steering,
            node.direction,
            node.distance_since_switch,
        )

    def _key_values(
        self,
        state: PlannerState,
        steering: float,
        direction: int,
        distance_since_switch: float,
    ) -> tuple[int, ...]:
        p = self.parameters
        switch_quantum = min(p.adaptive_primitive_lengths) if p.use_adaptive_primitive_length else p.primitive_length
        xy_key_width = min(p.xy_bin_width, switch_quantum)
        switch_bin = min(
            int(math.floor(distance_since_switch / switch_quantum + 1e-9)),
            int(math.ceil(p.minimum_direction_switch_distance / switch_quantum)),
        )
        return (
            round(state.x1 / xy_key_width),
            round(state.y1 / xy_key_width),
            round(wrap_to_pi(state.psi1) / p.truck_yaw_bin_width),
            round(wrap_to_pi(state.psi2) / p.trailer_yaw_bin_width),
            round(steering / p.steering_bin_width),
            direction,
            switch_bin,
        )

    @staticmethod
    def _edge_distance(edge: ValidatedEdgeResult) -> float:
        return sum(abs(value) for value in edge.travel_increments)

    @staticmethod
    def _primitive_length_tag(length: float) -> str:
        if math.isclose(length, 0.5, abs_tol=1.0e-9):
            return "0p5m"
        if math.isclose(length, 1.0, abs_tol=1.0e-9):
            return "1m"
        if math.isclose(length, 2.0, abs_tol=1.0e-9):
            return "2m"
        return f"{length:g}m".replace(".", "p")

    def _primitive_length(
        self,
        node: _Node,
        goal: ArticulatedRejoinGoal | ParkingGoalRegion,
        collision_checker: OccupancyGridCollisionChecker,
    ) -> float:
        """Select one edge length for every successor of an expanded node."""

        p = self.parameters
        if not p.use_adaptive_primitive_length:
            return p.primitive_length
        x2, y2 = trailer_rear_axle_position(node.state, self.geometry)
        gx2, gy2 = trailer_rear_axle_position(goal.state, self.geometry)
        distance = math.hypot(x2 - gx2, y2 - gy2)
        far_length, middle_length, near_length = p.adaptive_primitive_lengths
        far_threshold, near_threshold = p.adaptive_primitive_distance_thresholds
        if distance > far_threshold:
            length = far_length
        elif distance > near_threshold:
            length = middle_length
        else:
            length = near_length
        constrained = (
            collision_checker.state_occupancy_clearance(node.state, self.geometry)
            < p.adaptive_primitive_clearance_threshold
            or abs(node.state.gamma) + 1.0e-12 >= p.adaptive_primitive_articulation_threshold
        )
        if constrained:
            if length == far_length:
                length = middle_length
            elif length == middle_length:
                length = near_length
        return length

    def _make_candidate(
        self,
        parent,
        edge,
        direction,
        switched,
        candidate_cost,
        candidate_id,
        family_stage,
        distance_since_switch,
    ) -> _Node:
        return _Node(
            edge.final_state,
            edge.final_steering,
            direction,
            distance_since_switch,
            candidate_cost,
            parent,
            edge,
            candidate_id,
            parent.depth + 1,
            family_stage,
            parent.has_forward_to_reverse or (parent.direction == FORWARD and direction == REVERSE),
            parent.direction_switches + int(switched),
            (
                parent.forward_setup_distance + sum(edge.travel_increments)
                if parent.direction_switches == 0 and direction == FORWARD
                else parent.forward_setup_distance
            ),
            parent.root,
        )

    def _steering_targets(
        self,
        current_steering: float,
        primitive_length: float | None = None,
    ) -> tuple[float, ...]:
        """Return distinct requested targets for reachable steering trajectories."""

        p = self.parameters
        values = list(p.steering_targets)
        if p.steering_action_policy != "global":
            grid = p.adaptive_steering_grid
            scaled = current_steering / grid
            rounded_grid_index = math.floor(scaled + 0.5) if scaled >= 0.0 else math.ceil(scaled - 0.5)
            centre = max(
                -p.maximum_steering,
                min(p.maximum_steering, rounded_grid_index * grid),
            )
            for offset in range(
                -p.adaptive_steering_local_steps,
                p.adaptive_steering_local_steps + 1,
            ):
                values.append(
                    max(
                        -p.maximum_steering,
                        min(p.maximum_steering, centre + offset * grid),
                    )
                )
        target_by_value: dict[float, float] = {}
        for value in sorted(values):
            target_by_value.setdefault(round(value, 15), value)
        targets = tuple(target_by_value.values())
        if primitive_length is None:
            return targets

        reachable_change = p.maximum_steering_change_per_metre * primitive_length
        minimum = max(-p.maximum_steering, current_steering - reachable_change)
        maximum = min(p.maximum_steering, current_steering + reachable_change)
        representative_by_endpoint: dict[float, float] = {}
        for target in targets:
            endpoint = round(max(minimum, min(maximum, target)), 15)
            representative_by_endpoint.setdefault(endpoint, target)
        return tuple(sorted(representative_by_endpoint.values()))

    def _heuristic_components(
        self,
        node: _Node,
        goal: ArticulatedRejoinGoal,
        obstacle_cost: ObstacleCostField,
        reeds_shepp: ReedsSheppStateSpace,
        profiler: ArticulatedSearchProfiler | None = None,
        reeds_shepp_cache: dict[tuple[int, int, int], float] | None = None,
    ) -> OpenPriorityComponents:
        euclidean = math.hypot(
            node.state.x1 - goal.state.x1,
            node.state.y1 - goal.state.y1,
        )
        if profiler is None:
            obstacle = obstacle_cost.query(node.state.x1, node.state.y1)
        else:
            with profiler.measure("dijkstra_heuristic"):
                obstacle = obstacle_cost.query(node.state.x1, node.state.y1)
            profiler.increment("dijkstra_queries")
        p = self.parameters
        heuristic_key = (
            round(node.state.x1 / p.xy_bin_width),
            round(node.state.y1 / p.xy_bin_width),
            round(wrap_to_pi(node.state.psi1) / p.truck_yaw_bin_width),
        )
        cached = None if reeds_shepp_cache is None else reeds_shepp_cache.get(heuristic_key)
        if cached is None:
            if profiler is None:
                reeds_shepp_distance = reeds_shepp.distance(
                    (node.state.x1, node.state.y1, node.state.psi1),
                    (goal.state.x1, goal.state.y1, goal.state.psi1),
                )
            else:
                with profiler.measure("reeds_shepp_heuristic"):
                    reeds_shepp_distance = reeds_shepp.distance(
                        (node.state.x1, node.state.y1, node.state.psi1),
                        (goal.state.x1, goal.state.y1, goal.state.psi1),
                    )
                profiler.increment("reeds_shepp_cache_misses")
            if reeds_shepp_cache is not None:
                reeds_shepp_cache[heuristic_key] = reeds_shepp_distance
        else:
            reeds_shepp_distance = cached
            if profiler is not None:
                profiler.increment("reeds_shepp_cache_hits")
        finite_candidates = (value for value in (euclidean, obstacle, reeds_shepp_distance) if math.isfinite(value))
        selected = max(finite_candidates, default=math.inf)
        trailer_x, trailer_y = trailer_rear_axle_position(node.state, self.geometry)
        goal_trailer_x, goal_trailer_y = trailer_rear_axle_position(goal.state, self.geometry)
        trailer_position = math.hypot(trailer_x - goal_trailer_x, trailer_y - goal_trailer_y)
        truck_yaw_error = abs(wrap_to_pi(node.state.psi1 - goal.state.psi1))
        trailer_yaw_error = abs(wrap_to_pi(node.state.psi2 - goal.state.psi2))
        articulation_magnitude = abs(node.state.gamma)
        articulation_reserve = max(0.0, p.maximum_articulation - articulation_magnitude)
        steering_error = abs(node.steering - goal.terminal_steering)
        steering_reserve = max(0.0, p.maximum_steering - abs(node.steering))
        direction_mismatch = node.direction != goal.requested_direction

        enabled = p.use_articulated_heuristic_guidance
        weighted_trailer_position = p.trailer_position_heuristic_weight * trailer_position if enabled else 0.0
        weighted_truck_yaw = p.truck_yaw_heuristic_weight * truck_yaw_error if enabled else 0.0
        weighted_trailer_yaw = p.trailer_yaw_heuristic_weight * trailer_yaw_error if enabled else 0.0
        weighted_articulation = p.articulation_heuristic_weight * articulation_magnitude if enabled else 0.0
        weighted_steering = p.steering_heuristic_weight * steering_error if enabled else 0.0
        weighted_terminal_direction = (
            p.terminal_direction_heuristic_weight * float(direction_mismatch) if enabled else 0.0
        )
        articulated_guidance = sum(
            (
                weighted_trailer_position,
                weighted_truck_yaw,
                weighted_trailer_yaw,
                weighted_articulation,
                weighted_steering,
                weighted_terminal_direction,
            )
        )
        weighted_selected = p.heuristic_weight * selected
        return OpenPriorityComponents(
            euclidean_heuristic=euclidean,
            obstacle_heuristic=obstacle,
            reeds_shepp_heuristic=reeds_shepp_distance,
            selected_heuristic=selected,
            weighted_selected_heuristic=weighted_selected,
            trailer_position_distance=trailer_position,
            truck_yaw_error=truck_yaw_error,
            trailer_yaw_error=trailer_yaw_error,
            articulation_magnitude=articulation_magnitude,
            articulation_reserve=articulation_reserve,
            steering_error=steering_error,
            steering_reserve=steering_reserve,
            terminal_direction_mismatch=direction_mismatch,
            weighted_trailer_position=weighted_trailer_position,
            weighted_truck_yaw=weighted_truck_yaw,
            weighted_trailer_yaw=weighted_trailer_yaw,
            weighted_articulation=weighted_articulation,
            weighted_steering=weighted_steering,
            weighted_terminal_direction=weighted_terminal_direction,
            articulated_guidance=articulated_guidance,
            total_priority=node.cost + weighted_selected + articulated_guidance,
        )

    @staticmethod
    def _merge_rollout_profile(
        profiler: ArticulatedSearchProfiler,
        rollout_profiler: EdgeRolloutProfiler,
    ) -> None:
        if not profiler.enabled:
            return
        summary = rollout_profiler.summary()
        propagation = summary.seconds("propagation")
        collision = summary.seconds("collision")
        numerical = summary.seconds("numerical_and_articulation")
        allocation = summary.seconds("allocation_and_copying")
        profiler.add_time("dense_kinematic_rollout", propagation)
        profiler.add_time("truck_trailer_collision", collision)
        profiler.add_time("numerical_articulation_checks", numerical)
        profiler.add_time("node_trajectory_allocation_copying", allocation)
        measured = propagation + collision + numerical + allocation
        profiler.timings["other_rollout_overhead"] = max(0.0, profiler.timings["other_rollout_overhead"] - measured)
        for name, count in summary.counts:
            if count:
                profiler.counters[f"rollout_{name}_calls"] += count

    def _edge_cost(self, parent: _Node, edge: ValidatedEdgeResult, switched: bool, *, profiler=None) -> float:
        p = self.parameters
        length = sum(edge.travel_increments)
        cost = length * (p.reverse_cost_multiplier if edge.direction == REVERSE else 1.0)
        cost += p.steering_change_weight * abs(edge.final_steering - parent.steering)
        cost += p.articulation_weight * sum(
            abs(state.gamma) * ds for state, ds in zip(edge.states[1:], edge.travel_increments)
        )
        if switched:
            cost += p.direction_switch_penalty
        if edge.valid and self.semantic_cost_evaluator is not None:
            if profiler is None:
                cost += self.semantic_cost_evaluator.trajectory_exposure(
                    edge.states, edge.travel_increments
                ).weighted_cost
            else:
                with profiler.measure("semantic_cost"):
                    cost += self.semantic_cost_evaluator.trajectory_exposure(
                        edge.states, edge.travel_increments
                    ).weighted_cost
        return cost

    def _family_stage(self, parent_stage, state, direction, start) -> int:
        """Classify descendants of the expected north/east/reverse family."""

        stage = parent_stage
        if stage == 0 and direction == FORWARD and state.y1 >= start.y1 + 5.0:
            stage = 1
        if stage >= 1 and direction == FORWARD and state.y1 >= -6.0:
            stage = max(stage, 2)
        if stage >= 2 and direction == FORWARD and state.x1 >= 2.5:
            stage = max(stage, 3)
        if stage >= 3 and math.cos(state.psi1) >= 0.5 and math.cos(state.psi2) >= 0.25:
            stage = max(stage, 4)
        if stage >= 3 and direction == REVERSE:
            stage = 5
        return stage

    def _initial_family_stage(self, state) -> int:
        stage = 0
        if state.y1 >= -19.0:
            stage = 1
        if state.y1 >= -6.0:
            stage = 2
        if stage >= 2 and state.x1 >= 2.5:
            stage = 3
        if stage >= 3 and math.cos(state.psi1) >= 0.5 and math.cos(state.psi2) >= 0.25:
            stage = 4
        return stage

    @staticmethod
    def _family_label(stage: int) -> str:
        return (
            "south_start",
            "north_approach",
            "intersection_entry",
            "east_room",
            "reverse_ready",
            "post_switch_family",
        )[stage]

    def _trace_record(
        self,
        event,
        node,
        heuristic_components,
        *,
        entered_open=False,
        expanded=False,
        rejection_reason="",
    ):
        components = heuristic_components
        return SearchTraceRecord(
            event=event,
            node_id=node.node_id,
            parent_id=None if node.parent is None else node.parent.node_id,
            depth=node.depth,
            family_stage=self._family_label(node.family_stage),
            state=node.state,
            steering=node.steering,
            direction=node.direction,
            g_cost=node.cost,
            heuristic=components.selected_heuristic,
            weighted_heuristic=components.weighted_selected_heuristic,
            frenet_guidance_cost=0.0,
            euclidean_heuristic=components.euclidean_heuristic,
            obstacle_heuristic=components.obstacle_heuristic,
            reeds_shepp_heuristic=components.reeds_shepp_heuristic,
            selected_heuristic=components.selected_heuristic,
            weighted_selected_heuristic=components.weighted_selected_heuristic,
            orientation_heuristic=0.0,
            weighted_obstacle_heuristic=0.0,
            weighted_orientation_heuristic=0.0,
            total_priority=components.total_priority,
            entered_open=entered_open,
            expanded=expanded,
            rejection_reason=rejection_reason,
            root_id=node.root.root_id,
            root_station=node.root.route_station,
            root_initial_cost=node.root.initial_cost,
            priority_components=components,
        )

    def _partial_rank(self, node, goal, obstacle_cost, reeds_shepp, heuristic_components=None):
        x2, y2 = trailer_rear_axle_position(node.state, self.geometry)
        gx2, gy2 = trailer_rear_axle_position(goal.state, self.geometry)
        return (
            math.hypot(x2 - gx2, y2 - gy2)
            + 2.0 * abs(wrap_to_pi(node.state.psi1 - goal.state.psi1))
            + 3.0 * abs(wrap_to_pi(node.state.psi2 - goal.state.psi2)),
            (
                heuristic_components
                if heuristic_components is not None
                else self._heuristic_components(node, goal, obstacle_cost, reeds_shepp)
            ).selected_heuristic,
            node.cost,
        )

    def _consider_retained_node(
        self,
        node,
        components,
        goal,
        obstacle_cost,
        reeds_shepp,
        retained_nodes,
        retained_ranks,
    ):
        overall_rank = self._partial_rank(node, goal, obstacle_cost, reeds_shepp, components)
        candidates = [("best_overall_explored", overall_rank)]
        if node.has_forward_to_reverse:
            candidates.append(("best_forward_to_reverse", overall_rank))
        if node.direction == REVERSE:
            candidates.append(
                (
                    "closest_to_b_reverse",
                    self._loose_goal_rank(node, goal, components),
                )
            )
        if node.direction == REVERSE and node.direction_switches == 1 and node.forward_setup_distance > 1.0e-12:
            candidates.append(("best_exactly_one_forward_to_reverse", overall_rank))
        if node.state.y1 >= -6.0:
            x2, y2 = trailer_rear_axle_position(node.state, self.geometry)
            gx2, gy2 = trailer_rear_axle_position(goal.state, self.geometry)
            truck_error = abs(wrap_to_pi(node.state.psi1 - goal.state.psi1))
            trailer_error = abs(wrap_to_pi(node.state.psi2 - goal.state.psi2))
            position_error = math.hypot(x2 - gx2, y2 - gy2)
            candidates.append(
                (
                    "best_post_intersection_trailer_yaw",
                    (
                        trailer_error,
                        position_error,
                        components.selected_heuristic,
                        node.cost,
                    ),
                )
            )
            if node.state.x1 >= 2.5:
                candidates.append(
                    (
                        "best_reverse_ready_alignment",
                        (
                            max(truck_error, trailer_error),
                            truck_error + trailer_error,
                            abs(node.state.gamma),
                            position_error,
                            components.selected_heuristic,
                            node.cost,
                        ),
                    )
                )
        for label, rank in candidates:
            if label not in retained_ranks or rank < retained_ranks[label]:
                retained_ranks[label] = rank
                retained_nodes[label] = node

    def _build_retained_branches(
        self,
        retained_nodes,
        goal,
        obstacle_cost,
        reeds_shepp,
        open_heap,
        best_cost,
        expanded_node_ids,
    ):
        live_open_ids = {
            node.node_id
            for _, _, _, node in open_heap
            if node.node_id not in expanded_node_ids and node.cost <= best_cost.get(self._key(node), math.inf) + 1e-12
        }
        branches = []
        for label, node in retained_nodes.items():
            if node.node_id in live_open_ids:
                status = "open"
            elif node.node_id in expanded_node_ids:
                status = "closed_expanded"
            elif node.cost > best_cost.get(self._key(node), math.inf) + 1e-12:
                status = "dead_superseded"
            else:
                status = "dead_removed_from_open"
            components = self._heuristic_components(node, goal, obstacle_cost, reeds_shepp)
            states, steering, increments, directions = self._reconstruct(node)
            x2, y2 = trailer_rear_axle_position(node.state, self.geometry)
            gx2, gy2 = trailer_rear_axle_position(goal.state, self.geometry)
            position_error = math.hypot(x2 - gx2, y2 - gy2)
            truck_yaw_error = abs(wrap_to_pi(node.state.psi1 - goal.state.psi1))
            trailer_yaw_error = abs(wrap_to_pi(node.state.psi2 - goal.state.psi2))
            steering_error = abs(node.steering - goal.terminal_steering)
            rejoin_limits = self._proven_rejoin_limits(goal)
            branches.append(
                RetainedSearchBranch(
                    label=label,
                    terminal_node_id=node.node_id,
                    terminal_status=status,
                    depth=node.depth,
                    family_stage=self._family_label(node.family_stage),
                    terminal_state=node.state,
                    terminal_steering=node.steering,
                    terminal_direction=node.direction,
                    direction_switches=node.direction_switches,
                    forward_setup_distance=node.forward_setup_distance,
                    terminal_position_error=position_error,
                    terminal_truck_yaw_error=truck_yaw_error,
                    terminal_trailer_yaw_error=trailer_yaw_error,
                    terminal_steering_error=steering_error,
                    qualifies_rejoin_region=(
                        node.direction == goal.requested_direction
                        and position_error <= rejoin_limits[0] + 1.0e-12
                        and truck_yaw_error <= rejoin_limits[1] + 1.0e-12
                        and trailer_yaw_error <= rejoin_limits[2] + 1.0e-12
                    ),
                    g_cost=node.cost,
                    euclidean_heuristic=components.euclidean_heuristic,
                    obstacle_heuristic=components.obstacle_heuristic,
                    reeds_shepp_heuristic=components.reeds_shepp_heuristic,
                    selected_heuristic=components.selected_heuristic,
                    total_priority=components.total_priority,
                    states=states,
                    steering_profile=steering,
                    travel_increments=increments,
                    directions=directions,
                    root_id=node.root.root_id,
                    root_station=node.root.route_station,
                    root_initial_cost=node.root.initial_cost,
                )
            )
        return tuple(branches)

    @staticmethod
    def _proven_rejoin_limits(goal):
        """Return geometric rejoin limits; steering is intentionally absent."""

        return (
            max(goal.position_tolerance, 0.75),
            max(goal.truck_yaw_tolerance, math.radians(7.5)),
            max(goal.trailer_yaw_tolerance, math.radians(7.5)),
        )

    def _loose_goal_rank(self, node, goal, components):
        x2, y2 = trailer_rear_axle_position(node.state, self.geometry)
        gx2, gy2 = trailer_rear_axle_position(goal.state, self.geometry)
        errors = (
            math.hypot(x2 - gx2, y2 - gy2),
            abs(wrap_to_pi(node.state.psi1 - goal.state.psi1)),
            abs(wrap_to_pi(node.state.psi2 - goal.state.psi2)),
        )
        limits = self._proven_rejoin_limits(goal)
        ratios = tuple(error / limit for error, limit in zip(errors, limits))
        # Diagnostic retention only. This never participates in OPEN ranking.
        return (
            max(ratios),
            sum(ratios),
            errors[0],
            components.selected_heuristic,
            node.cost,
        )

    def _goal_reached(self, node, goal, checker) -> bool:
        if isinstance(goal, ParkingGoalRegion):
            return goal.evaluate(
                node.state,
                steering=node.steering,
                arrival_direction=node.direction,
                stopped=True,
                collision_checker=checker,
            ).parking_region_reached
        x2, y2 = trailer_rear_axle_position(node.state, self.geometry)
        gx2, gy2 = trailer_rear_axle_position(goal.state, self.geometry)
        return (
            node.direction == goal.requested_direction
            and math.hypot(
                node.state.x1 - goal.state.x1,
                node.state.y1 - goal.state.y1,
            )
            <= goal.position_tolerance
            and math.hypot(x2 - gx2, y2 - gy2) <= goal.position_tolerance
            and abs(wrap_to_pi(node.state.psi1 - goal.state.psi1)) <= goal.truck_yaw_tolerance
            and abs(wrap_to_pi(node.state.psi2 - goal.state.psi2)) <= goal.trailer_yaw_tolerance
            and (
                not goal.require_terminal_steering
                or abs(node.steering - goal.terminal_steering) <= goal.steering_tolerance
            )
            and (
                goal.articulation_tolerance is None
                or abs(wrap_to_pi(node.state.gamma - goal.state.gamma)) <= goal.articulation_tolerance
            )
            and abs(node.state.gamma) <= self.parameters.maximum_articulation
            and abs(node.steering) <= self.parameters.maximum_steering
            and checker.state_invalid_reason(node.state, self.geometry) is None
        )

    def _reconstruct(self, node):
        edges = []
        cursor = node
        while cursor.parent is not None:
            edges.append(cursor.edge)
            cursor = cursor.parent
        edges.reverse()
        states = [cursor.state]
        steering = []
        increments = []
        directions = []
        for edge in edges:
            states.extend(edge.states[1:])
            steering.extend(edge.steering_profile)
            increments.extend(edge.travel_increments)
            directions.extend(
                edge.directions if edge.directions else [int(edge.direction)] * len(edge.travel_increments)
            )
        return tuple(states), tuple(steering), tuple(increments), tuple(directions)

    def _stationary_durations(self, node):
        edges = []
        cursor = node
        while cursor.parent is not None:
            edges.append(cursor.edge)
            cursor = cursor.parent
        result = []
        for edge in reversed(edges):
            result.extend(
                edge.stationary_steering_durations
                if edge.stationary_steering_durations
                else [0.0] * len(edge.travel_increments)
            )
        return tuple(result)

    def _portion_labels(self, node):
        nodes = []
        cursor = node
        while cursor.parent is not None:
            nodes.append(cursor)
            cursor = cursor.parent
        result = []
        for child in reversed(nodes):
            result.extend([child.edge_source] * len(child.edge.travel_increments))
        return tuple(result)

    @staticmethod
    def _ancestry_nodes(node: _Node) -> tuple[_Node, ...]:
        nodes = []
        cursor = node
        while cursor is not None:
            nodes.append(cursor)
            cursor = cursor.parent
        return tuple(reversed(nodes))

    def _node_priority(self, node: _Node) -> float | None:
        if node.heuristic_components is None:
            return None
        if isinstance(node.heuristic_components, OpenPriorityComponents):
            return node.heuristic_components.total_priority
        # Compatibility for direct private-node diagnostic fixtures.
        return node.cost + self.parameters.heuristic_weight * node.heuristic_components[-1]

    def _build_winning_ancestry_audit(
        self,
        winning_node: _Node,
        open_heap,
        best_node_by_key,
        expanded_node_ids,
    ) -> tuple[WinningAncestryNodeAudit, ...]:
        """Snapshot ordering-neutral dominance evidence at success.

        A nearby OPEN comparison must match direction and lie within one
        current discretisation bin in each of truck x/y, truck yaw, and trailer
        yaw.  Up to three lower-priority live incumbents are retained, ordered
        deterministically by priority then node id.
        """

        live_open_by_id = {}
        for _, _, _, candidate in open_heap:
            key = self._key(candidate)
            if candidate.node_id not in expanded_node_ids and best_node_by_key.get(key) is candidate:
                live_open_by_id[candidate.node_id] = candidate
        live_open = tuple(live_open_by_id.values())
        live_open_ids = frozenset(live_open_by_id)
        live_open_by_cell = {}
        for candidate in live_open:
            candidate_key = self._key(candidate)
            cell = (*candidate_key[:4], candidate.direction)
            live_open_by_cell.setdefault(cell, []).append(candidate)

        def status(candidate: _Node) -> str:
            if candidate.node_id in expanded_node_ids:
                return "closed_expanded"
            if candidate.node_id in live_open_ids:
                return "live_open"
            return "retained_not_open"

        records = []
        for path_node in self._ancestry_nodes(winning_node):
            key = self._key(path_node)
            incumbent = best_node_by_key.get(key)
            final_incumbent = incumbent is path_node
            path_priority = self._node_priority(path_node)
            nearby = []
            if path_priority is not None:
                neighborhood = itertools.product((-1, 0, 1), repeat=4)
                nearby_candidates = itertools.chain.from_iterable(
                    live_open_by_cell.get(
                        tuple(key[index] + offset[index] for index in range(4)) + (path_node.direction,),
                        (),
                    )
                    for offset in neighborhood
                )
                for candidate in nearby_candidates:
                    if candidate.node_id == path_node.node_id:
                        continue
                    candidate_priority = self._node_priority(candidate)
                    if candidate_priority is None or candidate_priority >= path_priority - 1.0e-12:
                        continue
                    nearby.append((candidate_priority, candidate.node_id, candidate))
            nearby.sort(key=lambda item: (item[0], item[1]))
            nearby_records = tuple(
                NearbyOpenStateAudit(
                    node_id=candidate.node_id,
                    state_key=self._key(candidate),
                    state=candidate.state,
                    g_cost=candidate.cost,
                    steering=candidate.steering,
                    direction=candidate.direction,
                    distance_since_switch=candidate.distance_since_switch,
                    articulation=candidate.state.gamma,
                    total_priority=candidate_priority,
                    priority_delta=candidate_priority - path_priority,
                    priority_components=(
                        candidate.heuristic_components
                        if isinstance(
                            candidate.heuristic_components,
                            OpenPriorityComponents,
                        )
                        else None
                    ),
                )
                for candidate_priority, _, candidate in nearby[:3]
            )
            superseder = None if final_incumbent else incumbent
            if not path_node.initially_retained:
                final_status = "not_discretized_analytic"
            elif final_incumbent:
                final_status = f"final_incumbent_{status(path_node)}"
            elif superseder is not None:
                final_status = "superseded"
            else:
                final_status = "missing_final_incumbent"
            records.append(
                WinningAncestryNodeAudit(
                    node_id=path_node.node_id,
                    parent_id=(None if path_node.parent is None else path_node.parent.node_id),
                    depth=path_node.depth,
                    state_key=key,
                    state=path_node.state,
                    g_cost=path_node.cost,
                    steering=path_node.steering,
                    direction=path_node.direction,
                    distance_since_switch=path_node.distance_since_switch,
                    articulation=path_node.state.gamma,
                    total_priority=path_priority,
                    initially_retained=path_node.initially_retained,
                    final_incumbent=final_incumbent,
                    final_status=final_status,
                    superseder_node_id=(None if superseder is None else superseder.node_id),
                    superseder_state=(None if superseder is None else superseder.state),
                    superseder_cost=(None if superseder is None else superseder.cost),
                    superseder_steering=(None if superseder is None else superseder.steering),
                    superseder_direction=(None if superseder is None else superseder.direction),
                    superseder_distance_since_switch=(None if superseder is None else superseder.distance_since_switch),
                    superseder_articulation=(None if superseder is None else superseder.state.gamma),
                    superseder_status=("" if superseder is None else status(superseder)),
                    superseder_cost_delta=(None if superseder is None else superseder.cost - path_node.cost),
                    superseder_steering_delta=(
                        None if superseder is None else superseder.steering - path_node.steering
                    ),
                    superseder_articulation_delta=(
                        None if superseder is None else superseder.state.gamma - path_node.state.gamma
                    ),
                    nearby_better_open=nearby_records,
                    priority_components=(
                        path_node.heuristic_components
                        if isinstance(
                            path_node.heuristic_components,
                            OpenPriorityComponents,
                        )
                        else None
                    ),
                )
            )
        return tuple(records)

    def _success(
        self,
        node,
        goal,
        checker,
        expanded,
        generated,
        trace,
        search_trace,
        started,
        profiler=None,
        *,
        termination_kind="direct_goal",
        termination_payload=None,
        peak_open_size=0,
        roots=(),
        root_pops=None,
        root_expansions=None,
        analytic_stats=None,
        open_heap=(),
        best_node_by_key=None,
        expanded_node_ids=None,
    ):
        allocation_started = time.perf_counter() if profiler is not None and profiler.enabled else 0.0
        states, steering, increments, directions = self._reconstruct(node)
        if profiler is not None and profiler.enabled:
            profiler.add_time(
                "node_trajectory_allocation_copying",
                time.perf_counter() - allocation_started,
            )
        diagnostics = self._diagnostics(
            tuple(states),
            tuple(steering),
            tuple(increments),
            tuple(directions),
            goal,
            checker,
            expanded,
            generated,
            time.perf_counter() - started,
            "",
            profiler,
            termination_kind=termination_kind,
            peak_open_size=peak_open_size,
            roots=roots,
            winning_node=node,
            root_pops=root_pops,
            root_expansions=root_expansions,
            analytic_stats=analytic_stats,
        )
        ancestry_audit = ()
        if self.parameters.collect_winning_ancestry_audit:
            ancestry_audit = self._build_winning_ancestry_audit(
                node,
                open_heap,
                {} if best_node_by_key is None else best_node_by_key,
                set() if expanded_node_ids is None else expanded_node_ids,
            )
        return ArticulatedPlanResult(
            tuple(states),
            tuple(steering),
            tuple(increments),
            tuple(directions),
            diagnostics,
            tuple(trace),
            tuple(search_trace),
            (),
            termination_kind,
            termination_payload,
            node.steering,
            node.root.root_id,
            node.root.route_station,
            node.root.initial_cost,
            node.root.provenance,
            self._stationary_durations(node),
            ancestry_audit,
            self._portion_labels(node),
        )

    def _failure(
        self,
        start,
        goal,
        started,
        reason,
        expanded=0,
        generated=0,
        trace=(),
        search_trace=(),
        best_node=None,
        checker=None,
        retained_branches=(),
        profiler=None,
        *,
        peak_open_size=0,
        roots=(),
        root_pops=None,
        root_expansions=None,
        analytic_stats=None,
    ):
        allocation_started = time.perf_counter() if profiler is not None and profiler.enabled else 0.0
        states, steering, increments, directions = (
            self._reconstruct(best_node) if best_node is not None else ((start,), (), (), ())
        )
        if profiler is not None and profiler.enabled:
            profiler.add_time(
                "node_trajectory_allocation_copying",
                time.perf_counter() - allocation_started,
            )
        diagnostics = self._diagnostics(
            states,
            steering,
            increments,
            directions,
            goal,
            checker,
            expanded,
            generated,
            time.perf_counter() - started,
            reason,
            profiler,
            peak_open_size=peak_open_size,
            roots=roots,
            winning_node=best_node,
            root_pops=root_pops,
            root_expansions=root_expansions,
            analytic_stats=analytic_stats,
        )
        terminal_steering = best_node.steering if best_node is not None else None
        return ArticulatedPlanResult(
            states,
            steering,
            increments,
            directions,
            diagnostics,
            tuple(trace),
            tuple(search_trace),
            tuple(retained_branches),
            "failure",
            None,
            terminal_steering,
            None if best_node is None else best_node.root.root_id,
            None if best_node is None else best_node.root.route_station,
            None if best_node is None else best_node.root.initial_cost,
            None if best_node is None else best_node.root.provenance,
            () if best_node is None else self._stationary_durations(best_node),
            (),
            () if best_node is None else self._portion_labels(best_node),
        )

    def _diagnostics(
        self,
        states,
        steering,
        increments,
        directions,
        goal,
        checker,
        expanded,
        generated,
        runtime,
        reason,
        profiler=None,
        *,
        termination_kind=None,
        peak_open_size=0,
        roots=(),
        winning_node=None,
        root_pops=None,
        root_expansions=None,
        analytic_stats=None,
    ):
        x2, y2 = trailer_rear_axle_position(states[-1], self.geometry)
        gx2, gy2 = trailer_rear_axle_position(goal.state, self.geometry)
        segments: list[DirectionSegment] = []
        for direction, distance in zip(directions, increments):
            if segments and segments[-1].direction == direction:
                previous = segments[-1]
                segments[-1] = DirectionSegment(direction, previous.length + distance)
            else:
                segments.append(DirectionSegment(direction, distance))
        direction_switches = sum(
            left != right
            for left, right in zip(
                (
                    REVERSE if states[0].reverse else FORWARD,
                    *directions[:-1],
                ),
                directions,
            )
        )
        clearances = []
        if checker is not None:
            for state in states:
                value = checker.state_occupancy_clearance(state, self.geometry)
                if value is not None:
                    clearances.append(value)
        replay_error = 0.0
        replay = states[0]
        for expected, control, distance, direction in zip(states[1:], steering, increments, directions):
            replay = propagate_steering(replay, control, direction * distance, self.geometry)
            replay_error = max(
                replay_error,
                math.hypot(replay.x1 - expected.x1, replay.y1 - expected.y1),
                abs(wrap_to_pi(replay.psi1 - expected.psi1)),
                abs(wrap_to_pi(replay.psi2 - expected.psi2)),
            )
        root_pops = Counter() if root_pops is None else root_pops
        root_expansions = Counter() if root_expansions is None else root_expansions
        root_activity = tuple(
            ArticulatedRootSearchDiagnostics(
                root_id=root.root_id,
                route_station=root.route_station,
                initial_cost=root.initial_cost,
                popped_states=root_pops[root.root_id],
                expanded_states=root_expansions[root.root_id],
            )
            for root in roots
        )
        analytic_stats = analytic_stats or _AnalyticStats()
        return ArticulatedSearchDiagnostics(
            goal_reached=(termination_kind in ("direct_goal", "analytic_direct_goal"))
            if termination_kind
            else not reason,
            segments=tuple(segments),
            direction_switches=direction_switches,
            total_travel=sum(increments),
            maximum_steering=max((abs(value) for value in steering), default=0.0),
            maximum_articulation=max(abs(state.gamma) for state in states),
            minimum_clearance=min(clearances) if clearances else None,
            terminal_position_error=math.hypot(x2 - gx2, y2 - gy2),
            terminal_truck_yaw_error=abs(wrap_to_pi(states[-1].psi1 - goal.state.psi1)),
            terminal_trailer_yaw_error=abs(wrap_to_pi(states[-1].psi2 - goal.state.psi2)),
            replay_disagreement=replay_error,
            expanded_states=expanded,
            generated_states=generated,
            runtime_seconds=runtime,
            failure_reason=reason,
            profile=None if profiler is None else profiler.summary(),
            termination_kind=(termination_kind or ("failure" if reason else "direct_goal")),
            peak_open_size=int(peak_open_size),
            candidate_root_count=len(roots) if roots else 1,
            candidate_root_stations=tuple(root.route_station for root in roots),
            root_initial_costs=tuple(root.initial_cost for root in roots),
            roots_popped=sum(item.popped_states > 0 for item in root_activity),
            roots_expanded=sum(item.expanded_states > 0 for item in root_activity),
            root_activity=root_activity,
            winning_root_id=(None if winning_node is None else winning_node.root.root_id),
            winning_root_station=(None if winning_node is None else winning_node.root.route_station),
            winning_root_initial_cost=(None if winning_node is None else winning_node.root.initial_cost),
            winning_search_depth=(None if winning_node is None else winning_node.depth),
            steering_actions_generated=self._steering_actions_generated,
            mean_steering_actions_per_expanded_node=(self._steering_actions_generated / expanded if expanded else None),
            winning_physical_distance=(None if winning_node is None else sum(increments)),
            analytic_shots_attempted=analytic_stats.attempted,
            analytic_shots_rejected_before_propagation=analytic_stats.rejected_before_propagation,
            analytic_shots_rejected_truck_collision=analytic_stats.rejected_truck_collision,
            analytic_shots_rejected_trailer_collision=analytic_stats.rejected_trailer_collision,
            analytic_shots_rejected_articulation=analytic_stats.rejected_articulation,
            analytic_shots_rejected_steering_transition=analytic_stats.rejected_steering_transition,
            analytic_shots_rejected_terminal_state=analytic_stats.rejected_terminal_state,
            analytic_valid_shots=analytic_stats.valid,
            analytic_direct_goal_shots=analytic_stats.direct_goal,
            analytic_recovery_shots=analytic_stats.recovery,
            analytic_generation_seconds=analytic_stats.generation_seconds,
            analytic_ranking_seconds=analytic_stats.ranking_seconds,
            analytic_replay_seconds=analytic_stats.replay_seconds,
            analytic_termination_expansion=analytic_stats.termination_expansion,
            analytic_candidates_generated=analytic_stats.candidates_generated,
            analytic_candidates_evaluated=analytic_stats.candidates_evaluated,
            analytic_candidate_families_evaluated=len(analytic_stats.candidate_families_evaluated or ()),
            analytic_accepted_candidate_rank=analytic_stats.accepted_candidate_rank,
            analytic_shortest_failed_later_succeeded=(analytic_stats.shortest_failed_later_succeeded),
            analytic_candidate_rejections=tuple(
                (rank, reason, count)
                for (rank, reason), count in sorted((analytic_stats.candidate_rejections or {}).items())
            ),
        )


__all__ = ["ArticulatedStateSpacePlanner"]
