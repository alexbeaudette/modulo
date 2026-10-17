"""Immutable public types for local articulated A-to-B planning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..common import PlannerState
from ..common.baseline_authority import (
    HARD_ARTICULATION_LIMIT_RAD,
    HIGH_CAPABILITY_STEERING_TARGETS_RAD,
)


FORWARD = 1
REVERSE = -1


@dataclass(frozen=True)
class ArticulatedSearchRoot:
    """One validated physical state used to seed a shared OPEN search."""

    state: PlannerState
    initial_steering: float
    initial_cost: float = 0.0
    route_station: float = 0.0
    root_id: int | str = 0
    provenance: Any = None
    initial_distance_since_switch: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, PlannerState):
            raise TypeError("state must be PlannerState")
        values = (self.initial_steering, self.initial_cost, self.route_station)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("root steering, cost, and route station must be finite")
        if self.initial_distance_since_switch is not None and (
            not math.isfinite(self.initial_distance_since_switch) or self.initial_distance_since_switch < 0.0
        ):
            raise ValueError("initial distance since switch must be finite and nonnegative")
        if self.initial_cost < 0.0:
            raise ValueError("initial_cost must be nonnegative")
        if isinstance(self.root_id, bool) or not isinstance(self.root_id, (int, str)):
            raise TypeError("root_id must be an int or str")


@dataclass(frozen=True)
class ArticulatedRejoinGoal:
    """Complete downstream state and the tolerances required to rejoin it."""

    state: PlannerState
    requested_direction: int = FORWARD
    terminal_steering: float = 0.0
    position_tolerance: float = 0.75
    truck_yaw_tolerance: float = math.radians(7.5)
    trailer_yaw_tolerance: float = math.radians(7.5)
    steering_tolerance: float = math.radians(10.0)
    require_terminal_steering: bool = True
    articulation_tolerance: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, PlannerState):
            raise TypeError("state must be PlannerState")
        if self.requested_direction not in (FORWARD, REVERSE):
            raise ValueError("requested_direction must be +1 or -1")
        if not isinstance(self.require_terminal_steering, bool):
            raise TypeError("require_terminal_steering must be bool")
        values = (
            self.terminal_steering,
            self.position_tolerance,
            self.truck_yaw_tolerance,
            self.trailer_yaw_tolerance,
            self.steering_tolerance,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("goal values must be finite")
        if any(value <= 0.0 for value in values[1:]):
            raise ValueError("goal tolerances must be positive")
        if self.articulation_tolerance is not None and (
            not math.isfinite(self.articulation_tolerance) or self.articulation_tolerance <= 0.0
        ):
            raise ValueError("articulation tolerance must be finite and positive")


@dataclass(frozen=True)
class ArticulatedStateSpaceParameters:
    """Defaults for newly constructed articulated state-space planners.

    Frozen benchmark runners pass their named profile instead of these defaults.
    """

    # Motion primitives and propagation
    primitive_length: float = 1.0
    propagation_resolution: float = 0.15
    # Steering actions and limits
    steering_targets: tuple[float, ...] = HIGH_CAPABILITY_STEERING_TARGETS_RAD
    steering_action_policy: str = "global"
    adaptive_steering_grid: float = math.radians(5.0)
    adaptive_steering_local_steps: int = 1
    maximum_steering: float = math.radians(30.0)
    maximum_steering_change_per_metre: float = 0.35
    maximum_articulation: float = HARD_ARTICULATION_LIMIT_RAD
    # Search resolution and direction switching
    xy_bin_width: float = 0.75
    truck_yaw_bin_width: float = math.radians(15.0)
    trailer_yaw_bin_width: float = math.radians(15.0)
    steering_bin_width: float = math.radians(10.0)
    minimum_direction_switch_distance: float = 0.50
    # Cost weights
    direction_switch_penalty: float = 4.0
    reverse_cost_multiplier: float = 1.15
    steering_change_weight: float = 0.20
    articulation_weight: float = 0.05
    # Retained for artifact/API compatibility; local A-to-B ranking no longer
    # evaluates Frenet cross-track, heading, or station-progress costs.
    route_cross_track_weight: float = 5.0
    route_heading_weight: float = 3.0
    route_progress_weight: float = 5.0
    # Heuristic weights
    truck_yaw_heuristic_weight: float = 10.0
    trailer_yaw_heuristic_weight: float = 15.0
    steering_heuristic_weight: float = 0.25
    heuristic_weight: float = 2.0
    # Bounded search and diagnostics
    time_limit_seconds: float = 60.0
    maximum_expansions: int = 100_000
    maximum_trace_states: int = 10_000
    collect_winning_ancestry_audit: bool = True
    # Reeds-Shepp analytic expansion
    use_reeds_shepp_analytic_expansion: bool = False
    reeds_shepp_analytic_interval: int = 25
    reeds_shepp_analytic_max_distance: float = 35.0
    reeds_shepp_analytic_min_articulation_reserve: float = math.radians(5.0)
    reeds_shepp_analytic_candidate_limit: int = 1
    stationary_steering_rate: float = math.radians(20.0)
    stationary_steering_cost_per_second: float = 0.25
    # Articulated guidance is explicitly opt-in so the historical OPEN order is
    # preserved even though the retained yaw/steering weights are nonzero.
    use_articulated_heuristic_guidance: bool = False
    trailer_position_heuristic_weight: float = 0.0
    articulation_heuristic_weight: float = 0.0
    terminal_direction_heuristic_weight: float = 0.0
    # Adaptive motion primitives. Kept at the end to preserve the positional
    # order of the historical dataclass fields.
    use_adaptive_primitive_length: bool = True
    adaptive_primitive_lengths: tuple[float, float, float] = (2.0, 1.0, 0.5)
    adaptive_primitive_distance_thresholds: tuple[float, float] = (20.0, 10.0)
    adaptive_primitive_clearance_threshold: float = 3.0
    adaptive_primitive_articulation_threshold: float = math.radians(30.0)

    def __post_init__(self) -> None:
        positive = (
            self.primitive_length,
            *self.adaptive_primitive_lengths,
            *self.adaptive_primitive_distance_thresholds,
            self.adaptive_primitive_clearance_threshold,
            self.adaptive_primitive_articulation_threshold,
            self.propagation_resolution,
            self.adaptive_steering_grid,
            self.maximum_steering,
            self.maximum_steering_change_per_metre,
            self.maximum_articulation,
            self.xy_bin_width,
            self.truck_yaw_bin_width,
            self.trailer_yaw_bin_width,
            self.steering_bin_width,
            self.minimum_direction_switch_distance,
            self.time_limit_seconds,
            self.reeds_shepp_analytic_max_distance,
            self.stationary_steering_rate,
            self.stationary_steering_cost_per_second,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("positive planner parameters must be finite and positive")
        if not self.steering_targets:
            raise ValueError("steering_targets must not be empty")
        if self.steering_action_policy not in ("global", "adaptive_coarse_local"):
            raise ValueError("unsupported steering_action_policy")
        if isinstance(self.adaptive_steering_local_steps, bool) or self.adaptive_steering_local_steps < 1:
            raise ValueError("adaptive_steering_local_steps must be positive")
        if any(
            not math.isfinite(value) or abs(value) > self.maximum_steering + 1e-12 for value in self.steering_targets
        ):
            raise ValueError("steering target exceeds the steering limit")
        nonnegative = (
            self.direction_switch_penalty,
            self.reverse_cost_multiplier,
            self.steering_change_weight,
            self.articulation_weight,
            self.route_cross_track_weight,
            self.route_heading_weight,
            self.route_progress_weight,
            self.truck_yaw_heuristic_weight,
            self.trailer_yaw_heuristic_weight,
            self.steering_heuristic_weight,
            self.trailer_position_heuristic_weight,
            self.articulation_heuristic_weight,
            self.terminal_direction_heuristic_weight,
            self.heuristic_weight,
            self.reeds_shepp_analytic_min_articulation_reserve,
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in nonnegative):
            raise ValueError("cost weights must be finite and nonnegative")
        if isinstance(self.maximum_expansions, bool) or self.maximum_expansions <= 0:
            raise ValueError("maximum_expansions must be positive")
        if isinstance(self.maximum_trace_states, bool) or self.maximum_trace_states < 0:
            raise ValueError("maximum_trace_states must be nonnegative")
        if not isinstance(self.collect_winning_ancestry_audit, bool):
            raise ValueError("collect_winning_ancestry_audit must be bool")
        if not isinstance(self.use_adaptive_primitive_length, bool):
            raise ValueError("use_adaptive_primitive_length must be bool")
        if not (
            len(self.adaptive_primitive_lengths) == 3
            and self.adaptive_primitive_lengths[0]
            > self.adaptive_primitive_lengths[1]
            > self.adaptive_primitive_lengths[2]
        ):
            raise ValueError("adaptive primitive lengths must contain three descending values")
        if not (
            len(self.adaptive_primitive_distance_thresholds) == 2
            and self.adaptive_primitive_distance_thresholds[0] > self.adaptive_primitive_distance_thresholds[1]
        ):
            raise ValueError("adaptive primitive distance thresholds must contain two descending values")
        if not isinstance(self.use_reeds_shepp_analytic_expansion, bool):
            raise ValueError("use_reeds_shepp_analytic_expansion must be bool")
        if not isinstance(self.use_articulated_heuristic_guidance, bool):
            raise ValueError("use_articulated_heuristic_guidance must be bool")
        if isinstance(self.reeds_shepp_analytic_interval, bool) or self.reeds_shepp_analytic_interval <= 0:
            raise ValueError("reeds_shepp_analytic_interval must be positive")
        if (
            isinstance(self.reeds_shepp_analytic_candidate_limit, bool)
            or self.reeds_shepp_analytic_candidate_limit <= 0
        ):
            raise ValueError("reeds_shepp_analytic_candidate_limit must be positive")
        if self.reeds_shepp_analytic_min_articulation_reserve > self.maximum_articulation:
            raise ValueError("analytic articulation reserve exceeds articulation limit")


@dataclass(frozen=True)
class DirectionSegment:
    direction: int
    length: float

    @property
    def label(self) -> str:
        return "F" if self.direction == FORWARD else "R"


@dataclass(frozen=True)
class ArticulatedSearchProfile:
    """Opt-in, ordering-neutral timing and successor-count snapshot."""

    enabled: bool
    timings: tuple[tuple[str, float], ...] = ()
    counters: tuple[tuple[str, int], ...] = ()
    hard_rejections: tuple[tuple[str, int], ...] = ()

    def seconds(self, phase: str) -> float:
        return dict(self.timings).get(phase, 0.0)

    def count(self, name: str) -> int:
        return dict(self.counters).get(name, 0)


@dataclass(frozen=True)
class ArticulatedRootSearchDiagnostics:
    """OPEN activity attributable to one source root."""

    root_id: int | str
    route_station: float
    initial_cost: float
    popped_states: int
    expanded_states: int


@dataclass(frozen=True)
class ArticulatedSearchDiagnostics:
    goal_reached: bool
    segments: tuple[DirectionSegment, ...]
    direction_switches: int
    total_travel: float
    maximum_steering: float
    maximum_articulation: float
    minimum_clearance: float | None
    terminal_position_error: float
    terminal_truck_yaw_error: float
    terminal_trailer_yaw_error: float
    replay_disagreement: float
    expanded_states: int
    generated_states: int
    runtime_seconds: float
    failure_reason: str
    profile: ArticulatedSearchProfile | None = None
    termination_kind: str = "failure"
    peak_open_size: int = 0
    candidate_root_count: int = 1
    candidate_root_stations: tuple[float, ...] = ()
    root_initial_costs: tuple[float, ...] = ()
    roots_popped: int = 0
    roots_expanded: int = 0
    root_activity: tuple[ArticulatedRootSearchDiagnostics, ...] = ()
    winning_root_id: int | str | None = None
    winning_root_station: float | None = None
    winning_root_initial_cost: float | None = None
    winning_physical_distance: float | None = None
    winning_search_depth: int | None = None
    steering_actions_generated: int = 0
    mean_steering_actions_per_expanded_node: float | None = None
    analytic_shots_attempted: int = 0
    analytic_shots_rejected_before_propagation: int = 0
    analytic_shots_rejected_truck_collision: int = 0
    analytic_shots_rejected_trailer_collision: int = 0
    analytic_shots_rejected_articulation: int = 0
    analytic_shots_rejected_steering_transition: int = 0
    analytic_shots_rejected_terminal_state: int = 0
    analytic_valid_shots: int = 0
    analytic_direct_goal_shots: int = 0
    analytic_recovery_shots: int = 0
    analytic_generation_seconds: float = 0.0
    analytic_ranking_seconds: float = 0.0
    analytic_replay_seconds: float = 0.0
    analytic_termination_expansion: int | None = None
    analytic_candidates_generated: int = 0
    analytic_candidates_evaluated: int = 0
    analytic_candidate_families_evaluated: int = 0
    analytic_accepted_candidate_rank: int | None = None
    analytic_shortest_failed_later_succeeded: int = 0
    analytic_candidate_rejections: tuple[tuple[int, str, int], ...] = ()


@dataclass(frozen=True)
class SearchTraceRecord:
    """One immutable OPEN-list event used by offline search diagnostics."""

    event: str
    node_id: int
    parent_id: int | None
    depth: int
    family_stage: str
    state: PlannerState
    steering: float
    direction: int
    g_cost: float
    heuristic: float
    weighted_heuristic: float
    frenet_guidance_cost: float
    euclidean_heuristic: float
    obstacle_heuristic: float
    reeds_shepp_heuristic: float
    selected_heuristic: float
    weighted_selected_heuristic: float
    # Retained as zero-valued compatibility fields: these terms are no longer
    # additive contributors to OPEN priority.
    orientation_heuristic: float
    weighted_obstacle_heuristic: float
    weighted_orientation_heuristic: float
    total_priority: float
    entered_open: bool
    expanded: bool
    rejection_reason: str = ""
    root_id: int | str = 0
    root_station: float = 0.0
    root_initial_cost: float = 0.0
    priority_components: "OpenPriorityComponents | None" = None


@dataclass(frozen=True)
class OpenPriorityComponents:
    """Raw and weighted terms used to order one articulated OPEN node."""

    euclidean_heuristic: float
    obstacle_heuristic: float
    reeds_shepp_heuristic: float
    selected_heuristic: float
    weighted_selected_heuristic: float
    trailer_position_distance: float
    truck_yaw_error: float
    trailer_yaw_error: float
    articulation_magnitude: float
    articulation_reserve: float
    steering_error: float
    steering_reserve: float
    terminal_direction_mismatch: bool
    weighted_trailer_position: float
    weighted_truck_yaw: float
    weighted_trailer_yaw: float
    weighted_articulation: float
    weighted_steering: float
    weighted_terminal_direction: float
    articulated_guidance: float
    total_priority: float


@dataclass(frozen=True)
class RetainedSearchBranch:
    """Losslessly reconstructed diagnostic branch retained at termination."""

    label: str
    terminal_node_id: int
    terminal_status: str
    depth: int
    family_stage: str
    terminal_state: PlannerState
    terminal_steering: float
    terminal_direction: int
    direction_switches: int
    forward_setup_distance: float
    terminal_position_error: float
    terminal_truck_yaw_error: float
    terminal_trailer_yaw_error: float
    terminal_steering_error: float
    qualifies_rejoin_region: bool
    g_cost: float
    euclidean_heuristic: float
    obstacle_heuristic: float
    reeds_shepp_heuristic: float
    selected_heuristic: float
    total_priority: float
    states: tuple[PlannerState, ...]
    steering_profile: tuple[float, ...]
    travel_increments: tuple[float, ...]
    directions: tuple[int, ...]
    root_id: int | str = 0
    root_station: float = 0.0
    root_initial_cost: float = 0.0


@dataclass(frozen=True)
class NearbyOpenStateAudit:
    """One live OPEN incumbent that currently outranks a nearby path node.

    Nearby means matching direction and no more than one current planner bin
    away in truck ``x/y``, truck yaw, and trailer yaw.  The search ordering is
    not affected; at most three deterministic comparisons are retained per
    winning ancestry node.
    """

    node_id: int
    state_key: tuple[int, ...]
    state: PlannerState
    g_cost: float
    steering: float
    direction: int
    distance_since_switch: float
    articulation: float
    total_priority: float
    priority_delta: float
    priority_components: OpenPriorityComponents | None = None


@dataclass(frozen=True)
class WinningAncestryNodeAudit:
    """Dominance outcome for one primitive endpoint on the winning ancestry."""

    node_id: int
    parent_id: int | None
    depth: int
    state_key: tuple[int, ...]
    state: PlannerState
    g_cost: float
    steering: float
    direction: int
    distance_since_switch: float
    articulation: float
    total_priority: float | None
    initially_retained: bool
    final_incumbent: bool
    final_status: str
    superseder_node_id: int | None = None
    superseder_state: PlannerState | None = None
    superseder_cost: float | None = None
    superseder_steering: float | None = None
    superseder_direction: int | None = None
    superseder_distance_since_switch: float | None = None
    superseder_articulation: float | None = None
    superseder_status: str = ""
    superseder_cost_delta: float | None = None
    superseder_steering_delta: float | None = None
    superseder_articulation_delta: float | None = None
    nearby_better_open: tuple[NearbyOpenStateAudit, ...] = ()
    priority_components: OpenPriorityComponents | None = None


@dataclass(frozen=True)
class ArticulatedPlanResult:
    states: tuple[PlannerState, ...]
    steering_profile: tuple[float, ...]
    travel_increments: tuple[float, ...]
    directions: tuple[int, ...]
    diagnostics: ArticulatedSearchDiagnostics
    expanded_trace: tuple[PlannerState, ...] = ()
    search_trace: tuple[SearchTraceRecord, ...] = ()
    retained_branches: tuple[RetainedSearchBranch, ...] = ()
    termination_kind: str = "direct_goal"
    termination_payload: Any = None
    terminal_steering: float | None = None
    winning_root_id: int | str | None = None
    winning_root_station: float | None = None
    winning_root_initial_cost: float | None = None
    winning_root_provenance: Any = None
    stationary_steering_durations: tuple[float, ...] = ()
    winning_ancestry_audit: tuple[WinningAncestryNodeAudit, ...] = ()
    portion_labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        count = len(self.steering_profile)
        if not self.stationary_steering_durations:
            object.__setattr__(self, "stationary_steering_durations", (0.0,) * count)
        if len(self.stationary_steering_durations) != count:
            raise ValueError("stationary duration count must match controls")
        if not self.portion_labels:
            object.__setattr__(self, "portion_labels", ("physical_search",) * count)
        if len(self.portion_labels) != count:
            raise ValueError("portion label count must match controls")


__all__ = [
    "FORWARD",
    "REVERSE",
    "ArticulatedPlanResult",
    "ArticulatedRejoinGoal",
    "ArticulatedRootSearchDiagnostics",
    "ArticulatedSearchRoot",
    "ArticulatedSearchDiagnostics",
    "ArticulatedSearchProfile",
    "ArticulatedStateSpaceParameters",
    "DirectionSegment",
    "NearbyOpenStateAudit",
    "OpenPriorityComponents",
    "RetainedSearchBranch",
    "SearchTraceRecord",
    "WinningAncestryNodeAudit",
]
