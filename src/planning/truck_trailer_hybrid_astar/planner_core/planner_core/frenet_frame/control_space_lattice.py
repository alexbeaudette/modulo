"""Forward control-space Frenet lattice built from validated articulated edges.

This module intentionally owns only lattice expansion, pruning, costing, and
path reconstruction.  Vehicle propagation and hard edge feasibility remain in
``edge_rollout`` and the shared planner infrastructure.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Callable, Sequence

from ..common import (
    OccupancyGridCollisionChecker,
    PlannerGeometry,
    PlannerState,
    trailer_rear_axle_position,
    wrap_to_pi,
)
from ..common.baseline_authority import (
    FRENET_SEARCH_ARTICULATION_ENVELOPE_RAD,
    HARD_ARTICULATION_LIMIT_RAD,
)
from .coordinate_transform import cartesian_to_frenet, project_point_to_reference
from .local_projection import FrenetProjectionCache
from .profiling import FrenetProfiler, FrenetProfileSummary
from .reference import FORWARD, REVERSE, FrenetReference, build_frenet_reference
from .search_envelope import FrenetSearchEnvelope
from .soft_corridor import SoftRoadCorridor

if TYPE_CHECKING:
    from .edge_rollout import ValidatedEdgeResult


_DEFAULT_STEERING_SAMPLES = (
    -0.523599,
    -0.349066,
    -0.174533,
    0.0,
    0.174533,
    0.349066,
    0.523599,
)

_DEFAULT_SEARCH_ENVELOPE = FrenetSearchEnvelope(
    maximum_abs_truck_lateral_error=5.0,
    maximum_abs_trailer_lateral_error=5.0,
    maximum_abs_truck_heading_error=math.radians(60.0),
    maximum_abs_trailer_heading_error=math.radians(60.0),
    frenet_search_articulation_envelope=FRENET_SEARCH_ARTICULATION_ENVELOPE_RAD,
)


@dataclass(frozen=True)
class FrenetLatticeParameters:
    """Spatial discretisation, hard limits, pruning, and restrained costs."""

    planning_horizon: float = 18.0
    layer_distance: float = 3.0
    propagation_resolution: float = 0.15
    steering_samples: tuple[float, ...] = _DEFAULT_STEERING_SAMPLES
    maximum_steering: float = 0.523599
    maximum_articulation: float = HARD_ARTICULATION_LIMIT_RAD
    maximum_station_regression: float = 0.25
    minimum_station_progress: float = 0.05

    trailer_lateral_bin_width: float = 0.50
    trailer_heading_bin_width: float = math.radians(10.0)
    articulation_bin_width: float = math.radians(10.0)
    incoming_steering_bin_width: float = math.radians(10.0)
    nodes_per_bin: int = 2
    maximum_nodes_per_layer: int = 64
    maximum_steering_change_per_metre: float = 0.35
    projection_window_segments: int = 12
    use_local_projection: bool = True
    search_envelope: FrenetSearchEnvelope | None = _DEFAULT_SEARCH_ENVELOPE
    adaptive_steering_samples: bool = False
    adaptive_steering_sample_count: int = 7
    adaptive_parent_span: float = math.radians(25.0)
    adaptive_curvature_gain: float = 1.0
    adaptive_curvature_center_mode: str = "wheelbase_scaled"
    record_branch_diagnostics: bool = False
    goal_position_tolerance: float = 0.75
    goal_heading_tolerance: float = math.radians(5.0)
    goal_truck_position_tolerance: float | None = None
    goal_truck_heading_tolerance: float | None = None
    goal_articulation_tolerance: float | None = None
    goal_steering_tolerance: float | None = None
    goal_target_steering: float = 0.0
    goal_capture_distance: float = 3.0
    goal_layer_distance: float = 1.0
    goal_steering_sample_count: int = 11
    terminal_continuation_distance: float = 1.5
    terminal_continuation_sample_count: int = 3
    terminal_clearance_target: float = 1.0

    progress_weight: float = 0.10
    truck_lateral_weight: float = 0.10
    trailer_lateral_weight: float = 0.50
    truck_heading_weight: float = 0.10
    trailer_heading_weight: float = 0.35
    articulation_weight: float = 0.25
    reverse_articulation_weight: float = 0.50
    steering_change_weight: float = 0.10
    steering_smoothness_weight: float = 0.10
    steering_reference_weight: float = 0.05

    terminal_progress_weight: float = 1.0
    terminal_truck_lateral_weight: float = 0.25
    terminal_trailer_lateral_weight: float = 2.0
    terminal_truck_heading_weight: float = 0.25
    terminal_trailer_heading_weight: float = 3.0
    terminal_articulation_weight: float = 2.0
    terminal_steering_weight: float = 0.10
    terminal_successor_deficit_weight: float = 1.0
    terminal_clearance_weight: float = 1.0
    goal_position_weight: float = 8.0
    goal_heading_weight: float = 6.0
    goal_articulation_weight: float = 2.0
    goal_steering_weight: float = 0.25
    goal_direction_weight: float = 10.0
    # Reserved for a later mixed-direction phase.  R1 accepts exactly one
    # direction, so these values are intentionally inert.
    direction_switch_penalty: float = 1.0
    minimum_direction_switch_distance: float = 0.5
    mixed_goal_heuristic_weight: float = 0.0
    mixed_goal_reserve_fraction: float = 0.125
    mixed_lateral_huber_threshold: float | None = None
    mixed_heading_huber_threshold: float | None = None
    delayed_pruning_start_travel: float | None = None
    delayed_pruning_window_distance: float | None = None
    delayed_pruning_temporary_pool: int | None = None

    def __post_init__(self) -> None:
        positive = {
            "planning_horizon": self.planning_horizon,
            "layer_distance": self.layer_distance,
            "propagation_resolution": self.propagation_resolution,
            "maximum_steering": self.maximum_steering,
            "maximum_articulation": self.maximum_articulation,
            "minimum_station_progress": self.minimum_station_progress,
            "trailer_lateral_bin_width": self.trailer_lateral_bin_width,
            "trailer_heading_bin_width": self.trailer_heading_bin_width,
            "articulation_bin_width": self.articulation_bin_width,
            "incoming_steering_bin_width": self.incoming_steering_bin_width,
            "maximum_steering_change_per_metre": (
                self.maximum_steering_change_per_metre
            ),
            "adaptive_parent_span": self.adaptive_parent_span,
            "adaptive_curvature_gain": self.adaptive_curvature_gain,
            "goal_position_tolerance": self.goal_position_tolerance,
            "goal_heading_tolerance": self.goal_heading_tolerance,
            "goal_capture_distance": self.goal_capture_distance,
            "goal_layer_distance": self.goal_layer_distance,
            "terminal_continuation_distance": (
                self.terminal_continuation_distance
            ),
            "minimum_direction_switch_distance": (
                self.minimum_direction_switch_distance
            ),
        }
        for name, value in positive.items():
            _require_finite_number(name, value, positive=True)
        _require_finite_number(
            "maximum_station_regression",
            self.maximum_station_regression,
            nonnegative=True,
        )
        _require_finite_number(
            "terminal_clearance_target",
            self.terminal_clearance_target,
            nonnegative=True,
        )
        _require_finite_number(
            "direction_switch_penalty",
            self.direction_switch_penalty,
            nonnegative=True,
        )
        _require_finite_number(
            "mixed_goal_heuristic_weight",
            self.mixed_goal_heuristic_weight,
            nonnegative=True,
        )
        _require_finite_number(
            "mixed_goal_reserve_fraction",
            self.mixed_goal_reserve_fraction,
            nonnegative=True,
        )
        if self.mixed_goal_reserve_fraction > 1.0:
            raise ValueError("mixed_goal_reserve_fraction must not exceed 1.0")
        for name in (
            "goal_truck_position_tolerance",
            "goal_truck_heading_tolerance",
            "goal_articulation_tolerance",
            "goal_steering_tolerance",
            "mixed_lateral_huber_threshold",
            "mixed_heading_huber_threshold",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_finite_number(name, value, positive=True)
        _require_finite_number("goal_target_steering", self.goal_target_steering)
        if abs(self.goal_target_steering) > self.maximum_steering:
            raise ValueError("goal_target_steering exceeds maximum_steering")
        delayed_values = (
            self.delayed_pruning_start_travel,
            self.delayed_pruning_window_distance,
            self.delayed_pruning_temporary_pool,
        )
        if any(value is not None for value in delayed_values):
            if not all(value is not None for value in delayed_values):
                raise ValueError("delayed-pruning parameters must be set together")
            _require_finite_number(
                "delayed_pruning_start_travel",
                self.delayed_pruning_start_travel,
                nonnegative=True,
            )
            _require_finite_number(
                "delayed_pruning_window_distance",
                self.delayed_pruning_window_distance,
                positive=True,
            )
            pool = self.delayed_pruning_temporary_pool
            if isinstance(pool, bool) or not isinstance(pool, int) or pool <= 0:
                raise ValueError("delayed_pruning_temporary_pool must be a positive integer")
            if pool <= self.maximum_nodes_per_layer:
                raise ValueError("delayed temporary pool must exceed the normal beam")
        if self.maximum_steering >= 0.5 * math.pi:
            raise ValueError("maximum_steering must be less than pi/2")
        if self.maximum_articulation > math.pi:
            raise ValueError("maximum_articulation must not exceed pi")
        if not self.steering_samples:
            raise ValueError("steering_samples must not be empty")
        previous = -math.inf
        for steering in self.steering_samples:
            _require_finite_number("steering sample", steering)
            if abs(steering) > self.maximum_steering:
                raise ValueError("steering sample exceeds maximum_steering")
            if steering <= previous:
                raise ValueError("steering_samples must be strictly increasing")
            previous = steering
        for name, value in {
            "nodes_per_bin": self.nodes_per_bin,
            "maximum_nodes_per_layer": self.maximum_nodes_per_layer,
            "projection_window_segments": self.projection_window_segments,
            "adaptive_steering_sample_count": self.adaptive_steering_sample_count,
            "goal_steering_sample_count": self.goal_steering_sample_count,
            "terminal_continuation_sample_count": (
                self.terminal_continuation_sample_count
            ),
        }.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.search_envelope is not None and not isinstance(
            self.search_envelope, FrenetSearchEnvelope
        ):
            raise ValueError("search_envelope must be FrenetSearchEnvelope or None")
        for name in (
            "adaptive_steering_samples",
            "record_branch_diagnostics",
            "use_local_projection",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if self.adaptive_curvature_center_mode not in (
            "legacy_curvature",
            "wheelbase_scaled",
        ):
            raise ValueError(
                "adaptive_curvature_center_mode must be 'legacy_curvature' "
                "or 'wheelbase_scaled'"
            )
        for name, value in self._weights().items():
            _require_finite_number(name, value, nonnegative=True)

    def _weights(self) -> dict[str, float]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name.endswith("_weight")
        }


@dataclass(frozen=True)
class FrenetLatticeCostComponents:
    """Typed additive costs used by an edge, node, or terminal selection."""

    progress: float = 0.0
    truck_lateral: float = 0.0
    trailer_lateral: float = 0.0
    truck_heading: float = 0.0
    trailer_heading: float = 0.0
    articulation: float = 0.0
    steering_change: float = 0.0
    final_steering: float = 0.0
    steering_smoothness: float = 0.0
    steering_reference: float = 0.0
    direction_switch: float = 0.0
    soft_preferred_lane_centre: float = 0.0
    soft_centreline_crossing: float = 0.0
    soft_opposing_lane: float = 0.0
    soft_edge_proximity: float = 0.0
    goal_position: float = 0.0
    goal_heading: float = 0.0
    goal_articulation: float = 0.0
    goal_steering: float = 0.0
    goal_direction: float = 0.0
    terminal_successor_deficit: float = 0.0
    terminal_clearance: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.progress
            + self.truck_lateral
            + self.trailer_lateral
            + self.truck_heading
            + self.trailer_heading
            + self.articulation
            + self.steering_change
            + self.final_steering
            + self.steering_smoothness
            + self.steering_reference
            + self.direction_switch
            + self.soft_preferred_lane_centre
            + self.soft_centreline_crossing
            + self.soft_opposing_lane
            + self.soft_edge_proximity
            + self.goal_position
            + self.goal_heading
            + self.goal_articulation
            + self.goal_steering
            + self.goal_direction
            + self.terminal_successor_deficit
            + self.terminal_clearance
        )

    def plus(
        self, other: "FrenetLatticeCostComponents"
    ) -> "FrenetLatticeCostComponents":
        return FrenetLatticeCostComponents(
            **{
                name: getattr(self, name) + getattr(other, name)
                for name in self.__dataclass_fields__
            }
        )


@dataclass(frozen=True)
class FrenetLatticeNode:
    """One physically reached complete articulated state at a spatial layer."""

    state: PlannerState
    reference_station: float
    truck_lateral_error: float
    trailer_lateral_error: float
    truck_heading_error: float
    trailer_heading_error: float
    articulation: float
    incoming_steering: float
    accumulated_cost: float
    layer_index: int
    parent: "FrenetLatticeNode | None" = field(
        default=None, repr=False, compare=False
    )
    parent_index: int | None = None
    incoming_edge: "ValidatedEdgeResult | None" = field(
        default=None, repr=False, compare=False
    )
    accumulated_cost_components: FrenetLatticeCostComponents = field(
        default_factory=FrenetLatticeCostComponents
    )
    nominal_reference: bool = False
    direction: float = FORWARD
    distance_since_last_direction_switch: float = 0.0
    delayed_pruning_only_ancestry: bool = False
    delayed_pruning_origin_layer: int | None = None

    @property
    def station(self) -> float:
        """Compatibility shorthand for trailer-reference station."""

        return self.reference_station


@dataclass(frozen=True)
class FrenetLatticeLayerDiagnostics:
    """Branch accounting and retained spatial diversity for one layer."""

    layer_index: int
    travel_distance: float
    parent_count: int
    generated_count: int
    rejected_count: int
    pruned_count: int
    retained_count: int
    rejection_reasons: tuple[tuple[str, int], ...]
    retained_nodes: tuple[FrenetLatticeNode, ...]
    lateral_separation: float
    hard_rejected_count: int = 0
    search_envelope_pruned_count: int = 0
    beam_pruned_count: int = 0
    pruning_node_limit: int = 0
    normal_beam_retained_count: int = 0
    delayed_only_retained_count: int = 0
    delayed_ancestry_retained_count: int = 0


@dataclass(frozen=True)
class FrenetLatticeDiagnostics:
    """Complete deterministic search diagnostics."""

    layers: tuple[FrenetLatticeLayerDiagnostics, ...]
    generated_count: int
    rejected_count: int
    pruned_count: int
    retained_count: int
    rejection_reasons: tuple[tuple[str, int], ...]
    furthest_layer: int
    lateral_separation_by_layer: tuple[float, ...]
    hard_rejected_count: int = 0
    search_envelope_pruned_count: int = 0
    beam_pruned_count: int = 0
    branch_records: tuple["FrenetBranchDiagnostic", ...] = ()


@dataclass(frozen=True)
class FrenetBranchDiagnostic:
    """Optional immutable record of one generated branch."""

    layer_index: int
    parent_state: PlannerState
    target_steering: float
    final_state: PlannerState | None
    category: str
    reason: str = ""
    nominal_reference: bool = False
    edge: "ValidatedEdgeResult | None" = field(
        default=None, repr=False, compare=False
    )


@dataclass(frozen=True)
class FrenetGoalErrors:
    """Complete terminal error against an active articulated goal."""

    trailer_position: float
    trailer_heading: float
    truck_position: float
    truck_heading: float
    articulation: float
    final_steering: float
    direction_mismatch: bool = False


@dataclass(frozen=True)
class FrenetTerminalNodeViability:
    """Bounded continuation accounting for one terminal lattice node."""

    node_index: int
    attempted_count: int
    feasible_count: int
    best_minimum_clearance_m: float | None = None
    best_minimum_truck_clearance_m: float | None = None
    best_minimum_trailer_clearance_m: float | None = None


@dataclass(frozen=True)
class FrenetTerminalViabilityDiagnostics:
    """Continuation probes kept separate from ordinary lattice accounting."""

    continuation_distance: float = 0.0
    attempted_count: int = 0
    feasible_count: int = 0
    nodes: tuple[FrenetTerminalNodeViability, ...] = ()
    selected_node_index: int | None = None
    selected_feasible_count: int | None = None
    selected_minimum_clearance_m: float | None = None
    selected_minimum_truck_clearance_m: float | None = None
    selected_minimum_trailer_clearance_m: float | None = None


class FrenetLatticeStatus(str, Enum):
    """Explicit outcome semantics for the control-space lattice."""

    GOAL_REACHED = "goal_reached"
    COMPLETE_HORIZON = "complete_horizon"
    USABLE_PARTIAL = "usable_partial"
    FAILED = "failed"


@dataclass(frozen=True)
class FrenetLatticeResult:
    """Prototype non-ROS result from a forward control-space search."""

    status: FrenetLatticeStatus
    states: tuple[PlannerState, ...]
    steering: tuple[float, ...]
    travel_increments: tuple[float, ...]
    selected_nodes: tuple[FrenetLatticeNode, ...]
    selected_edges: tuple["ValidatedEdgeResult", ...]
    accumulated_cost: float
    accumulated_cost_components: FrenetLatticeCostComponents
    terminal_cost_components: FrenetLatticeCostComponents
    diagnostics: FrenetLatticeDiagnostics
    failure_reason: str
    runtime_seconds: float
    mode: str
    production_feasible: bool
    profile_summary: FrenetProfileSummary = field(
        default_factory=lambda: FrenetProfiler(False).summary()
    )
    goal_capture_active: bool = False
    goal_reached: bool = False
    best_goal_errors: FrenetGoalErrors | None = None
    expected_layer_count: int = 0
    terminal_viability: FrenetTerminalViabilityDiagnostics = field(
        default_factory=FrenetTerminalViabilityDiagnostics
    )
    adaptive_steering_centres: tuple[float, float] | None = None

    @property
    def success(self) -> bool:
        """Compatibility flag derived from the explicit planner status."""

        return self.status is not FrenetLatticeStatus.FAILED

    @property
    def valid(self) -> bool:
        return self.success

    @property
    def increments(self) -> tuple[float, ...]:
        return self.travel_increments

    @property
    def node_sequence(self) -> tuple[FrenetLatticeNode, ...]:
        return self.selected_nodes

    @property
    def edge_sequence(self) -> tuple["ValidatedEdgeResult", ...]:
        return self.selected_edges

    @property
    def terminal_valid_successor_count(self) -> int | None:
        """Return the selected leaf's bounded feasible-action count."""

        return self.terminal_viability.selected_feasible_count

    @property
    def terminal_minimum_clearance_m(self) -> float | None:
        """Return the best valid probe clearance for the selected leaf."""

        return self.terminal_viability.selected_minimum_clearance_m

    @property
    def terminal_minimum_truck_clearance_m(self) -> float | None:
        return self.terminal_viability.selected_minimum_truck_clearance_m

    @property
    def terminal_minimum_trailer_clearance_m(self) -> float | None:
        return self.terminal_viability.selected_minimum_trailer_clearance_m


def plan_forward_frenet_lattice(
    initial_state: PlannerState,
    geometry: PlannerGeometry,
    reference_or_global_path,
    *,
    parameters: FrenetLatticeParameters | None = None,
    collision_checker: OccupancyGridCollisionChecker | None = None,
    soft_corridor: SoftRoadCorridor | None = None,
    projection_cache: FrenetProjectionCache | None = None,
    profiler: FrenetProfiler | None = None,
    goal_state: PlannerState | None = None,
    terminal_evaluator: Callable[[PlannerState, float, int], object] | None = None,
    initial_steering: float = 0.0,
    allowed_directions: tuple[float, ...] = (FORWARD,),
) -> FrenetLatticeResult:
    """Expand a direction-aware steering lattice and select its best leaf.

    The established public forward entry point defaults to ``(+1,)``.  R1
    reverse uses the same implementation with ``(-1,)``. R2 mixed planning
    supplies both directions explicitly.
    """

    started = time.perf_counter()
    active_profiler = profiler or FrenetProfiler(False)
    params = parameters or FrenetLatticeParameters()
    mode = "production_feasible" if collision_checker is not None else "kinematic_only"
    empty_diagnostics = FrenetLatticeDiagnostics((), 0, 0, 0, 0, (), 0, ())

    try:
        directions = _planning_directions(allowed_directions)
        mixed_directions = len(directions) > 1
        if (
            params.delayed_pruning_start_travel is not None
            and not mixed_directions
        ):
            raise ValueError("delayed pruning is available only for mixed planning")
        with active_profiler.measure("reference"):
            reference = _coerce_reference(reference_or_global_path, directions)
        if projection_cache is None:
            projection_cache = FrenetProjectionCache(reference)
        elif projection_cache.reference is not reference:
            raise ValueError("projection_cache reference mismatch")
        if soft_corridor is not None and not isinstance(
            soft_corridor, SoftRoadCorridor
        ):
            raise TypeError("soft_corridor must be SoftRoadCorridor or None")
        if not math.isfinite(initial_steering):
            raise ValueError("initial_steering must be finite")
        if abs(initial_steering) > params.maximum_steering:
            raise ValueError("initial_steering exceeds maximum_steering")
        initial_metrics = _validate_initial_state(
            initial_state, geometry, reference, params, collision_checker, directions
        )
    except (TypeError, ValueError) as exc:
        return FrenetLatticeResult(
            FrenetLatticeStatus.FAILED,
            (),
            (),
            (),
            (),
            (),
            math.inf,
            FrenetLatticeCostComponents(),
            FrenetLatticeCostComponents(),
            empty_diagnostics,
            str(exc),
            time.perf_counter() - started,
            mode,
            False,
            active_profiler.summary(),
        )

    from .edge_rollout import rollout_transition_edge

    root = FrenetLatticeNode(
        state=initial_state,
        reference_station=initial_metrics[0],
        truck_lateral_error=initial_metrics[1],
        trailer_lateral_error=initial_metrics[2],
        truck_heading_error=initial_metrics[3],
        trailer_heading_error=initial_metrics[4],
        articulation=initial_metrics[5],
        incoming_steering=float(initial_steering),
        accumulated_cost=0.0,
        layer_index=0,
        direction=REVERSE if initial_state.reverse else FORWARD,
    )
    available = float(reference.station[-1]) - root.reference_station
    effective_horizon = (
        params.planning_horizon
        if mixed_directions
        else min(params.planning_horizon, available)
    )
    goal_capture_active, goal_progress = _goal_capture_status(
        goal_state,
        geometry,
        reference,
        root.reference_station,
        effective_horizon,
        params,
    )
    if goal_capture_active:
        effective_horizon = (
            max(effective_horizon, goal_progress)
            if mixed_directions
            else goal_progress
        )
    if effective_horizon < params.minimum_station_progress:
        return _failure_result(
            "insufficient forward reference remaining for lattice expansion",
            root,
            empty_diagnostics,
            started,
            mode,
            active_profiler,
        )

    retained_layers: list[tuple[FrenetLatticeNode, ...]] = [(root,)]
    layer_diagnostics: list[FrenetLatticeLayerDiagnostics] = []
    all_rejections: Counter[str] = Counter()
    branch_records: list[FrenetBranchDiagnostic] = []
    layer_distances = _layer_distances(
        effective_horizon,
        params,
        goal_capture_active=goal_capture_active,
    )
    maximum_layers = len(layer_distances)
    target_station = root.reference_station + effective_horizon
    travelled_before = 0.0
    completed_goal: tuple[
        FrenetLatticeCostComponents,
        FrenetGoalErrors,
        FrenetLatticeNode,
    ] | None = None

    for layer_index, edge_distance in enumerate(layer_distances, start=1):
        if edge_distance <= 0.0:
            break
        near_goal = bool(
            goal_capture_active
            and travelled_before
            >= effective_horizon - params.goal_capture_distance - 1.0e-12
        )
        parents = retained_layers[-1]
        children: list[FrenetLatticeNode] = []
        layer_rejections: Counter[str] = Counter()
        hard_rejected_count = 0
        envelope_pruned_count = 0
        generated_count = 0
        layer_goals: list[
            tuple[
                FrenetLatticeCostComponents,
                FrenetGoalErrors,
                FrenetLatticeNode,
            ]
        ] = []
        for parent_index, parent in enumerate(parents):
            targets = _steering_targets(
                parent,
                reference,
                geometry,
                params,
                sample_count=(
                    params.goal_steering_sample_count if near_goal else None
                ),
            )
            candidates = [(float(value), False) for value in targets]
            if reference.front_steering is not None:
                candidates.append(
                    (
                        _adaptive_steering_centres(
                            parent, reference, geometry, params
                        )[1],
                        True,
                    )
                )
            for edge_direction in directions:
                switched = edge_direction != parent.direction
                if (
                    switched
                    and parent.distance_since_last_direction_switch
                    < params.minimum_direction_switch_distance - 1.0e-12
                ):
                    continue
                for steering, nominal_reference in candidates:
                    generated_count += 1
                    edge = rollout_transition_edge(
                        parent.state,
                        parent.incoming_steering,
                        steering,
                        edge_distance,
                        geometry,
                        reference,
                        propagation_resolution=params.propagation_resolution,
                        maximum_steering=params.maximum_steering,
                        maximum_steering_change_per_metre=(
                            params.maximum_steering_change_per_metre
                        ),
                        maximum_articulation=params.maximum_articulation,
                        collision_checker=collision_checker,
                        maximum_station_regression=(
                            params.maximum_station_regression
                            if edge_direction == reference.direction
                            else None
                        ),
                        minimum_station_progress=(
                            params.minimum_station_progress
                            if edge_direction == reference.direction
                            else None
                        ),
                        search_envelope=params.search_envelope,
                        projection_cache=projection_cache,
                        projection_window_segments=params.projection_window_segments,
                        use_local_projection=params.use_local_projection,
                        profiler=active_profiler,
                        follow_reference_steering=nominal_reference,
                        direction=edge_direction,
                        allow_reference_direction_mismatch=mixed_directions,
                    )
                    if not edge.valid:
                        reason = edge.invalid_reason or "invalid edge"
                        layer_rejections[reason] += 1
                        if edge.rejection_category == "search_envelope":
                            envelope_pruned_count += 1
                        else:
                            hard_rejected_count += 1
                        if params.record_branch_diagnostics:
                            branch_records.append(
                                FrenetBranchDiagnostic(
                                    layer_index,
                                    parent.state,
                                    float(steering),
                                    edge.final_state,
                                    edge.rejection_category or "hard_invalid",
                                    reason,
                                    nominal_reference,
                                    edge,
                                )
                            )
                        continue
                    with active_profiler.measure("edge_cost"):
                        edge_cost = _edge_cost(
                            parent,
                            edge,
                            params,
                            reference,
                            geometry,
                            soft_corridor=soft_corridor,
                            mixed_directions=mixed_directions,
                        )
                    accumulated = parent.accumulated_cost_components.plus(edge_cost)
                    child = FrenetLatticeNode(
                            state=edge.final_state,
                            reference_station=edge.final_station,
                            truck_lateral_error=edge.final_truck_lateral_error,
                            trailer_lateral_error=edge.final_trailer_lateral_error,
                            truck_heading_error=edge.final_truck_heading_error,
                            trailer_heading_error=edge.final_trailer_heading_error,
                            articulation=wrap_to_pi(
                                edge.final_state.psi1 - edge.final_state.psi2
                            ),
                            incoming_steering=float(edge.final_steering),
                            accumulated_cost=accumulated.total,
                            layer_index=layer_index,
                            parent=parent,
                            parent_index=parent_index,
                            incoming_edge=edge,
                            accumulated_cost_components=accumulated,
                            nominal_reference=nominal_reference,
                            direction=edge_direction,
                            distance_since_last_direction_switch=(
                                edge_distance
                                if switched
                                else parent.distance_since_last_direction_switch
                                + edge_distance
                            ),
                            delayed_pruning_only_ancestry=(
                                parent.delayed_pruning_only_ancestry
                            ),
                            delayed_pruning_origin_layer=(
                                parent.delayed_pruning_origin_layer
                            ),
                        )
                    children.append(child)
                    if goal_capture_active and goal_state is not None and (
                        mixed_directions or terminal_evaluator is not None
                    ):
                        goal_errors = _goal_errors(
                            child, goal_state, geometry, params
                        )
                        terminal_reached = (
                            _terminal_evaluation_reached(
                                terminal_evaluator(
                                    child.state,
                                    child.incoming_steering,
                                    child.direction,
                                )
                            )
                            if terminal_evaluator is not None
                            else _goal_errors_within_tolerance(goal_errors, params)
                        )
                        if terminal_reached:
                            layer_goals.append(
                                (
                                    _goal_terminal_cost(
                                        child, goal_state, geometry, params
                                    ),
                                    goal_errors,
                                    child,
                                )
                            )

        travel_after = travelled_before + edge_distance
        pruning_node_limit = _delayed_pruning_node_limit(params, travel_after)
        with active_profiler.measure("diversity_pruning"):
            normal_retained = _diversity_prune(
                children,
                params,
                mixed_directions=mixed_directions,
                goal_state=goal_state if mixed_directions else None,
                geometry=geometry if mixed_directions else None,
                maximum_nodes_override=params.maximum_nodes_per_layer,
            )
            retained_unannotated = (
                normal_retained
                if pruning_node_limit == params.maximum_nodes_per_layer
                else _diversity_prune(
                    children,
                    params,
                    mixed_directions=mixed_directions,
                    goal_state=goal_state if mixed_directions else None,
                    geometry=geometry if mixed_directions else None,
                    maximum_nodes_override=pruning_node_limit,
                )
            )
        normal_retained_ids = {id(node) for node in normal_retained}
        retained_source_ids = {id(node) for node in retained_unannotated}
        retained = tuple(
            replace(
                node,
                delayed_pruning_only_ancestry=(
                    node.delayed_pruning_only_ancestry
                    or id(node) not in normal_retained_ids
                ),
                delayed_pruning_origin_layer=(
                    node.delayed_pruning_origin_layer
                    if node.delayed_pruning_origin_layer is not None
                    else (
                        layer_index
                        if id(node) not in normal_retained_ids
                        else None
                    )
                ),
            )
            for node in retained_unannotated
        )
        if params.record_branch_diagnostics:
            for child in children:
                branch_records.append(
                    FrenetBranchDiagnostic(
                        layer_index,
                        child.parent.state if child.parent else child.state,
                        float(
                            child.incoming_edge.target_steering
                            if child.incoming_edge is not None
                            else child.incoming_steering
                        ),
                        child.state,
                        (
                            "retained"
                            if id(child) in retained_source_ids
                            else "beam_pruned"
                        ),
                        "",
                        child.nominal_reference,
                        child.incoming_edge,
                    )
                )
        separation = _lateral_separation(retained)
        beam_pruned_count = len(children) - len(retained)
        layer_diag = FrenetLatticeLayerDiagnostics(
            layer_index=layer_index,
            travel_distance=edge_distance,
            parent_count=len(parents),
            generated_count=generated_count,
            rejected_count=sum(layer_rejections.values()),
            pruned_count=beam_pruned_count,
            retained_count=len(retained),
            rejection_reasons=tuple(sorted(layer_rejections.items())),
            retained_nodes=retained,
            lateral_separation=separation,
            hard_rejected_count=hard_rejected_count,
            search_envelope_pruned_count=envelope_pruned_count,
            beam_pruned_count=beam_pruned_count,
            pruning_node_limit=pruning_node_limit,
            normal_beam_retained_count=len(normal_retained),
            delayed_only_retained_count=sum(
                id(node) not in normal_retained_ids
                for node in retained_unannotated
            ),
            delayed_ancestry_retained_count=sum(
                node.delayed_pruning_only_ancestry for node in retained
            ),
        )
        layer_diagnostics.append(layer_diag)
        all_rejections.update(layer_rejections)
        if not retained:
            break
        retained_layers.append(retained)
        travelled_before += edge_distance
        if layer_goals:
            completed_goal = min(
                layer_goals,
                key=lambda item: (
                    item[2].accumulated_cost + item[0].total,
                    item[1].trailer_position,
                    item[1].trailer_heading,
                    *_node_tie_break(item[2]),
                ),
            )
            break

    with active_profiler.measure("diagnostics"):
        diagnostics = _package_diagnostics(
            layer_diagnostics, all_rejections, branch_records
        )
    if len(retained_layers) == 1:
        reason = (
            "all forward lattice branches were infeasible"
            + (
                f": {all_rejections.most_common(1)[0][0]}"
                if all_rejections
                else ""
            )
        )
        return _failure_result(
            reason, root, diagnostics, started, mode, active_profiler
        )

    terminal_layer = retained_layers[-1]
    if completed_goal is not None or goal_capture_active:
        viability_costs = {
            id(node): FrenetLatticeCostComponents() for node in terminal_layer
        }
        terminal_viability = FrenetTerminalViabilityDiagnostics()
    else:
        with active_profiler.measure("terminal_viability"):
            viability_costs, terminal_viability = _terminal_viability_costs(
                terminal_layer,
                geometry,
                reference,
                params,
                collision_checker,
                projection_cache,
                active_profiler,
                rollout_transition_edge,
            )
    with active_profiler.measure("terminal_selection"):
        if completed_goal is not None:
            terminal_cost, best_goal_errors, selected = completed_goal
            goal_reached = True
        elif goal_capture_active and goal_state is not None:
            goal_ranked = [
                (
                    _goal_terminal_cost(
                        node, goal_state, geometry, params
                    ),
                    _goal_errors(node, goal_state, geometry, params),
                    node,
                )
                for node in terminal_layer
            ]
            within_tolerance = [
                item
                for item in goal_ranked
                if (
                    _terminal_evaluation_reached(
                        terminal_evaluator(
                            item[2].state,
                            item[2].incoming_steering,
                            item[2].direction,
                        )
                    )
                    if terminal_evaluator is not None
                    else _goal_errors_within_tolerance(item[1], params)
                )
            ]
            pool = within_tolerance or goal_ranked
            terminal_cost, best_goal_errors, selected = min(
                pool,
                key=lambda item: (
                    item[0].total,
                    item[2].accumulated_cost,
                    item[1].trailer_position,
                    item[1].trailer_heading,
                    *_node_tie_break(item[2]),
                ),
            )
            goal_reached = bool(within_tolerance)
        else:
            ranked = [
                (
                    _terminal_cost(node, target_station, params, reference).plus(
                        viability_costs[id(node)]
                    ),
                    node,
                )
                for node in terminal_layer
            ]
            terminal_cost, selected = min(
                ranked,
                key=lambda item: (
                    item[1].accumulated_cost + item[0].total,
                    *_node_tie_break(item[1]),
                ),
            )
            best_goal_errors = None
            goal_reached = False
    if not goal_capture_active:
        selected_terminal_index = next(
            index
            for index, node in enumerate(terminal_layer)
            if node is selected
        )
        terminal_viability = replace(
            terminal_viability,
            selected_node_index=selected_terminal_index,
            selected_feasible_count=(
                terminal_viability.nodes[selected_terminal_index].feasible_count
            ),
            selected_minimum_clearance_m=(
                terminal_viability.nodes[
                    selected_terminal_index
                ].best_minimum_clearance_m
            ),
            selected_minimum_truck_clearance_m=(
                terminal_viability.nodes[
                    selected_terminal_index
                ].best_minimum_truck_clearance_m
            ),
            selected_minimum_trailer_clearance_m=(
                terminal_viability.nodes[
                    selected_terminal_index
                ].best_minimum_trailer_clearance_m
            ),
        )
    with active_profiler.measure("path_reconstruction"):
        selected_nodes, selected_edges = _trace_path(selected)
        states, steering, increments = _reconstruct_path(
            selected_nodes, selected_edges
        )
    total_components = selected.accumulated_cost_components.plus(terminal_cost)
    production_feasible = collision_checker is not None and all(
        edge.production_feasible for edge in selected_edges
    )
    if goal_reached:
        result_status = FrenetLatticeStatus.GOAL_REACHED
    elif goal_capture_active:
        result_status = FrenetLatticeStatus.USABLE_PARTIAL
    elif diagnostics.furthest_layer >= maximum_layers:
        result_status = FrenetLatticeStatus.COMPLETE_HORIZON
    else:
        result_status = FrenetLatticeStatus.USABLE_PARTIAL
    return FrenetLatticeResult(
        status=result_status,
        states=states,
        steering=steering,
        travel_increments=increments,
        selected_nodes=selected_nodes,
        selected_edges=selected_edges,
        accumulated_cost=total_components.total,
        accumulated_cost_components=total_components,
        terminal_cost_components=terminal_cost,
        diagnostics=diagnostics,
        failure_reason="",
        runtime_seconds=time.perf_counter() - started,
        mode=mode,
        production_feasible=production_feasible,
        profile_summary=active_profiler.summary(),
        goal_capture_active=goal_capture_active,
        goal_reached=goal_reached,
        best_goal_errors=best_goal_errors,
        expected_layer_count=maximum_layers,
        terminal_viability=terminal_viability,
        adaptive_steering_centres=_adaptive_steering_centres(
            root, reference, geometry, params
        ),
    )


def plan_reverse_frenet_lattice(*args, **kwargs) -> FrenetLatticeResult:
    """Plan the R1 fixed reverse-only Frenet mission guide."""

    if "allowed_directions" in kwargs:
        raise TypeError("plan_reverse_frenet_lattice fixes allowed_directions to (-1,)")
    parameters = kwargs.get("parameters") or FrenetLatticeParameters()
    kwargs["parameters"] = replace(
        parameters,
        maximum_steering=min(parameters.maximum_steering, math.radians(30.0)),
    )
    return plan_forward_frenet_lattice(*args, allowed_directions=(REVERSE,), **kwargs)


def plan_mixed_frenet_lattice(*args, **kwargs) -> FrenetLatticeResult:
    """Plan with reverse and forward branches at every eligible expansion."""

    if "allowed_directions" in kwargs:
        raise TypeError("plan_mixed_frenet_lattice fixes both allowed directions")
    parameters = kwargs.get("parameters") or FrenetLatticeParameters()
    kwargs["parameters"] = replace(
        parameters,
        maximum_steering=min(parameters.maximum_steering, math.radians(30.0)),
    )
    return plan_forward_frenet_lattice(
        *args,
        allowed_directions=(REVERSE, FORWARD),
        **kwargs,
    )


def _planning_directions(allowed_directions) -> tuple[float, ...]:
    directions = tuple(float(value) for value in allowed_directions)
    if not directions or len(set(directions)) != len(directions):
        raise ValueError("allowed_directions must contain unique directions")
    if any(value not in (FORWARD, REVERSE) for value in directions):
        raise ValueError("allowed_directions values must be +1.0 or -1.0")
    return directions


def _coerce_reference(value, directions: tuple[float, ...]) -> FrenetReference:
    reference = (
        value
        if isinstance(value, FrenetReference)
        else build_frenet_reference(value)
    )
    if reference.direction not in directions:
        raise ValueError("Frenet lattice reference direction must be allowed")
    arrays = (
        reference.x2,
        reference.y2,
        reference.station,
        reference.psi2,
        reference.motion_yaw,
        reference.curvature,
    )
    optional_arrays = tuple(
        values
        for values in (
            reference.x1,
            reference.y1,
            reference.front_steering,
            reference.truck_heading,
            reference.articulation,
        )
        if values is not None
    )
    if len(reference.station) < 2 or any(
        len(values) != len(reference.station) for values in arrays
    ):
        raise ValueError("invalid Frenet reference arrays")
    if any(not all(math.isfinite(float(item)) for item in values) for values in arrays):
        raise ValueError("Frenet reference must be finite")
    if (reference.x1 is None) != (reference.y1 is None):
        raise ValueError("guided truck reference requires both x1 and y1")
    if any(len(values) != len(reference.station) for values in optional_arrays):
        raise ValueError("invalid optional forward Frenet reference arrays")
    if any(
        not all(math.isfinite(float(item)) for item in values)
        for values in optional_arrays
    ):
        raise ValueError("optional forward Frenet reference must be finite")
    if reference.x1 is not None and any(
        math.hypot(float(rx - lx), float(ry - ly)) <= 0.0
        for lx, ly, rx, ry in zip(
            reference.x1[:-1],
            reference.y1[:-1],
            reference.x1[1:],
            reference.y1[1:],
        )
    ):
        raise ValueError("guided truck reference must not contain duplicate points")
    if any(
        float(right) <= float(left)
        for left, right in zip(reference.station[:-1], reference.station[1:])
    ):
        raise ValueError("forward Frenet reference station must strictly increase")
    return reference


def _validate_initial_state(
    state, geometry, reference, params, collision_checker, directions
) -> tuple[float, float, float, float, float, float]:
    if not isinstance(state, PlannerState):
        raise TypeError("initial_state must be PlannerState")
    if not isinstance(geometry, PlannerGeometry):
        raise TypeError("geometry must be PlannerGeometry")
    initial_direction = REVERSE if state.reverse else FORWARD
    if initial_direction not in directions:
        if directions == (FORWARD,):
            raise ValueError("forward Frenet lattice rejects reverse initial state")
        raise ValueError("initial state direction does not match Frenet lattice")
    if not all(
        math.isfinite(float(value))
        for value in (state.x1, state.y1, state.psi1, state.psi2)
    ):
        raise ValueError("initial state values must be finite")
    gamma = wrap_to_pi(state.psi1 - state.psi2)
    if abs(gamma) > params.maximum_articulation:
        raise ValueError("initial state exceeds maximum articulation")
    if collision_checker is not None:
        reason = collision_checker.state_invalid_reason(state, geometry)
        if reason is not None:
            raise ValueError(f"initial state is invalid: {reason}")
    values = _state_metrics(state, geometry, reference)
    if params.search_envelope is not None:
        from .edge_rollout import FrenetSampleMetrics

        envelope_reason = params.search_envelope.invalid_reason(
            FrenetSampleMetrics(
                truck_station=values[0],
                trailer_station=values[0],
                truck_lateral_error=values[1],
                trailer_lateral_error=values[2],
                truck_heading_error=values[3],
                trailer_heading_error=values[4],
                articulation=values[5],
            )
        )
        if envelope_reason is not None:
            raise ValueError(
                "initial state outside search envelope: "
                f"{envelope_reason}"
            )
    return values


def _state_metrics(state, geometry, reference):
    from .reference import sample_reference_at_station

    x2, y2 = trailer_rear_axle_position(state, geometry)
    if reference.x1 is None:
        truck_s, truck_d = cartesian_to_frenet(state.x1, state.y1, reference)
    else:
        projection = project_point_to_reference(
            state.x1, state.y1, reference, use_truck_trace=True
        )
        truck_s = projection[2]
        truck_ref_at_projection = sample_reference_at_station(truck_s, reference)
        truck_yaw = (
            (truck_ref_at_projection.motion_yaw if reference.direction == FORWARD else truck_ref_at_projection.psi2)
            if truck_ref_at_projection.truck_heading is None
            else truck_ref_at_projection.truck_heading
        )
        truck_d = (
            (state.x1 - projection[0]) * -math.sin(truck_yaw)
            + (state.y1 - projection[1]) * math.cos(truck_yaw)
        )
    trailer_s, trailer_d = cartesian_to_frenet(x2, y2, reference)
    truck_ref = sample_reference_at_station(truck_s, reference)
    trailer_ref = sample_reference_at_station(trailer_s, reference)
    return (
        trailer_s,
        truck_d,
        trailer_d,
        wrap_to_pi(
            state.psi1
            - (
                (truck_ref.motion_yaw if reference.direction == FORWARD else truck_ref.psi2)
                if truck_ref.truck_heading is None
                else truck_ref.truck_heading
            )
        ),
        wrap_to_pi(
            state.psi2
            - (trailer_ref.motion_yaw if reference.direction == FORWARD else trailer_ref.psi2)
        ),
        wrap_to_pi(state.psi1 - state.psi2),
    )


def _edge_cost(
    parent,
    edge,
    params,
    reference,
    geometry,
    *,
    soft_corridor=None,
    mixed_directions=False,
):
    metrics = tuple(edge.sample_metrics)
    increments = tuple(float(value) for value in edge.travel_increments)
    lateral_threshold = (
        params.mixed_lateral_huber_threshold if mixed_directions else None
    )
    heading_threshold = (
        params.mixed_heading_huber_threshold if mixed_directions else None
    )
    truck_lateral = _integrated_deviation_metric(
        metrics, increments, "truck_lateral_error", lateral_threshold
    )
    trailer_lateral = _integrated_deviation_metric(
        metrics, increments, "trailer_lateral_error", lateral_threshold
    )
    truck_heading = _integrated_deviation_metric(
        metrics, increments, "truck_heading_error", heading_threshold
    )
    trailer_heading = _integrated_deviation_metric(
        metrics, increments, "trailer_heading_error", heading_threshold
    )
    articulation = _integrated_articulation_error(metrics, increments)
    progress = max(0.0, edge.final_station - parent.reference_station)
    soft = (
        soft_corridor.integrated_cost(metrics, increments)
        if soft_corridor is not None
        else None
    )
    return FrenetLatticeCostComponents(
        progress=-params.progress_weight * progress,
        truck_lateral=params.truck_lateral_weight * truck_lateral,
        trailer_lateral=params.trailer_lateral_weight * trailer_lateral,
        truck_heading=params.truck_heading_weight * truck_heading,
        trailer_heading=params.trailer_heading_weight * trailer_heading,
        articulation=(
            params.reverse_articulation_weight
            if edge.direction == REVERSE
            else params.articulation_weight
        ) * articulation,
        steering_change=params.steering_change_weight
        * abs(float(edge.final_steering) - parent.incoming_steering),
        steering_smoothness=params.steering_smoothness_weight
        * float(edge.integrated_squared_steering_change),
        steering_reference=params.steering_reference_weight
        * _integrated_reference_steering_error(
            edge,
            reference,
            geometry,
            params.adaptive_curvature_gain,
            params.maximum_steering,
        ),
        direction_switch=(
            params.direction_switch_penalty
            if edge.direction != parent.direction
            else 0.0
        ),
        soft_preferred_lane_centre=(
            soft.preferred_lane_centre if soft is not None else 0.0
        ),
        soft_centreline_crossing=(
            soft.centreline_crossing if soft is not None else 0.0
        ),
        soft_opposing_lane=soft.opposing_lane if soft is not None else 0.0,
        soft_edge_proximity=soft.edge_proximity if soft is not None else 0.0,
    )


def _steering_targets(parent, reference, geometry, params, *, sample_count=None):
    if not params.adaptive_steering_samples and sample_count is None:
        return params.steering_samples
    requested_count = (
        params.adaptive_steering_sample_count
        if sample_count is None
        else int(sample_count)
    )
    if not params.adaptive_steering_samples:
        if requested_count == 1:
            return (0.0,)
        step = 2.0 * params.maximum_steering / (requested_count - 1)
        return tuple(
            -params.maximum_steering + index * step
            for index in range(requested_count)
        )
    centres = _adaptive_steering_centres(parent, reference, geometry, params)
    curvature_steering = centres[1]
    half_count = max(1, requested_count // 2)
    offsets = tuple(
        params.adaptive_parent_span * index / half_count
        for index in range(-half_count, half_count + 1)
    )
    candidates = {
        max(
            -params.maximum_steering,
            min(params.maximum_steering, centre + offset),
        )
        for centre in centres
        for offset in offsets
    }
    candidates.add(
        max(
            -params.maximum_steering,
            min(params.maximum_steering, parent.incoming_steering),
        )
    )
    ranked = sorted(
        candidates,
        key=lambda value: (
            min(
                abs(value - parent.incoming_steering),
                abs(value - curvature_steering),
            ),
            abs(value),
            value,
        ),
    )
    selected = ranked[:requested_count]
    return tuple(sorted(selected))


def _adaptive_steering_centres(parent, reference, geometry, params):
    from .reference import sample_reference_at_station

    sample = sample_reference_at_station(parent.reference_station, reference)
    reference_steering = (
        _reference_front_steering(
            sample.curvature,
            parent.direction,
            geometry,
            params.adaptive_curvature_gain,
            params.maximum_steering,
            mode=params.adaptive_curvature_center_mode,
        )
        if sample.front_steering is None
        else max(
            -params.maximum_steering,
            min(params.maximum_steering, float(sample.front_steering)),
        )
    )
    return (
        float(parent.incoming_steering),
        reference_steering,
    )


def _goal_capture_status(
    goal_state,
    geometry,
    reference,
    root_station,
    effective_horizon,
    params,
):
    if goal_state is None:
        return False, float(effective_horizon)
    if not isinstance(goal_state, PlannerState):
        raise TypeError("goal_state must be PlannerState or None")
    if any(
        not math.isfinite(value)
        for value in (
            goal_state.x1,
            goal_state.y1,
            goal_state.psi1,
            goal_state.psi2,
        )
    ):
        raise ValueError("goal_state must be finite")
    goal_x2, goal_y2 = trailer_rear_axle_position(goal_state, geometry)
    endpoint_distance = math.hypot(
        goal_x2 - float(reference.x2[-1]),
        goal_y2 - float(reference.y2[-1]),
    )
    endpoint_heading_error = abs(
        wrap_to_pi(goal_state.psi2 - float(reference.psi2[-1]))
    )
    available = float(reference.station[-1]) - float(root_station)
    endpoint_matches = (
        endpoint_distance <= 1.0e-6
        and endpoint_heading_error <= 1.0e-6
    )
    inside_horizon = (
        available >= params.minimum_station_progress
        and available
        <= float(params.planning_horizon) + 1.0e-9
    )
    return bool(endpoint_matches and inside_horizon), available


def _terminal_evaluation_reached(value) -> bool:
    """Normalize a shared terminal verdict while preserving nominal ranking."""

    reached = getattr(value, "parking_region_reached", value)
    if not isinstance(reached, bool):
        raise TypeError(
            "terminal_evaluator must return bool or an evaluation with "
            "parking_region_reached"
        )
    return reached


def _layer_distances(effective_horizon, params, *, goal_capture_active):
    distance = float(effective_horizon)
    if not goal_capture_active:
        count = int(math.ceil(distance / params.layer_distance))
        return tuple(
            min(params.layer_distance, distance - index * params.layer_distance)
            for index in range(count)
        )
    capture_distance = min(distance, params.goal_capture_distance)
    regular_distance = max(0.0, distance - capture_distance)
    regular_count = int(math.floor(regular_distance / params.layer_distance))
    distances = [params.layer_distance] * regular_count
    remaining = distance - sum(distances)
    refined_count = max(
        1, int(math.ceil(remaining / params.goal_layer_distance))
    )
    refined_distance = remaining / refined_count
    distances.extend(refined_distance for _ in range(refined_count))
    if any(value <= 0.0 for value in distances):
        raise RuntimeError("goal-capture layer schedule must be strictly positive")
    return tuple(distances)


def _goal_errors(node, goal_state, geometry, params):
    reached_x2, reached_y2 = trailer_rear_axle_position(node.state, geometry)
    goal_x2, goal_y2 = trailer_rear_axle_position(goal_state, geometry)
    return FrenetGoalErrors(
        trailer_position=math.hypot(
            reached_x2 - goal_x2, reached_y2 - goal_y2
        ),
        trailer_heading=abs(wrap_to_pi(node.state.psi2 - goal_state.psi2)),
        truck_position=math.hypot(
            node.state.x1 - goal_state.x1, node.state.y1 - goal_state.y1
        ),
        truck_heading=abs(wrap_to_pi(node.state.psi1 - goal_state.psi1)),
        articulation=abs(wrap_to_pi(node.articulation - goal_state.gamma)),
        final_steering=abs(
            float(node.incoming_steering) - params.goal_target_steering
        ),
        direction_mismatch=(node.direction != (REVERSE if goal_state.reverse else FORWARD)),
    )


def _goal_errors_within_tolerance(errors, params):
    return bool(
        errors.trailer_position <= params.goal_position_tolerance
        and errors.trailer_heading <= params.goal_heading_tolerance
        and (
            params.goal_truck_position_tolerance is None
            or errors.truck_position <= params.goal_truck_position_tolerance
        )
        and (
            params.goal_truck_heading_tolerance is None
            or errors.truck_heading <= params.goal_truck_heading_tolerance
        )
        and (
            params.goal_articulation_tolerance is None
            or errors.articulation <= params.goal_articulation_tolerance
        )
        and (
            params.goal_steering_tolerance is None
            or errors.final_steering <= params.goal_steering_tolerance
        )
        and not errors.direction_mismatch
    )


def _goal_terminal_cost(node, goal_state, geometry, params):
    errors = _goal_errors(node, goal_state, geometry, params)
    return FrenetLatticeCostComponents(
        goal_position=params.goal_position_weight * errors.trailer_position,
        goal_heading=params.goal_heading_weight * errors.trailer_heading,
        goal_articulation=(
            params.goal_articulation_weight * errors.articulation
        ),
        goal_steering=params.goal_steering_weight * errors.final_steering,
        goal_direction=(
            params.goal_direction_weight if errors.direction_mismatch else 0.0
        ),
    )


def _integrated_metric(metrics, increments, attribute):
    if not metrics or not increments:
        return 0.0
    values = [abs(float(getattr(item, attribute))) for item in metrics]
    if len(values) == len(increments) + 1:
        return sum(
            0.5 * (values[index] + values[index + 1]) * increments[index]
            for index in range(len(increments))
        )
    if len(values) == len(increments):
        return sum(value * distance for value, distance in zip(values, increments))
    # A valid rollout should use one of the two layouts.  Retaining this
    # deterministic fallback makes the lattice tolerant of diagnostic edges
    # that report only their endpoint metric.
    return values[-1] * sum(increments)


def _integrated_huber_metric(metrics, increments, attribute, threshold):
    """Integrate a quadratic-near-zero, linear-tail mixed-only penalty."""

    if not metrics or not increments:
        return 0.0

    def huber(value):
        magnitude = abs(float(value))
        if magnitude <= threshold:
            return magnitude * magnitude
        return 2.0 * threshold * magnitude - threshold * threshold

    values = [huber(getattr(item, attribute)) for item in metrics]
    if len(values) == len(increments) + 1:
        return sum(
            0.5 * (values[index] + values[index + 1]) * increments[index]
            for index in range(len(increments))
        )
    if len(values) == len(increments):
        return sum(value * distance for value, distance in zip(values, increments))
    return values[-1] * sum(increments)


def _integrated_deviation_metric(metrics, increments, attribute, threshold):
    if threshold is None:
        return _integrated_metric(metrics, increments, attribute)
    return _integrated_huber_metric(metrics, increments, attribute, threshold)


def _integrated_reference_steering_error(
    edge, reference, geometry, gain, maximum_steering
):
    from .reference import sample_reference_at_station

    metrics = tuple(edge.sample_metrics)
    increments = tuple(float(value) for value in edge.travel_increments)
    profile = tuple(float(value) for value in edge.steering_profile)
    if len(metrics) != len(increments) + 1 or len(profile) != len(increments):
        return 0.0
    total = 0.0
    for index, (steering, distance) in enumerate(zip(profile, increments)):
        station = 0.5 * (
            float(metrics[index].trailer_station)
            + float(metrics[index + 1].trailer_station)
        )
        sample = sample_reference_at_station(station, reference)
        desired = (
            _reference_front_steering(
                sample.curvature,
                edge.direction,
                geometry,
                gain,
                maximum_steering,
            )
            if sample.front_steering is None
            else max(
                -maximum_steering,
                min(maximum_steering, float(sample.front_steering)),
            )
        )
        total += abs(steering - desired) * distance
    return total


def _integrated_articulation_error(metrics, increments):
    values = tuple(
        abs(
            float(
                metric.articulation
                if metric.articulation_error is None
                else metric.articulation_error
            )
        )
        for metric in metrics
    )
    if not increments:
        return 0.0
    total = 0.0
    for index, distance in enumerate(increments):
        left = values[index]
        right = values[min(index + 1, len(values) - 1)]
        total += 0.5 * (left + right) * distance
    return total


def _reference_front_steering(
    curvature,
    direction,
    geometry,
    gain,
    maximum_steering,
    *,
    mode="wheelbase_scaled",
):
    scale = 1.0 if mode == "legacy_curvature" else geometry.truck_wheelbase
    desired = math.atan(
        float(direction) * scale * float(curvature) * float(gain)
    )
    return max(-maximum_steering, min(maximum_steering, desired))


def _diversity_prune(
    nodes,
    params,
    *,
    mixed_directions=False,
    goal_state=None,
    geometry=None,
    maximum_nodes_override=None,
):
    maximum_nodes = (
        params.maximum_nodes_per_layer
        if maximum_nodes_override is None
        else int(maximum_nodes_override)
    )
    if maximum_nodes <= 0:
        raise ValueError("maximum_nodes_override must be positive")
    heuristic_active = bool(
        mixed_directions
        and goal_state is not None
        and geometry is not None
        and params.mixed_goal_heuristic_weight > 0.0
    )
    if heuristic_active:
        ranking_key = lambda node: _mixed_node_sort_key(  # noqa: E731
            node, goal_state, geometry, params
        )
    else:
        ranking_key = _node_sort_key
    ordered = sorted(nodes, key=ranking_key)
    bins: dict[tuple[int, ...], list[FrenetLatticeNode]] = {}
    for node in ordered:
        key = (
            _bin(node.trailer_lateral_error, params.trailer_lateral_bin_width),
            _bin(node.trailer_heading_error, params.trailer_heading_bin_width),
            _bin(node.articulation, params.articulation_bin_width),
            _bin(node.incoming_steering, params.incoming_steering_bin_width),
            int(node.direction),
        )
        if mixed_directions:
            key += (
                _bin(node.reference_station, params.layer_distance),
                _bin(
                    node.distance_since_last_direction_switch,
                    params.minimum_direction_switch_distance,
                ),
            )
        bucket = bins.setdefault(key, [])
        if len(bucket) < params.nodes_per_bin:
            bucket.append(node)
    diverse = [
        (key, node)
        for key in sorted(bins)
        for node in bins[key]
    ]
    if len(diverse) <= maximum_nodes:
        return tuple(sorted((node for _, node in diverse), key=ranking_key))

    selected = []
    if heuristic_active and params.mixed_goal_reserve_fraction > 0.0:
        reserve_count = min(
            maximum_nodes,
            max(
                1,
                int(
                    math.ceil(
                        maximum_nodes
                        * params.mixed_goal_reserve_fraction
                    )
                ),
            ),
        )
        selected.extend(
            sorted(
                diverse,
                key=lambda item: (
                    _mixed_goal_to_go(item[1], goal_state, geometry, params),
                    ranking_key(item[1]),
                ),
            )[:reserve_count]
        )
    selected_ids = {id(item[1]) for item in selected}
    remaining = [item for item in diverse if id(item[1]) not in selected_ids]
    if remaining and len(selected) < maximum_nodes:
        first = min(remaining, key=lambda item: ranking_key(item[1]))
        selected.append(first)
        remaining.remove(first)
    while remaining and len(selected) < maximum_nodes:
        chosen = min(
            remaining,
            key=lambda item: (
                -min(
                    _bin_distance_squared(item[0], selected_item[0])
                    for selected_item in selected
                ),
                ranking_key(item[1]),
            ),
        )
        selected.append(chosen)
        remaining.remove(chosen)
    return tuple(sorted((node for _, node in selected), key=ranking_key))


def _delayed_pruning_node_limit(params, travel_after):
    """Return the diagnostic beam cap at one completed travel depth."""

    start = params.delayed_pruning_start_travel
    if start is None:
        return params.maximum_nodes_per_layer
    end = start + params.delayed_pruning_window_distance
    if start - 1.0e-12 <= travel_after < end - 1.0e-12:
        return params.delayed_pruning_temporary_pool
    return params.maximum_nodes_per_layer


def _bin(value, width):
    return math.floor(float(value) / float(width))


def _bin_distance_squared(left, right):
    return sum((a - b) ** 2 for a, b in zip(left, right))


def _node_sort_key(node):
    return (node.accumulated_cost, *_node_tie_break(node))


def _mixed_goal_to_go(node, goal_state, geometry, params):
    reached_x2, reached_y2 = trailer_rear_axle_position(node.state, geometry)
    goal_x2, goal_y2 = trailer_rear_axle_position(goal_state, geometry)
    trailer_distance = math.hypot(reached_x2 - goal_x2, reached_y2 - goal_y2)
    trailer_yaw_error = abs(wrap_to_pi(node.state.psi2 - goal_state.psi2))
    truck_yaw_error = abs(wrap_to_pi(node.state.psi1 - goal_state.psi1))
    return (
        params.goal_position_weight * trailer_distance
        + params.goal_heading_weight
        * (trailer_yaw_error + truck_yaw_error)
    )


def _mixed_node_sort_key(node, goal_state, geometry, params):
    goal_to_go = _mixed_goal_to_go(node, goal_state, geometry, params)
    return (
        node.accumulated_cost
        + params.mixed_goal_heuristic_weight * goal_to_go,
        goal_to_go,
        *_node_tie_break(node),
    )


def _node_tie_break(node):
    return (
        -node.reference_station,
        abs(node.trailer_lateral_error),
        abs(node.trailer_heading_error),
        abs(node.articulation),
        abs(node.incoming_steering),
        node.trailer_lateral_error,
        node.trailer_heading_error,
        node.articulation,
        node.incoming_steering,
        node.direction,
        node.distance_since_last_direction_switch,
        node.parent_index if node.parent_index is not None else -1,
    )


def _terminal_cost(node, target_station, params, reference):
    from .reference import sample_reference_at_station

    sample = sample_reference_at_station(node.reference_station, reference)
    articulation_error = (
        node.articulation
        if sample.articulation is None
        else wrap_to_pi(node.articulation - sample.articulation)
    )
    steering_error = (
        node.incoming_steering
        if sample.front_steering is None
        else node.incoming_steering - sample.front_steering
    )
    return FrenetLatticeCostComponents(
        progress=params.terminal_progress_weight
        * max(0.0, target_station - node.reference_station),
        truck_lateral=params.terminal_truck_lateral_weight
        * abs(node.truck_lateral_error),
        trailer_lateral=params.terminal_trailer_lateral_weight
        * abs(node.trailer_lateral_error),
        truck_heading=params.terminal_truck_heading_weight
        * abs(node.truck_heading_error),
        trailer_heading=params.terminal_trailer_heading_weight
        * abs(node.trailer_heading_error),
        articulation=params.terminal_articulation_weight
        * abs(articulation_error),
        final_steering=params.terminal_steering_weight
        * abs(steering_error),
    )


def _terminal_viability_costs(
    nodes,
    geometry,
    reference,
    params,
    collision_checker,
    projection_cache,
    profiler,
    rollout_transition,
):
    """Probe a bounded, collision-checked continuation beyond each leaf."""

    costs: dict[int, FrenetLatticeCostComponents] = {}
    node_diagnostics: list[FrenetTerminalNodeViability] = []
    attempted_total = 0
    feasible_total = 0
    for node_index, node in enumerate(nodes):
        remaining_reference = max(
            0.0, float(reference.station[-1]) - node.reference_station
        )
        distance = min(
            params.terminal_continuation_distance, remaining_reference
        )
        targets = (
            _terminal_viability_targets(node, reference, geometry, params)
            if distance >= params.minimum_station_progress
            else ()
        )
        feasible = 0
        best_minimum_clearance: float | None = None
        best_minimum_truck_clearance: float | None = None
        best_minimum_trailer_clearance: float | None = None
        for steering in targets:
            edge = rollout_transition(
                node.state,
                node.incoming_steering,
                steering,
                distance,
                geometry,
                reference,
                propagation_resolution=params.propagation_resolution,
                maximum_steering=params.maximum_steering,
                maximum_steering_change_per_metre=(
                    params.maximum_steering_change_per_metre
                ),
                maximum_articulation=params.maximum_articulation,
                collision_checker=collision_checker,
                maximum_station_regression=(
                    params.maximum_station_regression
                    if getattr(node, "direction", reference.direction)
                    == reference.direction
                    else None
                ),
                minimum_station_progress=(
                    params.minimum_station_progress
                    if getattr(node, "direction", reference.direction)
                    == reference.direction
                    else None
                ),
                search_envelope=params.search_envelope,
                projection_cache=projection_cache,
                projection_window_segments=params.projection_window_segments,
                use_local_projection=params.use_local_projection,
                profiler=profiler,
                direction=getattr(node, "direction", reference.direction),
                allow_reference_direction_mismatch=(
                    getattr(node, "direction", reference.direction)
                    != reference.direction
                ),
            )
            feasible += int(edge.valid)
            if edge.valid and collision_checker is not None:
                rollout_clearances = tuple(
                    collision_checker.state_body_occupancy_clearances(
                        state, geometry
                    )
                    for state in edge.states
                )
                probe_truck = min(value.truck for value in rollout_clearances)
                probe_trailer = min(
                    value.trailer for value in rollout_clearances
                )
                probe_clearance = min(probe_truck, probe_trailer)
                if (
                    best_minimum_clearance is None
                    or probe_clearance > best_minimum_clearance
                ):
                    best_minimum_clearance = probe_clearance
                    best_minimum_truck_clearance = probe_truck
                    best_minimum_trailer_clearance = probe_trailer
        attempted = len(targets)
        attempted_total += attempted
        feasible_total += feasible
        deficit = attempted - feasible
        costs[id(node)] = FrenetLatticeCostComponents(
            terminal_successor_deficit=(
                params.terminal_successor_deficit_weight * deficit
            ),
            terminal_clearance=(
                params.terminal_clearance_weight
                * max(
                    0.0,
                    params.terminal_clearance_target
                    - (
                        best_minimum_clearance
                        if best_minimum_clearance is not None
                        else 0.0
                    ),
                )
                if collision_checker is not None and attempted
                else 0.0
            ),
        )
        node_diagnostics.append(
            FrenetTerminalNodeViability(
                node_index=node_index,
                attempted_count=attempted,
                feasible_count=feasible,
                best_minimum_clearance_m=best_minimum_clearance,
                best_minimum_truck_clearance_m=(
                    best_minimum_truck_clearance
                ),
                best_minimum_trailer_clearance_m=(
                    best_minimum_trailer_clearance
                ),
            )
        )
    return costs, FrenetTerminalViabilityDiagnostics(
        continuation_distance=params.terminal_continuation_distance,
        attempted_count=attempted_total,
        feasible_count=feasible_total,
        nodes=tuple(node_diagnostics),
    )


def _terminal_viability_targets(node, reference, geometry, params):
    """Select at most the configured number of ordinary steering actions."""

    candidates = _steering_targets(node, reference, geometry, params)
    from .reference import sample_reference_at_station

    sample = sample_reference_at_station(node.reference_station, reference)
    reference_steering = _reference_front_steering(
        sample.curvature,
        node.direction,
        geometry,
        params.adaptive_curvature_gain,
        params.maximum_steering,
    )
    ranked = sorted(
        candidates,
        key=lambda value: (
            min(
                abs(value - node.incoming_steering),
                abs(value - reference_steering),
            ),
            abs(value - node.incoming_steering),
            abs(value),
            value,
        ),
    )
    count = min(params.terminal_continuation_sample_count, len(ranked))
    return tuple(sorted(ranked[:count]))


def _trace_path(selected):
    nodes = []
    cursor = selected
    while cursor is not None:
        nodes.append(cursor)
        cursor = cursor.parent
    nodes.reverse()
    edges = tuple(
        node.incoming_edge for node in nodes[1:] if node.incoming_edge is not None
    )
    return tuple(nodes), edges


def _reconstruct_path(nodes, edges):
    states = [nodes[0].state]
    steering: list[float] = []
    increments: list[float] = []
    for edge in edges:
        edge_states = list(edge.states)
        if edge_states and edge_states[0] == states[-1]:
            edge_states = edge_states[1:]
        edge_increments = list(float(value) for value in edge.travel_increments)
        if len(edge_states) != len(edge_increments):
            raise RuntimeError(
                "validated edge state/increment counts cannot reconstruct a path"
            )
        profile = tuple(edge.steering_profile)
        for interval_index, (state, distance) in enumerate(
            zip(edge_states, edge_increments)
        ):
            if state == states[-1]:
                raise RuntimeError("duplicate state inside validated edge")
            if distance <= 0.0:
                raise RuntimeError("validated edge returned nonpositive travel")
            states.append(state)
            steering.append(
                float(
                    profile[interval_index]
                )
                if len(profile) == len(edge_increments)
                else float(edge.steering)
            )
            increments.append(distance)
    return tuple(states), tuple(steering), tuple(increments)


def _package_diagnostics(layers, rejection_counts, branch_records=()):
    return FrenetLatticeDiagnostics(
        layers=tuple(layers),
        generated_count=sum(layer.generated_count for layer in layers),
        rejected_count=sum(layer.rejected_count for layer in layers),
        pruned_count=sum(layer.pruned_count for layer in layers),
        retained_count=sum(layer.retained_count for layer in layers),
        rejection_reasons=tuple(sorted(rejection_counts.items())),
        furthest_layer=max(
            (layer.layer_index for layer in layers if layer.retained_count), default=0
        ),
        lateral_separation_by_layer=tuple(
            layer.lateral_separation for layer in layers
        ),
        hard_rejected_count=sum(layer.hard_rejected_count for layer in layers),
        search_envelope_pruned_count=sum(
            layer.search_envelope_pruned_count for layer in layers
        ),
        beam_pruned_count=sum(layer.beam_pruned_count for layer in layers),
        branch_records=tuple(branch_records),
    )


def _lateral_separation(nodes):
    if len(nodes) < 2:
        return 0.0
    values = [node.trailer_lateral_error for node in nodes]
    return max(values) - min(values)


def _failure_result(reason, root, diagnostics, started, mode, profiler=None):
    return FrenetLatticeResult(
        FrenetLatticeStatus.FAILED,
        (),
        (),
        (),
        (root,),
        (),
        math.inf,
        FrenetLatticeCostComponents(),
        FrenetLatticeCostComponents(),
        diagnostics,
        reason,
        time.perf_counter() - started,
        mode,
        False,
        (profiler or FrenetProfiler(False)).summary(),
    )


def _require_finite_number(name, value, *, positive=False, nonnegative=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and value < 0.0:
        raise ValueError(f"{name} must be nonnegative")


# Readable aliases for callers that describe the operation as construction or
# expansion rather than planning.
build_forward_frenet_lattice = plan_forward_frenet_lattice
expand_control_space_lattice = plan_forward_frenet_lattice


__all__ = [
    "FrenetBranchDiagnostic",
    "FrenetLatticeCostComponents",
    "FrenetLatticeDiagnostics",
    "FrenetLatticeLayerDiagnostics",
    "FrenetLatticeNode",
    "FrenetLatticeParameters",
    "FrenetLatticeResult",
    "FrenetLatticeStatus",
    "FrenetTerminalNodeViability",
    "FrenetTerminalViabilityDiagnostics",
    "build_forward_frenet_lattice",
    "expand_control_space_lattice",
    "plan_forward_frenet_lattice",
    "plan_mixed_frenet_lattice",
    "plan_reverse_frenet_lattice",
]
