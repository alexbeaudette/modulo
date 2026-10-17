"""Immutable types for offline full-mission local repair."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..articulated_state_space import ArticulatedPlanResult, ArticulatedRejoinGoal
from ..common import PlannerState
from ..common.baseline_authority import HARD_ARTICULATION_LIMIT_RAD
from ..common.parking_goal import ParkingGoalEvaluation, ParkingGoalRegion


FRENET_RECOVERY_FAILURE_CATEGORIES = (
    "collision",
    "articulation",
    "heading_envelope",
    "steering",
    "candidate_exhaustion",
    "other",
)


@dataclass(frozen=True)
class MissionTrajectory:
    states: tuple[PlannerState, ...]
    steering: tuple[float, ...]
    travel_increments: tuple[float, ...]
    directions: tuple[int, ...]
    initial_steering: float = 0.0
    stationary_steering_durations: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        count = len(self.steering)
        if len(self.states) != count + 1:
            raise ValueError("mission states must equal control count plus one")
        if len(self.travel_increments) != count or len(self.directions) != count:
            raise ValueError("mission interval arrays must have equal lengths")
        if not self.stationary_steering_durations:
            object.__setattr__(
                self, "stationary_steering_durations", (0.0,) * count
            )
        if len(self.stationary_steering_durations) != count:
            raise ValueError("stationary duration count must match controls")
        if any(
            not math.isfinite(value) or value < 0.0
            for value in self.stationary_steering_durations
        ):
            raise ValueError("stationary durations must be finite and nonnegative")


def build_mission_trajectory(
    stage,
    states,
    steering,
    travel_increments,
    directions,
    initial_steering=0.0,
    stationary_steering_durations=(),
) -> MissionTrajectory:
    """Construct a mission while identifying the exact malformed boundary."""

    states = tuple(states)
    steering = tuple(steering)
    travel_increments = tuple(travel_increments)
    directions = tuple(directions)
    expected_states = len(steering) + 1
    if len(states) != expected_states:
        raise ValueError(
            f"{stage} — {len(states)} states / {len(steering)} controls; "
            f"expected {expected_states} states"
        )
    if len(travel_increments) != len(steering):
        raise ValueError(
            f"{stage} — {len(steering)} controls / "
            f"{len(travel_increments)} travel increments; expected equal counts"
        )
    if len(directions) != len(steering):
        raise ValueError(
            f"{stage} — {len(steering)} controls / {len(directions)} directions; "
            "expected equal counts"
        )
    # MissionTrajectory retains the authoritative invariant assertion.  The
    # checks above add boundary context; they do not normalize or slice data.
    return MissionTrajectory(
        states,
        steering,
        travel_increments,
        directions,
        float(initial_steering),
        tuple(stationary_steering_durations),
    )


@dataclass(frozen=True)
class MissionConflict:
    interval_index: int
    mission_station: float
    reason: str
    category: str
    state: PlannerState
    steering: float | None


@dataclass(frozen=True)
class MissionValidationResult:
    valid: bool
    states: tuple[PlannerState, ...]
    conflict: MissionConflict | None
    total_travel: float
    maximum_steering: float
    maximum_articulation: float
    minimum_clearance: float | None
    replay_disagreement: float
    direction_switches: int


@dataclass(frozen=True)
class FinalGoalErrors:
    truck_position: float
    trailer_position: float
    truck_yaw: float
    trailer_yaw: float
    articulation: float
    direction: int
    requested_direction: int
    steering: float
    requested_steering: float


@dataclass(frozen=True)
class RepairStartCandidate:
    candidate_id: int
    offset_before_problem: float
    nominal_index: int
    nominal_station: float
    state: PlannerState
    steering: float
    direction: int
    minimum_clearance: float | None = None


@dataclass(frozen=True)
class FrenetRecoverySolveDiagnostic:
    """Compact outcome of one complete lazy-recovery Frenet solve."""

    failure_category: str
    failure_reason: str
    stages_reached: int
    distance_reached: float


@dataclass(frozen=True)
class FrenetRecoveryViabilityResult:
    viable: bool
    bypassed: bool = False
    diagnostic: FrenetRecoverySolveDiagnostic | None = None


@dataclass(frozen=True)
class RepairGoalCandidate:
    candidate_id: int
    kind: str
    nominal_index: int | None
    nominal_station: float | None
    goal: ArticulatedRejoinGoal | ParkingGoalRegion
    suffix_valid: bool = False
    suffix_reason: str = "not_checked"
    suffix_minimum_clearance: float | None = None
    suffix: MissionTrajectory | None = None
    recovery_solve_diagnostic: FrenetRecoverySolveDiagnostic | None = None

    def __post_init__(self) -> None:
        if self.kind not in (
            "nominal_rejoin",
            "reverse_suffix_rejoin",
            "directional_suffix_rejoin",
            "final_goal",
        ):
            raise ValueError(
                "repair goal kind must be nominal_rejoin, reverse_suffix_rejoin, "
                "directional_suffix_rejoin, or final_goal"
            )


@dataclass(frozen=True)
class RepairCandidateAttempt:
    a_candidate_id: int
    b_candidate_id: int
    a_nominal_index: int
    a_nominal_station: float
    b_kind: str
    offset_after_failure: float | None
    nominal_index: int | None
    nominal_station: float | None
    goal_state: PlannerState
    search_result: ArticulatedPlanResult
    mission_validation: MissionValidationResult | None
    final_goal_errors: FinalGoalErrors | ParkingGoalEvaluation | None
    accepted: bool
    rejection_reason: str
    actual_terminal_state: PlannerState | None = None
    actual_terminal_steering: float | None = None
    executed_suffix: MissionTrajectory | None = None
    termination_kind: str = "direct_goal"
    root_initial_cost: float = 0.0
    accepted_recovery_station: float | None = None
    route_progress_undone: float = 0.0
    complete_mission_distance: float | None = None
    state_space_distance: float = 0.0
    direction_switch_count: int = 0


@dataclass(frozen=True)
class FrenetRecoveryFailureSummary:
    category: str
    count: int = 0
    runtime_seconds: float = 0.0
    total_distance_reached: float = 0.0
    maximum_distance_reached: float = 0.0
    total_stages_reached: int = 0
    maximum_stages_reached: int = 0
    early_failure_count: int = 0


@dataclass(frozen=True)
class FrenetRecoveryStatistics:
    candidates_considered: int = 0
    gate_rejected: int = 0
    solves: int = 0
    successes: int = 0
    cache_hits: int = 0
    runtime_seconds: float = 0.0
    gate_runtime_seconds: float = 0.0
    solve_runtime_seconds: float = 0.0
    scheduler_candidates_received: int = 0
    scheduler_suppressions: int = 0
    candidate_quality_improvements: int = 0
    solves_by_station_bucket: tuple[tuple[float, int], ...] = ()
    failure_summaries: tuple[FrenetRecoveryFailureSummary, ...] = ()
    failure_reasons: tuple[tuple[str, int], ...] = ()
    viability_checks: int = 0
    viability_rejects: int = 0
    viability_bypasses: int = 0
    viability_runtime_seconds: float = 0.0
    viability_failure_summaries: tuple[FrenetRecoveryFailureSummary, ...] = ()
    viability_failure_reasons: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class RepairSection:
    a_candidate_id: int
    b_candidate_id: int
    a_nominal_index: int
    b_nominal_index: int | None
    b_kind: str
    local_trajectory: MissionTrajectory


@dataclass(frozen=True)
class FullMissionRepairParameters:
    # A is one actual selected-path ancestor, not an A-search sweep.
    a_backoff: float = 10.0
    # B probes are cheap Frenet-suffix checks only.
    b_offsets: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0)
    suffix_minimum_clearance_reserve: float = 0.20
    # Generic A selection.  Candidates are taken only from the already
    # validated directional Frenet prefix and the latest qualifying state is
    # selected; no preference for an earlier handoff is encoded here.
    a_minimum_manoeuvring_reserve: float = 8.0
    a_candidate_spacing: float = 1.0
    a_candidate_count: int = 5
    a_maximum_steering: float = math.radians(20.0)
    a_maximum_articulation: float = math.radians(20.0)
    a_minimum_clearance_reserve: float = 0.20
    directional_b_candidate_spacing: float = 4.0
    # Generic feasibility-gap expansion.  These move the repair handoffs into
    # their independently validated Frenet regions; they are not search or
    # controller tuning parameters.
    repair_upstream_margin: float = 2.5
    repair_downstream_margin: float = 2.5
    forward_turn_reserve: float = 8.0
    reverse_turn_reserve: float = 4.0
    reverse_candidate_spacing: float = 4.0
    turn_heading_tolerance: float = math.radians(8.0)
    maximum_steering: float = math.radians(30.0)
    steering_limit_comparison_tolerance: float = 1.0e-6
    maximum_steering_change_per_metre: float = 0.35
    stationary_steering_rate: float = math.radians(20.0)
    maximum_articulation: float = HARD_ARTICULATION_LIMIT_RAD
    minimum_direction_switch_distance: float = 0.5
    dense_replay_resolution: float = 0.15
    replay_tolerance: float = 1.0e-9
    recovery_maximum_route_distance: float = 3.0
    recovery_maximum_heading_error: float = math.radians(35.0)
    recovery_articulation_reserve: float = math.radians(8.0)
    recovery_steering_reserve: float = math.radians(5.0)
    recovery_station_bucket: float = 1.0
    # None derives one normalized improvement step from the physical-search
    # discretization.  A finite positive override is useful for controlled
    # scheduler experiments without changing the recovery feasibility gate.
    recovery_scheduler_minimum_quality_improvement: float | None = None
    # Disabled by default. A positive distance runs a bounded structural
    # prefix-extinction screen before a complete lazy-recovery suffix solve.
    recovery_viability_distance: float | None = None

    def __post_init__(self) -> None:
        positive = (
            self.a_backoff,
            self.a_minimum_manoeuvring_reserve,
            self.a_candidate_spacing,
            self.a_maximum_steering,
            self.a_maximum_articulation,
            self.directional_b_candidate_spacing,
            self.forward_turn_reserve,
            self.reverse_turn_reserve,
            self.reverse_candidate_spacing,
            self.turn_heading_tolerance,
            self.maximum_steering,
            self.maximum_steering_change_per_metre,
            self.stationary_steering_rate,
            self.maximum_articulation,
            self.minimum_direction_switch_distance,
            self.dense_replay_resolution,
            self.replay_tolerance,
            self.recovery_maximum_route_distance,
            self.recovery_maximum_heading_error,
            self.recovery_station_bucket,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("repair parameters must be finite and positive")
        if (
            isinstance(self.a_candidate_count, bool)
            or not isinstance(self.a_candidate_count, int)
            or self.a_candidate_count < 2
        ):
            raise ValueError("a_candidate_count must be an integer of at least two")
        if (
            not math.isfinite(self.a_minimum_clearance_reserve)
            or self.a_minimum_clearance_reserve < 0.0
        ):
            raise ValueError("A clearance reserve must be finite and nonnegative")
        if (
            not math.isfinite(self.steering_limit_comparison_tolerance)
            or self.steering_limit_comparison_tolerance < 0.0
        ):
            raise ValueError(
                "steering comparison tolerance must be finite and nonnegative"
            )
        if (
            not math.isfinite(self.suffix_minimum_clearance_reserve)
            or self.suffix_minimum_clearance_reserve < 0.0
        ):
            raise ValueError("suffix clearance reserve must be finite and nonnegative")
        for label, value in (
            ("repair upstream margin", self.repair_upstream_margin),
            ("repair downstream margin", self.repair_downstream_margin),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{label} must be finite and nonnegative")
        if (
            self.recovery_scheduler_minimum_quality_improvement is not None
            and (
                not math.isfinite(
                    self.recovery_scheduler_minimum_quality_improvement
                )
                or self.recovery_scheduler_minimum_quality_improvement <= 0.0
            )
        ):
            raise ValueError(
                "recovery scheduler quality improvement must be finite and positive"
            )
        if (
            self.recovery_viability_distance is not None
            and (
                not math.isfinite(self.recovery_viability_distance)
                or self.recovery_viability_distance <= 0.0
            )
        ):
            raise ValueError(
                "recovery viability distance must be finite and positive"
            )
        if self.recovery_articulation_reserve >= self.maximum_articulation:
            raise ValueError("recovery articulation reserve must be below the hard limit")
        if self.recovery_steering_reserve >= self.maximum_steering:
            raise ValueError("recovery steering reserve must be below the hard limit")
        for label, value in (
            ("recovery articulation reserve", self.recovery_articulation_reserve),
            ("recovery steering reserve", self.recovery_steering_reserve),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{label} must be finite and nonnegative")
        for label, offsets in (("B", self.b_offsets),):
            if not offsets or any(
                not math.isfinite(value) or value <= 0.0 for value in offsets
            ):
                raise ValueError(f"{label} offsets must be finite and positive")
            if len(set(offsets)) != len(offsets):
                raise ValueError(f"{label} offsets must be unique")
            if tuple(sorted(offsets)) != offsets:
                raise ValueError(f"{label} offsets must be increasing")

    @property
    def a_lead_distance(self) -> float:
        """Compatibility name for the configured upstream reserve."""
        return self.a_backoff


@dataclass(frozen=True)
class FullMissionRepairPreparation:
    """Fast, immutable A/B contract prepared before local search construction."""

    nominal: MissionTrajectory
    nominal_validation: MissionValidationResult
    nominal_goal_errors: FinalGoalErrors | ParkingGoalEvaluation | None
    nominal_accepted: bool
    nominal_rejection_reason: str
    loss_index: int | None
    loss_station: float | None
    loss_reason: str
    selected_a: RepairStartCandidate | None
    checked_b: tuple[RepairGoalCandidate, ...]
    selected_b: RepairGoalCandidate | None
    final_goal: ArticulatedRejoinGoal | ParkingGoalRegion
    fallback_to_final_goal: bool
    runtime_seconds: float
    turn_entry_station: float | None = None
    turn_exit_station: float | None = None
    complete_frenet_attempted: bool = True
    complete_frenet_success: bool = False
    complete_frenet_reason: str = ""
    start_feasibility_frontier: RepairStartCandidate | None = None
    goal_feasibility_frontier: RepairGoalCandidate | None = None
    raw_gap_length: float | None = None
    selected_a_upstream_margin: float = 0.0
    selected_b_downstream_margin: float = 0.0
    expanded_gap_length: float | None = None
    prefix_length: float = 0.0
    suffix_length: float = 0.0
    recovery_route: tuple[object, ...] = ()
    preflight_frenet_solves: int = 1
    a_candidates: tuple[RepairStartCandidate, ...] = ()
    validated_prefixes: tuple[MissionTrajectory, ...] = ()


@dataclass(frozen=True)
class FullMissionRepairResult:
    nominal: MissionTrajectory
    nominal_validation: MissionValidationResult
    nominal_goal_errors: FinalGoalErrors | ParkingGoalEvaluation | None
    nominal_accepted: bool
    nominal_rejection_reason: str
    problem_station: float | None
    a_candidates: tuple[RepairStartCandidate, ...]
    b_candidates: tuple[RepairGoalCandidate, ...]
    attempts: tuple[RepairCandidateAttempt, ...]
    selected_attempt_index: int | None
    repair_sections: tuple[RepairSection, ...]
    repaired: MissionTrajectory | None
    repaired_validation: MissionValidationResult | None
    final_goal_errors: FinalGoalErrors | ParkingGoalEvaluation | None
    runtime_seconds: float
    blocker: str
    recovery_statistics: FrenetRecoveryStatistics = FrenetRecoveryStatistics()

    @property
    def selected_trajectory(self) -> MissionTrajectory | None:
        if self.nominal_accepted:
            return self.nominal
        return self.repaired

    @property
    def a_index(self) -> int | None:
        if self.selected_attempt_index is not None:
            return self.attempts[self.selected_attempt_index].a_nominal_index
        return self.a_candidates[0].nominal_index if self.a_candidates else None

    @property
    def a_station(self) -> float | None:
        if self.selected_attempt_index is not None:
            return self.attempts[self.selected_attempt_index].a_nominal_station
        return self.a_candidates[0].nominal_station if self.a_candidates else None


__all__ = [
    "build_mission_trajectory",
    "FinalGoalErrors",
    "FRENET_RECOVERY_FAILURE_CATEGORIES",
    "FrenetRecoveryFailureSummary",
    "FrenetRecoverySolveDiagnostic",
    "FrenetRecoveryStatistics",
    "FrenetRecoveryViabilityResult",
    "FullMissionRepairParameters",
    "FullMissionRepairPreparation",
    "FullMissionRepairResult",
    "MissionConflict",
    "MissionTrajectory",
    "MissionValidationResult",
    "RepairCandidateAttempt",
    "RepairGoalCandidate",
    "RepairSection",
    "RepairStartCandidate",
]
