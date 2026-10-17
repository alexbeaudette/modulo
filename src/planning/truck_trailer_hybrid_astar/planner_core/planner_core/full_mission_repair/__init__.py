"""Offline initial-planning local repair for complete missions."""

from .pipeline import (
    execute_prepared_repair,
    prepare_full_mission_repair,
    repair_full_mission,
)
from .types import (
    FinalGoalErrors,
    FrenetRecoveryFailureSummary,
    FrenetRecoverySolveDiagnostic,
    FrenetRecoveryStatistics,
    FrenetRecoveryViabilityResult,
    FullMissionRepairParameters,
    FullMissionRepairPreparation,
    FullMissionRepairResult,
    MissionConflict,
    MissionTrajectory,
    MissionValidationResult,
    RepairCandidateAttempt,
    RepairGoalCandidate,
    RepairSection,
    RepairStartCandidate,
)
from .validation import final_goal_errors, validate_control_mission
from .cusp import (
    CuspProposal,
    CuspState,
    generate_one_cusp_rs_proposals,
    splice_one_cusp_segments,
)
from .recovery_scheduler import (
    FrenetRecoveryScheduler,
    RecoveryCandidateFeatures,
    RecoverySchedulingDecision,
)
from .bidirectional import (
    generate_upstream_a_candidates,
    reseed_reverse_frenet_suffix,
    select_conservative_latest_a,
)
from .directional import (
    DirectionalRecoveryProjection,
    directionalize_route,
    gate_actual_frenet_recovery,
    project_actual_state_to_route,
    reseed_directional_frenet_suffix,
    screen_actual_state_frenet_recovery,
    select_directional_frenet_boundaries,
    solve_actual_state_frenet_recovery,
)

__all__ = [
    "CuspProposal",
    "CuspState",
    "FinalGoalErrors",
    "DirectionalRecoveryProjection",
    "FrenetRecoveryFailureSummary",
    "FrenetRecoverySolveDiagnostic",
    "FrenetRecoveryStatistics",
    "FrenetRecoveryViabilityResult",
    "FrenetRecoveryScheduler",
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
    "RecoveryCandidateFeatures",
    "RecoverySchedulingDecision",
    "final_goal_errors",
    "execute_prepared_repair",
    "generate_upstream_a_candidates",
    "generate_one_cusp_rs_proposals",
    "gate_actual_frenet_recovery",
    "prepare_full_mission_repair",
    "repair_full_mission",
    "project_actual_state_to_route",
    "reseed_reverse_frenet_suffix",
    "reseed_directional_frenet_suffix",
    "screen_actual_state_frenet_recovery",
    "splice_one_cusp_segments",
    "select_conservative_latest_a",
    "select_directional_frenet_boundaries",
    "solve_actual_state_frenet_recovery",
    "directionalize_route",
    "validate_control_mission",
]
