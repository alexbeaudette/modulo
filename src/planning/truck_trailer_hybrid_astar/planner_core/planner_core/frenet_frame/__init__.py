"""Frenet candidate-planner prototype."""

from .candidate import FrenetCandidate
from .candidate_generator import generate_candidate_set
from .control_space_lattice import (
    FrenetBranchDiagnostic,
    FrenetLatticeCostComponents,
    FrenetLatticeDiagnostics,
    FrenetLatticeLayerDiagnostics,
    FrenetLatticeNode,
    FrenetLatticeParameters,
    FrenetLatticeResult,
    FrenetLatticeStatus,
    FrenetTerminalNodeViability,
    FrenetTerminalViabilityDiagnostics,
    build_forward_frenet_lattice,
    expand_control_space_lattice,
    plan_forward_frenet_lattice,
    plan_mixed_frenet_lattice,
    plan_reverse_frenet_lattice,
)
from .coordinate_transform import (
    cartesian_to_frenet,
    compute_arc_length,
    frenet_to_cartesian,
    get_reference_heading,
    project_point_to_reference,
    reference_arrays,
)
from .costs import (
    calculate_candidate_cost,
    check_candidate_circle_collision,
    select_best_candidate,
)
from .edge_rollout import (
    FrenetSampleMetrics,
    ValidatedEdgeResult,
    rollout_forward_edge,
    rollout_forward_transition_edge,
    rollout_edge,
    rollout_transition_edge,
)
from .body_sweep import BodySweepDiagnostics, calculate_body_sweep_diagnostics
from .convergence import (
    PropagationResolutionResult,
    compare_propagation_resolutions,
)
from .local_projection import (
    FrenetProjectionCache,
    LocalProjectionResult,
    project_point_to_reference_local,
)
from .mission_guide import (
    ForwardArticulatedManeuver,
    ArticulatedManeuver,
    ForwardArticulatedState,
    ManeuverBoundaryClassification,
    ManeuverProjection,
    MissionGuideWindow,
)
from .profiling import FrenetProfiler, FrenetProfileSummary, median_profile
from .search_envelope import FrenetSearchEnvelope
from .soft_corridor import (
    SoftCorridorCosts,
    SoftCorridorSample,
    SoftRoadCorridor,
)
from .planner import FrenetParameters, FrenetPlanner
from .polynomials import generate_quintic_lateral_path

__all__ = [
    "FrenetCandidate",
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
    "FrenetParameters",
    "FrenetPlanner",
    "FrenetSampleMetrics",
    "FrenetSearchEnvelope",
    "FrenetProjectionCache",
    "LocalProjectionResult",
    "ForwardArticulatedManeuver",
    "ArticulatedManeuver",
    "ForwardArticulatedState",
    "ManeuverBoundaryClassification",
    "ManeuverProjection",
    "MissionGuideWindow",
    "FrenetProfiler",
    "FrenetProfileSummary",
    "SoftCorridorCosts",
    "SoftCorridorSample",
    "SoftRoadCorridor",
    "BodySweepDiagnostics",
    "PropagationResolutionResult",
    "ValidatedEdgeResult",
    "build_forward_frenet_lattice",
    "calculate_candidate_cost",
    "cartesian_to_frenet",
    "check_candidate_circle_collision",
    "compute_arc_length",
    "frenet_to_cartesian",
    "expand_control_space_lattice",
    "generate_candidate_set",
    "generate_quintic_lateral_path",
    "get_reference_heading",
    "project_point_to_reference",
    "plan_forward_frenet_lattice",
    "plan_mixed_frenet_lattice",
    "plan_reverse_frenet_lattice",
    "reference_arrays",
    "select_best_candidate",
    "rollout_forward_edge",
    "rollout_forward_transition_edge",
    "rollout_edge",
    "rollout_transition_edge",
    "project_point_to_reference_local",
    "calculate_body_sweep_diagnostics",
    "compare_propagation_resolutions",
    "median_profile",
]
