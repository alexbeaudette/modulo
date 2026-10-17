"""Explicit constraint/validation contract of the native backend."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PlannerCapabilityProfile:
    name: str
    schema: str
    enforced: tuple[str, ...]
    not_enforced_or_evaluated: tuple[str, ...]
    qualified_claims: tuple[str, ...]
    dominance: str


CPP_HYBRID_ASTAR_V1_CAPABILITIES = PlannerCapabilityProfile(
    name="cpp_hybrid_astar_v1",
    schema="truck_trailer_planner_capabilities/v1",
    enforced=("steering_angle", "articulation", "collision", "directed_parking_region", "independent_final_replay"),
    not_enforced_or_evaluated=("steering_rate", "minimum_direction_switch_distance"),
    qualified_claims=("terminal_stop_intent_only", "geometric_path_requires_controller_timing"),
    dominance="pose_plus_arrival_direction; steering excluded",
)


__all__ = ["CPP_HYBRID_ASTAR_V1_CAPABILITIES", "PlannerCapabilityProfile"]
