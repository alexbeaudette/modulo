"""Configuration for the repository-integrated C++ Hybrid A* V1 backend."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


def _positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class PropagationConfig:
    resolution_m: float = 0.15
    fixed_edge_length_m: float = 1.0
    adaptive: bool = True
    far_distance_m: float = 20.0
    near_distance_m: float = 10.0
    far_edge_length_m: float = 2.0
    middle_edge_length_m: float = 1.0
    near_edge_length_m: float = 0.5
    clearance_shorten_threshold_m: float = 3.0
    articulation_shorten_threshold_rad: float = math.radians(30.0)

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name != "adaptive":
                _positive(name, value)


@dataclass(frozen=True)
class PrimitiveConfig:
    action_set: str = "alex_seven"
    steering_angles_rad: tuple[float, ...] | None = None
    enable_forward: bool = True
    enable_reverse: bool = True
    near_goal_refinement_enabled: bool = True
    near_goal_refinement_distance_m: float = 20.0
    near_goal_turning_steps: int = 6

    def __post_init__(self) -> None:
        if self.action_set not in {
            "alex_seven", "alex_thirteen", "repository_dense", "custom"
        }:
            raise ValueError("unsupported steering action set")
        values = self.resolved_steering_angles(math.radians(30.0))
        if not values or not all(math.isfinite(value) for value in values):
            raise ValueError("steering action set must be non-empty and finite")
        if not (self.enable_forward or self.enable_reverse):
            raise ValueError("at least one motion direction must be enabled")
        _positive("near_goal_refinement_distance_m", self.near_goal_refinement_distance_m)
        if self.near_goal_turning_steps < 1:
            raise ValueError("near_goal_turning_steps must be positive")

    def resolved_steering_angles(self, maximum: float) -> tuple[float, ...]:
        if self.action_set == "alex_seven":
            return tuple(maximum * v for v in (-1.0, -2/3, -1/3, 0.0, 1/3, 2/3, 1.0))
        if self.action_set == "alex_thirteen":
            return tuple(maximum * i / 6.0 for i in range(-6, 7))
        if self.action_set == "repository_dense":
            return tuple(maximum * v for v in (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0))
        return tuple(self.steering_angles_rad or ())


@dataclass(frozen=True)
class DiscretizationConfig:
    xy_resolution_m: float = 0.5
    tractor_yaw_bins: int = 72
    trailer_yaw_bins: int = 72
    direction_aware_dominance: bool = True

    def __post_init__(self) -> None:
        _positive("xy_resolution_m", self.xy_resolution_m)
        if self.tractor_yaw_bins < 4 or self.trailer_yaw_bins < 4:
            raise ValueError("yaw bin counts must be at least four")


@dataclass(frozen=True)
class CostConfig:
    heuristic_weight: float = 1.0
    path_weight: float = 1.0
    reverse_weight: float = 0.2
    steering_weight: float = 0.05
    steering_change_weight: float = 0.25
    articulation_weight: float = 0.0
    direction_switch_penalty: float = 3.0
    articulated_heuristic_guidance: bool = True
    trailer_position_heuristic_weight: float = 0.0
    truck_yaw_heuristic_weight: float = 0.0
    trailer_yaw_heuristic_weight: float = 1.0
    terminal_direction_heuristic_weight: float = 0.5

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name == "articulated_heuristic_guidance":
                continue
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class ConnectorConfig:
    connector_first: bool = True
    physical_straight_shot: bool = True
    two_stage_reeds_shepp: bool = True
    rs_prefilter_enabled: bool = True
    reeds_shepp_cache: bool = True
    multi_radius_reeds_shepp: bool = True
    shot_distance_m: float = 20.0
    shot_step_m: float = 0.15
    shot_interval_expansions: int = 25


    def __post_init__(self) -> None:
        _positive("shot_distance_m", self.shot_distance_m)
        _positive("shot_step_m", self.shot_step_m)
        if self.shot_interval_expansions <= 0:
            raise ValueError("shot interval must be positive")


@dataclass(frozen=True)
class CollisionConfig:
    cascade_enabled: bool = True
    body_sample_resolution_m: float = 0.15
    obstacle_threshold: int = 50

    def __post_init__(self) -> None:
        _positive("body_sample_resolution_m", self.body_sample_resolution_m)
        if not -128 <= self.obstacle_threshold <= 127:
            raise ValueError("obstacle threshold must fit int8 occupancy semantics")


@dataclass(frozen=True)
class DiagnosticConfig:
    mode: str = "counters"
    maximum_trace_records: int = 50_000
    retain_branches: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"off", "counters", "bounded_trace"}:
            raise ValueError("unsupported diagnostic mode")
        if self.maximum_trace_records < 0:
            raise ValueError("maximum trace records must be nonnegative")


@dataclass(frozen=True)
class RestartConfig:
    enabled: bool = False
    maximum_restarts: int = 1
    branch_policy: str = "repository_default"

    def __post_init__(self) -> None:
        if self.maximum_restarts not in (0, 1):
            raise ValueError("this backend supports at most one restart")


@dataclass(frozen=True)
class BudgetConfig:
    maximum_expansions: int = 200_000
    wall_time_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.maximum_expansions <= 0:
            raise ValueError("maximum expansions must be positive")
        _positive("wall_time_seconds", self.wall_time_seconds)


@dataclass(frozen=True)
class CppHybridAStarV1Config:
    """Resolved settings; intentionally independent of frozen Python V4."""

    propagation: PropagationConfig = field(default_factory=PropagationConfig)
    primitives: PrimitiveConfig = field(default_factory=PrimitiveConfig)
    discretization: DiscretizationConfig = field(default_factory=DiscretizationConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    connectors: ConnectorConfig = field(default_factory=ConnectorConfig)
    collision: CollisionConfig = field(default_factory=CollisionConfig)
    diagnostics: DiagnosticConfig = field(default_factory=DiagnosticConfig)
    restart: RestartConfig = field(default_factory=RestartConfig)
    budgets: BudgetConfig = field(default_factory=BudgetConfig)
    maximum_steering_rad: float = math.radians(30.0)
    maximum_articulation_rad: float = math.radians(68.75)
    final_replay_required: bool = True

    def __post_init__(self) -> None:
        _positive("maximum_steering_rad", self.maximum_steering_rad)
        _positive("maximum_articulation_rad", self.maximum_articulation_rad)
        if any(abs(v) > self.maximum_steering_rad + 1e-12 for v in self.primitives.resolved_steering_angles(self.maximum_steering_rad)):
            raise ValueError("steering action exceeds maximum steering")

    def effective_configuration(self) -> dict:
        return asdict(self)


__all__ = ["BudgetConfig", "CollisionConfig", "ConnectorConfig", "CostConfig", "CppHybridAStarV1Config", "DiagnosticConfig", "DiscretizationConfig", "PrimitiveConfig", "PropagationConfig", "RestartConfig"]
