"""Configuration for the report-driven C++ Hybrid A* V2 cascade backend."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from planner_core.cpp_hybrid_astar_v1.config import (
    BudgetConfig,
    CollisionConfig,
    ConnectorConfig,
    CostConfig,
    CppHybridAStarV1Config,
    DiscretizationConfig,
    PrimitiveConfig,
    PropagationConfig,
)


def _positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class CascadeBudgetConfig:
    total_seconds: float = 20.0
    shooting_seconds: float = 8.0

    def __post_init__(self) -> None:
        _positive("total_seconds", self.total_seconds)
        _positive("shooting_seconds", self.shooting_seconds)


@dataclass(frozen=True)
class LocalConnectorConfig:
    """Budgeted intermediate-state connector scheduling configuration."""

    enabled: bool = False
    direct_goal_dijkstra_distance_m: float = 40.0
    # Negative selects half the maximum active inflated body width in native.
    clearance_radius_m: float = -1.0
    min_processed_expansion_interval: int = 50
    fallback_processed_expansion_interval: int = 20000
    per_attempt_seconds: float = 2.2
    cumulative_seconds: float = 6.6
    reserved_search_seconds: float = 6.0
    max_attempts: int = 12
    callback_control_capacity: int = 8192
    round_robin_variant_ids: tuple[str, ...] = (
        "fr_3x3",
        "rfr_2x2x3",
        "frfr_2x2x2x3",
        "r_straight_1",
    )

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be bool")
        _positive(
            "direct_goal_dijkstra_distance_m",
            self.direct_goal_dijkstra_distance_m,
        )
        if (
            not math.isfinite(self.clearance_radius_m)
            or (
                self.clearance_radius_m < 0.0
                and self.clearance_radius_m != -1.0
            )
        ):
            raise ValueError(
                "clearance_radius_m must be -1 (derived) or finite and nonnegative"
            )
        for name in (
            "min_processed_expansion_interval",
            "fallback_processed_expansion_interval",
            "max_attempts",
            "callback_control_capacity",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            self.fallback_processed_expansion_interval
            < self.min_processed_expansion_interval
        ):
            raise ValueError(
                "fallback_processed_expansion_interval must not be smaller than "
                "min_processed_expansion_interval"
            )
        for name in (
            "per_attempt_seconds",
            "cumulative_seconds",
            "reserved_search_seconds",
        ):
            _positive(name, getattr(self, name))
        if self.per_attempt_seconds > self.cumulative_seconds:
            raise ValueError("per_attempt_seconds must not exceed cumulative_seconds")
        known = {"r_straight_1", "fr_3x3", "rfr_2x2x3", "frfr_2x2x2x3"}
        if not self.round_robin_variant_ids:
            raise ValueError("round_robin_variant_ids must not be empty")
        unknown = set(self.round_robin_variant_ids) - known
        if unknown:
            raise ValueError(f"unknown round-robin variant ids: {sorted(unknown)}")


@dataclass(frozen=True)
class ShootingConfig:
    enabled: bool = True
    seed_policy: str = "geometry"
    random_seed: int = 0
    maneuver_variant_ids: tuple[str, ...] = ("fr_3x3",)
    gaussian_samples_per_seed: int = 1
    samples_per_segment: int = 16
    maximum_function_evaluations: int = 100
    minimum_segment_length_m: float = 0.1
    position_residual_scale: float = 10.0
    yaw_residual_scale: float = 100.0
    steering_residual_scale: float = 100.0
    clearance_residual_scale: float = 5.0
    articulation_residual_scale: float = 50.0
    desired_clearance_m: float = 0.35
    articulation_soft_margin_rad: float = math.radians(2.0)
    relative_difference_step: float = 1.0e-4
    function_tolerance: float = 1.0e-6

    def __post_init__(self) -> None:
        if self.seed_policy not in {"geometry", "gaussian"}:
            raise ValueError("seed_policy must be 'geometry' or 'gaussian'")
        known_variants = {"r_straight_1", "fr_3x3", "rfr_2x2x3", "frfr_2x2x2x3"}
        if not self.maneuver_variant_ids:
            raise ValueError("maneuver_variant_ids must not be empty")
        unknown = set(self.maneuver_variant_ids) - known_variants
        if unknown:
            raise ValueError(f"unknown maneuver variant ids: {sorted(unknown)}")
        if len(set(self.maneuver_variant_ids)) != len(self.maneuver_variant_ids):
            raise ValueError("maneuver_variant_ids must be unique")
        if (
            isinstance(self.gaussian_samples_per_seed, bool)
            or self.gaussian_samples_per_seed < 0
        ):
            raise ValueError("gaussian_samples_per_seed must be nonnegative")
        if self.samples_per_segment < 1 or self.maximum_function_evaluations < 1:
            raise ValueError("shooting sample and evaluation counts must be positive")
        for name in (
            "minimum_segment_length_m", "position_residual_scale",
            "yaw_residual_scale", "steering_residual_scale",
            "clearance_residual_scale",
            "articulation_residual_scale", "desired_clearance_m",
            "articulation_soft_margin_rad", "relative_difference_step",
            "function_tolerance",
        ):
            _positive(name, getattr(self, name))


@dataclass(frozen=True)
class ReportTerminalConfig:
    longitudinal_tolerance_m: float = 0.5
    lateral_tolerance_m: float = 0.3
    trailer_yaw_tolerance_rad: float = math.radians(3.0)
    articulation_tolerance_rad: float = math.radians(8.0)
    final_direction: int = -1

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name != "final_direction":
                _positive(name, value)
        if self.final_direction not in (-1, 1):
            raise ValueError("final_direction must be -1 or +1")


@dataclass(frozen=True)
class TimingConfig:
    speed_cap_mps: float = 1.0
    acceleration_mps2: float = 0.5
    steering_rate_radps: float = math.radians(15.0)
    maximum_spatial_step_m: float = 0.1

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            _positive(name, value)


@dataclass(frozen=True)
class SteeringDynamicsConfig:
    """Steering-history settings shared by native search and Python replay."""

    maximum_steering_change_per_metre: float = 0.35
    steering_bin_width_rad: float = math.radians(5.0)
    adaptive_steering_selection: bool = True
    adaptive_steering_grid_rad: float = math.radians(5.0)
    adaptive_steering_local_steps: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.adaptive_steering_selection, bool):
            raise TypeError("adaptive_steering_selection must be bool")
        for name in (
            "maximum_steering_change_per_metre",
            "steering_bin_width_rad",
            "adaptive_steering_grid_rad",
        ):
            _positive(name, getattr(self, name))
        if (
            isinstance(self.adaptive_steering_local_steps, bool)
            or self.adaptive_steering_local_steps < 1
        ):
            raise ValueError("adaptive_steering_local_steps must be positive")
        if (
            self.adaptive_steering_selection
            and self.steering_bin_width_rad > self.adaptive_steering_grid_rad
        ):
            raise ValueError(
                "steering_bin_width_rad must not exceed "
                "adaptive_steering_grid_rad when adaptive steering is enabled"
            )


def report_fallback_config() -> CppHybridAStarV1Config:
    """Closest current native ABI profile to the report's adaptive fallback.

    V2 orchestration owns the exact 5 cm replay, report terminal checks, total
    budget, and cascade ordering. The native engine remains the fallback; its
    V2 ABI receives this action set plus the separate steering-dynamics policy.
    """

    steering = tuple(math.radians(-30.0 + 3.75 * i) for i in range(17))
    return CppHybridAStarV1Config(
        propagation=PropagationConfig(
            resolution_m=0.1,
            fixed_edge_length_m=1.0,
            adaptive=True,
            far_distance_m=60.0,
            near_distance_m=25.0,
            far_edge_length_m=5.0,
            middle_edge_length_m=2.0,
            near_edge_length_m=1.0,
            clearance_shorten_threshold_m=1.0,
            articulation_shorten_threshold_rad=math.radians(66.75),
        ),
        primitives=PrimitiveConfig(
            action_set="custom",
            steering_angles_rad=steering,
            enable_forward=True,
            enable_reverse=True,
            near_goal_refinement_enabled=False,
        ),
        discretization=DiscretizationConfig(
            xy_resolution_m=0.35,
            tractor_yaw_bins=120,
            trailer_yaw_bins=120,
            direction_aware_dominance=True,
        ),
        costs=CostConfig(
            heuristic_weight=1.0,
            path_weight=1.0,
            reverse_weight=0.15,
            steering_weight=0.08,
            steering_change_weight=0.12,
            articulation_weight=0.25,
            direction_switch_penalty=8.0,
            articulated_heuristic_guidance=True,
            trailer_position_heuristic_weight=2.0,
            truck_yaw_heuristic_weight=0.0,
            trailer_yaw_heuristic_weight=8.0,
            terminal_direction_heuristic_weight=0.5,
        ),
        connectors=ConnectorConfig(
            connector_first=True,
            physical_straight_shot=True,
            two_stage_reeds_shepp=False,
            rs_prefilter_enabled=False,
            reeds_shepp_cache=False,
            multi_radius_reeds_shepp=False,
            shot_interval_expansions=25,
        ),
        collision=CollisionConfig(
            cascade_enabled=True,
            body_sample_resolution_m=0.15,
            obstacle_threshold=50,
        ),
        budgets=BudgetConfig(maximum_expansions=30_000, wall_time_seconds=20.0),
        maximum_steering_rad=math.radians(30.0),
        maximum_articulation_rad=math.radians(68.75),
        final_replay_required=True,
    )


@dataclass(frozen=True)
class CppHybridAStarV2Config:
    budgets: CascadeBudgetConfig = field(default_factory=CascadeBudgetConfig)
    shooting: ShootingConfig = field(default_factory=ShootingConfig)
    local_connectors: LocalConnectorConfig = field(
        default_factory=LocalConnectorConfig
    )
    terminal: ReportTerminalConfig = field(default_factory=ReportTerminalConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    steering_dynamics: SteeringDynamicsConfig = field(
        default_factory=SteeringDynamicsConfig
    )
    fallback: CppHybridAStarV1Config = field(default_factory=report_fallback_config)
    validation_step_m: float = 0.05

    def __post_init__(self) -> None:
        _positive("validation_step_m", self.validation_step_m)
        if (
            self.local_connectors.enabled
            and self.local_connectors.cumulative_seconds
            + self.local_connectors.reserved_search_seconds
            > self.budgets.total_seconds
        ):
            raise ValueError(
                "local connector cumulative and reserved-search budgets must fit "
                "within total_seconds"
            )
        if self.terminal.final_direction != -1 and self.shooting.enabled:
            # The six-segment template is specifically F,F,F,R,R,R.
            object.__setattr__(self, "shooting", replace(self.shooting, enabled=False))


__all__ = [
    "CascadeBudgetConfig", "CppHybridAStarV2Config", "LocalConnectorConfig",
    "ReportTerminalConfig", "ShootingConfig", "SteeringDynamicsConfig", "TimingConfig",
    "report_fallback_config",
]
