"""Explicit budgets and shared physical limits for the Gaussian cascade."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from planner_core.articulated_state_space import ArticulatedStateSpaceParameters
from planner_core.v4.planner import V4ReplayParameters


def _fallback_parameters() -> ArticulatedStateSpaceParameters:
    return ArticulatedStateSpaceParameters(
        steering_action_policy="adaptive_coarse_local",
        maximum_articulation=math.radians(68.75),
        propagation_resolution=0.05,
        time_limit_seconds=20.0,
        maximum_expansions=30_000,
    )


@dataclass(frozen=True)
class V5GaussianConfig:
    """Keep the standalone six-segment Gaussian policy; configure its budget.

    ``total_seconds`` bounds the combined search, including shooting. A final
    physical validation already in progress may finish after the deadline.
    Setting ``shooting_seconds=0`` explicitly selects the fallback-only ablation.
    The fallback time limit is also capped by the remaining total budget.
    """

    total_seconds: float = 20.0
    shooting_seconds: float = 8.0
    random_seed: int = 0
    samples_per_segment: int = 16
    maximum_function_evaluations: int = 100
    replay: V4ReplayParameters = field(
        default_factory=lambda: V4ReplayParameters(dense_replay_resolution=0.05)
    )
    fallback: ArticulatedStateSpaceParameters = field(default_factory=_fallback_parameters)

    def __post_init__(self) -> None:
        if not math.isfinite(self.total_seconds) or self.total_seconds <= 0:
            raise ValueError("total_seconds must be finite and positive")
        if not math.isfinite(self.shooting_seconds) or self.shooting_seconds < 0:
            raise ValueError("shooting_seconds must be finite and nonnegative")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError("random_seed must be a nonnegative integer")
        for name in ("samples_per_segment", "maximum_function_evaluations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.replay, V4ReplayParameters):
            raise TypeError("replay must be V4ReplayParameters")
        if not isinstance(self.fallback, ArticulatedStateSpaceParameters):
            raise TypeError("fallback must be ArticulatedStateSpaceParameters")
        for name in (
            "maximum_steering", "maximum_steering_change_per_metre",
            "stationary_steering_rate", "maximum_articulation",
            "minimum_direction_switch_distance", "dense_replay_resolution", "replay_tolerance",
        ):
            value = getattr(self.replay, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"replay.{name} must be finite and positive")
        tolerance = self.replay.steering_limit_comparison_tolerance
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("steering comparison tolerance must be finite and nonnegative")
        if self.replay.maximum_steering >= math.pi / 2 or self.replay.maximum_articulation >= math.pi:
            raise ValueError("steering/articulation limits are outside the physical angular domain")
        if self.fallback.propagation_resolution > self.replay.dense_replay_resolution:
            raise ValueError("fallback propagation resolution must not exceed dense replay resolution")
        for name in (
            "maximum_steering", "maximum_articulation", "maximum_steering_change_per_metre",
            "minimum_direction_switch_distance", "stationary_steering_rate",
        ):
            if not math.isclose(getattr(self.replay, name), getattr(self.fallback, name), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"replay and fallback {name} must match")


__all__ = ["V5GaussianConfig"]
