"""Map-neutral request and directed terminal region for V4 missions."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..common import OccupancyGridCollisionChecker, PlannerGeometry, PlannerState
from ..common.parking_goal import (
    ParkingGoalEvaluation,
    ParkingGoalRegion,
)


@dataclass(frozen=True)
class DirectedParkingGoalRegion(ParkingGoalRegion):
    """Parking region with an optional hard trailer-heading tolerance."""

    maximum_abs_trailer_yaw_error: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        value = self.maximum_abs_trailer_yaw_error
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            raise ValueError("trailer yaw tolerance must be finite and positive")

    def evaluate(self, *args, **kwargs) -> ParkingGoalEvaluation:
        evaluation = super().evaluate(*args, **kwargs)
        limit = self.maximum_abs_trailer_yaw_error
        if limit is None or abs(evaluation.nominal_pose_quality.trailer_yaw_error) <= limit:
            return evaluation
        reasons = (*evaluation.rejection_reasons, "trailer_yaw_tolerance_exceeded")
        return replace(
            evaluation,
            parking_region_reached=False,
            trailer_orientation_ok=False,
            rejection_reasons=reasons,
        )


@dataclass(frozen=True)
class V4MissionRequest:
    """Fully materialized mission inputs independent of a named map adapter."""

    mission_id: str
    map_id: str
    geometry: PlannerGeometry
    collision_checker: OccupancyGridCollisionChecker
    start: PlannerState
    goal: ParkingGoalRegion
    initial_steering: float = 0.0
    initial_distance_since_switch: float | None = None

    def __post_init__(self) -> None:
        if not self.mission_id.strip() or not self.map_id.strip():
            raise ValueError("mission_id and map_id must be non-empty")
        if self.goal.geometry != self.geometry:
            raise ValueError("mission goal geometry must match mission geometry")
        if not math.isfinite(self.initial_steering):
            raise ValueError("initial steering must be finite")
        if self.initial_distance_since_switch is not None and (
            not math.isfinite(self.initial_distance_since_switch)
            or self.initial_distance_since_switch < 0.0
        ):
            raise ValueError(
                "initial distance since switch must be finite and nonnegative"
            )


__all__ = ["DirectedParkingGoalRegion", "V4MissionRequest"]
