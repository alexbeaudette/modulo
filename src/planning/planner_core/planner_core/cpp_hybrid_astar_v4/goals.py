"""V4-only goal wrapper for bays where facing and final gear do not matter.

For a parallel bay the rig may end facing either way along the bay and may
arrive with either gear. Rather than changing the shared goal contract (the
Python planners assume a +/-1 arrival direction), V4 wraps the mission goal:
the same parking envelope, articulation, steering and trailer-yaw tolerance,
but trailer/truck yaw errors are measured against the nearer of the two
facings and any arrival gear is accepted. The native search receives the
matching settings (goal direction 0, folded trailer-yaw tolerance).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import ClassVar

from planner_core.common import wrap_to_pi
from planner_core.common.parking_goal import (
    PARKING_ORIENTATION_POLICY_EITHER,
    ParkingGoalEvaluation,
    ParkingGoalRegion,
)
from planner_core.v4.mission import DirectedParkingGoalRegion


def nearer_facing_error(error: float) -> float:
    """Yaw error to the nearer of the two facings along the parking axis."""
    return wrap_to_pi(error - math.pi) if abs(error) > 0.5 * math.pi else error


@dataclass(frozen=True)
class FlexibleParkingGoalRegion(DirectedParkingGoalRegion):
    """Either facing, either final gear; otherwise the wrapped goal's region."""

    # Read by the native adapter: 0 = any arrival gear; fold trailer yaw.
    native_goal_direction: ClassVar[int] = 0
    native_trailer_yaw_either_polarity: ClassVar[bool] = True
    # Report-style terminal checks are nominal-pose based; judge on evaluate().
    report_terminal_checks: ClassVar[bool] = False

    @classmethod
    def from_goal(cls, goal: ParkingGoalRegion) -> "FlexibleParkingGoalRegion":
        values = {
            item.name: getattr(goal, item.name)
            for item in fields(ParkingGoalRegion)
        }
        values["parking_orientation_policy"] = PARKING_ORIENTATION_POLICY_EITHER
        values["maximum_abs_trailer_yaw_error"] = getattr(
            goal, "maximum_abs_trailer_yaw_error", None
        )
        return cls(**values)

    def evaluate(self, state, *, steering, arrival_direction, stopped, collision_checker) -> ParkingGoalEvaluation:
        if arrival_direction not in (-1, 1):
            raise ValueError("arrival_direction must be +1 or -1")
        base = ParkingGoalRegion.evaluate(
            self, state, steering=steering,
            arrival_direction=self.requested_arrival_direction,
            stopped=stopped, collision_checker=collision_checker,
        )
        quality = base.nominal_pose_quality
        truck_error = nearer_facing_error(quality.truck_yaw_error)
        trailer_error = nearer_facing_error(quality.trailer_yaw_error)
        reasons = list(base.rejection_reasons)
        reached = base.parking_region_reached
        trailer_ok = base.trailer_orientation_ok
        limit = self.maximum_abs_trailer_yaw_error
        if limit is not None and abs(trailer_error) > limit:
            reached, trailer_ok = False, False
            reasons.append("trailer_yaw_tolerance_exceeded")
        return replace(
            base,
            parking_region_reached=reached,
            arrival_direction_ok=True,
            trailer_orientation_ok=trailer_ok,
            nominal_pose_quality=replace(
                quality, truck_yaw_error=truck_error, trailer_yaw_error=trailer_error
            ),
            rejection_reasons=tuple(reasons),
        )


__all__ = ["FlexibleParkingGoalRegion", "nearer_facing_error"]
