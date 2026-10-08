"""V4-compatible parallel parking policy and goal-out guidance targets.

The original parking envelope remains authoritative. Alternative parked
states guide search only; they never redefine the accepted parking region.
"""

from dataclasses import dataclass, replace

from planner_core.common import PlannerState
from planner_core.cpp_hybrid_astar_v4.exit_library import mirrored_parked_state
from planner_core.cpp_hybrid_astar_v4.goals import FlexibleParkingGoalRegion


@dataclass(frozen=True)
class ParkingTarget:
    target_id: str
    state: PlannerState
    arrival_direction: int
    polarity: int = 1


def is_flexible_goal(goal) -> bool:
    return isinstance(goal, FlexibleParkingGoalRegion)


def apply_parking_policy(goal, circulation, enabled=True):
    """Apply flexible facing/gear only to a semantically identified parallel bay."""
    if enabled and circulation is not None and any(
        space.space_id == circulation.target_space_id and space.family in {"parallel", "staging_parallel"}
        for space in circulation.spaces
    ):
        return goal if is_flexible_goal(goal) else FlexibleParkingGoalRegion.from_goal(goal)
    return goal


def parking_targets(goal) -> tuple[ParkingTarget, ...]:
    nominal = replace(goal.nominal_state, reverse=False)
    if not is_flexible_goal(goal):
        return (ParkingTarget("nominal", nominal, int(goal.requested_arrival_direction)),)
    mirrored = mirrored_parked_state(nominal, goal.parking_yaw, goal.geometry)
    return tuple(
        ParkingTarget(f"{name}_{'F' if direction == 1 else 'R'}", state, direction, polarity)
        for name, state, polarity in (("nominal", nominal, 1), ("mirrored", mirrored, -1))
        for direction in (-1, 1)
    )
