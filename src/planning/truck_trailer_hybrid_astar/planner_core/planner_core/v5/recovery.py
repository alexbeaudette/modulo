"""Start recovery for starts the forward lane stage cannot leave (``stages.start_recovery``).

Some starts face a wall, a bay row or the wrong way, so the forward-only lane
search has no successor (``open_list_exhausted``) or no forward route at all
(``start_not_connected_to_approach_region``). Recovery searches both gears from
the start for the cheapest manoeuvre to a state from which forward lane driving
can begin: collision-free on the transit map, on the forward route field, and
able to drive forward along that route. The ordinary lane stage then continues
from its end state.

Empty parking spaces are a last resort, not a cost trade: tier one searches the
transit map (every space blocked); only if it fails, and the policy allows it,
tier two searches the mission map, where empty spaces are free and occupied
spaces stay obstacles. The recovered state itself is always outside every
space, so all later stages keep their normal restrictions.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from planner_core.articulated_state_space import (
    FORWARD,
    ArticulatedSearchRoot,
    ArticulatedStateSpaceParameters,
    ArticulatedStateSpacePlanner,
)
from planner_core.articulated_state_space.types import REVERSE, OpenPriorityComponents
from planner_core.common import (
    OccupancyGridCollisionChecker,
    PlannerState,
    propagate_steering,
    trailer_rear_axle_position,
)
from planner_core.full_mission_repair.types import MissionTrajectory

from .circulation import RouteField, route_field_for_region

# Lane failures that mean the rig cannot get going forward from the start.
RECOVERABLE_LANE_FAILURES = frozenset({"open_list_exhausted", "start_not_connected_to_approach_region"})


@dataclass(frozen=True)
class RecoveryGoal:
    """A state from which forward lane driving can begin."""

    route_field: RouteField
    transit_checker: OccupancyGridCollisionChecker
    state: PlannerState  # the start; required by the shared search interface
    probe_length: float
    probe_steering: tuple[float, ...]
    minimum_direction_switch_distance: float
    requested_direction: int = FORWARD
    # Read only by the shared search's retained-branch diagnostics.
    terminal_steering: float = 0.0
    require_terminal_steering: bool = False
    position_tolerance: float = 3.0
    truck_yaw_tolerance: float = math.radians(10.0)
    trailer_yaw_tolerance: float = math.radians(10.0)
    steering_tolerance: float = math.radians(30.0)
    articulation_tolerance: float | None = None


@dataclass(frozen=True)
class StartRecoveryResult:
    success: bool
    failure_reason: str
    trajectory: MissionTrajectory | None
    tier: str  # "aisles" | "empty_spaces" | ""
    expansions: int
    seconds: float
    tiers_tried: tuple[str, ...] = ()

    @property
    def end_state(self) -> PlannerState | None:
        return None if self.trajectory is None else self.trajectory.states[-1]


class RecoveryPlanner(ArticulatedStateSpacePlanner):
    """Uniform-cost search in both gears to the nearest lane-startable state."""

    def _build_obstacle_cost_field(self, collision_checker, goal):
        return None

    def _validate_common_inputs(self, goal, checker) -> None:
        if not isinstance(goal, RecoveryGoal):
            raise TypeError("recovery goal must be RecoveryGoal")
        if not isinstance(checker, OccupancyGridCollisionChecker):
            raise TypeError("collision_checker must be OccupancyGridCollisionChecker")

    def _heuristic_components(self, node, goal, obstacle_cost, reeds_shepp, profiler=None,
                              reeds_shepp_cache=None) -> OpenPriorityComponents:
        p = self.parameters
        state = node.state
        return OpenPriorityComponents(
            euclidean_heuristic=0.0, obstacle_heuristic=0.0, reeds_shepp_heuristic=math.inf,
            selected_heuristic=0.0, weighted_selected_heuristic=0.0, trailer_position_distance=0.0,
            truck_yaw_error=0.0, trailer_yaw_error=0.0, articulation_magnitude=abs(state.gamma),
            articulation_reserve=max(0.0, p.maximum_articulation - abs(state.gamma)),
            steering_error=abs(node.steering), steering_reserve=max(0.0, p.maximum_steering - abs(node.steering)),
            terminal_direction_mismatch=False, weighted_trailer_position=0.0, weighted_truck_yaw=0.0,
            weighted_trailer_yaw=0.0, weighted_articulation=0.0, weighted_steering=0.0,
            weighted_terminal_direction=0.0, articulated_guidance=0.0, total_priority=node.cost,
        )

    def _goal_reached(self, node, goal, checker) -> bool:
        if node.parent is None:
            return False  # recovery must move; the start already failed the lane stage
        if node.direction == REVERSE and node.distance_since_switch < goal.minimum_direction_switch_distance:
            return False  # the lane's first forward move would be an illegal gear change
        return lane_can_start(node.state, goal, self.geometry)


def lane_can_start(state: PlannerState, goal: RecoveryGoal, geometry) -> bool:
    """Outside every space, on the forward route, and able to drive forward along it."""

    if goal.transit_checker.state_invalid_reason(state, geometry) is not None:
        return False
    x2, y2 = trailer_rear_axle_position(state, geometry)
    value = goal.route_field.query(x2, y2, state.psi2)
    if not math.isfinite(value):
        return False
    steps = max(1, int(math.ceil(goal.probe_length / 0.5)))
    for steering in goal.probe_steering:
        probe = state
        for _ in range(steps):
            probe = propagate_steering(probe, steering, goal.probe_length / steps, geometry)
            if goal.transit_checker.state_invalid_reason(probe, geometry) is not None:
                break
        else:
            px2, py2 = trailer_rear_axle_position(probe, geometry)
            if goal.route_field.query(px2, py2, probe.psi2) <= value - 0.5 * goal.probe_length:
                return True
    return False


def recovery_parameters(lane_config, limits, time_limit: float, maximum_expansions: int):
    return ArticulatedStateSpaceParameters(
        steering_targets=tuple(lane_config.steering_targets),
        steering_action_policy="adaptive_coarse_local",
        maximum_steering=limits.maximum_steering,
        maximum_steering_change_per_metre=limits.maximum_steering_change_per_metre,
        maximum_articulation=limits.maximum_articulation,
        minimum_direction_switch_distance=limits.minimum_direction_switch_distance,
        stationary_steering_rate=limits.stationary_steering_rate,
        propagation_resolution=lane_config.propagation_resolution,
        use_adaptive_primitive_length=True,
        adaptive_primitive_lengths=(1.0, 0.75, 0.5),
        adaptive_primitive_distance_thresholds=(20.0, 10.0),
        adaptive_primitive_clearance_threshold=lane_config.clearance_threshold_m,
        adaptive_primitive_articulation_threshold=lane_config.articulation_threshold_rad,
        heuristic_weight=1.0,
        steering_change_weight=lane_config.steering_change_weight,
        truck_yaw_bin_width=lane_config.yaw_bin_width_rad,
        trailer_yaw_bin_width=lane_config.yaw_bin_width_rad,
        time_limit_seconds=max(time_limit, 1e-3),
        maximum_expansions=maximum_expansions,
        maximum_trace_states=2000,
        collect_winning_ancestry_audit=False,
    )


def run_start_recovery(start, initial_steering, initial_distance_since_switch, mission_checker, transit_checker,
                       region, geometry, lane_config, limits, *, allow_empty_spaces: bool, deadline: float,
                       time_limit_seconds: float, maximum_expansions: int,
                       cancel_requested=None) -> StartRecoveryResult:
    """Tiered recovery: aisles only, then (optionally) empty spaces as a last resort."""

    begun = time.perf_counter()
    field = route_field_for_region(region, transit_checker, geometry, lane_config, limits)
    goal = RecoveryGoal(
        field, transit_checker, start,
        probe_length=geometry.trailer_wheelbase,
        probe_steering=tuple(sorted(set(lane_config.steering_targets), key=abs)),
        minimum_direction_switch_distance=limits.minimum_direction_switch_distance,
    )
    tiers = [("aisles", transit_checker)]
    if allow_empty_spaces:
        tiers.append(("empty_spaces", mission_checker))
    expansions, tried, reason = 0, [], "no_time"
    for tier, checker in tiers:
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0 or (cancel_requested is not None and cancel_requested()):
            break
        tried.append(tier)
        planner = RecoveryPlanner(geometry, recovery_parameters(
            lane_config, limits, min(time_limit_seconds, remaining), maximum_expansions))
        result = planner.plan_multi(
            (ArticulatedSearchRoot(start, float(initial_steering),
                                   initial_distance_since_switch=initial_distance_since_switch),),
            goal, collision_checker=checker, cancel_requested=cancel_requested,
            allowed_directions=(FORWARD, REVERSE),
        )
        expansions += result.diagnostics.expanded_states
        if result.diagnostics.goal_reached:
            trajectory = MissionTrajectory(
                tuple(result.states), tuple(result.steering_profile), tuple(result.travel_increments),
                tuple(result.directions), float(initial_steering), tuple(result.stationary_steering_durations),
            )
            return StartRecoveryResult(True, "", trajectory, tier, expansions, time.perf_counter() - begun,
                                       tuple(tried))
        reason = f"{tier}:{result.diagnostics.failure_reason or 'search_failed'}"
    return StartRecoveryResult(False, reason, None, "", expansions, time.perf_counter() - begun, tuple(tried))


__all__ = [
    "RECOVERABLE_LANE_FAILURES", "RecoveryGoal", "RecoveryPlanner", "StartRecoveryResult", "lane_can_start",
    "run_start_recovery",
]
