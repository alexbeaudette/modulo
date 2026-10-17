"""Goal-side exit library: forward legs driven out of the parked pose.

The kinematic model is geometrically reversible, so a collision-free forward
leg out of the bay, reversed, is a valid final reverse leg into it. The exit
endpoints therefore mark where a manoeuvre's final reverse leg can begin, and
are found from the goal pose and occupancy grid alone (no lane semantics).
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass

import numpy as np

from planner_core.common import PlannerState, trailer_rear_axle_position, wrap_to_pi
from planner_core.common.collision import articulated_footprint_corners
from planner_core.cpp_hybrid_astar_v2.cascade import _parked_seed_state

from .fast_solver import averaged_curvature_rollout, batch_body_clearances, steering_schedule


@dataclass(frozen=True)
class GoalExit:
    exit_id: int
    section_count: int
    lengths: tuple[float, ...]
    steering: tuple[float, ...]
    end_state: PlannerState
    end_steering: float
    # +1: out of the nominal parked pose; -1: out of the mirrored parked pose
    # (same bay, opposite facing), used when either facing is accepted.
    polarity: int = 1
    template: str = ""


@dataclass(frozen=True)
class ExitLibrary:
    """Valid exits grouped by final-leg section count, with array views."""

    exits: dict[int, tuple[GoalExit, ...]]
    arrays: dict[int, np.ndarray]
    generated: dict[int, int]
    rejected: dict[int, dict[str, int]]
    build_seconds: float
    # Goal-out start (parked seed) state per polarity.
    parked: dict[int, PlannerState] | None = None

    def polarities(self, count: int) -> np.ndarray:
        return np.array([item.polarity for item in self.exits.get(count, ())], dtype=int)

    def summary(self) -> dict:
        return {
            "build_seconds": self.build_seconds,
            "sections": {
                str(count): {
                    "generated": self.generated.get(count, 0),
                    "valid": len(self.exits.get(count, ())),
                    "rejected": dict(self.rejected.get(count, {})),
                }
                for count in sorted(self.generated)
            },
        }


def _candidate_legs(config, wheelbase, truck_wheelbase):
    """Yield (section_count, lengths, steering, template) goal-out legs."""
    for length, steering in itertools.product(
        config.single_lengths_wheelbases, config.single_steering_deg
    ):
        yield 1, (length * wheelbase,), (math.radians(steering),), "single_arc"
    for straight, turn, steering, final, fraction in itertools.product(
        config.straight_lengths_wheelbases,
        config.turn_lengths_wheelbases,
        config.turn_steering_deg,
        config.final_lengths_wheelbases,
        config.final_steering_fractions,
    ):
        turn_steering = math.radians(steering)
        yield (
            3,
            (straight * wheelbase, turn * wheelbase, final * wheelbase),
            (0.0, turn_steering, fraction * turn_steering),
            "straight_turn",
        )
    # S-exits: turn out of the bay, run straight at that angle, counter-turn
    # back along the aisle. Reversed, this is the single reverse S-curve that
    # the parallel escape catalogue found for bays with a free neighbour.
    for side, turn, turn_steering, straight, counter, counter_steering in itertools.product(
        (1.0, -1.0),
        config.s_turn_lengths_wheelbases,
        config.s_turn_steering_deg,
        config.s_straight_lengths_wheelbases,
        config.s_counter_lengths_wheelbases,
        config.s_counter_steering_deg,
    ):
        yield (
            3,
            (turn * wheelbase, straight * wheelbase, counter * wheelbase),
            (
                side * math.radians(turn_steering),
                0.0,
                -side * math.radians(counter_steering),
            ),
            "s_exit",
        )
    for side, straight, heading, steering, final in itertools.product(
        (1.0, -1.0),
        config.out_straight_lengths_wheelbases,
        config.out_turn_heading_deg,
        config.out_turn_steering_deg,
        config.out_final_lengths_wheelbases,
    ):
        arc = math.radians(heading) * truck_wheelbase / math.tan(math.radians(steering))
        yield (
            3,
            (straight * wheelbase, arc, final * wheelbase),
            (0.0, side * math.radians(steering), 0.0),
            "turn_out",
        )


def mirrored_parked_state(nominal: PlannerState, parking_yaw: float, geometry) -> PlannerState:
    """The same bay occupied facing the opposite way.

    Mirroring the aligned combination about the centre of its footprint along
    the parking axis keeps the occupied span, so the mirrored pose lies in the
    same parking envelope.
    """

    ox, oy = trailer_rear_axle_position(nominal, geometry)
    cosine, sine = math.cos(parking_yaw), math.sin(parking_yaw)
    footprint = articulated_footprint_corners(nominal, geometry)
    along = [
        cosine * (x - ox) + sine * (y - oy)
        for x, y in (*footprint.truck, *footprint.trailer)
    ]
    shift = min(along) + max(along)
    heading = wrap_to_pi(parking_yaw + math.pi)
    x2, y2 = ox + shift * cosine, oy + shift * sine
    return PlannerState(
        x2 - geometry.hitch_offset * math.cos(heading) + geometry.trailer_wheelbase * math.cos(heading),
        y2 - geometry.hitch_offset * math.sin(heading) + geometry.trailer_wheelbase * math.sin(heading),
        heading,
        heading,
        nominal.reverse,
    )


def _seed(state: PlannerState, config) -> PlannerState:
    """Nudge a parked state slightly forward, as ``_parked_seed_state`` does."""
    epsilon = min(0.05, 0.5 * config.terminal.longitudinal_tolerance_m)
    return PlannerState(
        state.x1 + epsilon * math.cos(state.psi2),
        state.y1 + epsilon * math.sin(state.psi2),
        state.psi1, state.psi2, False,
    )


def _leg_invalid_reason(states, geometry, collision_checker, maximum_articulation):
    for state in states[1:]:
        if abs(state.gamma) > maximum_articulation + 1.0e-9:
            return "articulation_limit_exceeded"
        if collision_checker.state_map_collision_reason(state, geometry):
            return "collision"
    return None


def build_exit_library(goal, geometry, collision_checker, config, *, polarities=(1,)) -> ExitLibrary:
    """Drive the configured goal-out legs and keep the collision-free ones.

    Rollouts use the fast solver's residual integration (the exact
    rate-limited ``_fixed_rollout`` steering schedule, coarse averaged-curvature
    RK4), so an exit endpoint matches the solver's goal-out endpoint. A
    vectorised body-clearance check discards colliding legs before the
    authoritative per-state check.
    ``polarities`` may include -1 to also drive out of the mirrored parked
    pose (for goals that accept either facing).
    """

    begun = time.perf_counter()
    library_config = config.entry_gate.exits
    parked_by_polarity = {}
    for polarity in polarities:
        if polarity == 1:
            parked_by_polarity[1] = _parked_seed_state(goal, geometry, config)
        else:
            parked_by_polarity[-1] = _seed(
                mirrored_parked_state(goal.nominal_state, goal.parking_yaw, geometry), config
            )
    exits: dict[int, list[GoalExit]] = {1: [], 3: []}
    generated = {1: 0, 3: 0}
    rejected: dict[int, dict[str, int]] = {1: {}, 3: {}}
    legs = tuple(_candidate_legs(
        library_config, geometry.trailer_wheelbase, geometry.truck_wheelbase
    ))
    for polarity, parked in parked_by_polarity.items():
        if collision_checker.state_map_collision_reason(parked, geometry):
            continue
        for count, lengths, steering, template in legs:
            _build_one(
                exits, generated, rejected, count, lengths, steering, template,
                polarity, parked, geometry, collision_checker, config, library_config,
            )
    arrays = {
        count: np.array(
            [
                (item.end_state.x1, item.end_state.y1, item.end_state.psi1,
                 item.end_state.gamma)
                for item in items
            ],
            dtype=float,
        ).reshape(-1, 4)
        for count, items in exits.items()
    }
    return ExitLibrary(
        {count: tuple(items) for count, items in exits.items()},
        arrays,
        generated,
        rejected,
        time.perf_counter() - begun,
        parked_by_polarity,
    )


def _build_one(exits, generated, rejected, count, lengths, steering, template,
               polarity, parked, geometry, collision_checker, config, library_config):
    """Roll out one goal-out leg and keep it if collision-free."""
    generated[count] += 1
    controls = tuple(zip(lengths, steering))
    samples = max(
        config.shooting.samples_per_segment,
        math.ceil(max(lengths) / library_config.check_step_m),
    )
    schedule, end_steering = steering_schedule(
        controls,
        samples,
        initial_steering=0.0,
        maximum_steering_change_per_metre=(
            config.steering_dynamics.maximum_steering_change_per_metre
        ),
        maximum_integration_step_m=config.validation_step_m,
        reversible_steering_rate=True,
    )
    rows = averaged_curvature_rollout(
        parked, schedule, geometry, config.entry_gate.residual_integration_step_m
    )
    gamma = np.abs(np.arctan2(np.sin(rows[1:, 2] - rows[1:, 3]), np.cos(rows[1:, 2] - rows[1:, 3])))
    reason = None
    if np.any(gamma > config.fallback.maximum_articulation_rad + 1.0e-9):
        reason = "articulation_limit_exceeded"
    elif np.any(batch_body_clearances(rows[1:], geometry, collision_checker) < 0.0):
        reason = "collision"
    elif gamma[-1] > library_config.maximum_end_articulation_rad:
        reason = "end_articulation"
    states = [PlannerState(*row, False) for row in rows]
    if reason is None:
        reason = _leg_invalid_reason(
            states, geometry, collision_checker,
            config.fallback.maximum_articulation_rad,
        )
    if reason is not None:
        rejected[count][reason] = rejected[count].get(reason, 0) + 1
        return
    exits[count].append(
        GoalExit(
            sum(len(group) for group in exits.values()),
            count,
            tuple(lengths),
            tuple(steering),
            states[-1],
            float(end_steering),
            polarity,
            template,
        )
    )


@dataclass(frozen=True)
class GuidancePose:
    x: float
    y: float
    yaw: float
    cost_to_goal_m: float
    kind: str
    exit_id: int


def _point_in_polygon(point, polygon) -> bool:
    x, y = point
    inside = False
    count = len(polygon)
    for index in range(count):
        ax, ay = polygon[index]
        bx, by = polygon[(index + 1) % count]
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def _cell_cost(grid, traversal_cost, x, y) -> float:
    cosine, sine = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
    dx, dy = x - grid.origin_x, y - grid.origin_y
    gx = int(math.floor((cosine * dx + sine * dy) / grid.resolution))
    gy = int(math.floor((-sine * dx + cosine * dy) / grid.resolution))
    if not (0 <= gx < grid.width and 0 <= gy < grid.height):
        return math.inf
    return float(traversal_cost[gy * grid.width + gx])


def has_open_approach(state, geometry, collision_checker, gate_config, *, goal=None, traversal_cost=None) -> bool:
    """Whether a rig can arrive at ``state`` driving forward from open space.

    The aligned rig shifted back along its truck heading by each of
    ``guidance_approach_wheelbases`` must be collision-free, with its axles
    and hitch outside the goal envelope and outside costly cells (empty
    parking spots). A pose facing out of a bay fails: behind it is the bay.
    """

    envelope = None if goal is None else goal.envelope_polygon
    grid = collision_checker.grid
    for back in gate_config.guidance_approach_wheelbases:
        distance = back * geometry.trailer_wheelbase
        shifted = PlannerState(
            state.x1 - distance * math.cos(state.psi1),
            state.y1 - distance * math.sin(state.psi1),
            state.psi1, state.psi2, False,
        )
        if collision_checker.state_map_collision_reason(shifted, geometry):
            return False
        hitch = (
            shifted.x1 + geometry.hitch_offset * math.cos(shifted.psi1),
            shifted.y1 + geometry.hitch_offset * math.sin(shifted.psi1),
        )
        points = ((shifted.x1, shifted.y1), hitch, trailer_rear_axle_position(shifted, geometry))
        for point in points:
            if envelope is not None and _point_in_polygon(point, envelope):
                return False
            if traversal_cost is not None and _cell_cost(grid, traversal_cost, *point) > 0.0:
                return False
    return True


def guidance_poses(library, geometry, collision_checker, gate_config, *, goal=None, traversal_cost=None):
    """Entry poses that steer the native search towards goal-side manoeuvres.

    Poses are truck rear-axle poses with the remaining path length to the
    parked pose. Pre-cusp poses shift a 3-section cusp back along its truck
    heading with the cusp articulation retained, and are kept only when that
    state is collision-free. With ``guidance_require_open_approach`` only
    poses a rig can reach driving forward from open space are used (staging
    poses in the aisle rather than poses facing out of the bay); if none
    qualifies, all are used.
    """

    candidates = []
    # A forward-driving rig arrives nearly aligned, so an exit/cusp endpoint
    # still swung beyond this articulation is not a pose it can arrive at; it
    # stays reachable through its pre-cusp poses (FR prefix does the swing).
    aligned = gate_config.guidance_maximum_entry_articulation_rad
    for item in library.exits.get(1, ()):
        state = item.end_state
        if abs(state.gamma) <= aligned:
            candidates.append(
                GuidancePose(state.x1, state.y1, state.psi1, sum(item.lengths), "exit", item.exit_id)
            )
    for item in library.exits.get(3, ()):
        state = item.end_state
        leg = sum(item.lengths)
        if abs(state.gamma) <= aligned:
            candidates.append(
                GuidancePose(state.x1, state.y1, state.psi1, leg, "cusp", item.exit_id)
            )
        for back in gate_config.guidance_pre_cusp_wheelbases:
            distance = back * geometry.trailer_wheelbase
            shifted = PlannerState(
                state.x1 - distance * math.cos(state.psi1),
                state.y1 - distance * math.sin(state.psi1),
                state.psi1,
                state.psi2,
                False,
            )
            if collision_checker.state_map_collision_reason(shifted, geometry):
                continue
            candidates.append(
                GuidancePose(
                    shifted.x1, shifted.y1, shifted.psi1, leg + distance,
                    "pre_cusp", item.exit_id,
                )
            )
    if gate_config.guidance_require_open_approach:
        open_candidates = [
            pose for pose in candidates
            if has_open_approach(
                PlannerState(pose.x, pose.y, pose.yaw, pose.yaw, False) if pose.kind == "pre_cusp"
                else _pose_state(library, pose),
                geometry, collision_checker, gate_config,
                goal=goal, traversal_cost=traversal_cost,
            )
        ]
        if open_candidates:
            candidates = open_candidates
    candidates.sort(key=lambda pose: pose.cost_to_goal_m)
    kept, seen = [], set()
    for pose in candidates:
        key = (
            round(pose.x / gate_config.guidance_dedup_cell_m),
            round(pose.y / gate_config.guidance_dedup_cell_m),
            round(math.remainder(pose.yaw, 2.0 * math.pi) / gate_config.guidance_dedup_yaw_rad),
        )
        if key in seen:
            continue
        seen.add(key)
        kept.append(pose)
        if len(kept) >= gate_config.guidance_max_poses:
            break
    return tuple(kept)


def _pose_state(library, pose) -> PlannerState:
    for items in library.exits.values():
        for item in items:
            if item.exit_id == pose.exit_id:
                return item.end_state
    return PlannerState(pose.x, pose.y, pose.yaw, pose.yaw, False)


__all__ = [
    "ExitLibrary", "GoalExit", "GuidancePose", "build_exit_library", "guidance_poses",
    "has_open_approach",
]
