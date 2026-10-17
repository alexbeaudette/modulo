"""Target-bay parking approach region derived from goal-out exits.

The articulated model is reversible, so a collision-free leg driven *out* of
the parked pose, reversed, is a valid arrival leg *into* it. For reverse
parking the exits are forward legs; their end states are setup states in the
circulation space from which the rig reverses into the bay ("drive past, then
reverse in"). For forward parking the exits are reverse legs and the rig
arrives facing the bay. Setup states are found from the goal pose and the
occupancy grids alone, with no scenario waypoints.

The lane stage stops when the rig is inside the tolerance box of any setup
state (in that setup's trailer frame). The box extends backwards along the
setup's validated straight approach by ``backoff`` metres, so a handoff may
also lie before the setup, as the imported cross-side staging hands off in the
aisle before the bay; the FR family then drives past. The exit that produced
the setup is kept: reversed, it seeds the direct connector's arrival phase.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from planner_core.common import PlannerState, trailer_rear_axle_position, wrap_to_pi
from planner_core.cpp_hybrid_astar_v4.fast_solver import batch_body_clearances

from .batch_kinematics import batch_propagate_curvature, wrap_to_pi_array
from .goals import parking_targets


@dataclass(frozen=True)
class GoalExit:
    """One goal-out leg: three constant-target sections from the parked pose."""

    exit_id: int
    template: str
    lengths: tuple[float, float, float]
    steering: tuple[float, float, float]
    gear: int
    end_state: PlannerState
    end_steering: float
    target_id: str = "nominal"
    goal_state: PlannerState | None = None
    polarity: int = 1

    @property
    def length(self) -> float:
        return float(sum(self.lengths))


@dataclass(frozen=True)
class SetupPose:
    setup_id: int
    state: PlannerState
    exit: GoalExit


@dataclass(frozen=True)
class ApproachMatch:
    setup_id: int
    longitudinal_error: float
    lateral_error: float
    trailer_yaw_error: float
    articulation: float
    score: float


@dataclass(frozen=True)
class ApproachRegion:
    """Union of tolerance boxes around validated setup states."""

    goal_state: PlannerState
    exit_gear: int
    setups: tuple[SetupPose, ...]
    geometry: object
    longitudinal_tolerance: float
    lateral_tolerance: float
    trailer_yaw_tolerance: float
    maximum_articulation: float
    generated_exits: int
    screened_exits: int
    rejected: dict
    build_seconds: float
    backoff: float = 0.0
    # Keep the parking seeds independently of the stricter forward-lane
    # setup filter. A multi-gear connector can reach a bent exit endpoint.
    direct_exits: tuple[GoalExit, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.setups

    def match(self, state: PlannerState) -> ApproachMatch | None:
        """Best setup whose tolerance box contains ``state``, else ``None``."""

        best = None
        if abs(state.gamma) > self.maximum_articulation:
            return None
        x2, y2 = trailer_rear_axle_position(state, self.geometry)
        for setup in self.setups:
            longitudinal, lateral, yaw = self._errors(setup.state, state, x2, y2)
            if (
                -self.longitudinal_tolerance - self.backoff <= longitudinal <= self.longitudinal_tolerance
                and abs(lateral) <= self.lateral_tolerance
                and abs(yaw) <= self.trailer_yaw_tolerance
            ):
                score = self._score(longitudinal, lateral, yaw, state.gamma)
                if best is None or score < best.score:
                    best = ApproachMatch(setup.setup_id, longitudinal, lateral, yaw, state.gamma, score)
        return best

    def contains(self, state: PlannerState) -> bool:
        return self.match(state) is not None

    def nearest(self, state: PlannerState) -> tuple[SetupPose, float]:
        """Setup with the smallest normalized pose error (diagnostics/seeding)."""

        x2, y2 = trailer_rear_axle_position(state, self.geometry)
        ranked = []
        for setup in self.setups:
            longitudinal, lateral, yaw = self._errors(setup.state, state, x2, y2)
            ranked.append((self._score(longitudinal, lateral, yaw, state.gamma), setup.setup_id, setup))
        ranked.sort(key=lambda item: (item[0], item[1]))
        return ranked[0][2], ranked[0][0]

    def setup(self, setup_id: int) -> SetupPose:
        for setup in self.setups:
            if setup.setup_id == setup_id:
                return setup
        raise KeyError(setup_id)

    def _errors(self, reference: PlannerState, state: PlannerState, x2: float, y2: float):
        rx, ry = trailer_rear_axle_position(reference, self.geometry)
        cosine, sine = math.cos(reference.psi2), math.sin(reference.psi2)
        dx, dy = x2 - rx, y2 - ry
        return (
            cosine * dx + sine * dy,
            -sine * dx + cosine * dy,
            wrap_to_pi(state.psi2 - reference.psi2),
        )

    def _score(self, longitudinal: float, lateral: float, yaw: float, articulation: float) -> float:
        behind = self.longitudinal_tolerance + self.backoff
        return max(
            (longitudinal / self.longitudinal_tolerance) if longitudinal >= 0.0 else (-longitudinal / behind),
            abs(lateral) / self.lateral_tolerance,
            abs(yaw) / self.trailer_yaw_tolerance,
            abs(articulation) / self.maximum_articulation,
        )

    def summary(self) -> dict:
        return {
            "setup_count": len(self.setups),
            "exit_gear": self.exit_gear,
            "generated_exits": self.generated_exits,
            "screened_exits": self.screened_exits,
            "direct_exit_count": len(self.direct_exits),
            "rejected": dict(self.rejected),
            "build_seconds": self.build_seconds,
            "tolerances": {
                "longitudinal_m": self.longitudinal_tolerance,
                "backoff_m": self.backoff,
                "lateral_m": self.lateral_tolerance,
                "trailer_yaw_deg": math.degrees(self.trailer_yaw_tolerance),
                "maximum_articulation_deg": math.degrees(self.maximum_articulation),
            },
            "templates": sorted({setup.exit.template for setup in self.setups}),
        }


def exit_templates(config, trailer_wheelbase: float, truck_wheelbase: float):
    """Yield (template, lengths, steering) goal-out legs (three sections each)."""

    wheelbase = trailer_wheelbase
    for length in config.straight_lengths_wheelbases:
        section = length * wheelbase / 3.0
        yield "straight", (section, section, section), (0.0, 0.0, 0.0)
    for side, straight, heading, steering, final in itertools.product(
        (1.0, -1.0), config.out_straight_lengths_wheelbases, config.out_turn_heading_deg,
        config.out_turn_steering_deg, config.out_final_lengths_wheelbases,
    ):
        arc = math.radians(heading) * truck_wheelbase / math.tan(math.radians(steering))
        yield (
            "turn_out",
            (straight * wheelbase, arc, final * wheelbase),
            (0.0, side * math.radians(steering), 0.0),
        )
    for side, turn, turn_steering, straight, counter, counter_steering in itertools.product(
        (1.0, -1.0), config.s_turn_lengths_wheelbases, config.s_turn_steering_deg,
        config.s_straight_lengths_wheelbases, config.s_counter_lengths_wheelbases,
        config.s_counter_steering_deg,
    ):
        yield (
            "s_exit",
            (turn * wheelbase, straight * wheelbase, counter * wheelbase),
            (side * math.radians(turn_steering), 0.0, -side * math.radians(counter_steering)),
        )


def batch_goal_out_rollout(goal_state, lengths, steering, gear, geometry, rate, step, sample_spacing,
                           *, section_steering="ramp"):
    """Roll out many three-section legs; same schedule as the reconstruction.

    Returns end states ``(E, 4)``, end steering ``(E,)``, sampled states
    ``(E, S, 4)`` and the maximum absolute articulation along each leg.
    """

    count = lengths.shape[0]
    ones = np.ones(count)
    x1, y1 = goal_state.x1 * ones, goal_state.y1 * ones
    psi1, psi2 = goal_state.psi1 * ones, goal_state.psi2 * ones
    current = np.zeros(count)
    previous_step = None
    maximum_gamma = np.abs(wrap_to_pi_array(psi1 - psi2))
    samples = []
    travelled = 0.0
    next_sample = sample_spacing
    for section in range(lengths.shape[1]):
        if section_steering == "stop":
            current = steering[:, section].copy()
        # Per-leg fine step, as ``reconstruct`` uses: ceil(L/step) equal steps.
        substeps = np.maximum(1, np.ceil(lengths[:, section] / step - 1e-9)).astype(int)
        per_step = lengths[:, section] / substeps
        for k in range(int(substeps.max())):
            active = k < substeps
            length = np.where(active, per_step, 0.0)
            bound = length if previous_step is None else np.minimum(length, previous_step)
            change = np.clip(steering[:, section] - current, -rate * bound, rate * bound)
            current = current + change
            curvature = np.tan(current) / geometry.truck_wheelbase
            x1, y1, psi1, psi2 = batch_propagate_curvature(x1, y1, psi1, psi2, curvature, gear * length, geometry)
            previous_step = np.where(active, length, previous_step if previous_step is not None else length)
            maximum_gamma = np.maximum(maximum_gamma, np.abs(wrap_to_pi_array(psi1 - psi2)))
            travelled += step
            if travelled >= next_sample:
                samples.append(np.stack((x1, y1, psi1, psi2), axis=1))
                next_sample += sample_spacing
    samples.append(np.stack((x1, y1, psi1, psi2), axis=1))
    return np.stack((x1, y1, psi1, psi2), axis=1), current, np.stack(samples, axis=1), maximum_gamma


def _backed_off(state: PlannerState, distance: float) -> PlannerState:
    """The aligned-approximation state ``distance`` metres earlier along travel."""

    return PlannerState(
        state.x1 - distance * math.cos(state.psi1),
        state.y1 - distance * math.sin(state.psi1),
        state.psi1,
        state.psi2,
        False,
    )


def _screen_exits(goal_state, exit_gear, templates, geometry, mission_checker, config, limits, mode):
    lengths = np.asarray([item[1] for item in templates], dtype=float)
    steering = np.asarray([item[2] for item in templates], dtype=float)
    ends, end_steering, samples, maximum_gamma = batch_goal_out_rollout(
        goal_state, lengths, steering, exit_gear, geometry,
        limits.maximum_steering_change_per_metre, config.rollout_step_m, 0.5,
        section_steering=mode,
    )
    rejected = {"articulation": 0, "clearance": 0, "end_articulation": 0, "end_transit": 0, "open_approach": 0}
    exits = []
    count = samples.shape[0]
    clearance = batch_body_clearances(samples.reshape(-1, 4), geometry, mission_checker).reshape(count, -1)
    for index, (template, section_lengths, section_steering) in enumerate(templates):
        if maximum_gamma[index] > limits.maximum_articulation:
            rejected["articulation"] += 1
            continue
        if float(np.min(clearance[index])) <= 0.0:
            rejected["clearance"] += 1
            continue
        end = PlannerState(*(float(value) for value in ends[index]), False)
        exits.append(GoalExit(
            len(exits), template, tuple(float(v) for v in section_lengths),
            tuple(float(v) for v in section_steering), exit_gear, end, float(end_steering[index]),
        ))
    return exits, rejected


def _build_single_region(goal, geometry, mission_checker, transit_checker, config, limits,
                         *, section_steering="ramp") -> ApproachRegion:
    """Build ramped lane setups and independently screened connector seeds.

    Screening is guidance only; reconstructed candidates still require dense
    authoritative replay and terminal acceptance.
    """
    if section_steering not in {"ramp", "stop"}:
        raise ValueError("section_steering must be 'ramp' or 'stop'")
    begun = time.perf_counter()
    exit_gear = -int(goal.requested_arrival_direction)
    goal_state = PlannerState(goal.nominal_state.x1, goal.nominal_state.y1,
                              goal.nominal_state.psi1, goal.nominal_state.psi2, False)
    templates = list(exit_templates(config, geometry.trailer_wheelbase, geometry.truck_wheelbase))
    exits, rejected = _screen_exits(goal_state, exit_gear, templates, geometry, mission_checker,
                                    config, limits, "ramp")
    direct_exits = exits if section_steering == "ramp" else _screen_exits(
        goal_state, exit_gear, templates, geometry, mission_checker, config, limits, section_steering,
    )[0]
    screened = len(exits)
    setups: list[SetupPose] = []
    # Prefer nearly aligned ends (a forward rig arrives aligned), then short exits.
    bucket = config.setup_articulation_bucket_rad
    ranked = sorted(
        exits, key=lambda item: (int(abs(item.end_state.gamma) // bucket), item.length, item.exit_id)
    )
    for goal_exit in ranked:
        state = goal_exit.end_state
        if abs(state.gamma) > config.maximum_setup_articulation_rad:
            rejected["end_articulation"] += 1
            continue
        if transit_checker.state_invalid_reason(state, geometry) is not None:
            rejected["end_transit"] += 1
            continue
        if any(
            transit_checker.state_invalid_reason(
                _backed_off(state, fraction * geometry.trailer_wheelbase), geometry
            ) is not None
            for fraction in config.open_approach_wheelbases
        ):
            rejected["open_approach"] += 1
            continue
        duplicate = False
        for existing in setups:
            if (
                math.hypot(existing.state.x1 - state.x1, existing.state.y1 - state.y1)
                <= config.setup_deduplication_position_m
                and abs(wrap_to_pi(existing.state.psi2 - state.psi2)) <= config.setup_deduplication_yaw_rad
            ):
                duplicate = True
                break
        if duplicate:
            continue
        setups.append(SetupPose(len(setups), state, goal_exit))
        if len(setups) >= config.maximum_setup_poses:
            break
    return ApproachRegion(
        goal_state, exit_gear, tuple(setups), geometry,
        config.longitudinal_tolerance_m, config.lateral_tolerance_m,
        config.trailer_yaw_tolerance_rad, config.maximum_articulation_rad,
        len(templates), screened, rejected, time.perf_counter() - begun,
        config.backoff_wheelbases * geometry.trailer_wheelbase,
        tuple(direct_exits),
    )


def build_approach_region(goal, geometry, mission_checker, transit_checker, config, limits,
                          *, section_steering="ramp") -> ApproachRegion:
    """Union lane setups for all accepted facings/gears; keep seed provenance."""
    targets = parking_targets(goal)
    if len(targets) == 1:
        return _build_single_region(goal, geometry, mission_checker, transit_checker, config, limits,
                                    section_steering=section_steering)
    begun = time.perf_counter()
    regions, setups, exits = [], [], []
    rejected = {}
    for target in targets:
        proxy = SimpleNamespace(nominal_state=target.state, requested_arrival_direction=target.arrival_direction)
        region = _build_single_region(proxy, geometry, mission_checker, transit_checker, config, limits,
                                      section_steering=section_steering)
        regions.append(region)

        def tagged(item, index):
            return replace(item, exit_id=index, target_id=target.target_id,
                           goal_state=target.state, polarity=target.polarity)

        for setup in region.setups:
            setups.append(SetupPose(len(setups), setup.state, tagged(setup.exit, len(setups))))
        for item in region.direct_exits:
            exits.append(tagged(item, len(exits)))
        for name, count in region.rejected.items():
            rejected[name] = rejected.get(name, 0) + count
    return replace(regions[0], setups=tuple(setups), direct_exits=tuple(exits),
                   generated_exits=sum(r.generated_exits for r in regions),
                   screened_exits=sum(r.screened_exits for r in regions), rejected=rejected,
                   build_seconds=time.perf_counter() - begun)


__all__ = [
    "ApproachMatch", "ApproachRegion", "GoalExit", "SetupPose", "batch_goal_out_rollout",
    "build_approach_region", "exit_templates",
]
