"""Goal-out nonlinear shooting for R / FR / RFR / FRFR parking manoeuvres.

A family is a string of alternating gear phases (``"FR"`` = forward, then
reverse). Each phase has ``sections_per_phase`` constant-target steering
sections, parameterised by a positive length and a steering target:

``z = [length_0 .. length_{n-1}, steering_0 .. steering_{n-1}]``.

All phases but the last are rolled out from the start state with their own
gear. The last (arrival) phase is rolled out from the parked goal state in the
*opposite* gear -- for reverse parking this is the stable forward direction --
and its samples are reversed afterwards to become the executed arrival phase::

    start ---- prefix phases ----> a   (meeting state)
                                   ^
    goal  ---- goal-out rollout -> b

The residual asks ``a == b`` as a complete articulated state (truck rear-axle
position, truck heading and trailer heading), plus clearance and articulation
hinge terms. Section lengths are box-bounded positive and steering targets are
box-bounded by the steering limit.

Steering semantics (``section_steering``) both satisfy the replay contract:

- ``"ramp"`` (default): within a gear phase, steering moves toward each
  section target at the spatial rate limit (continuous steering while
  moving); at a gear change the vehicle is stopped and may steer in place to
  the next phase's first target (an explicit stationary interval). The
  goal-out rollout starts at zero steering at the parked pose and bounds every
  change by the shorter neighbouring step, so its reversal is rate-feasible.
- ``"stop"``: the imported ``yard_maneuver_search`` model. Every section is
  driven at constant steering and every section change is an explicit stop
  with steering in place.

The imported search also adds a weak ``0.1 * sqrt(sum of lengths)`` residual
(``length_residual_weight``); the exact polish omits it so the seam closes.

Optimizer convergence is never feasibility: ``reconstruct`` rebuilds the
candidate with the authoritative ``propagate_steering`` at a fine step, and the
caller replays it with ``validate_control_mission`` and the parking contract.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from planner_core.common import PlannerState, propagate_steering, wrap_to_pi
from planner_core.cpp_hybrid_astar_v4.fast_solver import batch_body_clearances
from planner_core.full_mission_repair.types import MissionTrajectory

from .batch_kinematics import batch_propagate_curvature, wrap_to_pi_array
from .config import FAMILY_GEARS


@dataclass(frozen=True)
class ManoeuvreFamily:
    """Gear-phase family with a fixed number of sections per phase."""

    name: str
    gears: tuple[int, ...]
    sections_per_phase: int

    @property
    def section_count(self) -> int:
        return len(self.gears) * self.sections_per_phase

    @property
    def prefix_section_count(self) -> int:
        return (len(self.gears) - 1) * self.sections_per_phase

    @property
    def arrival_gear(self) -> int:
        return self.gears[-1]

    @property
    def direction_changes(self) -> int:
        return len(self.gears) - 1


def make_family(name: str, sections_per_phase: int = 3) -> ManoeuvreFamily:
    if not name or any(char not in FAMILY_GEARS for char in name):
        raise ValueError(f"family {name!r} must be a string of F/R phases")
    if any(left == right for left, right in zip(name, name[1:])):
        raise ValueError(f"family {name!r} phases must alternate gears")
    if sections_per_phase < 1:
        raise ValueError("sections_per_phase must be positive")
    return ManoeuvreFamily(name, tuple(FAMILY_GEARS[char] for char in name), int(sections_per_phase))


@dataclass(frozen=True)
class ShootingProblem:
    """One family from one articulated start state to one parked goal state."""

    family: ManoeuvreFamily
    start: PlannerState
    start_steering: float
    # Gear of the motion that arrived at ``start`` (a gear change at the first
    # phase therefore means the vehicle is stopped there).
    start_direction: int
    goal_state: PlannerState
    geometry: object
    collision_checker: object
    lower: np.ndarray
    upper: np.ndarray
    maximum_steering: float
    maximum_steering_change_per_metre: float
    stationary_steering_rate: float
    maximum_articulation: float
    config: object  # V5DirectConnectorConfig
    goal_steering: float = 0.0

    @property
    def dimension(self) -> int:
        return 2 * self.family.section_count


def build_problem(family, start, start_steering, start_direction, goal_state, geometry, checker, config, limits):
    """Bounds: positive section lengths, steering within the hard limit."""

    count = family.section_count
    wheelbase = float(geometry.trailer_wheelbase)
    maximum_length = config.maximum_section_length_wheelbases * wheelbase
    lengths_upper = np.full(count, maximum_length, dtype=float)
    # The first section of each start-side phase may be a long approach run
    # (the imported cascade's approach reaches past the start-goal distance;
    # in RFR/FRFR it follows the preparatory phase).
    for phase in range(len(family.gears) - 1):
        lengths_upper[phase * family.sections_per_phase] = max(maximum_length, config.first_section_maximum_length_m)
    lower = np.r_[np.full(count, config.minimum_section_length_m), np.full(count, -limits.maximum_steering)]
    upper = np.r_[lengths_upper, np.full(count, limits.maximum_steering)]
    if np.any(upper <= lower):
        raise ValueError("direct connector bounds are empty")
    if start_direction not in (-1, 1):
        raise ValueError("start_direction must be +1 or -1")
    return ShootingProblem(
        family, start, float(start_steering), int(start_direction), goal_state, geometry, checker,
        lower, upper, float(limits.maximum_steering), float(limits.maximum_steering_change_per_metre),
        float(limits.stationary_steering_rate), float(limits.maximum_articulation), config,
    )


def _section_plan(family: ManoeuvreFamily):
    """Return per-section (gear, phase index, first-in-phase) for the prefix."""

    plan = []
    for phase, gear in enumerate(family.gears[:-1]):
        for local in range(family.sections_per_phase):
            plan.append((gear, phase, local == 0))
    return plan


class _Rollout:
    """Batched rollout of both halves for a set of parameter vectors.

    ``exact=False`` (coarse): a fixed step with a remainder step (continuous in
    each length) and a mean ramp curvature that models the fine reconstruction.
    ``exact=True`` (polish): the reconstruction's own partition, ``ceil(L/h)``
    equal steps per section holding each step's end steering, so the rollout
    reproduces ``reconstruct`` up to floating-point round-off.
    """

    def __init__(self, problem: ShootingProblem, *, exact: bool = False):
        self.problem = problem
        config = problem.config
        self.exact = exact
        self.stop_and_steer = config.section_steering == "stop"
        self.step = float(config.reconstruction_step_m if exact else config.residual_step_m)
        self.fine_lead = 0.5 * float(config.reconstruction_step_m) * problem.maximum_steering_change_per_metre
        self.samples = int(config.samples_per_section)

    def _curvature(self, steering, target, applied, length):
        """Mean truck curvature over a coarse step whose steering ramps.

        The authoritative reconstruction holds each fine step's end steering,
        which leads a continuous ramp by half a fine step; the three-point
        average includes that lead so coarse and fine paths agree closely.
        """

        problem = self.problem
        difference = target - steering
        sign = np.sign(difference)
        reach = np.abs(applied - steering)
        wheelbase = problem.geometry.truck_wheelbase
        total = np.zeros_like(steering)
        for fraction in (1.0 / 6.0, 0.5, 5.0 / 6.0):
            ramp = np.minimum(reach, problem.maximum_steering_change_per_metre * fraction * length + self.fine_lead)
            total = total + np.tan(steering + sign * ramp)
        return total / (3.0 * wheelbase)

    def _run(self, state, steering, lengths, targets, gears, first_flags, *, reversible):
        """Integrate consecutive sections; return end state, steering, samples."""

        problem = self.problem
        rate = problem.maximum_steering_change_per_metre
        wheelbase = problem.geometry.truck_wheelbase
        x1, y1, psi1, psi2 = state
        samples = []
        previous_step = None
        for index in range(lengths.shape[1]):
            gear = gears[index]
            length = lengths[:, index]
            target = targets[:, index]
            if first_flags[index]:
                steering = target.copy()
            if self.exact:
                member_counts = np.maximum(1, np.ceil(length / self.step - 1e-9)).astype(int)
                member_steps = length / member_counts
                count = int(member_counts.max())
            else:
                count = max(1, int(math.ceil(float(np.max(length)) / self.step - 1e-9)))
            # Exactly ``samples`` recorded states per section (repeats allowed),
            # so the residual dimension never depends on the parameters.
            recorded = [
                min(count - 1, int(math.ceil((sample + 1) * count / self.samples)) - 1)
                for sample in range(self.samples)
            ]
            for k in range(count):
                if self.exact:
                    step = np.where(k < member_counts, member_steps, 0.0)
                else:
                    step = np.clip(length - k * self.step, 0.0, self.step)
                bound = step if (not reversible or previous_step is None) else np.minimum(step, previous_step)
                change = np.clip(target - steering, -rate * bound, rate * bound)
                applied = steering + change
                if self.exact:
                    curvature = np.tan(applied) / wheelbase
                else:
                    curvature = self._curvature(steering, target, applied, step)
                x1, y1, psi1, psi2 = batch_propagate_curvature(
                    x1, y1, psi1, psi2, curvature, gear * step, problem.geometry
                )
                steering = applied
                if reversible:
                    previous_step = np.where(step > 0.0, step, previous_step if previous_step is not None else step)
                for _ in range(recorded.count(k)):
                    samples.append(np.stack((x1, y1, psi1, psi2), axis=-1))
        return (x1, y1, psi1, psi2), steering, samples

    def evaluate(self, parameters: np.ndarray):
        """Return (prefix end, goal-out end, start steering, goal-out steering, samples)."""

        problem = self.problem
        family = problem.family
        batch = parameters.shape[0]
        count = family.section_count
        lengths = parameters[:, :count]
        targets = parameters[:, count:]
        start = problem.start
        ones = np.ones(batch)
        prefix_count = family.prefix_section_count
        state = (start.x1 * ones, start.y1 * ones, start.psi1 * ones, start.psi2 * ones)
        steering = problem.start_steering * ones
        samples = []
        if prefix_count:
            plan = _section_plan(family)
            gears = [gear for gear, _, _ in plan]
            previous = problem.start_direction
            flags = []
            for gear, _, first in plan:
                flags.append(self.stop_and_steer or (first and gear != previous))
                previous = gear
            state, steering, samples = self._run(
                state, steering, lengths[:, :prefix_count], targets[:, :prefix_count], gears, flags,
                reversible=False,
            )
        goal = problem.goal_state
        goal_state = (goal.x1 * ones, goal.y1 * ones, goal.psi1 * ones, goal.psi2 * ones)
        out_gear = -family.arrival_gear
        spp = family.sections_per_phase
        out_end, out_steering, out_samples = self._run(
            goal_state, problem.goal_steering * ones, lengths[:, prefix_count:], targets[:, prefix_count:],
            [out_gear] * spp, [self.stop_and_steer] * spp, reversible=True,
        )
        return state, out_end, steering, out_steering, samples + out_samples


def _seam_is_cusp(problem: ShootingProblem) -> bool:
    family = problem.family
    previous = family.gears[-2] if len(family.gears) > 1 else problem.start_direction
    return previous != family.arrival_gear


class ShootingResidual:
    """Batched residual/Jacobian with evaluation accounting and a deadline."""

    def __init__(self, problem: ShootingProblem, *, deadline: float, budget, exact: bool = False):
        self.problem = problem
        self.rollout = _Rollout(problem, exact=exact)
        self.deadline = deadline
        self.budget = budget
        self.evaluations = 0
        self._cache_key = None
        self._cache_value = None
        config = problem.config
        self.soft_articulation = problem.maximum_articulation - config.articulation_soft_margin_rad
        self.cusp_seam = _seam_is_cusp(problem)
        # The exact polish only closes the seam; the weak length preference
        # belongs to the coarse solve.
        self.length_weight = 0.0 if exact else float(config.length_residual_weight)
        count = problem.family.section_count
        self.epsilon = np.r_[np.full(count, 1.0e-3), np.full(count, 1.0e-4)]

    def batch(self, parameters: np.ndarray) -> np.ndarray:
        if time.perf_counter() >= self.deadline:
            raise DirectConnectorInterrupted("deadline")
        if not self.budget.consume(parameters.shape[0]):
            raise DirectConnectorInterrupted("evaluation_budget")
        self.evaluations += parameters.shape[0]
        problem = self.problem
        config = problem.config
        prefix_end, out_end, prefix_steering, out_steering, samples = self.rollout.evaluate(parameters)
        ax, ay, apsi1, apsi2 = prefix_end
        bx, by, bpsi1, bpsi2 = out_end
        columns = [
            config.position_residual_weight * (ax - bx),
            config.position_residual_weight * (ay - by),
            config.yaw_residual_weight * wrap_to_pi_array(apsi1 - bpsi1),
            config.yaw_residual_weight * wrap_to_pi_array(apsi2 - bpsi2),
        ]
        if not self.cusp_seam and not self.rollout.stop_and_steer:
            # Arriving in the arrival gear already: prefer no stop-and-steer.
            columns.append(config.yaw_residual_weight * 0.1 * (prefix_steering - out_steering))
        if self.length_weight > 0.0:
            total = np.sum(parameters[:, : problem.family.section_count], axis=1)
            columns.append(self.length_weight * np.sqrt(np.maximum(total, 0.0)))
        residual = [np.stack(columns, axis=1)]
        if samples:
            stacked = np.stack(samples, axis=1)  # (batch, samples, 4)
            batch_size, sample_count, _ = stacked.shape
            if config.clearance_residual_weight > 0.0:
                clearance = batch_body_clearances(
                    stacked.reshape(-1, 4), problem.geometry, problem.collision_checker
                ).reshape(batch_size, -1)
                residual.append(
                    config.clearance_residual_weight * np.maximum(config.desired_clearance_m - clearance, 0.0)
                )
            gamma = np.abs(wrap_to_pi_array(stacked[:, :, 2] - stacked[:, :, 3]))
            residual.append(config.articulation_residual_weight * np.maximum(gamma - self.soft_articulation, 0.0))
        return np.concatenate(residual, axis=1)

    def fun(self, x: np.ndarray) -> np.ndarray:
        key = x.tobytes()
        if key != self._cache_key:
            self._cache_key = key
            self._cache_value = self.batch(x[None, :])[0]
        return self._cache_value

    def jac(self, x: np.ndarray) -> np.ndarray:
        problem = self.problem
        steps = self.epsilon.copy()
        backward = x + steps > problem.upper
        steps[backward] *= -1.0
        perturbed = np.repeat(x[None, :], x.size, axis=0)
        perturbed[np.arange(x.size), np.arange(x.size)] += steps
        base = self.fun(x)
        values = self.batch(perturbed)
        return ((values - base[None, :]) / steps[:, None]).T

    def seam_errors(self, x: np.ndarray) -> tuple[float, float]:
        prefix_end, out_end, _, _, _ = self.rollout.evaluate(x[None, :])
        position = math.hypot(float(prefix_end[0][0] - out_end[0][0]), float(prefix_end[1][0] - out_end[1][0]))
        yaw = max(
            abs(wrap_to_pi(float(prefix_end[2][0] - out_end[2][0]))),
            abs(wrap_to_pi(float(prefix_end[3][0] - out_end[3][0]))),
        )
        return position, yaw


class DirectConnectorInterrupted(RuntimeError):
    """Raised inside the residual when the shared budget or deadline ends."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class EvaluationBudget:
    """Shared residual-evaluation budget across every family and seed."""

    def __init__(self, maximum: int):
        self.maximum = int(maximum)
        self.used = 0

    def consume(self, count: int) -> bool:
        if self.used + count > self.maximum:
            return False
        self.used += count
        return True

    @property
    def exhausted(self) -> bool:
        return self.used >= self.maximum


@dataclass(frozen=True)
class SolveOutcome:
    parameters: np.ndarray
    cost: float
    evaluations: int
    seam_position_error: float
    seam_yaw_error: float
    status: int
    interrupted: str = ""


def prescreen_costs(problem: ShootingProblem, vectors: np.ndarray, *, deadline: float, budget) -> np.ndarray:
    """Initial residual cost for many seeds in one batched rollout."""

    residual = ShootingResidual(problem, deadline=deadline, budget=budget)
    values = residual.batch(np.clip(vectors, problem.lower, problem.upper))
    return 0.5 * np.sum(values * values, axis=1)


def _least_squares(residual: ShootingResidual, x0: np.ndarray, max_nfev: int):
    problem = residual.problem
    return least_squares(
        residual.fun, x0, jac=residual.jac, bounds=(problem.lower, problem.upper),
        method="trf", x_scale="jac", max_nfev=max_nfev, ftol=1.0e-8, xtol=1.0e-8, gtol=1.0e-8,
    )


def solve(problem: ShootingProblem, initial: np.ndarray, *, deadline: float, budget) -> SolveOutcome:
    """Coarse bounded least squares, then an exact polish if the seam closes.

    The polish uses the reconstruction's own integration, so the rebuilt
    candidate meets at the optimizer's seam instead of drifting through a
    long, unstable reverse phase.
    """

    config = problem.config
    residual = ShootingResidual(problem, deadline=deadline, budget=budget)
    inset = np.minimum(1.0e-6, 0.25 * (problem.upper - problem.lower))
    x0 = np.clip(np.asarray(initial, dtype=float), problem.lower + inset, problem.upper - inset)
    evaluations = 0
    try:
        solved = _least_squares(residual, x0, config.maximum_evaluations_per_solve)
        evaluations = residual.evaluations
        x = np.asarray(solved.x, dtype=float)
        cost, status = float(solved.cost), int(solved.status)
        position, yaw = residual.seam_errors(x)
        if (config.polish_maximum_evaluations > 0 and position <= config.seam_position_tolerance_m
                and yaw <= config.seam_yaw_tolerance_rad):
            fine = ShootingResidual(problem, deadline=deadline, budget=budget, exact=True)
            polished = _least_squares(fine, np.clip(x, problem.lower + inset, problem.upper - inset),
                                      config.polish_maximum_evaluations)
            evaluations += fine.evaluations
            x = np.asarray(polished.x, dtype=float)
            cost = float(polished.cost)
            position, yaw = fine.seam_errors(x)
    except DirectConnectorInterrupted as interrupted:
        return SolveOutcome(x0, math.inf, max(evaluations, residual.evaluations), math.inf, math.inf, -99,
                            interrupted.reason)
    except (FloatingPointError, np.linalg.LinAlgError, ValueError) as error:
        return SolveOutcome(x0, math.inf, max(evaluations, residual.evaluations), math.inf, math.inf, -98,
                            f"{type(error).__name__}: {error}"[:120])
    return SolveOutcome(x, cost, evaluations, position, yaw, status)


@dataclass(frozen=True)
class ReconstructedManoeuvre:
    """Authoritative fine-resolution rebuild of one optimizer solution."""

    family: str
    parameters: tuple[float, ...]
    trajectory: MissionTrajectory
    prefix_end_state: PlannerState
    goal_out_end_state: PlannerState
    seam_position_error: float
    seam_yaw_error: float
    terminal_state: PlannerState
    gear_sequence: tuple[int, ...]
    path_length: float
    steering_effort: float
    stationary_steering_events: int


class _ControlBuilder:
    def __init__(self, start: PlannerState, steering: float, direction: int, geometry, stationary_rate: float):
        self.states = [start]
        self.steering = []
        self.increments = []
        self.directions = []
        self.durations = []
        self.current = float(steering)
        self.direction = int(direction)
        self.geometry = geometry
        self.stationary_rate = stationary_rate
        self.stationary_events = 0

    def steer_in_place(self, target: float, direction: int) -> None:
        target = float(target)
        if target == self.current and direction == self.direction:
            return
        if target == self.current:
            # A gear change needs no stationary interval; the next moving
            # interval carries the new direction.
            return
        self.steering.append(target)
        self.increments.append(0.0)
        self.directions.append(int(direction))
        self.durations.append(abs(target - self.current) / self.stationary_rate)
        self.states.append(self.states[-1])
        self.current = target
        self.direction = int(direction)
        self.stationary_events += 1

    def move(self, applied: float, distance: float, direction: int) -> None:
        self.states.append(propagate_steering(self.states[-1], applied, direction * distance, self.geometry))
        self.steering.append(float(applied))
        self.increments.append(float(distance))
        self.directions.append(int(direction))
        self.durations.append(0.0)
        self.current = float(applied)
        self.direction = int(direction)


def _fine_steps(length: float, step: float) -> tuple[int, float]:
    count = max(1, int(math.ceil(length / step - 1e-9)))
    return count, length / count


def reconstruct(problem: ShootingProblem, parameters) -> ReconstructedManoeuvre:
    """Rebuild controls and states with ``propagate_steering`` at a fine step."""

    family = problem.family
    config = problem.config
    rate = problem.maximum_steering_change_per_metre
    step = float(config.reconstruction_step_m)
    x = np.clip(np.asarray(parameters, dtype=float), problem.lower, problem.upper)
    count = family.section_count
    lengths = [float(value) for value in x[:count]]
    targets = [float(value) for value in x[count:]]
    builder = _ControlBuilder(problem.start, problem.start_steering, problem.start_direction,
                              problem.geometry, problem.stationary_steering_rate)
    prefix_count = family.prefix_section_count
    stop_and_steer = config.section_steering == "stop"
    for index, (gear, _, first) in enumerate(_section_plan(family)):
        if stop_and_steer or (first and gear != builder.direction):
            builder.steer_in_place(targets[index], gear)
        substeps, length = _fine_steps(lengths[index], step)
        for _ in range(substeps):
            change = max(-rate * length, min(rate * length, targets[index] - builder.current))
            builder.move(builder.current + change, length, gear)
    prefix_end = builder.states[-1]

    # Goal-out rollout from the parked state (authoritative, fine step).
    out_gear = -family.arrival_gear
    goal_state = problem.goal_state
    applied_out = []
    steps_out = []
    current = float(problem.goal_steering)
    previous_step = None
    state = goal_state
    for index in range(prefix_count, count):
        substeps, length = _fine_steps(lengths[index], step)
        if stop_and_steer:
            current = targets[index]
        for _ in range(substeps):
            bound = length if previous_step is None else min(length, previous_step)
            change = max(-rate * bound, min(rate * bound, targets[index] - current))
            current += change
            state = propagate_steering(state, current, out_gear * length, problem.geometry)
            applied_out.append(current)
            steps_out.append(length)
            previous_step = length
    goal_out_end = state

    # Execute the reversed goal-out samples from the actual prefix end.
    arrival = family.arrival_gear
    first_applied = applied_out[-1]
    if arrival != builder.direction:
        builder.steer_in_place(first_applied, arrival)
    for applied, length in zip(reversed(applied_out), reversed(steps_out)):
        if abs(applied - builder.current) > rate * length + 1e-12:
            # A change the moving rate limit cannot cover (a stop-and-steer
            # section boundary, or a same-gear seam): explicit stop.
            builder.steer_in_place(applied, arrival)
        builder.move(applied, length, arrival)
    trajectory = MissionTrajectory(
        tuple(builder.states), tuple(builder.steering), tuple(builder.increments),
        tuple(builder.directions), float(problem.start_steering), tuple(builder.durations),
    )
    gears = []
    for distance, direction in zip(trajectory.travel_increments, trajectory.directions):
        if distance > 0.0 and (not gears or gears[-1] != direction):
            gears.append(direction)
    effort = 0.0
    previous = float(problem.start_steering)
    for value in trajectory.steering:
        effort += abs(value - previous)
        previous = value
    position = math.hypot(prefix_end.x1 - goal_out_end.x1, prefix_end.y1 - goal_out_end.y1)
    yaw = max(abs(wrap_to_pi(prefix_end.psi1 - goal_out_end.psi1)), abs(wrap_to_pi(prefix_end.psi2 - goal_out_end.psi2)))
    return ReconstructedManoeuvre(
        family.name, tuple(float(value) for value in x), trajectory, prefix_end, goal_out_end, position, yaw,
        trajectory.states[-1], tuple(gears), float(sum(trajectory.travel_increments)), effort,
        builder.stationary_events,
    )


__all__ = [
    "DirectConnectorInterrupted", "EvaluationBudget", "ManoeuvreFamily", "ReconstructedManoeuvre",
    "ShootingProblem", "ShootingResidual", "SolveOutcome", "build_problem", "make_family",
    "prescreen_costs", "reconstruct", "solve",
]
