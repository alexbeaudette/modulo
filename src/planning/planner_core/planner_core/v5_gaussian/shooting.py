"""Gaussian-seeded six-section shooting for the V5 parking planner.

This module intentionally contains only the source planner's ``FR`` shooting
stage.  It uses the repository's authoritative articulated propagation and
leaves hard collision, terminal, steering-history, and mission acceptance to
the caller-provided ``accept_candidate`` callback.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares

from planner_core.common import (
    PlannerState,
    articulated_footprint_corners,
    propagate_steering,
    wrap_to_pi,
)


Control = tuple[float, float]


@dataclass(frozen=True)
class ShootingResult:
    controls: tuple[Control, ...] | None
    attempts: int
    evaluations: int
    timed_out: bool
    cancelled: bool
    last_rejection: str = ""


class _DeadlineExpired(RuntimeError):
    pass


class _Cancelled(RuntimeError):
    pass


def _map_extent(checker) -> float:
    grid = checker.grid
    return float(max(grid.width * grid.resolution, grid.height * grid.resolution))


def gaussian_initial_guesses(
    start: PlannerState,
    terminal: PlannerState,
    geometry,
    checker,
    config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the six perturbed geometry means and their box constraints.

    The parameter vector is ``[length_0..5, steering_0..5]``.  Sections 0--2
    execute forward from ``start``.  Sections 3--5 grow forward from the exact
    terminal state and are reversed when constructing the executable suffix.
    """

    maximum_steering = float(config.replay.maximum_steering)
    extent = _map_extent(checker)
    drawbar = float(geometry.trailer_wheelbase)
    minimum_length = 0.1
    lower = np.r_[
        np.full(6, minimum_length), np.full(6, -maximum_steering)
    ]
    upper = np.r_[
        [extent, 3 * drawbar, 3 * drawbar, 3 * drawbar, 3 * drawbar, 5 * drawbar],
        np.full(6, maximum_steering),
    ]
    if np.any(upper <= lower):
        raise ValueError("map/vehicle dimensions cannot support shooting segment bounds")
    # Keep the source inset for normal bounds without inverting unusually
    # narrow, valid steering intervals.
    inset = np.minimum(1.0e-6, 0.25 * (upper - lower))

    heading_change = wrap_to_pi(start.psi1 - terminal.psi1)
    primary_side = 1.0 if heading_change >= 0.0 else -1.0
    direct_distance = math.hypot(start.x1 - terminal.x1, start.y1 - terminal.y1)
    approach = min(direct_distance + 0.8 * drawbar, extent)
    minimum_radius = float(geometry.truck_wheelbase) / max(
        math.tan(maximum_steering), 1.0e-9
    )
    dx, dy = start.x1 - terminal.x1, start.y1 - terminal.y1
    lateral = -math.sin(terminal.psi1) * dx + math.cos(terminal.psi1) * dy

    means: list[np.ndarray] = []
    for turn_side in (primary_side, -primary_side):
        for escape_length in drawbar * np.asarray((0.6, 0.9, 1.2)):
            lengths = np.asarray(
                [
                    approach,
                    drawbar,
                    0.75 * drawbar,
                    escape_length,
                    0.72 * drawbar,
                    2.2 * drawbar,
                ],
                dtype=float,
            )
            steering = np.deg2rad(
                [0.0, 0.0, 0.0, 0.0, turn_side * min(25.0, math.degrees(maximum_steering)), 0.0]
            )
            if abs(heading_change) < math.radians(15.0):
                radius = max(0.75 * drawbar, 1.5 * minimum_radius)
                angle = math.acos(
                    float(np.clip(1.0 - abs(lateral) / (2.0 * radius), -0.5, 0.999))
                )
                lateral_sign = 1.0 if lateral >= 0.0 else -1.0
                delta = (
                    math.atan(float(geometry.truck_wheelbase) / radius)
                    * lateral_sign
                    * turn_side
                )
                lengths[3:6] = (radius * angle, radius * angle, 2.0 * escape_length)
                steering[3:6] = (delta, -delta, 0.0)
            elif abs(heading_change) < math.radians(75.0):
                lengths[4] = (
                    abs(heading_change)
                    * float(geometry.truck_wheelbase)
                    / max(math.tan(abs(float(steering[4]))), 1.0e-9)
                )
            means.append(np.clip(np.r_[lengths, steering], lower + inset, upper - inset))

    means_array = np.asarray(means, dtype=float)
    generator = np.random.default_rng(config.random_seed)
    sigma = np.concatenate(
        (
            np.maximum(0.2 * means_array[:, :6], 0.5),
            np.full_like(means_array[:, 6:], math.radians(4.0)),
        ),
        axis=1,
    )
    guesses = np.clip(
        generator.normal(means_array, sigma), lower + inset, upper - inset
    )
    return guesses, lower, upper


def _rollout(
    initial: PlannerState,
    lengths: np.ndarray,
    steering: np.ndarray,
    samples_per_segment: int,
    geometry,
) -> tuple[PlannerState, ...]:
    state = initial
    states: list[PlannerState] = []
    for length, angle in zip(lengths, steering):
        step = float(length) / samples_per_segment
        for _ in range(samples_per_segment):
            state = propagate_steering(state, float(angle), step, geometry)
            states.append(state)
    return tuple(states)


@dataclass(frozen=True)
class _SignedGuidanceField:
    """Bilinear signed-distance guidance in the active grid's coordinates."""

    values: np.ndarray
    grid: object

    @classmethod
    def build(cls, checker) -> "_SignedGuidanceField":
        # Include the map boundary in the guidance, also on otherwise empty
        # maps; EDT without an occupied border has no obstacle to measure to.
        occupied = np.pad(
            np.asarray(checker.occupied_array, dtype=bool), 1, constant_values=True,
        )
        resolution = float(checker.grid.resolution)
        values = distance_transform_edt(
            ~occupied, sampling=resolution
        ) - distance_transform_edt(occupied, sampling=resolution)
        return cls(np.asarray(values[1:-1, 1:-1], dtype=float), checker.grid)

    def query(self, points: np.ndarray) -> np.ndarray:
        """Return bilinear values; every point outside the map is occupied."""

        points = np.asarray(points, dtype=float)
        grid = self.grid
        cosine, sine = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
        dx = points[..., 0] - grid.origin_x
        dy = points[..., 1] - grid.origin_y
        # EDT samples live at occupancy-cell centres, hence the half-cell shift.
        gx = (cosine * dx + sine * dy) / grid.resolution - 0.5
        gy = (-sine * dx + cosine * dy) / grid.resolution - 0.5
        outside = (
            (gx < 0.0)
            | (gy < 0.0)
            | (gx > grid.width - 1)
            | (gy > grid.height - 1)
        )
        gx = np.clip(gx, 0.0, grid.width - 1)
        gy = np.clip(gy, 0.0, grid.height - 1)
        x0 = np.floor(gx).astype(np.intp)
        y0 = np.floor(gy).astype(np.intp)
        x1 = np.minimum(x0 + 1, grid.width - 1)
        y1 = np.minimum(y0 + 1, grid.height - 1)
        tx, ty = gx - x0, gy - y0
        interpolated = (
            (1.0 - tx) * (1.0 - ty) * self.values[y0, x0]
            + tx * (1.0 - ty) * self.values[y0, x1]
            + (1.0 - tx) * ty * self.values[y1, x0]
            + tx * ty * self.values[y1, x1]
        )
        return np.where(outside, -10.0, interpolated)


def _body_guidance_points(
    states: tuple[PlannerState, ...], geometry
) -> np.ndarray:
    """Return ``(state, body, corner-or-midpoint, xy)`` guidance samples."""

    bodies = []
    for state in states:
        footprint = articulated_footprint_corners(state, geometry)
        state_bodies = []
        for corners in (footprint.truck, footprint.trailer):
            corners_array = np.asarray(corners, dtype=float)
            midpoints = 0.5 * (
                corners_array + np.roll(corners_array, 1, axis=0)
            )
            state_bodies.append(np.concatenate((corners_array, midpoints)))
        bodies.append(state_bodies)
    return np.asarray(bodies, dtype=float)


def solve_gaussian(
    start: PlannerState,
    goal,
    geometry,
    checker,
    config,
    *,
    deadline: float,
    accept_candidate: Callable[[tuple[Control, ...]], bool],
    cancel_requested=None,
) -> ShootingResult:
    """Solve the Gaussian FR shooting problem until accepted or interrupted."""

    if cancel_requested is not None and cancel_requested():
        return ShootingResult(None, 0, 0, False, True)
    if time.perf_counter() >= deadline:
        return ShootingResult(None, 0, 0, True, False)
    terminal = goal.nominal_state
    guesses, lower, upper = gaussian_initial_guesses(
        start, terminal, geometry, checker, config
    )
    samples_per_segment = config.samples_per_segment
    maximum_evaluations = config.maximum_function_evaluations
    maximum_articulation = float(config.replay.maximum_articulation)
    desired_clearance = float(checker.grid.resolution) + 0.1
    attempts = 0
    evaluations = 0
    last_rejection = ""
    guidance: _SignedGuidanceField | None = None

    def interrupted() -> None:
        if cancel_requested is not None and cancel_requested():
            raise _Cancelled
        if time.perf_counter() >= deadline:
            raise _DeadlineExpired

    def residual(parameters: np.ndarray) -> np.ndarray:
        nonlocal evaluations, guidance
        interrupted()
        if guidance is None:
            # EDT construction is intentionally lazy, after the first deadline
            # and cancellation check, so an already-expired solve does no work.
            guidance = _SignedGuidanceField.build(checker)
            interrupted()
        evaluations += 1
        lengths, steering = parameters[:6], parameters[6:]
        prefix = _rollout(
            start, lengths[:3], steering[:3], samples_per_segment, geometry
        )
        goal_out = _rollout(
            terminal, lengths[3:], steering[3:], samples_per_segment, geometry
        )
        a, b = prefix[-1], goal_out[-1]
        values = [
            10.0 * (a.x1 - b.x1),
            10.0 * (a.y1 - b.y1),
            100.0 * wrap_to_pi(a.psi1 - b.psi1),
            100.0 * wrap_to_pi(a.psi2 - b.psi2),
        ]
        soft_articulation = maximum_articulation - math.radians(2.0)
        states = (*prefix, *goal_out)
        point_clearance = guidance.query(
            _body_guidance_points(states, geometry)
        )
        obstacle = 5.0 * np.maximum(desired_clearance - point_clearance, 0.0)
        articulation = 50.0 * np.maximum(
            np.fromiter((abs(state.gamma) for state in states), dtype=float)
            - soft_articulation,
            0.0,
        )
        values.extend(obstacle.ravel())
        values.extend(articulation)
        return np.asarray(values, dtype=float)

    for initial in guesses:
        try:
            interrupted()
            solved = least_squares(
                residual,
                initial,
                bounds=(lower, upper),
                method="trf",
                jac="2-point",
                diff_step=1.0e-4,
                max_nfev=maximum_evaluations,
                ftol=1.0e-6,
            )
            attempts += 1
            interrupted()
        except _Cancelled:
            return ShootingResult(
                None, attempts, evaluations, False, True, last_rejection
            )
        except _DeadlineExpired:
            return ShootingResult(
                None, attempts, evaluations, True, False, last_rejection
            )
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            # A failed numerical solve is not a feasible trajectory. Keep the
            # remaining cascade budget available to the shared search.
            return ShootingResult(
                None, attempts, evaluations, False, False,
                f"numerical_solver_failure: {type(error).__name__}",
            )

        parameters = solved.x
        prefix_controls = tuple(
            (float(parameters[index]), float(parameters[index + 6]))
            for index in range(3)
        )
        goal_out_controls = tuple(
            (-float(parameters[index]), float(parameters[index + 6]))
            for index in range(5, 2, -1)
        )
        controls = prefix_controls + goal_out_controls
        if accept_candidate(controls):
            return ShootingResult(controls, attempts, evaluations, False, False)
        last_rejection = "candidate_rejected"

    return ShootingResult(
        None, attempts, evaluations, False, False, last_rejection
    )


__all__ = ["ShootingResult", "gaussian_initial_guesses", "solve_gaussian"]
