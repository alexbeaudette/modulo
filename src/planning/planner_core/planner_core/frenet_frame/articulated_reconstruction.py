"""Sequential bounded reconstruction through the shared articulated model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..common import (
    PlannerGeometry,
    PlannerState,
    propagate_steering,
    trailer_rear_axle_position,
    wrap_to_pi,
)
from .candidate import FrenetCandidate
from .reference import FORWARD, REVERSE


@dataclass(frozen=True)
class ArticulatedReconstructionResult:
    """Controls, states, and diagnostics from one candidate reconstruction.

    Successful results contain all candidate samples and intervals. Failed
    results contain only states and controls actually produced through the
    failure index; missing states are never fabricated or padded.
    """

    states: tuple[PlannerState, ...]
    steering: np.ndarray
    propagation_distance: np.ndarray
    x2_position_residual: np.ndarray
    psi2_residual: np.ndarray
    success: bool
    failure_index: int | None
    failure_reason: str
    initial_x2_position_residual: float
    initial_psi2_residual: float
    max_x2_position_residual: float
    max_psi2_residual: float
    max_state_replay_residual: float
    max_abs_steering: float
    max_abs_gamma: float


def reconstruct_articulated_candidate(
    start_state: PlannerState,
    geometry: PlannerGeometry,
    candidate: FrenetCandidate,
    *,
    maximum_steering: float,
    max_abs_gamma: float,
    x2_position_tolerance: float,
    psi2_tolerance: float,
    replay_tolerance: float,
    minimum_interval_length: float,
    propagation_distance_tolerance: float,
    max_x1_travel_per_interval: float,
    solver_iteration_limit: int,
    solver_convergence_tolerance: float,
) -> ArticulatedReconstructionResult:
    """Reconstruct one constant-direction candidate using bounded shooting."""

    result = _reconstruct_articulated_candidate(
        start_state,
        geometry,
        candidate,
        maximum_steering=maximum_steering,
        max_abs_gamma=max_abs_gamma,
        x2_position_tolerance=x2_position_tolerance,
        psi2_tolerance=psi2_tolerance,
        replay_tolerance=replay_tolerance,
        minimum_interval_length=minimum_interval_length,
        propagation_distance_tolerance=propagation_distance_tolerance,
        max_x1_travel_per_interval=max_x1_travel_per_interval,
        solver_iteration_limit=solver_iteration_limit,
        solver_convergence_tolerance=solver_convergence_tolerance,
    )
    candidate.reconstruction = result
    if not result.success:
        candidate.feasible = False
        candidate.cost = float("inf")
        candidate.invalid_reason = result.failure_reason
    return result


def _reconstruct_articulated_candidate(
    start_state: PlannerState,
    geometry: PlannerGeometry,
    candidate: FrenetCandidate,
    *,
    maximum_steering: float,
    max_abs_gamma: float,
    x2_position_tolerance: float,
    psi2_tolerance: float,
    replay_tolerance: float,
    minimum_interval_length: float,
    propagation_distance_tolerance: float,
    max_x1_travel_per_interval: float,
    solver_iteration_limit: int,
    solver_convergence_tolerance: float,
) -> ArticulatedReconstructionResult:
    parameter_error = _validate_parameters(
        maximum_steering,
        max_abs_gamma,
        x2_position_tolerance,
        psi2_tolerance,
        replay_tolerance,
        minimum_interval_length,
        propagation_distance_tolerance,
        max_x1_travel_per_interval,
        solver_iteration_limit,
        solver_convergence_tolerance,
    )
    if parameter_error:
        return _failure((), (), (), (), 0, f"nonfinite_solution: {parameter_error}")

    count = len(candidate.x2)
    arrays = (
        candidate.x2,
        candidate.y2,
        candidate.psi2,
        candidate.path_station,
    )
    if (
        count < 2
        or any(np.asarray(values).shape != (count,) for values in arrays)
        or any(not np.all(np.isfinite(values)) for values in arrays)
    ):
        return _failure(
            (), (), (), (), 0, "nonfinite_solution: invalid candidate arrays"
        )
    if candidate.direction not in (FORWARD, REVERSE):
        return _failure((), (), (), (), 0, "wrong_direction: invalid candidate")
    expected_reverse = candidate.direction == REVERSE
    if start_state.reverse != expected_reverse:
        return _failure(
            (start_state,),
            (),
            (),
            (),
            0,
            "wrong_direction: start state and candidate disagree",
        )
    if not _finite_state(start_state):
        return _failure(
            (), (), (), (), 0, "nonfinite_solution: start state is not finite"
        )

    start_x2_y2 = trailer_rear_axle_position(start_state, geometry)
    initial_position_error = math.hypot(
        start_x2_y2[0] - float(candidate.x2[0]),
        start_x2_y2[1] - float(candidate.y2[0]),
    )
    initial_yaw_error = abs(
        wrap_to_pi(start_state.psi2 - float(candidate.psi2[0]))
    )
    if (
        initial_position_error > x2_position_tolerance
        or initial_yaw_error > psi2_tolerance
    ):
        return _failure(
            (start_state,),
            (),
            (),
            (),
            0,
            "initial_state_mismatch: candidate does not start at actual trailer pose",
            initial_position_residual=initial_position_error,
            initial_yaw_residual=initial_yaw_error,
        )
    initial_gamma = abs(
        wrap_to_pi(start_state.psi1 - start_state.psi2)
    )
    if initial_gamma > max_abs_gamma:
        return _failure(
            (start_state,),
            (),
            (),
            (),
            0,
            "gamma_limit_exceeded: initial state",
            initial_position_residual=initial_position_error,
            initial_yaw_residual=initial_yaw_error,
        )

    states = [start_state]
    steering_commands: list[float] = []
    distances: list[float] = []
    position_residuals: list[float] = []
    yaw_residuals: list[float] = []
    previous_steering = 0.0
    previous_distance = candidate.direction * min(
        float(candidate.path_station[1] - candidate.path_station[0]),
        max_x1_travel_per_interval,
    )

    for index in range(count - 1):
        interval_length = float(
            candidate.path_station[index + 1] - candidate.path_station[index]
        )
        if (
            not math.isfinite(interval_length)
            or interval_length <= minimum_interval_length
        ):
            return _failure(
                states,
                steering_commands,
                position_residuals,
                yaw_residuals,
                index,
                "degenerate_candidate_interval: path spacing is too small",
                distances,
            )
        distance_guess = candidate.direction * min(
            max_x1_travel_per_interval,
            max(
                minimum_interval_length,
                0.5 * (abs(previous_distance) + interval_length),
            ),
        )
        solution = _solve_interval(
            states[-1],
            geometry,
            float(candidate.x2[index + 1]),
            float(candidate.y2[index + 1]),
            float(candidate.psi2[index + 1]),
            candidate.direction,
            previous_steering,
            distance_guess,
            maximum_steering,
            max_x1_travel_per_interval,
            propagation_distance_tolerance,
            x2_position_tolerance,
            psi2_tolerance,
            solver_iteration_limit,
            solver_convergence_tolerance,
        )
        if solution is None:
            return _failure(
                states,
                steering_commands,
                position_residuals,
                yaw_residuals,
                index,
                "reconstruction_solver_failed: no finite bounded solution",
                distances,
            )
        steering, distance, next_state, position_error, yaw_error, converged = solution
        if not all(
            math.isfinite(value)
            for value in (steering, distance, position_error, yaw_error)
        ) or not _finite_state(next_state):
            return _failure(
                states,
                steering_commands,
                position_residuals,
                yaw_residuals,
                index,
                "nonfinite_solution: interval solution is not finite",
                distances,
            )
        if candidate.direction * distance <= 0.0:
            return _failure(
                states + [next_state],
                steering_commands + [steering],
                position_residuals + [position_error],
                yaw_residuals + [yaw_error],
                index,
                "wrong_direction: solved truck travel has the wrong sign",
                distances + [distance],
            )
        if abs(distance) < propagation_distance_tolerance:
            return _failure(
                states + [next_state],
                steering_commands + [steering],
                position_residuals + [position_error],
                yaw_residuals + [yaw_error],
                index,
                "degenerate_candidate_interval: solved truck travel is too small",
                distances + [distance],
            )
        if abs(steering) > maximum_steering + solver_convergence_tolerance:
            return _failure(
                states + [next_state],
                steering_commands + [steering],
                position_residuals + [position_error],
                yaw_residuals + [yaw_error],
                index,
                "steering_limit_exceeded: solved steering exceeds its bound",
                distances + [distance],
            )
        gamma = abs(
            wrap_to_pi(next_state.psi1 - next_state.psi2)
        )
        if gamma > max_abs_gamma:
            return _failure(
                states + [next_state],
                steering_commands + [steering],
                position_residuals + [position_error],
                yaw_residuals + [yaw_error],
                index,
                "gamma_limit_exceeded: reconstructed state",
                distances + [distance],
            )
        if not converged:
            reason = (
                "steering_limit_exceeded: target requires steering beyond bound"
                if abs(steering) >= maximum_steering - 1.0e-7
                and (
                    position_error > x2_position_tolerance
                    or yaw_error > psi2_tolerance
                )
                else "reconstruction_solver_failed: iteration limit reached"
            )
            return _failure(
                states + [next_state],
                steering_commands + [steering],
                position_residuals + [position_error],
                yaw_residuals + [yaw_error],
                index,
                reason,
                distances + [distance],
            )
        if position_error > x2_position_tolerance:
            reason = (
                "steering_limit_exceeded: target requires steering beyond bound"
                if abs(steering) >= maximum_steering - 1.0e-7
                else "x2_position_residual_exceeded"
            )
            return _failure(
                states + [next_state],
                steering_commands + [steering],
                position_residuals + [position_error],
                yaw_residuals + [yaw_error],
                index,
                reason,
                distances + [distance],
            )
        if yaw_error > psi2_tolerance:
            reason = (
                "steering_limit_exceeded: target requires steering beyond bound"
                if abs(steering) >= maximum_steering - 1.0e-7
                else "psi2_residual_exceeded"
            )
            return _failure(
                states + [next_state],
                steering_commands + [steering],
                position_residuals + [position_error],
                yaw_residuals + [yaw_error],
                index,
                reason,
                distances + [distance],
            )
        states.append(next_state)
        steering_commands.append(steering)
        distances.append(distance)
        position_residuals.append(position_error)
        yaw_residuals.append(yaw_error)
        previous_steering = steering
        previous_distance = distance

    return _replay_and_package(
        states,
        steering_commands,
        distances,
        position_residuals,
        yaw_residuals,
        geometry,
        candidate,
        maximum_steering,
        max_abs_gamma,
        x2_position_tolerance,
        psi2_tolerance,
        replay_tolerance,
        initial_position_error,
        initial_yaw_error,
    )


def _solve_interval(
    state,
    geometry,
    target_x,
    target_y,
    target_yaw,
    direction,
    steering_guess,
    distance_guess,
    maximum_steering,
    maximum_distance,
    minimum_distance,
    position_tolerance,
    yaw_tolerance,
    iteration_limit,
    convergence_tolerance,
):
    lower = np.asarray([-maximum_steering, minimum_distance])
    upper = np.asarray([maximum_steering, maximum_distance])
    initial_magnitude = min(max(abs(distance_guess), 1.0e-9), maximum_distance)
    starts = (
        np.asarray([steering_guess, initial_magnitude], dtype=float),
        np.asarray([0.0, initial_magnitude], dtype=float),
        np.asarray([0.5 * maximum_steering, initial_magnitude], dtype=float),
        np.asarray([-0.5 * maximum_steering, initial_magnitude], dtype=float),
    )
    best = None
    best_key = None
    for start in starts:
        variables = np.clip(start, lower, upper)
        residual, raw, next_state = _interval_residual(
            state,
            geometry,
            variables,
            direction,
            target_x,
            target_y,
            target_yaw,
            position_tolerance,
            yaw_tolerance,
        )
        if residual is None:
            continue
        objective = 0.5 * float(residual @ residual)
        converged = (
            raw[0] <= position_tolerance and raw[1] <= yaw_tolerance
        )
        for _ in range(iteration_limit):
            if converged:
                break
            jacobian = _finite_difference_jacobian(
                state,
                geometry,
                variables,
                lower,
                upper,
                direction,
                target_x,
                target_y,
                target_yaw,
                position_tolerance,
                yaw_tolerance,
            )
            if jacobian is None:
                break
            normal = jacobian.T @ jacobian + 1.0e-6 * np.eye(2)
            gradient = jacobian.T @ residual
            try:
                step = np.linalg.solve(normal, -gradient)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(normal, -gradient, rcond=None)[0]
            if not np.all(np.isfinite(step)):
                break
            accepted = False
            for line_search in range(12):
                trial = np.clip(
                    variables + (0.5**line_search) * step, lower, upper
                )
                trial_residual, trial_raw, trial_state = _interval_residual(
                    state,
                    geometry,
                    trial,
                    direction,
                    target_x,
                    target_y,
                    target_yaw,
                    position_tolerance,
                    yaw_tolerance,
                )
                if trial_residual is None:
                    continue
                trial_objective = 0.5 * float(trial_residual @ trial_residual)
                if trial_objective < objective:
                    change = float(np.linalg.norm(trial - variables))
                    improvement = objective - trial_objective
                    variables = trial
                    residual = trial_residual
                    raw = trial_raw
                    next_state = trial_state
                    objective = trial_objective
                    accepted = True
                    converged = (
                        raw[0] <= position_tolerance
                        and raw[1] <= yaw_tolerance
                    ) or (
                        change <= convergence_tolerance
                        or improvement <= convergence_tolerance
                    )
                    break
            if not accepted:
                projected_step = np.clip(
                    variables + step, lower, upper
                ) - variables
                converged = (
                    float(np.linalg.norm(projected_step))
                    <= convergence_tolerance
                )
                break
        item = (
            variables[0],
            direction * variables[1],
            next_state,
            raw[0],
            raw[1],
            converged,
            objective,
        )
        physical_feasible = (
            raw[0] <= position_tolerance and raw[1] <= yaw_tolerance
        )
        key = (not physical_feasible, objective)
        if best is None or key < best_key:
            best = item
            best_key = key
    return None if best is None else best[:-1]


def _interval_residual(
    state,
    geometry,
    variables,
    direction,
    target_x,
    target_y,
    target_yaw,
    position_tolerance,
    yaw_tolerance,
):
    steering = float(variables[0])
    distance = direction * float(variables[1])
    try:
        next_state = propagate_steering(state, steering, distance, geometry)
        x2, y2 = trailer_rear_axle_position(next_state, geometry)
    except (TypeError, ValueError, OverflowError):
        return None, None, None
    values = (x2, y2, next_state.psi2)
    if not all(math.isfinite(value) for value in values):
        return None, None, None
    dx = x2 - target_x
    dy = y2 - target_y
    yaw = wrap_to_pi(next_state.psi2 - target_yaw)
    position_error = math.hypot(dx, dy)
    residual = np.asarray(
        [dx / position_tolerance, dy / position_tolerance, yaw / yaw_tolerance],
        dtype=float,
    )
    return residual, (position_error, abs(yaw)), next_state


def _finite_difference_jacobian(
    state,
    geometry,
    variables,
    lower,
    upper,
    direction,
    target_x,
    target_y,
    target_yaw,
    position_tolerance,
    yaw_tolerance,
):
    jacobian = np.empty((3, 2), dtype=float)
    steps = (1.0e-5, max(1.0e-6, 1.0e-4 * max(variables[1], 1.0e-3)))
    for column, step in enumerate(steps):
        left = variables.copy()
        right = variables.copy()
        left[column] = max(lower[column], variables[column] - step)
        right[column] = min(upper[column], variables[column] + step)
        span = right[column] - left[column]
        if span <= 0.0:
            return None
        left_residual, _, _ = _interval_residual(
            state,
            geometry,
            left,
            direction,
            target_x,
            target_y,
            target_yaw,
            position_tolerance,
            yaw_tolerance,
        )
        right_residual, _, _ = _interval_residual(
            state,
            geometry,
            right,
            direction,
            target_x,
            target_y,
            target_yaw,
            position_tolerance,
            yaw_tolerance,
        )
        if left_residual is None or right_residual is None:
            return None
        jacobian[:, column] = (right_residual - left_residual) / span
    return jacobian if np.all(np.isfinite(jacobian)) else None


def _replay_and_package(
    states,
    steering,
    distances,
    position_residuals,
    yaw_residuals,
    geometry,
    candidate,
    maximum_steering,
    max_abs_gamma,
    position_tolerance,
    yaw_tolerance,
    replay_tolerance,
    initial_position_residual,
    initial_yaw_residual,
):
    replay_state = states[0]
    maximum_replay = 0.0
    replay_positions: list[float] = []
    replay_yaws: list[float] = []
    for index, (command, distance) in enumerate(zip(steering, distances)):
        if abs(command) > maximum_steering:
            return _failure(
                states,
                steering,
                replay_positions,
                replay_yaws,
                index,
                "steering_limit_exceeded: replay command",
                distances,
                max_state_replay_residual=maximum_replay,
            )
        if candidate.direction * distance <= 0.0:
            return _failure(
                states,
                steering,
                replay_positions,
                replay_yaws,
                index,
                "wrong_direction: replay distance",
                distances,
                max_state_replay_residual=maximum_replay,
            )
        replay_state = propagate_steering(
            replay_state, command, distance, geometry
        )
        stored = states[index + 1]
        replay_components = (
            math.hypot(replay_state.x1 - stored.x1, replay_state.y1 - stored.y1),
            abs(wrap_to_pi(replay_state.psi1 - stored.psi1)),
            abs(wrap_to_pi(replay_state.psi2 - stored.psi2)),
        )
        maximum_replay = max(maximum_replay, *replay_components)
        if (
            any(value > replay_tolerance for value in replay_components)
            or replay_state.reverse != stored.reverse
        ):
            return _failure(
                states,
                steering,
                replay_positions,
                replay_yaws,
                index,
                "kinematic_replay_failed: stored state differs from shared replay",
                distances,
                max_state_replay_residual=maximum_replay,
            )
        replay_gamma = abs(
            wrap_to_pi(replay_state.psi1 - replay_state.psi2)
        )
        if replay_gamma > max_abs_gamma:
            return _failure(
                states,
                steering,
                replay_positions,
                replay_yaws,
                index,
                "gamma_limit_exceeded: replay state",
                distances,
                max_state_replay_residual=maximum_replay,
            )
        x2, y2 = trailer_rear_axle_position(replay_state, geometry)
        position_error = math.hypot(
            x2 - candidate.x2[index + 1],
            y2 - candidate.y2[index + 1],
        )
        yaw_error = abs(
            wrap_to_pi(
                replay_state.psi2 - candidate.psi2[index + 1]
            )
        )
        replay_positions.append(position_error)
        replay_yaws.append(yaw_error)
        if position_error > position_tolerance:
            return _failure(
                states,
                steering,
                replay_positions,
                replay_yaws,
                index,
                "x2_position_residual_exceeded: replay",
                distances,
                max_state_replay_residual=maximum_replay,
            )
        if yaw_error > yaw_tolerance:
            return _failure(
                states,
                steering,
                replay_positions,
                replay_yaws,
                index,
                "psi2_residual_exceeded: replay",
                distances,
                max_state_replay_residual=maximum_replay,
            )

    gamma = [
        abs(wrap_to_pi(state.psi1 - state.psi2)) for state in states
    ]
    return ArticulatedReconstructionResult(
        states=tuple(states),
        steering=np.asarray(steering, dtype=float),
        propagation_distance=np.asarray(distances, dtype=float),
        x2_position_residual=np.asarray(replay_positions, dtype=float),
        psi2_residual=np.asarray(replay_yaws, dtype=float),
        success=True,
        failure_index=None,
        failure_reason="",
        initial_x2_position_residual=initial_position_residual,
        initial_psi2_residual=initial_yaw_residual,
        max_x2_position_residual=max(
            [initial_position_residual, *replay_positions]
        ),
        max_psi2_residual=max(
            [initial_yaw_residual, *replay_yaws]
        ),
        max_state_replay_residual=maximum_replay,
        max_abs_steering=max(
            (abs(value) for value in steering), default=0.0
        ),
        max_abs_gamma=max(gamma, default=0.0),
    )


def _failure(
    states,
    steering,
    position_residuals,
    yaw_residuals,
    failure_index,
    reason,
    distances=(),
    *,
    max_state_replay_residual=0.0,
    initial_position_residual=0.0,
    initial_yaw_residual=0.0,
):
    gamma = [
        abs(wrap_to_pi(state.psi1 - state.psi2)) for state in states
    ]
    return ArticulatedReconstructionResult(
        states=tuple(states),
        steering=np.asarray(steering, dtype=float),
        propagation_distance=np.asarray(distances, dtype=float),
        x2_position_residual=np.asarray(position_residuals, dtype=float),
        psi2_residual=np.asarray(yaw_residuals, dtype=float),
        success=False,
        failure_index=failure_index,
        failure_reason=reason,
        initial_x2_position_residual=initial_position_residual,
        initial_psi2_residual=initial_yaw_residual,
        max_x2_position_residual=max(
            [initial_position_residual, *position_residuals]
        ),
        max_psi2_residual=max(
            [initial_yaw_residual, *yaw_residuals]
        ),
        max_state_replay_residual=max_state_replay_residual,
        max_abs_steering=max(
            (abs(value) for value in steering), default=0.0
        ),
        max_abs_gamma=max(gamma, default=0.0),
    )


def _finite_state(state: PlannerState) -> bool:
    return all(
        math.isfinite(value)
        for value in (state.x1, state.y1, state.psi1, state.psi2)
    )


def _validate_parameters(
    maximum_steering,
    max_abs_gamma,
    position_tolerance,
    yaw_tolerance,
    replay_tolerance,
    minimum_interval_length,
    propagation_distance_tolerance,
    maximum_distance,
    iteration_limit,
    convergence_tolerance,
):
    positive = {
        "maximum_steering": maximum_steering,
        "max_abs_gamma": max_abs_gamma,
        "x2_position_tolerance": position_tolerance,
        "psi2_tolerance": yaw_tolerance,
        "replay_tolerance": replay_tolerance,
        "minimum_interval_length": minimum_interval_length,
        "propagation_distance_tolerance": propagation_distance_tolerance,
        "max_x1_travel_per_interval": maximum_distance,
        "solver_convergence_tolerance": convergence_tolerance,
    }
    for name, value in positive.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0.0
        ):
            return f"{name} must be finite and positive"
    if maximum_steering >= 0.5 * math.pi:
        return "maximum_steering must be less than pi/2"
    if max_abs_gamma > math.pi:
        return "max_abs_gamma must not exceed pi"
    if propagation_distance_tolerance > maximum_distance:
        return "propagation_distance_tolerance must not exceed maximum distance"
    if (
        isinstance(iteration_limit, bool)
        or not isinstance(iteration_limit, int)
        or iteration_limit <= 0
    ):
        return "solver_iteration_limit must be a positive integer"
    return ""
