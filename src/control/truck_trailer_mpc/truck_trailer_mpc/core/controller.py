"""Controller orchestration for joint steering and velocity MPC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import TruckTrailerMpcConfig
from .error_state_cost import (
    build_error_state_multi_input_qp_problem,
    physical_state_to_error_state,
)
from .geometry import measurement_from_state
from .math_utils import wrap_to_pi_float
from .models import build_affine_model
from .path_reference import PathReference
from .planned_tracking import planned_tracking_reference, rollout_prediction
from .qp_solver import QpSolver
from .reference_builder import generate_reference
from .two_input_model import build_affine_v1_input_model


@dataclass(frozen=True)
class ControllerCommand:
    """Physical command produced by one MPC step."""

    delta: float
    V1: float


@dataclass(frozen=True)
class ControllerOutput:
    """Controller result, metadata, and next reference search index."""

    command: ControllerCommand
    debug: dict
    search_start_idx: int


class TruckTrailerMpcController:
    """Path-aligned error-state MPC with physical ``u = [delta, V1]``."""

    def __init__(self, config: TruckTrailerMpcConfig | None = None, solver: QpSolver | None = None):
        self.config = config or TruckTrailerMpcConfig()
        self.solver = solver or QpSolver()

    def step(
        self,
        state,
        delta_prev: float,
        V1_reference: float,
        path_reference: PathReference,
        search_start_idx: int = 0,
        measured_V1: float | None = None,
        measured_delta: float | None = None,
        speed_limit_mps: float | None = None,
    ) -> ControllerOutput:
        """Run one joint steering/speed MPC step.

        The physical prediction remains ``[X2,Y2,psi2,gamma]``. Only its cost
        is projected into ``[e_y,e_psi,e_gamma]`` at each reference stage.
        ``delta_prev`` contains the last commanded steering (and optionally
        speed) for input-rate constraints. Pass wheel feedback separately as
        ``measured_delta`` for the measured-state model.
        """
        config = self.config
        previous_input = np.asarray(delta_prev, dtype=float).reshape(-1)
        if previous_input.size not in (1, 2):
            raise ValueError("previous input must contain delta, optionally followed by V1")
        delta_previous = float(previous_input[0])
        delta_measured = (delta_previous if measured_delta is None
                          else _finite_float(measured_delta, "measured_delta"))
        X = np.asarray(state, dtype=float).reshape(4).copy()
        X[2] = wrap_to_pi_float(float(X[2]))
        X[3] = wrap_to_pi_float(float(X[3]))
        V1_reference = _finite_float(V1_reference, "V1_reference")
        if speed_limit_mps is not None:
            speed_limit_mps = _finite_float(speed_limit_mps, 'speed_limit_mps')
            if speed_limit_mps < 0:
                raise ValueError('speed_limit_mps must be nonnegative')
            V1_reference = float(np.clip(V1_reference, -speed_limit_mps, speed_limit_mps))
            if path_reference.velocity is not None:
                from dataclasses import replace
                path_reference = replace(path_reference, velocity=np.clip(
                    path_reference.velocity, -speed_limit_mps, speed_limit_mps))
        V1_measured = (
            V1_reference if measured_V1 is None else _finite_float(measured_V1, "measured_V1")
        )
        V1_previous = float(previous_input[1]) if previous_input.size == 2 else V1_measured
        V1_linearization = V1_measured
        if abs(V1_linearization) <= np.finfo(float).eps and V1_reference != 0.0:
            V1_linearization = V1_reference

        measurement = measurement_from_state(X, V1_measured, config.geom)
        active_label, active_idx = _active_label_from_nearest_path_sample(
            X, path_reference, search_start_idx
        )
        model = build_affine_v1_input_model(X, delta_measured, V1_linearization, config)

        # Retain closest-point/lookahead diagnostics and the legacy lookahead
        # mode. Planned mode replaces the stage references and QP prediction
        # below with a matched preview and nonlinear nominal rollout.
        reference_model = build_affine_model(X, delta_measured, V1_linearization, config)
        ref = generate_reference(
            X,
            reference_model.Ad,
            reference_model.Bd,
            reference_model.Wd,
            np.array([delta_measured]),
            V1_linearization,
            active_label,
            path_reference,
            config,
        )
        V1_ref_horizon, V1_ref_indices = _velocity_reference_horizon(
            ref, path_reference, active_label, V1_reference
        )
        U_ref = np.vstack([np.zeros(config.N), V1_ref_horizon])
        V1_lower, V1_upper = _speed_bounds(config, path_reference, active_idx)
        # The rate limit is measured from the previous command, so start it
        # inside the allowed gear or the QP is infeasible after a gear lock.
        V1_previous = float(np.clip(V1_previous, V1_lower, V1_upper))
        if speed_limit_mps is not None:
            V1_lower, V1_upper = max(V1_lower, -speed_limit_mps), min(V1_upper, speed_limit_mps)
        u_previous = np.array([delta_previous, V1_previous])
        prediction_matrices = None
        nominal_states, nominal_inputs = None, None
        if config.gamma_reference_mode == "planned":
            ref, U_ref, V1_ref_indices = planned_tracking_reference(
                X, ref, path_reference, active_label, V1_reference, config
            )
            V1_ref_horizon = U_ref[1]
            prediction_matrices, nominal_states, nominal_inputs = rollout_prediction(
                X, U_ref, u_previous, np.array([config.umin, V1_lower]),
                np.array([config.umax, V1_upper]), config,
            )
        motion_sign = float(np.sign(V1_ref_horizon[0]) or np.sign(V1_reference) or 1.0)
        Q, weight_mode = config.weights_for_mode(motion_sign)
        problem, error_prediction = build_error_state_multi_input_qp_problem(
            model.Ad,
            model.Bd,
            model.Wd,
            Q,
            config.R,
            config.P,
            config.N,
            u_previous,
            X,
            ref,
            U_ref,
            np.array([config.umin, V1_lower]),
            np.array([config.umax, V1_upper]),
            np.array([config.delta_umin, config.V1_rate_min]),
            np.array([config.delta_umax, config.V1_rate_max]),
            prediction_matrices=prediction_matrices,
        )
        solution = self.solver.solve(problem)
        u_plan = solution.U.reshape((config.nu, config.N), order="F")
        # The solver meets bounds only to its tolerance; a -1e-5 m/s command on a
        # forward path would still ask for the other gear.
        command = ControllerCommand(
            delta=float(u_plan[0, 0]), V1=float(np.clip(u_plan[1, 0], V1_lower, V1_upper))
        )
        error_state = physical_state_to_error_state(
            X, ref.X_ref0, ref.Y_ref0, ref.theta_ref0, ref.gamma_ref
        )
        debug = {
            "measurement": measurement,
            "model": model,
            "reference_model": reference_model,
            "prediction_mode": "planned_rollout" if prediction_matrices is not None else "measured_affine",
            "nominal_states": nominal_states,
            "nominal_inputs": nominal_inputs,
            "delta_measured": delta_measured,
            "delta_previous_command": delta_previous,
            "ref": ref,
            "u_plan": u_plan,
            "u_reference": U_ref,
            "error_state": error_state,
            "error_prediction": error_prediction,
            "cost_formulation": "path_aligned_3_state_error",
            "V1_reference_horizon": V1_ref_horizon,
            "V1_reference_indices": V1_ref_indices,
            "V1_reference": V1_reference,
            "V1_measured": V1_measured,
            "V1_linearization": V1_linearization,
            "V1_bounds": (V1_lower, V1_upper),
            "weight_mode": weight_mode,
            "active_label": active_label,
            "active_path_idx": active_idx,
            "solver": solution,
            "solver_status": solution.status,
            "solver_iterations": solution.iterations,
            "solver_objective": solution.objective,
        }
        return ControllerOutput(command=command, debug=debug, search_start_idx=int(ref.i0))


def _velocity_reference_horizon(ref, path: PathReference, label: float, fallback: float):
    """Pair each projected state reference with its synchronized path speed."""
    if path.velocity is None:
        return np.full(ref.X_des.size, float(fallback)), np.full(ref.X_des.size, -1, dtype=int)
    candidates = np.flatnonzero(path.label == label)
    if candidates.size == 0:
        return np.full(ref.X_des.size, float(fallback)), np.full(ref.X_des.size, -1, dtype=int)
    indices = np.empty(ref.X_des.size, dtype=int)
    for stage in range(ref.X_des.size):
        distances = np.hypot(
            path.x[candidates] - float(ref.X_des[stage]),
            path.y[candidates] - float(ref.Y_des[stage]),
        )
        indices[stage] = int(candidates[int(np.argmin(distances))])
    return np.asarray(path.velocity[indices], dtype=float), indices


def _speed_bounds(config, path: PathReference, active_idx: int) -> tuple[float, float]:
    """V1 bounds, optionally restricted to the gear of the active path sample."""
    lower, upper = float(config.V1_min_mps), float(config.V1_max_mps)
    if not getattr(config, "lock_speed_to_path_direction", False):
        return lower, upper
    index = int(np.clip(active_idx, 0, path.length - 1))
    within = getattr(config, "speed_direction_lock_distance_m", None)
    if within is not None:
        segment_end = int(np.flatnonzero(path.label == path.label[index])[-1])
        if float(path.s[segment_end] - path.s[index]) > float(within):
            return lower, upper
    direction = float(path.direction[index])
    if direction > 0.0:
        return max(lower, 0.0), upper
    if direction < 0.0:
        return lower, min(upper, 0.0)
    return lower, upper


def _active_label_from_nearest_path_sample(
    X, path: PathReference, search_start_idx: int
) -> tuple[float, int]:
    start_idx = int(np.clip(search_start_idx, 0, path.length - 1))
    distances = np.hypot(path.x[start_idx:] - float(X[0]), path.y[start_idx:] - float(X[1]))
    idx = start_idx + int(np.argmin(distances))
    return float(path.label[idx]), idx


def _finite_float(value, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result
