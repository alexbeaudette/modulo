"""Two-input error-state MPC variants with physical V1 speed control."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

try:
    import scipy.sparse as sp
except ImportError:  # pragma: no cover - exercised on minimal installs
    sp = None

from .Error_State_Lateral_MPC import (
    ErrorStatePrediction,
    ErrorStateQpProblem,
    build_error_state_prediction_terms,
    normalize_error_state_weight,
    physical_state_to_error_state,
)
from .config import FourStateMpcConfig
from .error_state_slack_mpc import (
    ErrorStateSlackQpProblem,
    ErrorStateSlackSettings,
    apply_soft_band_weight_scaling,
    build_error_state_slack_settings,
    build_harsh_turn_supervisor_config,
    build_slack_augmented_problem,
    build_slack_debug,
    decide_supervisor_mode,
)
from .four_state_mpc import ControllerCommand, ControllerOutput, _active_label_from_nearest_path_sample
from .geometry import measurement_from_state
from .math_utils import clamp, wrap_to_pi_float
from .models import build_affine_v1_input_model
from .path_reference import PathReference
from .qp_solver import (
    QpSolver,
    build_multi_input_constraints,
    build_multi_input_rate_operator,
    build_prediction_matrices,
    normalize_input_weight,
    normalize_stagewise_input,
)
from .reference_builder import ReferenceHorizon, generate_reference


NU_V1 = 2


@dataclass(frozen=True)
class V1ReferencePlan:
    """Stagewise V1 references, bounds, and diagnostics for the two-input MPC."""

    U_ref: np.ndarray
    V1_ref: np.ndarray
    V1_ref_raw: np.ndarray
    delta_ref: np.ndarray
    delta_ref_target: float
    V1_ref_nominal: float
    V1_ref_effective: float
    V1_ref_adaptive: dict
    V1_profile_current: dict
    V1_profile: dict
    V1_min_profile: np.ndarray
    V1_max_profile: np.ndarray
    V1_rate_limit: float
    V1_profile_active: np.ndarray
    V1_profile_combined_scale: float
    V1_adaptive_speed_scale: float
    V1_adaptive_trigger: str
    station_preview_speed_mps: float


class ErrorStateV1MpcController:
    """Error-state MPC that optimizes physical ``u = [delta_f, V1]``."""

    def __init__(self, config: FourStateMpcConfig | None = None, solver: QpSolver | None = None):
        self.config = config or FourStateMpcConfig()
        self.solver = solver or QpSolver.from_config(self.config)

    def step(
        self,
        state,
        delta_prev,
        V1_reference: float,
        path_reference: PathReference,
        search_start_idx: int = 0,
        measured_V1: float | None = None,
        *,
        planned_steering_rad: float | None = None,
    ) -> ControllerOutput:
        return _run_error_state_v1_step(
            self.config,
            self.solver,
            state,
            delta_prev,
            V1_reference,
            path_reference,
            search_start_idx,
            slack_settings=None,
            supervisor_decision=None,
            measured_V1=measured_V1,
            planned_steering_rad=planned_steering_rad,
        )


class ErrorStateSlackV1MpcController:
    """Slack-augmented two-input V1 error-state MPC."""

    def __init__(self, config: FourStateMpcConfig | None = None, solver: QpSolver | None = None):
        self.config = config or FourStateMpcConfig()
        self.solver = solver or QpSolver.from_config(self.config)

    def step(
        self,
        state,
        delta_prev,
        V1_reference: float,
        path_reference: PathReference,
        search_start_idx: int = 0,
        measured_V1: float | None = None,
    ) -> ControllerOutput:
        return _run_error_state_v1_step(
            self.config,
            self.solver,
            state,
            delta_prev,
            V1_reference,
            path_reference,
            search_start_idx,
            slack_settings=build_error_state_slack_settings(self.config),
            supervisor_decision=None,
            measured_V1=measured_V1,
        )


class SupervisedErrorStateSlackV1MpcController:
    """Supervisor wrapper around the slack two-input V1 controller."""

    def __init__(self, config: FourStateMpcConfig | None = None, solver: QpSolver | None = None):
        self.config = config or FourStateMpcConfig()
        self.solver = solver or QpSolver.from_config(self.config)

    def step(
        self,
        state,
        delta_prev,
        V1_reference: float,
        path_reference: PathReference,
        search_start_idx: int = 0,
        measured_V1: float | None = None,
    ) -> ControllerOutput:
        X = _normalize_state(state)
        decision = decide_supervisor_mode(X, path_reference, search_start_idx, self.config)
        step_config = build_harsh_turn_supervisor_config(self.config) if decision.active else self.config
        return _run_error_state_v1_step(
            step_config,
            self.solver,
            X,
            delta_prev,
            V1_reference,
            path_reference,
            search_start_idx,
            slack_settings=build_error_state_slack_settings(step_config),
            supervisor_decision=decision,
            measured_V1=measured_V1,
        )


def _steering_reference(ref, planned_steering_rad, config):
    """Use the current planned tire angle as the target of the existing rate ramp."""
    if planned_steering_rad is None:
        return ref
    angle = float(planned_steering_rad)
    if not np.isfinite(angle) or not config.umin - 1e-6 <= angle <= config.umax + 1e-6:
        raise ValueError("Invalid planned baseline steering angle")
    # Direct steering has no curvature inversion. Express tan(angle) over unity.
    return replace(
        ref, delta_ref=clamp(angle, config.umin, config.umax), delta_ref_raw=angle,
        delta_ref_tan_raw=float(np.tan(angle)), delta_ref_denominator=1.0, delta_ref_valid=True,
    )


def _run_error_state_v1_step(
    config: FourStateMpcConfig,
    solver: QpSolver,
    state,
    delta_prev,
    V1_reference: float,
    path_reference: PathReference,
    search_start_idx: int,
    slack_settings: ErrorStateSlackSettings | None,
    supervisor_decision,
    measured_V1: float | None = None,
    planned_steering_rad: float | None = None,
) -> ControllerOutput:
    X = _normalize_state(state)
    V1_reference = float(V1_reference)
    u_prev = normalize_previous_v1_input(delta_prev, V1_reference)
    active_label, active_idx = _active_label_from_nearest_path_sample(X, path_reference, search_start_idx)
    V1_effective, adaptive = compute_effective_V1_reference(X, V1_reference, path_reference, config, search_start_idx)
    V1_measured = _normalize_measured_v1(measured_V1)
    V1_linearization_seed = u_prev[1] if V1_measured is None else V1_measured
    V1_linearization = choose_v1_linearization_speed(
        V1_linearization_seed, V1_effective, config
    )
    measurement = measurement_from_state(X, V1_linearization, config.geom)
    model = build_affine_v1_input_model(X, u_prev[0], V1_linearization, config)
    ref = generate_reference(X, model.Ad, model.Bd, model.Wd, u_prev, V1_effective, active_label, path_reference, config)
    ref = _steering_reference(ref, planned_steering_rad, config)
    v1_ref = build_v1_reference_plan(X, u_prev, V1_reference, V1_effective, adaptive, ref, path_reference, config)
    gamma_source_isolation = verify_gamma_source_isolation(
        X,
        model,
        u_prev,
        V1_reference,
        V1_effective,
        adaptive,
        active_label,
        path_reference,
        config,
        ref,
        v1_ref,
        planned_steering_rad=planned_steering_rad,
    )
    motion_sign = float(np.sign(V1_effective) or np.sign(V1_reference) or 1.0)
    Q, weight_mode = config.weights_for_mode(motion_sign)

    if slack_settings is None:
        problem = build_error_state_v1_qp_problem(
            model.Ad,
            model.Bd,
            model.Wd,
            Q,
            config.R_v1,
            config.P_v1,
            config.N,
            u_prev,
            X,
            ref,
            v1_ref.U_ref,
            np.vstack([config.umin * np.ones(config.N), v1_ref.V1_min_profile]),
            np.vstack([config.umax * np.ones(config.N), v1_ref.V1_max_profile]),
            np.array([config.delta_umin, -v1_ref.V1_rate_limit]),
            np.array([config.delta_umax, v1_ref.V1_rate_limit]),
        )
        solution = solver.solve(problem)
        decision_stack = np.asarray(solution.U, dtype=float).reshape(-1)
        u_stack = decision_stack
        slack_plan = None
    else:
        problem = build_error_state_v1_slack_qp_problem(
            model.Ad,
            model.Bd,
            model.Wd,
            Q,
            config.R_v1,
            config.P_v1,
            config.N,
            u_prev,
            X,
            ref,
            v1_ref.U_ref,
            np.vstack([config.umin * np.ones(config.N), v1_ref.V1_min_profile]),
            np.vstack([config.umax * np.ones(config.N), v1_ref.V1_max_profile]),
            np.array([config.delta_umin, -v1_ref.V1_rate_limit]),
            np.array([config.delta_umax, v1_ref.V1_rate_limit]),
            slack_settings,
        )
        solution = solver.solve(problem)
        decision_stack = np.asarray(solution.U, dtype=float).reshape(-1)
        u_stack = decision_stack[: problem.num_inputs]
        slack_stack = decision_stack[problem.num_inputs : problem.num_inputs + problem.num_slack]
        slack_plan = slack_stack.reshape((3, config.N), order="F")

    u_plan = u_stack.reshape((NU_V1, config.N), order="F")
    delta_cmd = float(u_plan[0, 0])
    V1_cmd = float(u_plan[1, 0])
    command = ControllerCommand(delta=delta_cmd, V1=V1_cmd)
    current_error = physical_state_to_error_state(X, ref.X_ref0, ref.Y_ref0, ref.theta_ref0, ref.gamma_ref, ref.tracking_point, ref.tracking_length_m)
    V2_runtime = predicted_trailer_speed(V1_cmd, delta_cmd, float(X[3]), config)
    debug = {
        "measurement": measurement,
        "model": model,
        "ref": ref,
        "u_plan": u_plan,
        "decision_stack": decision_stack,
        "weight_mode": weight_mode,
        "active_label": active_label,
        "active_path_idx": active_idx,
        "error_state": current_error,
        "error_prediction": problem.error_prediction,
        "cost_formulation": "path_aligned_3_state_error_v1" if slack_settings is None else "path_aligned_3_state_error_slack_v1",
        "solver": solution,
        "solver_status": solution.status,
        "solver_iterations": solution.iterations,
        "solver_objective": solution.objective,
        "V1_cmd": V1_cmd,
        "V1_previous_command": float(u_prev[1]),
        "V1_measured": V1_measured,
        "V1_linearization": V1_linearization,
        "V1_ref": float(v1_ref.V1_ref[0]),
        "V1_reference": float(v1_ref.V1_ref[0]),
        "V1_ref_nominal": v1_ref.V1_ref_nominal,
        "V1_ref_effective": v1_ref.V1_ref_effective,
        "V1_ref_adaptive": v1_ref.V1_ref_adaptive,
        "V1_profile_current": v1_ref.V1_profile_current,
        "V1_profile": v1_ref.V1_profile,
        "V1_min": float(v1_ref.V1_min_profile[0]),
        "V1_max": float(v1_ref.V1_max_profile[0]),
        "V1_min_profile": v1_ref.V1_min_profile,
        "V1_max_profile": v1_ref.V1_max_profile,
        "V1_rate_limit": v1_ref.V1_rate_limit,
        "V1_profile_active": bool(v1_ref.V1_profile_active[0]),
        "V1_profile_combined_scale": v1_ref.V1_profile_combined_scale,
        "V1_adaptive_speed_scale": v1_ref.V1_adaptive_speed_scale,
        "V1_adaptive_trigger": v1_ref.V1_adaptive_trigger,
        "V2_predicted_or_runtime": V2_runtime,
        "station_preview_speed_mps": v1_ref.station_preview_speed_mps,
        "delta_ref": float(v1_ref.delta_ref[0]),
        "delta_ref_target": ref.delta_ref,
        "steering_reference_source": "rolling_plan" if planned_steering_rad is not None else "controller_generated",
        "delta_ref_raw": ref.delta_ref_raw,
        "delta_ref_tan_raw": ref.delta_ref_tan_raw,
        "delta_ref_denominator": ref.delta_ref_denominator,
        "delta_ref_valid": ref.delta_ref_valid,
        "kappa_preview": ref.kappa_preview,
        "sT_unclamped": ref.sT_unclamped,
        "preview_clamped": ref.preview_clamped,
        "endpoint_clamped": ref.endpoint_clamped,
        "continuation_used": ref.continuation_used,
        "continuation_length_m": ref.continuation_length_m,
        "kappa_source_idx": ref.kappa_source_idx,
        "gamma_lookahead_nominal_m": ref.gamma_lookahead_nominal_m,
        "gamma_preview_distance_m": ref.gamma_preview_distance_m,
        "path_is_terminal": ref.path_is_terminal,
        "path_stop_at_end": ref.path_stop_at_end,
        "U_ref": v1_ref.U_ref,
        "gamma_source_isolation": gamma_source_isolation,
    }
    if slack_plan is not None:
        debug.update(
            {
                "slack_settings": problem.slack_settings,
                "slack_plan": slack_plan,
                "slack_y": slack_plan[0],
                "slack_psi": slack_plan[1],
                "slack_gamma": slack_plan[2],
                **build_slack_debug(slack_plan, problem.slack_settings.active_tolerance),
            }
        )
    if supervisor_decision is not None:
        debug.update(
            {
                "supervisor_mode": supervisor_decision.mode,
                "supervisor_active": supervisor_decision.active,
                "supervisor_trigger": supervisor_decision.trigger,
                "supervisor_decision": supervisor_decision,
            }
        )
    return ControllerOutput(command=command, debug=debug, search_start_idx=int(ref.i0))


def verify_gamma_source_isolation(
    X,
    model,
    u_prev,
    V1_reference: float,
    V1_effective: float,
    adaptive: dict,
    active_label: float,
    path: PathReference,
    config: FourStateMpcConfig,
    selected_ref: ReferenceHorizon,
    selected_v1_ref: V1ReferencePlan,
    planned_steering_rad: float | None = None,
) -> dict:
    """Assert before solving that changing source changes gamma references only."""
    alternate_source = (
        "rolling_plan" if config.gamma_reference_source == "controller_generated" else "controller_generated"
    )
    alternate_config = replace(config, gamma_reference_source=alternate_source)
    alternate_ref = generate_reference(
        X,
        model.Ad,
        model.Bd,
        model.Wd,
        u_prev,
        V1_effective,
        active_label,
        path,
        alternate_config,
    )
    alternate_ref = _steering_reference(alternate_ref, planned_steering_rad, alternate_config)
    alternate_v1_ref = build_v1_reference_plan(
        X,
        u_prev,
        V1_reference,
        V1_effective,
        adaptive,
        alternate_ref,
        path,
        alternate_config,
    )

    array_pairs = {
        "trailer_x": (selected_ref.X_des, alternate_ref.X_des),
        "trailer_y": (selected_ref.Y_des, alternate_ref.Y_des),
        "trailer_heading": (selected_ref.theta_des, alternate_ref.theta_des),
        "station": (selected_ref.reference_station_horizon, alternate_ref.reference_station_horizon),
        "path_index": (selected_ref.reference_index_horizon, alternate_ref.reference_index_horizon),
        "steering_reference": (selected_v1_ref.delta_ref, alternate_v1_ref.delta_ref),
        "speed_reference": (selected_v1_ref.V1_ref, alternate_v1_ref.V1_ref),
        "raw_speed_reference": (selected_v1_ref.V1_ref_raw, alternate_v1_ref.V1_ref_raw),
        "input_reference": (selected_v1_ref.U_ref, alternate_v1_ref.U_ref),
    }
    for name, (selected, alternate) in array_pairs.items():
        if not np.array_equal(selected, alternate):
            raise AssertionError(f"gamma_reference_source changed non-gamma reference {name}")

    scalar_pairs = {
        "curvature_reference": (selected_ref.kappa_preview, alternate_ref.kappa_preview),
        "steering_target": (selected_ref.delta_ref, alternate_ref.delta_ref),
        "raw_steering_target": (selected_ref.delta_ref_raw, alternate_ref.delta_ref_raw),
        "steering_tangent": (selected_ref.delta_ref_tan_raw, alternate_ref.delta_ref_tan_raw),
        "steering_denominator": (selected_ref.delta_ref_denominator, alternate_ref.delta_ref_denominator),
    }
    for name, (selected, alternate) in scalar_pairs.items():
        if selected != alternate:
            raise AssertionError(f"gamma_reference_source changed non-gamma reference {name}")
    if selected_ref.delta_ref_valid != alternate_ref.delta_ref_valid:
        raise AssertionError("gamma_reference_source changed steering reference validity")

    wrapped_difference = (
        np.asarray(selected_ref.gamma_ref_horizon) - np.asarray(alternate_ref.gamma_ref_horizon) + np.pi
    ) % (2.0 * np.pi) - np.pi
    return {
        "selected_source": str(config.gamma_reference_source),
        "compared_source": alternate_source,
        "selected_source_used": selected_ref.gamma_reference_source_used,
        "compared_source_used": alternate_ref.gamma_reference_source_used,
        "non_gamma_references_identical": True,
        "max_wrapped_gamma_difference_rad": float(np.max(np.abs(wrapped_difference))),
    }


def build_error_state_v1_qp_problem(
    Ad,
    Bd,
    Wd,
    Q,
    R,
    P,
    N,
    U0,
    X0,
    ref: ReferenceHorizon,
    U_ref,
    umin,
    umax,
    delta_umin,
    delta_umax,
) -> ErrorStateQpProblem:
    Ax, Bu, D = build_prediction_matrices(Ad, Bd, Wd, N)
    error_prediction = build_error_state_prediction_terms(Ax, Bu, D, ref)
    H, f, _ = build_error_state_v1_cost_terms(error_prediction, Q, R, P, N, U0, X0, U_ref)
    T, t0, lb_u, ub_u, lbA, ubA = build_multi_input_constraints(Bd, N, U0, umin, umax, delta_umin, delta_umax)
    nU = int(lb_u.size)
    if sp is None:
        A = np.vstack([np.eye(nU), T])
    else:
        A = sp.vstack([sp.eye(nU, format="csc"), sp.csc_matrix(T)], format="csc")
    return ErrorStateQpProblem(
        H=H,
        f=f,
        A=A,
        lower=np.concatenate([lb_u, lbA]),
        upper=np.concatenate([ub_u, ubA]),
        Ax=Ax,
        Bu=Bu,
        D=D,
        rate_operator=T,
        rate_offset=t0,
        error_prediction=error_prediction,
    )


def build_error_state_v1_slack_qp_problem(
    Ad,
    Bd,
    Wd,
    Q,
    R,
    P,
    N,
    U0,
    X0,
    ref: ReferenceHorizon,
    U_ref,
    umin,
    umax,
    delta_umin,
    delta_umax,
    slack_settings: ErrorStateSlackSettings,
) -> ErrorStateSlackQpProblem:
    Ax, Bu, D = build_prediction_matrices(Ad, Bd, Wd, N)
    error_prediction = build_error_state_prediction_terms(Ax, Bu, D, ref)
    H_u, f_u, error_free_response = build_error_state_v1_cost_terms(
        error_prediction, Q, R, P, N, U0, X0, U_ref, slack_settings
    )
    T, _, lb_u, ub_u, lbA, ubA = build_multi_input_constraints(Bd, N, U0, umin, umax, delta_umin, delta_umax)
    return build_slack_augmented_problem(
        H_u,
        f_u,
        error_prediction,
        error_free_response,
        T,
        lb_u,
        ub_u,
        lbA,
        ubA,
        Ax,
        Bu,
        D,
        slack_settings,
    )


def build_error_state_v1_cost_terms(
    error_prediction: ErrorStatePrediction,
    Q,
    R,
    P,
    N,
    U0,
    X0,
    U_ref,
    slack_settings: ErrorStateSlackSettings | None = None,
):
    Qe = normalize_error_state_weight(Q)
    if slack_settings is not None:
        Qe = apply_soft_band_weight_scaling(Qe, slack_settings)
    Qbar = np.kron(np.eye(N), Qe)
    Rbar = np.kron(np.eye(N), normalize_input_weight(R, NU_V1, "R"))
    Pbar = np.kron(np.eye(N), normalize_input_weight(P, NU_V1, "P"))
    T = build_multi_input_rate_operator(N, NU_V1)
    t0 = np.zeros(N * NU_V1)
    t0[:NU_V1] = np.asarray(U0, dtype=float).reshape(NU_V1)
    U_ref_stack = normalize_stagewise_input(U_ref, NU_V1, N, "U_ref").reshape(N * NU_V1, order="F")
    X0 = np.asarray(X0, dtype=float).reshape(4)
    error_free_response = error_prediction.error_Ax @ X0 + error_prediction.error_D
    H = 2.0 * (error_prediction.error_Bu.T @ Qbar @ error_prediction.error_Bu + Rbar + T.T @ Pbar @ T)
    H = 0.5 * (H + H.T)
    f = 2.0 * (error_prediction.error_Bu.T @ Qbar @ error_free_response - Rbar @ U_ref_stack - T.T @ Pbar @ t0)
    return H, f, error_free_response


def normalize_previous_v1_input(delta_prev, V1_reference: float) -> np.ndarray:
    values = np.asarray(delta_prev, dtype=float).reshape(-1)
    if values.size == 1:
        return np.array([float(values[0]), float(V1_reference)], dtype=float)
    if values.size >= 2:
        return np.array([float(values[0]), float(values[1])], dtype=float)
    raise ValueError("previous input must contain delta_f, optionally followed by V1")


def _normalize_measured_v1(measured_V1: float | None) -> float | None:
    if measured_V1 is None:
        return None
    value = float(measured_V1)
    if not np.isfinite(value):
        raise ValueError("measured V1 must be finite")
    return value


def choose_v1_linearization_speed(V1_prev: float, V1_ref: float, config: FourStateMpcConfig) -> float:
    threshold = abs(float(config.V1_profile_stop_tolerance_mps))
    if abs(float(V1_prev)) >= threshold:
        return float(V1_prev)
    return float(V1_ref)


def build_v1_reference_plan(
    X,
    u_prev,
    V1_reference_nominal: float,
    V1_reference_effective: float,
    adaptive: dict,
    ref: ReferenceHorizon,
    path: PathReference,
    config: FourStateMpcConfig,
) -> V1ReferencePlan:
    N = int(config.N)
    U_ref = np.zeros((NU_V1, N), dtype=float)
    V1_ref = np.zeros(N, dtype=float)
    V1_ref_raw = np.zeros(N, dtype=float)
    delta_ref = np.zeros(N, dtype=float)
    profile = initialize_V1_profile_log(N)
    s0 = float(path.s[min(max(int(ref.i0), 0), path.length - 1)])
    station_preview_speed = abs(predicted_trailer_speed(V1_reference_effective, float(u_prev[0]), float(X[3]), config))
    station_step = station_preview_speed * float(config.Ts)
    rate_limit = float(config.Ts) * abs(float(config.V1_rate_max_mps2))
    previous_speed_ref = float(u_prev[1])
    previous_delta_ref = float(u_prev[0])
    for stage_idx in range(N):
        station = clamp(s0 + (stage_idx + 1) * station_step, float(path.s[0]), float(path.s[-1]))
        nearest_idx = int(np.argmin(np.abs(path.s - station)))
        geo_scale = compute_geometry_V1_scale(float(path.kappa[nearest_idx]), config)
        profiled, profile_k = apply_start_end_V1_profile(V1_reference_effective * geo_scale, path, config, station)
        rate_feasible = rate_feasible_speed_reference(previous_speed_ref, profiled, rate_limit)
        delta_rate_feasible = previous_delta_ref + clamp(
            ref.delta_ref - previous_delta_ref, float(config.delta_umin), float(config.delta_umax)
        )
        V1_ref_raw[stage_idx] = profiled
        V1_ref[stage_idx] = rate_feasible
        delta_ref[stage_idx] = delta_rate_feasible
        U_ref[:, stage_idx] = [delta_rate_feasible, rate_feasible]
        previous_speed_ref = rate_feasible
        previous_delta_ref = delta_rate_feasible
        write_V1_profile_log(profile, stage_idx, profile_k)
    _, current_profile = apply_start_end_V1_profile(V1_reference_effective, path, config, s0)
    V1_min_profile, V1_max_profile = compute_stagewise_directional_V1_bounds(V1_ref, V1_reference_effective, profile, config)
    return V1ReferencePlan(
        U_ref=U_ref,
        V1_ref=V1_ref,
        V1_ref_raw=V1_ref_raw,
        delta_ref=delta_ref,
        delta_ref_target=float(ref.delta_ref),
        V1_ref_nominal=float(V1_reference_nominal),
        V1_ref_effective=float(V1_reference_effective),
        V1_ref_adaptive=adaptive,
        V1_profile_current=current_profile,
        V1_profile=profile,
        V1_min_profile=V1_min_profile,
        V1_max_profile=V1_max_profile,
        V1_rate_limit=rate_limit,
        V1_profile_active=np.asarray(profile["active"], dtype=bool),
        V1_profile_combined_scale=float(current_profile["combined_scale"]),
        V1_adaptive_speed_scale=float(adaptive.get("speed_scale", 1.0)),
        V1_adaptive_trigger=str(adaptive.get("trigger", "disabled")),
        station_preview_speed_mps=float(station_preview_speed),
    )


def compute_effective_V1_reference(X, V1_reference_nominal: float, path: PathReference, config: FourStateMpcConfig, search_start_idx: int):
    tracking = compute_current_tracking_diagnostic(X, path, search_start_idx)
    adaptive = {
        "enabled": False,
        "nominal_reference": float(V1_reference_nominal),
        "effective_reference": float(V1_reference_nominal),
        "speed_scale": 1.0,
        "trigger": "disabled",
        "cross_track_error_m": tracking["cross_track_error_m"],
        "heading_error_rad": tracking["heading_error_rad"],
        "gamma_rad": float(X[3]),
        "cte_score": 0.0,
        "heading_score": 0.0,
        "gamma_score": 0.0,
    }
    if not bool(config.enable_adaptive_V1_reference):
        return float(V1_reference_nominal), adaptive
    adaptive["enabled"] = True
    adaptive["trigger"] = "nominal"
    min_scale = clamp(float(config.adaptive_V1_min_scale), 0.0, 1.0)
    adaptive["cte_score"] = ramp_score(abs(tracking["cross_track_error_m"]), config.adaptive_V1_cte_start_m, config.adaptive_V1_cte_full_m)
    adaptive["heading_score"] = ramp_score(abs(tracking["heading_error_rad"]), config.adaptive_V1_heading_start_rad, config.adaptive_V1_heading_full_rad)
    adaptive["gamma_score"] = ramp_score(abs(float(X[3])), config.adaptive_V1_gamma_start_rad, config.adaptive_V1_gamma_full_rad)
    scores = np.array([adaptive["cte_score"], adaptive["heading_score"], adaptive["gamma_score"]], dtype=float)
    dominant_idx = int(np.argmax(scores))
    dominant_score = float(scores[dominant_idx])
    if dominant_score > 0.0:
        adaptive["trigger"] = ["cross_track", "heading", "articulation"][dominant_idx]
    speed_scale = 1.0 - (1.0 - min_scale) * dominant_score
    V1_effective = apply_V1_speed_scale_with_bounds(V1_reference_nominal, speed_scale, config)
    adaptive["effective_reference"] = V1_effective
    adaptive["speed_scale"] = abs(V1_effective) / max(abs(float(V1_reference_nominal)), np.finfo(float).eps)
    return V1_effective, adaptive


def compute_current_tracking_diagnostic(X, path: PathReference, search_start_idx: int) -> dict:
    start = min(max(0, int(search_start_idx)), max(0, path.length - 1))
    distances = np.hypot(path.x[start:] - float(X[0]), path.y[start:] - float(X[1]))
    local_idx = int(np.argmin(distances)) if distances.size else 0
    idx = start + local_idx
    theta_ref = float(path.theta[idx])
    dx = float(X[0]) - float(path.x[idx])
    dy = float(X[1]) - float(path.y[idx])
    return {
        "ref_idx": idx,
        "cross_track_error_m": float(-np.sin(theta_ref) * dx + np.cos(theta_ref) * dy),
        "heading_error_rad": wrap_to_pi_float(float(X[2]) - theta_ref),
    }


def ramp_score(value: float, start_value: float, full_value: float) -> float:
    if float(full_value) <= float(start_value):
        return float(float(value) >= float(full_value))
    return clamp((float(value) - float(start_value)) / (float(full_value) - float(start_value)), 0.0, 1.0)


def apply_V1_speed_scale_with_bounds(V1_reference: float, speed_scale: float, config: FourStateMpcConfig) -> float:
    direction_sign = float(np.sign(V1_reference) or 1.0)
    min_abs = abs(float(config.V1_min_abs_mps))
    max_abs = abs(float(config.V1_max_abs_mps))
    scaled_abs = clamp(abs(float(V1_reference)) * float(speed_scale), min_abs, max_abs)
    return direction_sign * scaled_abs


def apply_start_end_V1_profile(V1_reference: float, path: PathReference, config: FourStateMpcConfig, station: float):
    enabled = bool(config.enable_start_end_V1_profile)
    station = clamp(float(station), float(path.s[0]), float(path.s[-1]))
    remaining = max(float(path.s[-1]) - station, 0.0)
    start_ramp = abs(float(config.V1_profile_start_ramp_m))
    end_ramp = abs(float(config.V1_profile_end_ramp_m))
    start_scale = 1.0
    end_scale = 1.0
    if enabled:
        if bool(path.is_terminal) and start_ramp > 0.0:
            start_scale = clamp(station / start_ramp, 0.0, 1.0)
        if bool(path.stop_at_end) and end_ramp > 0.0:
            end_scale = clamp(remaining / end_ramp, 0.0, 1.0)
    combined_scale = min(start_scale, end_scale)
    profiled = float(V1_reference) * combined_scale
    profile = {
        "enabled": enabled,
        "active": bool(enabled and combined_scale < 0.999),
        "station_m": station,
        "remaining_m": remaining,
        "start_scale": start_scale,
        "end_scale": end_scale,
        "combined_scale": combined_scale,
        "V1_reference_in": float(V1_reference),
        "V1_reference_profile": profiled,
    }
    return profiled, profile


def rate_feasible_speed_reference(previous: float, desired: float, rate_limit: float) -> float:
    """Move a speed reference by one admissible step, stopping before reversal."""
    previous = float(previous)
    desired = float(desired)
    limit = abs(float(rate_limit))
    if limit <= np.finfo(float).eps:
        return previous
    if previous * desired < 0.0:
        step = min(abs(previous), limit)
        return float(previous - np.sign(previous) * step)
    return float(previous + clamp(desired - previous, -limit, limit))


def initialize_V1_profile_log(num_stages: int) -> dict:
    return {
        "enabled": np.zeros(num_stages, dtype=bool),
        "active": np.zeros(num_stages, dtype=bool),
        "station_m": np.full(num_stages, np.nan),
        "remaining_m": np.full(num_stages, np.nan),
        "start_scale": np.full(num_stages, np.nan),
        "end_scale": np.full(num_stages, np.nan),
        "combined_scale": np.full(num_stages, np.nan),
        "V1_reference_in": np.full(num_stages, np.nan),
        "V1_reference_profile": np.full(num_stages, np.nan),
    }


def write_V1_profile_log(profile_log: dict, stage_idx: int, profile: dict) -> None:
    for key in profile_log:
        profile_log[key][stage_idx] = profile[key]


def compute_geometry_V1_scale(kappa_ref: float, config: FourStateMpcConfig) -> float:
    if not bool(config.enable_geometry_adaptive_V1_ref):
        return 1.0
    min_scale = clamp(float(config.geometry_adaptive_V1_min_scale), 0.0, 1.0)
    start = abs(float(config.geometry_adaptive_V1_kappa_start_1pm))
    full = abs(float(config.geometry_adaptive_V1_kappa_full_1pm))
    if full <= start:
        ramp = float(abs(float(kappa_ref)) >= full)
    else:
        ramp = clamp((abs(float(kappa_ref)) - start) / (full - start), 0.0, 1.0)
    return 1.0 - (1.0 - min_scale) * ramp


def compute_stagewise_directional_V1_bounds(V1_reference_profile, V1_direction_reference: float, profile: dict, config: FourStateMpcConfig):
    refs = np.asarray(V1_reference_profile, dtype=float).reshape(-1)
    min_abs = abs(float(config.V1_min_abs_mps))
    max_abs = abs(float(config.V1_max_abs_mps))
    if min_abs > max_abs:
        raise ValueError("V1_min_abs_mps must be less than or equal to V1_max_abs_mps.")
    direction_sign = float(np.sign(V1_direction_reference))
    if direction_sign == 0.0:
        finite = refs[np.isfinite(refs) & (refs != 0.0)]
        direction_sign = float(np.sign(finite[0])) if finite.size else 1.0
    active = np.asarray(profile.get("active", np.zeros(refs.size, dtype=bool)), dtype=bool).reshape(-1)
    lower = np.zeros(refs.size, dtype=float)
    upper = np.zeros(refs.size, dtype=float)
    for idx in range(refs.size):
        stage_sign = float(np.sign(refs[idx]))
        transition = bool(active[idx] or abs(refs[idx]) < min_abs)
        if stage_sign < 0.0:
            lower[idx] = -max_abs
            upper[idx] = 0.0 if transition else -min_abs
        elif stage_sign > 0.0:
            lower[idx] = 0.0 if transition else min_abs
            upper[idx] = max_abs
        else:
            lower[idx] = 0.0
            upper[idx] = 0.0
    return lower, upper


def predicted_trailer_speed(V1: float, delta_f: float, gamma: float, config: FourStateMpcConfig) -> float:
    geom = config.geom
    return float(V1) * (np.cos(float(gamma)) - (geom.L1c / geom.L1) * np.sin(float(gamma)) * np.tan(float(delta_f)))


def _normalize_state(state) -> np.ndarray:
    X = np.asarray(state, dtype=float).reshape(4).copy()
    X[2] = wrap_to_pi_float(float(X[2]))
    X[3] = wrap_to_pi_float(float(X[3]))
    return X
