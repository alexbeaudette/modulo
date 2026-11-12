"""Slack, soft-band, and supervisor variants for the error-state MPC."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

try:
    import scipy.sparse as sp
except ImportError:  # pragma: no cover - exercised on minimal installs
    sp = None

from .Error_State_Lateral_MPC import (
    ErrorStatePrediction,
    physical_state_to_error_state,
    build_error_state_prediction_terms,
    normalize_error_state_weight,
)
from .config import FourStateMpcConfig
from .four_state_mpc import (
    ControllerCommand,
    ControllerOutput,
    _active_label_from_nearest_path_sample,
)
from .geometry import measurement_from_state
from .math_utils import wrap_to_pi_float
from .models import build_affine_model
from .path_reference import PathReference
from .qp_solver import QpProblem, QpSolver, build_constraints, build_prediction_matrices
from .reference_builder import ReferenceHorizon, generate_reference


@dataclass(frozen=True)
class ErrorStateSlackSettings:
    """Normalized slack settings for the error stack [e_y, e_psi, e_gamma]."""

    mode: Literal["soft_bound", "soft_error_band"]
    error_soft_bounds: np.ndarray
    Ws: np.ndarray
    ws_linear: np.ndarray
    state_weight_scale: np.ndarray
    active_tolerance: float
    constraint_infinity: float


@dataclass(frozen=True)
class ErrorStateSlackQpProblem(QpProblem):
    """QP problem with slack variables appended after the steering plan."""

    error_prediction: ErrorStatePrediction
    slack_settings: ErrorStateSlackSettings
    num_inputs: int
    num_slack: int
    error_free_response: np.ndarray


@dataclass(frozen=True)
class SupervisorDecision:
    """Mode decision made by the direct-steering supervisor wrapper."""

    mode: str
    active: bool
    trigger: str
    cross_track_error_m: float
    gamma_abs_rad: float
    curvature_abs_1pm: float


class ErrorStateSlackLateralMpcController:
    """Four-state MPC using [e_y,e_psi,e_gamma] cost plus nonnegative slack."""

    def __init__(self, config: FourStateMpcConfig | None = None, solver: QpSolver | None = None):
        self.config = config or FourStateMpcConfig()
        self.solver = solver or QpSolver.from_config(self.config)

    def step(
        self,
        state,
        delta_prev: float,
        V1_reference: float,
        path_reference: PathReference,
        search_start_idx: int = 0,
    ) -> ControllerOutput:
        """Run one slack-augmented error-state MPC step."""
        return _run_error_state_slack_step(
            self.config,
            self.solver,
            state,
            delta_prev,
            V1_reference,
            path_reference,
            search_start_idx,
            supervisor_decision=None,
        )


class SupervisedErrorStateSlackLateralMpcController:
    """Supervisor wrapper around the slack error-state four-state MPC.

    The four-state Python controller commands physical truck steering directly.
    In harsh-turn mode this wrapper therefore strengthens gamma tracking and
    gamma slack cost rather than porting the trailer-LTV delta_T reference push.
    """

    def __init__(self, config: FourStateMpcConfig | None = None, solver: QpSolver | None = None):
        self.config = config or FourStateMpcConfig()
        self.solver = solver or QpSolver.from_config(self.config)

    def step(
        self,
        state,
        delta_prev: float,
        V1_reference: float,
        path_reference: PathReference,
        search_start_idx: int = 0,
    ) -> ControllerOutput:
        """Run one supervised slack MPC step."""
        X = _normalize_state(state)
        decision = decide_supervisor_mode(X, path_reference, search_start_idx, self.config)
        step_config = self.config
        if decision.active:
            step_config = build_harsh_turn_supervisor_config(self.config)
        return _run_error_state_slack_step(
            step_config,
            self.solver,
            X,
            delta_prev,
            V1_reference,
            path_reference,
            search_start_idx,
            supervisor_decision=decision,
        )


def _run_error_state_slack_step(
    config: FourStateMpcConfig,
    solver: QpSolver,
    state,
    delta_prev: float,
    V1_reference: float,
    path_reference: PathReference,
    search_start_idx: int,
    supervisor_decision: SupervisorDecision | None,
) -> ControllerOutput:
    X = _normalize_state(state)
    V1_reference = float(V1_reference)
    measurement = measurement_from_state(X, V1_reference, config.geom)
    active_label, active_idx = _active_label_from_nearest_path_sample(X, path_reference, search_start_idx)
    model = build_affine_model(X, delta_prev, V1_reference, config)
    ref = generate_reference(
        X,
        model.Ad,
        model.Bd,
        model.Wd,
        np.array([delta_prev]),
        V1_reference,
        active_label,
        path_reference,
        config,
    )
    motion_sign = float(np.sign(V1_reference) or 1.0)
    Q, weight_mode = config.weights_for_mode(motion_sign)
    problem = build_error_state_slack_qp_problem(
        model.Ad,
        model.Bd,
        model.Wd,
        Q,
        config.R,
        config.P,
        config.N,
        np.array([delta_prev]),
        X,
        ref,
        config.umin,
        config.umax,
        config.delta_umin,
        config.delta_umax,
        build_error_state_slack_settings(config),
    )
    solution = solver.solve(problem)
    decision_stack = np.asarray(solution.U, dtype=float).reshape(-1)
    u_stack = decision_stack[: problem.num_inputs]
    slack_stack = decision_stack[problem.num_inputs : problem.num_inputs + problem.num_slack]
    u_plan = u_stack.reshape((config.nu, config.N), order="F")
    slack_plan = slack_stack.reshape((3, config.N), order="F")
    delta = float(u_plan[0, 0])
    command = ControllerCommand(delta=delta, V1=V1_reference)
    current_error = physical_state_to_error_state(
        X,
        ref.X_ref0,
        ref.Y_ref0,
        ref.theta_ref0,
        ref.gamma_ref,
        ref.tracking_point,
        ref.tracking_length_m,
    )
    slack_debug = build_slack_debug(slack_plan, problem.slack_settings.active_tolerance)
    debug = {
        "measurement": measurement,
        "model": model,
        "ref": ref,
        "u_plan": u_plan,
        "decision_stack": decision_stack,
        "weight_mode": weight_mode,
        "active_label": active_label,
        "active_path_idx": active_idx,
        "V1_reference": V1_reference,
        "error_state": current_error,
        "error_prediction": problem.error_prediction,
        "cost_formulation": "path_aligned_3_state_error_slack",
        "slack_settings": problem.slack_settings,
        "slack_plan": slack_plan,
        "slack_y": slack_plan[0],
        "slack_psi": slack_plan[1],
        "slack_gamma": slack_plan[2],
        "solver": solution,
        "solver_status": solution.status,
        "solver_iterations": solution.iterations,
        "solver_objective": solution.objective,
        **slack_debug,
    }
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


def build_error_state_slack_qp_problem(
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
    umin,
    umax,
    delta_umin,
    delta_umax,
    slack_settings: ErrorStateSlackSettings,
):
    """Build a condensed QP with steering variables and error slack variables."""
    Ax, Bu, D = build_prediction_matrices(Ad, Bd, Wd, N)
    error_prediction = build_error_state_prediction_terms(Ax, Bu, D, ref)
    H_u, f_u, error_free_response = build_error_state_slack_cost_terms(
        error_prediction, Q, R, P, N, U0, X0, slack_settings
    )
    T, t0, lb_u, ub_u, lbA, ubA = build_constraints(Bd, N, U0, umin, umax, delta_umin, delta_umax)
    del t0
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


def build_error_state_slack_cost_terms(
    error_prediction: ErrorStatePrediction,
    Q,
    R,
    P,
    N,
    U0,
    X0,
    slack_settings: ErrorStateSlackSettings,
):
    """Build the steering-only part of the slack QP objective."""
    Qe = normalize_error_state_weight(Q)
    Qe = apply_soft_band_weight_scaling(Qe, slack_settings)
    Qbar = np.kron(np.eye(N), Qe)
    Rbar = float(R) * np.eye(N)
    Pbar = float(P) * np.eye(N)
    T = np.eye(N) - np.diag(np.ones(N - 1), -1)
    t0 = np.zeros(N)
    t0[0] = float(np.asarray(U0).reshape(-1)[0])
    X0 = np.asarray(X0, dtype=float).reshape(4)
    error_free_response = error_prediction.error_Ax @ X0 + error_prediction.error_D
    H_u = 2.0 * (error_prediction.error_Bu.T @ Qbar @ error_prediction.error_Bu + Rbar + T.T @ Pbar @ T)
    H_u = 0.5 * (H_u + H_u.T)
    f_u = 2.0 * (error_prediction.error_Bu.T @ Qbar @ error_free_response - T.T @ Pbar @ t0)
    return H_u, f_u, error_free_response


def build_slack_augmented_problem(
    H_u,
    f_u,
    error_prediction: ErrorStatePrediction,
    error_free_response,
    rate_operator,
    lb_u,
    ub_u,
    lb_rate,
    ub_rate,
    Ax,
    Bu,
    D,
    slack_settings: ErrorStateSlackSettings,
) -> ErrorStateSlackQpProblem:
    """Append nonnegative slack variables and soft error-band constraints."""
    nU = int(np.asarray(f_u).size)
    ns = int(np.asarray(error_free_response).size)
    nz = nU + ns
    bounds = expand_error_bounds(slack_settings.error_soft_bounds, ns)
    Wsbar = build_stagewise_slack_weight_matrix(slack_settings.Ws, ns)
    linear_weights = expand_error_bounds(slack_settings.ws_linear, ns)
    inf = float(slack_settings.constraint_infinity)

    H = np.zeros((nz, nz), dtype=float)
    H[:nU, :nU] = H_u
    H[nU:, nU:] = 2.0 * Wsbar
    H = 0.5 * (H + H.T)
    f = np.concatenate([np.asarray(f_u, dtype=float).reshape(nU), linear_weights])

    I_slack = np.eye(ns)
    rate_aug = np.hstack([rate_operator, np.zeros((rate_operator.shape[0], ns))])
    error_upper = np.hstack([error_prediction.error_Bu, -I_slack])
    error_lower = np.hstack([error_prediction.error_Bu, I_slack])

    if sp is None:
        A = np.vstack([np.eye(nz), rate_aug, error_upper, error_lower])
    else:
        A = sp.vstack(
            [
                sp.eye(nz, format="csc"),
                sp.csc_matrix(rate_aug),
                sp.csc_matrix(error_upper),
                sp.csc_matrix(error_lower),
            ],
            format="csc",
        )

    lower = np.concatenate(
        [
            np.asarray(lb_u, dtype=float).reshape(nU),
            np.zeros(ns),
            np.asarray(lb_rate, dtype=float).reshape(nU),
            -inf * np.ones(ns),
            -bounds - error_free_response,
        ]
    )
    upper = np.concatenate(
        [
            np.asarray(ub_u, dtype=float).reshape(nU),
            inf * np.ones(ns),
            np.asarray(ub_rate, dtype=float).reshape(nU),
            bounds - error_free_response,
            inf * np.ones(ns),
        ]
    )

    return ErrorStateSlackQpProblem(
        H=H,
        f=f,
        A=A,
        lower=lower,
        upper=upper,
        Ax=Ax,
        Bu=Bu,
        D=D,
        rate_operator=rate_operator,
        rate_offset=np.zeros(nU),
        error_prediction=error_prediction,
        slack_settings=slack_settings,
        num_inputs=nU,
        num_slack=ns,
        error_free_response=error_free_response,
    )


def build_error_state_slack_settings(config: FourStateMpcConfig) -> ErrorStateSlackSettings:
    """Collect slack settings from config, including soft-band mode aliases."""
    mode = str(config.error_state_slack_mode).lower().strip().replace("-", "_").replace(" ", "_")
    if mode not in ("soft_bound", "soft_error_band"):
        raise ValueError(f"Unsupported error_state_slack_mode: {config.error_state_slack_mode!r}")
    if mode == "soft_error_band":
        bounds = np.array(
            [
                abs(float(config.soft_error_band_lateral_m)),
                abs(float(config.soft_error_band_heading_rad)),
                abs(float(config.soft_error_band_gamma_rad)),
            ],
            dtype=float,
        )
        Ws = np.diag(
            [
                abs(float(config.soft_error_band_slack_lateral_weight)),
                abs(float(config.soft_error_band_slack_heading_weight)),
                abs(float(config.soft_error_band_slack_gamma_weight)),
            ]
        )
        ws_linear = np.array(
            [
                abs(float(config.soft_error_band_slack_lateral_linear_weight)),
                abs(float(config.soft_error_band_slack_heading_linear_weight)),
                abs(float(config.soft_error_band_slack_gamma_linear_weight)),
            ],
            dtype=float,
        )
        state_weight_scale = np.array(
            [
                abs(float(config.soft_error_band_inside_lateral_weight_scale)),
                abs(float(config.soft_error_band_inside_heading_weight_scale)),
                abs(float(config.soft_error_band_inside_gamma_weight_scale)),
            ],
            dtype=float,
        )
    else:
        bounds = np.array(
            [
                abs(float(config.error_state_slack_lateral_bound_m)),
                abs(float(config.error_state_slack_heading_bound_rad)),
                abs(float(config.error_state_slack_gamma_bound_rad)),
            ],
            dtype=float,
        )
        Ws = normalize_square_weight(config.error_state_slack_Ws, 3, "error_state_slack_Ws")
        ws_linear = normalize_vector(config.error_state_slack_linear_weight, 3, "error_state_slack_linear_weight")
        state_weight_scale = np.ones(3)
    return ErrorStateSlackSettings(
        mode=mode,
        error_soft_bounds=bounds,
        Ws=Ws,
        ws_linear=ws_linear,
        state_weight_scale=state_weight_scale,
        active_tolerance=abs(float(config.error_state_slack_active_tolerance)),
        constraint_infinity=abs(float(config.qp_constraint_infinity)),
    )


def apply_soft_band_weight_scaling(Qe, slack_settings: ErrorStateSlackSettings):
    """Reduce inside-band error weights for soft_error_band mode."""
    Qe = np.asarray(Qe, dtype=float)
    if slack_settings.mode != "soft_error_band":
        return Qe
    off_diagonal = Qe - np.diag(np.diag(Qe))
    if np.any(np.abs(off_diagonal) > 1.0e-12):
        raise ValueError("soft_error_band requires diagonal error-state weights.")
    return np.diag(slack_settings.state_weight_scale) @ Qe


def build_slack_debug(slack_plan, active_tolerance: float) -> dict:
    """Summarize the slack plan using the same names as the MATLAB diagnostics."""
    slack_plan = np.asarray(slack_plan, dtype=float).reshape(3, -1)
    slack_y = slack_plan[0]
    slack_psi = slack_plan[1]
    slack_gamma = slack_plan[2]
    return {
        "max_slack_y_m": float(np.max(np.abs(slack_y))) if slack_y.size else 0.0,
        "rms_slack_y_m": _rms(slack_y),
        "max_slack_psi_rad": float(np.max(np.abs(slack_psi))) if slack_psi.size else 0.0,
        "rms_slack_psi_rad": _rms(slack_psi),
        "max_slack_gamma_rad": float(np.max(np.abs(slack_gamma))) if slack_gamma.size else 0.0,
        "rms_slack_gamma_rad": _rms(slack_gamma),
        "slack_active_fraction": float(np.mean(slack_plan > float(active_tolerance))) if slack_plan.size else 0.0,
    }


def decide_supervisor_mode(
    X,
    path_reference: PathReference,
    search_start_idx: int,
    config: FourStateMpcConfig,
) -> SupervisorDecision:
    """Choose baseline or harsh-turn mode from gamma, lateral error, and curvature."""
    mode = str(config.supervisor_mode).lower().strip().replace("-", "_").replace(" ", "_")
    active_label, active_idx = _active_label_from_nearest_path_sample(X, path_reference, search_start_idx)
    del active_label
    theta_ref = float(path_reference.theta[active_idx])
    dx = float(X[0]) - float(path_reference.x[active_idx])
    dy = float(X[1]) - float(path_reference.y[active_idx])
    cross_track_error = -np.sin(theta_ref) * dx + np.cos(theta_ref) * dy
    gamma_abs = abs(float(X[3]))
    curvature_abs = float(np.max(np.abs(path_reference.kappa[active_idx : min(active_idx + 10, path_reference.length)])))

    if mode == "off":
        return SupervisorDecision("baseline", False, "off", cross_track_error, gamma_abs, curvature_abs)
    if mode == "force_harsh_turn":
        return SupervisorDecision("harsh_turn", True, "forced", cross_track_error, gamma_abs, curvature_abs)
    if mode != "auto_harsh_turn":
        raise ValueError(f"Unsupported supervisor_mode: {config.supervisor_mode!r}")

    if gamma_abs >= abs(float(config.supervisor_gamma_trigger_rad)):
        return SupervisorDecision("harsh_turn", True, "gamma", cross_track_error, gamma_abs, curvature_abs)
    if (
        not _is_forward_correction_auxiliary_path(path_reference)
        and abs(cross_track_error) >= abs(float(config.supervisor_cross_track_trigger_m))
    ):
        return SupervisorDecision("harsh_turn", True, "cross_track", cross_track_error, gamma_abs, curvature_abs)
    if curvature_abs >= abs(float(config.supervisor_curvature_trigger_1pm)):
        return SupervisorDecision("harsh_turn", True, "curvature", cross_track_error, gamma_abs, curvature_abs)
    return SupervisorDecision("baseline", False, "none", cross_track_error, gamma_abs, curvature_abs)


def build_harsh_turn_supervisor_config(config: FourStateMpcConfig) -> FourStateMpcConfig:
    """Return a config with stronger gamma tracking and gamma slack cost."""
    gamma_scale = abs(float(config.supervisor_harsh_turn_gamma_weight_scale))
    slack_gamma_scale = abs(float(config.supervisor_harsh_turn_slack_gamma_weight_scale))
    Q_fwd = normalize_error_state_weight(config.Q_fwd).copy()
    Q_rev = normalize_error_state_weight(config.Q_rev).copy()
    Q_fwd[2, 2] *= gamma_scale
    Q_rev[2, 2] *= gamma_scale
    Ws = normalize_square_weight(config.error_state_slack_Ws, 3, "error_state_slack_Ws").copy()
    Ws[2, 2] *= slack_gamma_scale
    return replace(config, Q_fwd=Q_fwd, Q_rev=Q_rev, error_state_slack_Ws=Ws)


def _is_forward_correction_auxiliary_path(path_reference: PathReference) -> bool:
    path_type = str(getattr(path_reference, "type", "")).lower()
    return path_type.startswith("forward_correction_")


def expand_error_bounds(value, ns: int):
    """Expand 3-element, 3-by-N, or stacked slack arrays to the full error stack."""
    value = np.asarray(value, dtype=float)
    if value.ndim == 0:
        return abs(float(value)) * np.ones(ns)
    flat = value.reshape(-1)
    if flat.size == 3:
        N = ns // 3
        return np.tile(np.abs(flat), N)
    if flat.size == ns:
        return np.abs(flat)
    raise ValueError(f"Expected scalar, 3 values, or {ns} values for error stack expansion.")


def build_stagewise_slack_weight_matrix(value, ns: int):
    """Build a diagonal or block-diagonal slack weight matrix."""
    value = np.asarray(value, dtype=float)
    if value.ndim == 0:
        return abs(float(value)) * np.eye(ns)
    if value.shape == (3, 3):
        N = ns // 3
        return np.kron(np.eye(N), value)
    flat = value.reshape(-1)
    if flat.size == 3:
        N = ns // 3
        return np.kron(np.eye(N), np.diag(np.abs(flat)))
    if flat.size == ns:
        return np.diag(np.abs(flat))
    raise ValueError(f"Expected scalar, 3-by-3, 3 values, or {ns} values for slack weights.")


def normalize_vector(value, size: int, label: str) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    if value.ndim == 0:
        return float(value) * np.ones(size)
    flat = value.reshape(-1)
    if flat.size != size:
        raise ValueError(f"{label} must be scalar or contain {size} values.")
    return flat.astype(float)


def normalize_square_weight(value, size: int, label: str) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    if value.ndim == 0:
        return float(value) * np.eye(size)
    flat = value.reshape(-1)
    if value.shape == (size, size):
        return value.astype(float)
    if flat.size == size:
        return np.diag(flat.astype(float))
    raise ValueError(f"{label} must be scalar, {size}-by-{size}, or contain {size} values.")


def _normalize_state(state) -> np.ndarray:
    X = np.asarray(state, dtype=float).reshape(4).copy()
    X[2] = wrap_to_pi_float(float(X[2]))
    X[3] = wrap_to_pi_float(float(X[3]))
    return X


def _rms(values) -> float:
    values = np.asarray(values, dtype=float).reshape(-1)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(finite**2)))
