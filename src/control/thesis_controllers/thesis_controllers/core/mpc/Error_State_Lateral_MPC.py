"""Three-state error-model MPC for the four-state truck-trailer plant."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import scipy.sparse as sp
except ImportError:  # pragma: no cover - exercised on minimal installs
    sp = None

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
class ErrorStatePrediction:
    """Condensed prediction matrices for `[e_y, e_psi, e_gamma]`."""

    error_Ax: np.ndarray
    error_Bu: np.ndarray
    error_D: np.ndarray
    Cbar: np.ndarray
    offset: np.ndarray
    error_reference: np.ndarray


@dataclass(frozen=True)
class ErrorStateQpProblem(QpProblem):
    """QP problem plus the three-state error prediction debug payload."""

    error_prediction: ErrorStatePrediction


class ErrorStateLateralMpcController:
    """MPC controller using the three-state error model `[e_y,e_psi,e_gamma]`."""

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
        """Run one MPC step with a path-aligned three-state error model."""
        config = self.config
        X = np.asarray(state, dtype=float).reshape(4).copy()
        X[2] = wrap_to_pi_float(float(X[2]))
        X[3] = wrap_to_pi_float(float(X[3]))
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
        problem = build_error_state_qp_problem(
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
        )
        solution = self.solver.solve(problem)
        u_plan = solution.U.reshape((config.nu, config.N), order="F")
        delta = float(u_plan[0, 0])
        command = ControllerCommand(delta=delta, V1=V1_reference)
        current_error = physical_state_to_error_state(
            X,
            ref.X_ref0,
            ref.Y_ref0,
            ref.theta_ref0,
            ref.gamma_ref,
        )
        debug = {
            "measurement": measurement,
            "model": model,
            "ref": ref,
            "u_plan": u_plan,
            "weight_mode": weight_mode,
            "active_label": active_label,
            "active_path_idx": active_idx,
            "V1_reference": V1_reference,
            "error_state": current_error,
            "error_prediction": problem.error_prediction,
            "cost_formulation": "path_aligned_3_state_error",
            "solver": solution,
            "solver_status": solution.status,
            "solver_iterations": solution.iterations,
            "solver_objective": solution.objective,
        }
        return ControllerOutput(command=command, debug=debug, search_start_idx=int(ref.i0))


def physical_state_to_error_state(X, X_ref: float, Y_ref: float, psi_ref: float, gamma_ref: float, tracking_point: str = "trailer_rear_axle", tracking_length_m: float = 0.0):
    """Map `[X2,Y2,psi2,gamma]` into `[e_y,e_psi,e_gamma]`."""
    X = np.asarray(X, dtype=float).reshape(4)
    psi_ref = float(psi_ref)
    x_track = float(X[0])
    y_track = float(X[1])
    if str(tracking_point) == "hitch":
        x_track += float(tracking_length_m) * np.cos(float(X[2]))
        y_track += float(tracking_length_m) * np.sin(float(X[2]))
    e_y = -np.sin(psi_ref) * (x_track - float(X_ref)) + np.cos(psi_ref) * (
        y_track - float(Y_ref)
    )
    e_psi = wrap_to_pi_float(float(X[2]) - psi_ref)
    e_gamma = wrap_to_pi_float(float(X[3]) - float(gamma_ref))
    return np.array([e_y, e_psi, e_gamma], dtype=float)


def build_error_state_qp_problem(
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
):
    """Build a condensed QP whose prediction model is `[e_y,e_psi,e_gamma]`."""
    Ax, Bu, D = build_prediction_matrices(Ad, Bd, Wd, N)
    error_prediction = build_error_state_prediction_terms(Ax, Bu, D, ref)
    H, f = build_error_state_cost_terms(error_prediction, Q, R, P, N, U0, X0)
    T, t0, lb_u, ub_u, lbA, ubA = build_constraints(Bd, N, U0, umin, umax, delta_umin, delta_umax)
    if sp is None:
        A = np.vstack([np.eye(N), T])
    else:
        A = sp.vstack([sp.eye(N, format="csc"), sp.csc_matrix(T)], format="csc")
    lower = np.concatenate([lb_u, lbA])
    upper = np.concatenate([ub_u, ubA])
    return ErrorStateQpProblem(
        H=H,
        f=f,
        A=A,
        lower=lower,
        upper=upper,
        Ax=Ax,
        Bu=Bu,
        D=D,
        rate_operator=T,
        rate_offset=t0,
        error_prediction=error_prediction,
    )


def build_error_state_prediction_terms(Ax, Bu, D, ref: ReferenceHorizon) -> ErrorStatePrediction:
    """Project stacked physical predictions into stacked `[e_y,e_psi,e_gamma]`."""
    Ax = np.asarray(Ax, dtype=float)
    Bu = np.asarray(Bu, dtype=float)
    D = np.asarray(D, dtype=float).reshape(-1)
    nx = 4
    ne = 3
    N = int(Ax.shape[0] // nx)
    Cbar = np.zeros((N * ne, N * nx))
    offset = np.zeros(N * ne)
    error_reference = np.zeros(N * ne)
    for stage_idx in range(N):
        row = slice(stage_idx * ne, (stage_idx + 1) * ne)
        col = slice(stage_idx * nx, (stage_idx + 1) * nx)
        X_ref = float(ref.X_des[stage_idx])
        Y_ref = float(ref.Y_des[stage_idx])
        psi_ref = float(ref.theta_des[stage_idx])
        gamma_ref = float(
            ref.gamma_ref
            if ref.gamma_reference_source_used == "controller_generated"
            else ref.gamma_ref_horizon[stage_idx]
        )
        sin_ref = np.sin(psi_ref)
        cos_ref = np.cos(psi_ref)
        lateral_theta_gain = float(ref.tracking_length_m) if str(ref.tracking_point) == "hitch" else 0.0
        Cbar[row, col] = np.array(
            [
                [-sin_ref, cos_ref, lateral_theta_gain, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        offset[row] = np.array(
            [
                sin_ref * X_ref - cos_ref * Y_ref - lateral_theta_gain * psi_ref,
                -psi_ref,
                -gamma_ref,
            ],
            dtype=float,
        )
    error_Ax = Cbar @ Ax
    error_Bu = Cbar @ Bu
    error_D = Cbar @ D + offset
    return ErrorStatePrediction(
        error_Ax=error_Ax,
        error_Bu=error_Bu,
        error_D=error_D,
        Cbar=Cbar,
        offset=offset,
        error_reference=error_reference,
    )


def build_error_state_cost_terms(error_prediction: ErrorStatePrediction, Q, R, P, N, U0, X0):
    """Build QP Hessian/gradient for the three-state error model."""
    Qe = normalize_error_state_weight(Q)
    Qbar = np.kron(np.eye(N), Qe)
    Rbar = float(R) * np.eye(N)
    Pbar = float(P) * np.eye(N)
    T = np.eye(N) - np.diag(np.ones(N - 1), -1)
    t0 = np.zeros(N)
    t0[0] = float(np.asarray(U0).reshape(-1)[0])
    X0 = np.asarray(X0, dtype=float).reshape(4)
    E0 = error_prediction.error_Ax @ X0 + error_prediction.error_D
    H = 2.0 * (error_prediction.error_Bu.T @ Qbar @ error_prediction.error_Bu + Rbar + T.T @ Pbar @ T)
    H = 0.5 * (H + H.T)
    f = 2.0 * (error_prediction.error_Bu.T @ Qbar @ E0 - T.T @ Pbar @ t0)
    return H, f


def normalize_error_state_weight(Q):
    """Reduce scalar, 3-state, or four-state weights to `[e_y,e_psi,e_gamma]`."""
    Q = np.asarray(Q, dtype=float)
    if Q.ndim == 0:
        return float(Q) * np.eye(3)
    if Q.shape == (3, 3):
        return Q
    if Q.shape == (4, 4):
        lateral_weight = float(np.mean([Q[0, 0], Q[1, 1]]))
        return np.diag([lateral_weight, Q[2, 2], Q[3, 3]])
    raise ValueError("Error-state weight must be scalar, 3-by-3, or 4-by-4.")
