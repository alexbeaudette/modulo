"""Path-aligned three-state error cost for the physical four-state plant."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import scipy.sparse as sp
except ImportError:  # pragma: no cover
    sp = None

from .multi_input_qp import (
    build_multi_input_constraints,
    build_multi_input_rate_operator,
    normalize_input_weight,
    normalize_stagewise_input,
)
from .qp_solver import QpProblem, build_prediction_matrices


@dataclass(frozen=True)
class ErrorStatePrediction:
    """Condensed prediction for ``[e_y, e_psi, e_gamma]``."""

    error_Ax: np.ndarray
    error_Bu: np.ndarray
    error_D: np.ndarray
    Cbar: np.ndarray
    offset: np.ndarray


def build_error_state_multi_input_qp_problem(
    Ad,
    Bd,
    Wd,
    Q,
    R,
    P,
    N,
    U0,
    X0,
    ref,
    U_ref,
    umin,
    umax,
    rate_min,
    rate_max,
    *,
    prediction_matrices=None,
) -> tuple[QpProblem, ErrorStatePrediction]:
    """Build the joint-input QP using a path-aligned lateral error cost."""
    Ax, Bu, D = (build_prediction_matrices(Ad, Bd, Wd, N)
                 if prediction_matrices is None else prediction_matrices)
    prediction = build_error_state_prediction(Ax, Bu, D, ref)
    H, f = build_error_state_multi_input_cost_terms(
        prediction, Q, R, P, N, U0, X0, U_ref
    )
    T, t0, lb_u, ub_u, lb_rate, ub_rate = build_multi_input_constraints(
        Bd, N, U0, umin, umax, rate_min, rate_max
    )
    nU = lb_u.size
    if sp is None:
        constraint_matrix = np.vstack([np.eye(nU), T])
    else:
        constraint_matrix = sp.vstack(
            [sp.eye(nU, format="csc"), sp.csc_matrix(T)], format="csc"
        )
    problem = QpProblem(
        H=H,
        f=f,
        A=constraint_matrix,
        lower=np.concatenate([lb_u, lb_rate]),
        upper=np.concatenate([ub_u, ub_rate]),
        Ax=Ax,
        Bu=Bu,
        D=D,
        rate_operator=T,
        rate_offset=t0,
    )
    return problem, prediction


def build_error_state_prediction(Ax, Bu, D, ref) -> ErrorStatePrediction:
    """Project stacked physical states into stagewise path-frame errors."""
    Ax = np.asarray(Ax, dtype=float)
    Bu = np.asarray(Bu, dtype=float)
    D = np.asarray(D, dtype=float).reshape(-1)
    nx = 4
    ne = 3
    N = Ax.shape[0] // nx
    Cbar = np.zeros((N * ne, N * nx))
    offset = np.zeros(N * ne)
    for stage in range(N):
        row = slice(stage * ne, (stage + 1) * ne)
        col = slice(stage * nx, (stage + 1) * nx)
        x_ref = float(ref.X_des[stage])
        y_ref = float(ref.Y_des[stage])
        psi_ref = float(ref.theta_des[stage])
        sin_ref = np.sin(psi_ref)
        cos_ref = np.cos(psi_ref)
        Cbar[row, col] = np.array(
            [
                [-sin_ref, cos_ref, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        offset[row] = np.array(
            [sin_ref * x_ref - cos_ref * y_ref, -psi_ref, -float(ref.gamma_des[stage])]
        )
    return ErrorStatePrediction(
        error_Ax=Cbar @ Ax,
        error_Bu=Cbar @ Bu,
        error_D=Cbar @ D + offset,
        Cbar=Cbar,
        offset=offset,
    )


def build_error_state_multi_input_cost_terms(
    prediction: ErrorStatePrediction, Q, R, P, N, U0, X0, U_ref
):
    """Build Hessian and gradient for state error, input, and rate costs."""
    Qe = normalize_error_state_weight(Q)
    nu = prediction.error_Bu.shape[1] // int(N)
    Qbar = np.kron(np.eye(N), Qe)
    Rbar = np.kron(np.eye(N), normalize_input_weight(R, nu, "R"))
    Pbar = np.kron(np.eye(N), normalize_input_weight(P, nu, "P"))
    T = build_multi_input_rate_operator(N, nu)
    t0 = np.zeros(N * nu)
    t0[:nu] = np.asarray(U0, dtype=float).reshape(nu)
    U_ref_stack = normalize_stagewise_input(U_ref, nu, N, "U_ref").reshape(
        N * nu, order="F"
    )
    free_error = prediction.error_Ax @ np.asarray(X0, dtype=float).reshape(4) + prediction.error_D
    H = 2.0 * (
        prediction.error_Bu.T @ Qbar @ prediction.error_Bu
        + Rbar
        + T.T @ Pbar @ T
    )
    H = 0.5 * (H + H.T)
    f = 2.0 * (
        prediction.error_Bu.T @ Qbar @ free_error
        - Rbar @ U_ref_stack
        - T.T @ Pbar @ t0
    )
    return H, f


def normalize_error_state_weight(Q) -> np.ndarray:
    """Map physical-state weights onto ``[e_y, e_psi, e_gamma]``."""
    Q = np.asarray(Q, dtype=float)
    if Q.ndim == 0:
        return float(Q) * np.eye(3)
    if Q.shape == (3, 3):
        return Q
    if Q.shape == (4, 4):
        return np.diag([np.mean([Q[0, 0], Q[1, 1]]), Q[2, 2], Q[3, 3]])
    raise ValueError("Error-state weight must be scalar, 3-by-3, or 4-by-4.")


def physical_state_to_error_state(X, x_ref, y_ref, psi_ref, gamma_ref) -> np.ndarray:
    """Map ``[X2,Y2,psi2,gamma]`` to the current path-frame error."""
    from .math_utils import wrap_to_pi_float

    X = np.asarray(X, dtype=float).reshape(4)
    dx = float(X[0]) - float(x_ref)
    dy = float(X[1]) - float(y_ref)
    return np.array(
        [
            -np.sin(psi_ref) * dx + np.cos(psi_ref) * dy,
            wrap_to_pi_float(float(X[2]) - float(psi_ref)),
            wrap_to_pi_float(float(X[3]) - float(gamma_ref)),
        ]
    )
