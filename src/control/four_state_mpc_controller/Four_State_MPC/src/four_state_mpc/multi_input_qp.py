"""Condensed QP assembly for stage-major multi-input plans."""

from __future__ import annotations

import numpy as np

try:
    import scipy.sparse as sp
except ImportError:  # pragma: no cover
    sp = None

from .qp_solver import QpProblem, build_prediction_matrices


def build_multi_input_qp_problem(
    Ad, Bd, Wd, Q, R, P, N, U0, X0, X_ref, U_ref,
    umin, umax, rate_min, rate_max,
):
    Ax, Bu, D = build_prediction_matrices(Ad, Bd, Wd, N)
    H, f = build_multi_input_cost_terms(
        Ax, Bu, D, Q, R, P, N, U0, X0, X_ref, U_ref
    )
    T, t0, lb_u, ub_u, lb_rate, ub_rate = build_multi_input_constraints(
        Bd, N, U0, umin, umax, rate_min, rate_max
    )
    nU = lb_u.size
    if sp is None:
        A = np.vstack([np.eye(nU), T])
    else:
        A = sp.vstack([sp.eye(nU, format="csc"), sp.csc_matrix(T)], format="csc")
    return QpProblem(
        H=H, f=f, A=A,
        lower=np.concatenate([lb_u, lb_rate]),
        upper=np.concatenate([ub_u, ub_rate]),
        Ax=Ax, Bu=Bu, D=D, rate_operator=T, rate_offset=t0,
    )


def build_multi_input_cost_terms(Ax, Bu, D, Q, R, P, N, U0, X0, X_ref, U_ref):
    Q = np.asarray(Q, dtype=float)
    nu = np.asarray(Bu).shape[1] // int(N)
    Qbar = np.kron(np.eye(N), Q)
    Rbar = np.kron(np.eye(N), normalize_input_weight(R, nu, "R"))
    Pbar = np.kron(np.eye(N), normalize_input_weight(P, nu, "P"))
    T = build_multi_input_rate_operator(N, nu)
    t0 = np.zeros(N * nu)
    t0[:nu] = np.asarray(U0, dtype=float).reshape(nu)
    X0 = np.asarray(X0, dtype=float).reshape(Q.shape[0])
    X_ref = np.asarray(X_ref, dtype=float).reshape(N * Q.shape[0])
    U_ref = normalize_stagewise_input(U_ref, nu, N, "U_ref").reshape(N * nu, order="F")
    free_response = np.asarray(Ax) @ X0 + np.asarray(D) - X_ref
    H = 2.0 * (np.asarray(Bu).T @ Qbar @ np.asarray(Bu) + Rbar + T.T @ Pbar @ T)
    H = 0.5 * (H + H.T)
    f = 2.0 * (
        np.asarray(Bu).T @ Qbar @ free_response - Rbar @ U_ref - T.T @ Pbar @ t0
    )
    return H, f


def build_multi_input_constraints(Bd, N, U0, umin, umax, rate_min, rate_max):
    nu = np.asarray(Bd).reshape(np.asarray(Bd).shape[0], -1).shape[1]
    U0 = np.asarray(U0, dtype=float).reshape(nu)
    lb_u = normalize_stagewise_input(umin, nu, N, "umin").reshape(N * nu, order="F")
    ub_u = normalize_stagewise_input(umax, nu, N, "umax").reshape(N * nu, order="F")
    lower_rate = normalize_input_vector(rate_min, nu, "rate_min")
    upper_rate = normalize_input_vector(rate_max, nu, "rate_max")
    T = build_multi_input_rate_operator(N, nu)
    t0 = np.zeros(N * nu)
    t0[:nu] = U0
    return T, t0, lb_u, ub_u, np.tile(lower_rate, N) + t0, np.tile(upper_rate, N) + t0


def build_multi_input_rate_operator(N: int, nu: int) -> np.ndarray:
    return np.kron(np.eye(N) - np.diag(np.ones(N - 1), -1), np.eye(nu))


def normalize_stagewise_input(value, nu: int, N: int, label: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return float(arr) * np.ones((nu, N))
    if arr.shape == (nu, N):
        return arr
    flat = arr.reshape(-1)
    if flat.size == nu:
        return np.tile(flat.reshape(nu, 1), (1, N))
    if flat.size == nu * N:
        return flat.reshape((nu, N), order="F")
    raise ValueError(f"{label} must be scalar, length {nu}, or shape ({nu}, {N}).")


def normalize_input_vector(value, nu: int, label: str) -> np.ndarray:
    flat = np.asarray(value, dtype=float).reshape(-1)
    if flat.size == 1:
        return np.full(nu, float(flat[0]))
    if flat.size != nu:
        raise ValueError(f"{label} must be scalar or contain {nu} values.")
    return flat


def normalize_input_weight(value, nu: int, label: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return float(arr) * np.eye(nu)
    if arr.shape == (nu, nu):
        return arr
    flat = arr.reshape(-1)
    if flat.size == nu:
        return np.diag(flat)
    raise ValueError(f"{label} must be scalar, length {nu}, or shape ({nu}, {nu}).")
