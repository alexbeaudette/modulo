"""Condensed QP assembly and OSQP solver adapter for FourStateMPC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import scipy.sparse as sp
except ImportError:  # pragma: no cover - exercised on minimal installs
    sp = None


@dataclass(frozen=True)
class QpProblem:
    """Condensed finite-horizon steering QP."""

    H: np.ndarray
    f: np.ndarray
    A: object
    lower: np.ndarray
    upper: np.ndarray
    Ax: np.ndarray
    Bu: np.ndarray
    D: np.ndarray
    rate_operator: np.ndarray
    rate_offset: np.ndarray


@dataclass(frozen=True)
class QpSolution:
    """QP solution and solver metadata."""

    U: np.ndarray
    status: str
    objective: float
    iterations: int | None


class QpSolver:
    """OSQP-backed solver matching the MATLAB condensed QP formulation."""

    def __init__(
        self,
        *,
        max_iter: int = 20000,
        eps_abs: float | None = None,
        eps_rel: float | None = None,
        polish: bool = False,
        warm_start: bool = True,
        rho: float | None = None,
        row_scaling: bool = False,
    ):
        self.max_iter = int(max(1, max_iter))
        self.eps_abs = eps_abs
        self.eps_rel = eps_rel
        self.polish = bool(polish)
        self.warm_start = bool(warm_start)
        if rho is not None and (not np.isfinite(rho) or float(rho) <= 0):
            raise ValueError("rho must be finite and positive, or None for the OSQP default")
        self.rho = None if rho is None else float(rho)
        self.row_scaling = bool(row_scaling)
        self._last_solution: np.ndarray | None = None

    @classmethod
    def from_config(cls, config, *, rho: float | None = None, row_scaling: bool = False) -> "QpSolver":
        return cls(
            max_iter=getattr(config, "osqp_max_iter", 20000),
            eps_abs=getattr(config, "osqp_eps_abs", None),
            eps_rel=getattr(config, "osqp_eps_rel", None),
            polish=getattr(config, "osqp_polish", False),
            warm_start=getattr(config, "osqp_warm_start", True),
            rho=rho,
            row_scaling=row_scaling,
        )

    def solve(self, problem: QpProblem) -> QpSolution:
        if sp is None:
            raise RuntimeError("SciPy is required for OSQP-based FourStateMPC solving.")
        try:
            import osqp
        except ImportError as exc:
            raise RuntimeError("OSQP is required for FourStateMPC solving.") from exc
        solver = osqp.OSQP()
        setup_kwargs = {
            "P": sp.csc_matrix(problem.H),
            "q": problem.f,
            "A": problem.A,
            "l": problem.lower,
            "u": problem.upper,
            "verbose": False,
            "polish": self.polish,
            "max_iter": self.max_iter,
        }
        if self.row_scaling:
            # Positive row scaling preserves the feasible set and primal units.
            # Keep the original problem intact for physical-unit postsolve checks.
            matrix = sp.csc_matrix(problem.A, dtype=float, copy=True)
            norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).reshape(-1))
            if not np.all(np.isfinite(norms)):
                raise ValueError("constraint row norms must be finite for row scaling")
            scales = np.ones_like(norms)
            nonzero = norms > 0.
            scales[nonzero] = 1. / norms[nonzero]
            setup_kwargs["A"] = (sp.diags(scales, format="csc") @ matrix).tocsc()
            setup_kwargs["l"] = scales * problem.lower
            setup_kwargs["u"] = scales * problem.upper
        if self.rho is not None:
            setup_kwargs["rho"] = self.rho
        if self.eps_abs is not None:
            setup_kwargs["eps_abs"] = float(self.eps_abs)
        if self.eps_rel is not None:
            setup_kwargs["eps_rel"] = float(self.eps_rel)
        solver.setup(
            **setup_kwargs,
        )
        if self.warm_start and self._last_solution is not None and self._last_solution.size == problem.f.size:
            solver.warm_start(x=self._last_solution)
        result = solver.solve()
        if result.x is None or result.info.status_val not in (1, 2):
            raise RuntimeError(f"OSQP failed: {result.info.status}")
        U = np.asarray(result.x, dtype=float)
        if self.warm_start:
            self._last_solution = U.copy()
        objective = 0.5 * U @ problem.H @ U + problem.f @ U
        return QpSolution(
            U=U,
            status=str(result.info.status),
            objective=float(objective),
            iterations=int(result.info.iter),
        )


def build_qp_problem(Ad, Bd, Wd, Q, R, P, N, U0, X0, X_ref, umin, umax, delta_umin, delta_umax):
    """Build a condensed QP for the affine model and steering constraints."""
    Ax, Bu, D = build_prediction_matrices(Ad, Bd, Wd, N)
    H, f = build_cost_terms(Ax, Bu, D, Q, R, P, N, U0, X0, X_ref)
    T, t0, lb_u, ub_u, lbA, ubA = build_constraints(Bd, N, U0, umin, umax, delta_umin, delta_umax)
    if sp is None:
        A = np.vstack([np.eye(N), T])
    else:
        A = sp.vstack([sp.eye(N, format="csc"), sp.csc_matrix(T)], format="csc")
    lower = np.concatenate([lb_u, lbA])
    upper = np.concatenate([ub_u, ubA])
    return QpProblem(H=H, f=f, A=A, lower=lower, upper=upper, Ax=Ax, Bu=Bu, D=D, rate_operator=T, rate_offset=t0)


def build_prediction_matrices(Ad, Bd, Wd, N: int):
    """Build stacked prediction matrices for a time-invariant affine model."""
    Ad = np.asarray(Ad, dtype=float)
    Bd = np.asarray(Bd, dtype=float).reshape(Ad.shape[0], -1)
    Wd = np.asarray(Wd, dtype=float).reshape(Ad.shape[0])
    nx = Ad.shape[0]
    nu = Bd.shape[1]
    Ax = np.zeros((N * nx, nx))
    Bu = np.zeros((N * nx, N * nu))
    D = np.zeros(N * nx)
    # Reuse each power without changing matrix_power's multiplication order.
    # The previous nested loop recomputed the same powers O(N**2) times.
    powers = [np.linalg.matrix_power(Ad, exponent) for exponent in range(N + 1)]
    input_terms = [power @ Bd for power in powers[:-1]]
    affine_terms = [power @ Wd for power in powers[:-1]]
    for i in range(1, N + 1):
        row = slice((i - 1) * nx, i * nx)
        Ax[row, :] = powers[i]
        current_sum = np.zeros(nx)
        for j in range(1, i + 1):
            col = slice((j - 1) * nu, j * nu)
            Bu[row, col] = input_terms[i - j]
            current_sum = current_sum + affine_terms[j - 1]
        D[row] = current_sum
    return Ax, Bu, D


def build_cost_terms(Ax, Bu, D, Q, R, P, N, U0, X0, X_ref):
    """Build Hessian and gradient for the MATLAB prototype objective."""
    Q = normalize_physical_state_weight(Q)
    nx = Q.shape[0]
    Qbar = np.kron(np.eye(N), Q)
    Rbar = float(R) * np.eye(N)
    Pbar = float(P) * np.eye(N)
    T = np.eye(N) - np.diag(np.ones(N - 1), -1)
    t0 = np.zeros(N)
    t0[0] = float(np.asarray(U0).reshape(-1)[0])
    X0 = np.asarray(X0, dtype=float).reshape(nx)
    X_ref = np.asarray(X_ref, dtype=float).reshape(N * nx)
    H = 2.0 * (Bu.T @ Qbar @ Bu + Rbar + T.T @ Pbar @ T)
    H = 0.5 * (H + H.T)
    f = 2.0 * (Bu.T @ Qbar @ (Ax @ X0 + D - X_ref) - T.T @ Pbar @ t0)
    return H, f


def normalize_physical_state_weight(Q) -> np.ndarray:
    """Expand 3-state error weights only for the legacy physical-state QP."""
    Q = np.asarray(Q, dtype=float)
    if Q.ndim == 0:
        return float(Q) * np.eye(4)
    if Q.shape == (4, 4):
        return Q
    if Q.shape == (3, 3):
        physical = np.zeros((4, 4), dtype=float)
        physical[0, 0] = Q[0, 0]
        physical[1, 1] = Q[0, 0]
        physical[2, 2] = Q[1, 1]
        physical[3, 3] = Q[2, 2]
        return physical
    raise ValueError("Physical-state weight must be scalar, 3-by-3, or 4-by-4.")


def build_constraints(Bd, N, U0, umin, umax, delta_umin, delta_umax):
    """Build steering magnitude and steering-rate constraints."""
    nu = np.asarray(Bd).reshape(np.asarray(Bd).shape[0], -1).shape[1]
    if nu != 1:
        raise ValueError("FourStateMPC QP currently expects one steering input.")
    T = np.eye(N) - np.diag(np.ones(N - 1), -1)
    t0 = np.zeros(N)
    t0[0] = float(np.asarray(U0).reshape(-1)[0])
    lb_u = float(umin) * np.ones(N)
    ub_u = float(umax) * np.ones(N)
    lbA = float(delta_umin) * np.ones(N) + t0
    ubA = float(delta_umax) * np.ones(N) + t0
    return T, t0, lb_u, ub_u, lbA, ubA

def build_multi_input_qp_problem(Ad, Bd, Wd, Q, R, P, N, U0, X0, X_ref, U_ref, umin, umax, delta_umin, delta_umax):
    """Build a condensed QP for a multi-input affine model."""
    Ax, Bu, D = build_prediction_matrices(Ad, Bd, Wd, N)
    H, f = build_multi_input_cost_terms(Ax, Bu, D, Q, R, P, N, U0, X0, X_ref, U_ref)
    T, t0, lb_u, ub_u, lbA, ubA = build_multi_input_constraints(Bd, N, U0, umin, umax, delta_umin, delta_umax)
    nU = int(lb_u.size)
    if sp is None:
        A = np.vstack([np.eye(nU), T])
    else:
        A = sp.vstack([sp.eye(nU, format="csc"), sp.csc_matrix(T)], format="csc")
    lower = np.concatenate([lb_u, lbA])
    upper = np.concatenate([ub_u, ubA])
    return QpProblem(H=H, f=f, A=A, lower=lower, upper=upper, Ax=Ax, Bu=Bu, D=D, rate_operator=T, rate_offset=t0)


def build_multi_input_cost_terms(Ax, Bu, D, Q, R, P, N, U0, X0, X_ref, U_ref):
    """Build Hessian/gradient with input tracking and input-rate penalties."""
    nx = np.asarray(Q).shape[0]
    nU = int(np.asarray(Bu).shape[1])
    nu = nU // int(N)
    Qbar = np.kron(np.eye(N), np.asarray(Q, dtype=float))
    Rbar = np.kron(np.eye(N), normalize_input_weight(R, nu, "R"))
    Pbar = np.kron(np.eye(N), normalize_input_weight(P, nu, "P"))
    T = build_multi_input_rate_operator(N, nu)
    t0 = np.zeros(N * nu)
    t0[:nu] = np.asarray(U0, dtype=float).reshape(nu)
    X0 = np.asarray(X0, dtype=float).reshape(nx)
    X_ref = np.asarray(X_ref, dtype=float).reshape(N * nx)
    U_ref = normalize_stagewise_input(U_ref, nu, N, "U_ref").reshape(N * nu, order="F")
    free_response = Ax @ X0 + D - X_ref
    H = 2.0 * (Bu.T @ Qbar @ Bu + Rbar + T.T @ Pbar @ T)
    H = 0.5 * (H + H.T)
    f = 2.0 * (Bu.T @ Qbar @ free_response - Rbar @ U_ref - T.T @ Pbar @ t0)
    return H, f


def build_multi_input_constraints(Bd, N, U0, umin, umax, delta_umin, delta_umax):
    """Build stagewise input and rate constraints for a stage-major input stack."""
    nu = np.asarray(Bd).reshape(np.asarray(Bd).shape[0], -1).shape[1]
    U0 = np.asarray(U0, dtype=float).reshape(nu)
    lb_u = normalize_stagewise_input(umin, nu, N, "umin").reshape(N * nu, order="F")
    ub_u = normalize_stagewise_input(umax, nu, N, "umax").reshape(N * nu, order="F")
    rate_min = normalize_input_vector(delta_umin, nu, "delta_umin")
    rate_max = normalize_input_vector(delta_umax, nu, "delta_umax")
    T = build_multi_input_rate_operator(N, nu)
    t0 = np.zeros(N * nu)
    t0[:nu] = U0
    lbA = np.tile(rate_min, N) + t0
    ubA = np.tile(rate_max, N) + t0
    return T, t0, lb_u, ub_u, lbA, ubA


def build_multi_input_rate_operator(N: int, nu: int) -> np.ndarray:
    T_stage = np.eye(N) - np.diag(np.ones(N - 1), -1)
    return np.kron(T_stage, np.eye(nu))


def normalize_stagewise_input(value, nu: int, N: int, label: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return float(arr) * np.ones((nu, N))
    if arr.shape == (nu, N):
        return arr.astype(float)
    flat = arr.reshape(-1)
    if flat.size == nu:
        return np.tile(flat.reshape(nu, 1), (1, N))
    if nu == 1 and flat.size == N:
        return flat.reshape(1, N)
    if flat.size == nu * N:
        return flat.reshape((nu, N), order="F")
    raise ValueError(f"{label} must be scalar, length {nu}, shape ({nu}, {N}), or length {nu * N}.")


def normalize_input_vector(value, nu: int, label: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return float(arr) * np.ones(nu)
    flat = arr.reshape(-1)
    if flat.size != nu:
        raise ValueError(f"{label} must be scalar or contain {nu} values.")
    return flat.astype(float)


def normalize_input_weight(value, nu: int, label: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return float(arr) * np.eye(nu)
    if arr.shape == (nu, nu):
        return arr.astype(float)
    flat = arr.reshape(-1)
    if flat.size == nu:
        return np.diag(flat.astype(float))
    raise ValueError(f"{label} must be scalar, length {nu}, or shape ({nu}, {nu}).")
