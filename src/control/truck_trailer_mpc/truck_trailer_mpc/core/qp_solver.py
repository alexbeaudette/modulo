"""Condensed QP assembly and OSQP solver adapter for TruckTrailerMPC."""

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
    """OSQP-backed solver matching the MATLAB condensed QP formulation.

    The OSQP workspace is built once and reused. `setup()` performs the symbolic
    analysis and initial factorization, and calling it every control step was the
    dominant cost in this loop. Across steps only the numeric values change --
    the sparsity patterns of P and A are fixed by the horizon -- so subsequent
    steps go through `update()`, which reuses the symbolic analysis.

    The cache is keyed on the sparsity patterns; anything unexpected (a changed
    horizon, an OSQP build without `update`) falls back to a fresh `setup()`, so
    behaviour is unchanged in the worst case.
    """

    def __init__(self):
        self._solver = None
        self._signature = None

    @staticmethod
    def _signature_of(P_csc, A_csc):
        """Sparsity fingerprint; `update()` is only valid while this holds."""
        return (
            P_csc.shape,
            A_csc.shape,
            P_csc.indptr.tobytes(),
            P_csc.indices.tobytes(),
            A_csc.indptr.tobytes(),
            A_csc.indices.tobytes(),
        )

    def solve(self, problem: QpProblem) -> QpSolution:
        if sp is None:
            raise RuntimeError("SciPy is required for OSQP-based TruckTrailerMPC solving.")
        try:
            import osqp
        except ImportError as exc:
            raise RuntimeError("OSQP is required for TruckTrailerMPC solving.") from exc

        # OSQP reads only the upper triangle of P; keep it consistent between
        # setup() and update() so the value vectors line up.
        P_csc = sp.triu(sp.csc_matrix(problem.H), format="csc")
        A_csc = sp.csc_matrix(problem.A)
        signature = self._signature_of(P_csc, A_csc)

        result = None
        if self._solver is not None and self._signature == signature:
            try:
                self._solver.update(
                    Px=P_csc.data, Ax=A_csc.data, q=problem.f, l=problem.lower, u=problem.upper
                )
                result = self._solver.solve()
            except Exception:  # pragma: no cover - falls back to a clean setup
                self._solver = None
                self._signature = None

        if result is None:
            solver = osqp.OSQP()
            solver.setup(
                P=P_csc,
                q=problem.f,
                A=A_csc,
                l=problem.lower,
                u=problem.upper,
                verbose=False,
                polish=False,
                max_iter=20000,
            )
            result = solver.solve()
            self._solver = solver
            self._signature = signature

        if result.x is None or result.info.status_val not in (1, 2):
            raise RuntimeError(f"OSQP failed: {result.info.status}")
        U = np.asarray(result.x, dtype=float)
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
    """Build stacked prediction matrices for a time-invariant affine model.

    The powers of `Ad` are accumulated once and reused. The previous version
    called `np.linalg.matrix_power` inside a double loop -- O(N^2) calls, about
    820 of them per control step at N=40 -- recomputing the same powers over and
    over. `Bu` is block-Toeplitz (block (i, j) is Ad^(i-j) @ Bd) and `D` is a
    running sum, so both follow from one pass.
    """
    Ad = np.asarray(Ad, dtype=float)
    Bd = np.asarray(Bd, dtype=float).reshape(Ad.shape[0], -1)
    Wd = np.asarray(Wd, dtype=float).reshape(Ad.shape[0])
    nx = Ad.shape[0]
    nu = Bd.shape[1]

    # a_pow[k] = Ad^k, ab[k] = Ad^k @ Bd, for k = 0 .. N-1 (plus Ad^N for Ax).
    a_pow = [np.eye(nx)]
    for _ in range(N):
        a_pow.append(a_pow[-1] @ Ad)
    ab = [p @ Bd for p in a_pow[:N]]

    Ax = np.zeros((N * nx, nx))
    Bu = np.zeros((N * nx, N * nu))
    D = np.zeros(N * nx)
    running = np.zeros(nx)
    for i in range(1, N + 1):
        row = slice((i - 1) * nx, i * nx)
        Ax[row, :] = a_pow[i]
        # D[i] = sum_{j=1..i} Ad^(j-1) @ Wd, i.e. D[i] = D[i-1] + Ad^(i-1) @ Wd.
        running = running + a_pow[i - 1] @ Wd
        D[row] = running
        for j in range(1, i + 1):
            col = slice((j - 1) * nu, j * nu)
            Bu[row, col] = ab[i - j]
    return Ax, Bu, D


def build_time_varying_prediction_matrices(Ad, Bd, Wd):
    """Condense stagewise affine models into X = Ax*x0 + Bu*U + D."""
    Ad, Bd, Wd = (np.asarray(value, dtype=float) for value in (Ad, Bd, Wd))
    N, nx, nu = Bd.shape
    if Ad.shape != (N, nx, nx) or Wd.shape != (N, nx):
        raise ValueError("Stagewise affine model dimensions do not match.")
    Ax, Bu, D = np.zeros((N * nx, nx)), np.zeros((N * nx, N * nu)), np.zeros(N * nx)
    state_map, input_map, offset = np.eye(nx), np.zeros((nx, N * nu)), np.zeros(nx)
    for stage in range(N):
        state_map = Ad[stage] @ state_map
        input_map = Ad[stage] @ input_map
        offset = Ad[stage] @ offset + Wd[stage]
        input_map[:, stage * nu:(stage + 1) * nu] += Bd[stage]
        row = slice(stage * nx, (stage + 1) * nx)
        Ax[row], Bu[row], D[row] = state_map, input_map, offset
    return Ax, Bu, D


def build_cost_terms(Ax, Bu, D, Q, R, P, N, U0, X0, X_ref):
    """Build Hessian and gradient for the MATLAB prototype objective."""
    nx = np.asarray(Q).shape[0]
    Qbar = np.kron(np.eye(N), np.asarray(Q, dtype=float))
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


def build_constraints(Bd, N, U0, umin, umax, delta_umin, delta_umax):
    """Build steering magnitude and steering-rate constraints."""
    nu = np.asarray(Bd).reshape(np.asarray(Bd).shape[0], -1).shape[1]
    if nu != 1:
        raise ValueError("TruckTrailerMPC QP currently expects one steering input.")
    T = np.eye(N) - np.diag(np.ones(N - 1), -1)
    t0 = np.zeros(N)
    t0[0] = float(np.asarray(U0).reshape(-1)[0])
    lb_u = float(umin) * np.ones(N)
    ub_u = float(umax) * np.ones(N)
    lbA = float(delta_umin) * np.ones(N) + t0
    ubA = float(delta_umax) * np.ones(N) + t0
    return T, t0, lb_u, ub_u, lbA, ubA
