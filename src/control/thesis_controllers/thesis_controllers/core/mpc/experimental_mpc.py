"""Opt-in, stagewise kinematic MPC; no planner, CarSim, or training dependencies.

Install as ``four_state_mpc.experimental_mpc``. The caller supplies a coherent
time-domain reference and owns progress, stop/gear supervision and collision
checking. No solver result here certifies physical collision-free execution.
"""
from __future__ import annotations

import time
from math import sin, cos, tan
from dataclasses import replace
from typing import Callable, TypedDict

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_discrete_are

from .config import FourStateMpcConfig
from .four_state_mpc import ControllerCommand, ControllerOutput
from .error_state_v1_mpc import compute_stagewise_directional_V1_bounds
from .models import continuous_dynamics
from .qp_solver import QpProblem, QpSolver

# Existing measured-stop threshold also bounds the moving DARE surrogate domain.
TERMINAL_MIN_MOVING_SPEED_MPS = 0.05


class _RequiredStageReference(TypedDict):
    positions: np.ndarray  # [N+1,4]: trailer x,y,yaw,gamma
    controls: np.ndarray  # [N,2]: physical delta,signed truck V1


class StageReference(_RequiredStageReference, total=False):
    direction: int
    speed_transition: np.ndarray
    measured_speed_reference: np.ndarray  # [N+1], physical measured V1 for F2
    physical_speed_profile: np.ndarray  # [N], known interval-average V1; fixes Vcmd
    physical_speed_kind: str  # driving_interval_average (default) or braking_interval_average
    search_start_idx: int
    state_inequalities: list[dict]
    nonlinear_state_validator: Callable[[np.ndarray], None]


def continuous_model(state, command, config, *, speed_tau=0.0, speed_bias=0.0, residual_model=None, physical_speed=None):
    """Shared nonlinear kinematics plus analytical state/input Jacobians.

    ``speed_tau > 0`` adds measured V1 as state 4 and models
    dv/dt = (V1_command + speed_bias - v)/speed_tau. Bias is an explicitly
    identified fixed parameter, never an unobserved online adaptation.
    """
    x = np.asarray(state, dtype=float)
    u = np.asarray(command, dtype=float)
    n = 5 if speed_tau > 0.0 else 4
    if x.shape != (n,) or u.shape != (2,):
        raise ValueError("state/command dimensions do not match selected model")
    if physical_speed is not None and (speed_tau > 0 or not np.isfinite(physical_speed)):
        raise ValueError("physical_speed must be finite and cannot combine with speed_tau")
    delta, requested_v = u
    v = float(physical_speed) if physical_speed is not None else (x[4] if n == 5 else requested_v)
    theta, gamma = x[2:4]
    l1, lc, l2 = config.geom.L1, config.geom.L1c, config.geom.L2
    h = lc / l1
    sg, cg, st, ct = np.sin(gamma), np.cos(gamma), np.sin(theta), np.cos(theta)
    td, sec2 = np.tan(delta), 1.0 / np.cos(delta) ** 2
    speed_factor = cg - h * td * sg
    speed_gamma = -v * (sg + h * td * cg)
    speed_delta = -v * h * sec2 * sg
    yaw_gamma = v / l2 * (cg - h * td * sg)
    yaw_delta = v * h / l2 * sec2 * cg
    f = np.zeros(n)
    f[:4] = continuous_dynamics(x[:4], float(delta), float(v), config)
    a, b = np.zeros((n, n)), np.zeros((n, 2))
    a[0, 2], a[1, 2] = -v * speed_factor * st, v * speed_factor * ct
    a[0, 3], a[1, 3] = speed_gamma * ct, speed_gamma * st
    a[2, 3], a[3, 3] = yaw_gamma, -yaw_gamma
    b[:4, 0] = [speed_delta * ct, speed_delta * st, yaw_delta, v / l1 * sec2 - yaw_delta]
    speed_jac = continuous_dynamics(x[:4], float(delta), 1.0, config)
    if n == 5:
        a[:4, 4] = speed_jac
        f[4] = (requested_v + speed_bias - v) / speed_tau
        a[4, 4], b[4, 1] = -1.0 / speed_tau, 1.0 / speed_tau
    elif physical_speed is None:
        b[:, 1] = speed_jac
    if residual_model is not None:
        # A frozen provider returns derivatives in world-state coordinates,
        # using physical signed speed (not target speed for the lag model).
        correction, rx, ru = residual_model(x[:4].copy(), np.array([delta, v]))
        correction, rx, ru = (np.asarray(value, dtype=float) for value in (correction, rx, ru))
        if (correction.shape != (4,) or rx.shape != (4, 4) or ru.shape != (4, 2)
                or not all(np.all(np.isfinite(value)) for value in (correction, rx, ru))):
            raise ValueError("residual model must return finite derivative[4], jac_x[4,4], jac_u[4,2]")
        f[:4] += correction
        a[:4, :4] += rx
        b[:4, 0] += ru[:, 0]
        if n == 5:
            a[:4, 4] += ru[:, 1]
        elif physical_speed is None:
            b[:, 1] += ru[:, 1]
    return f, a, b


def linearized_rk4(state, command, config, *, speed_tau=0.0, speed_bias=0.0, residual_model=None, physical_speed=None):
    """RK4 discrete flow, exact Jacobians of that RK4 map and affine offset.

    Angular states remain locally unwrapped during differentiation/integration.
    A caller wraps differences; wrapping the map would introduce discontinuities.
    """
    x, u = np.asarray(state, dtype=float), np.asarray(command, dtype=float)
    n, dt = x.size, float(config.Ts)
    ident = np.eye(n)
    model_options = dict(speed_tau=speed_tau, speed_bias=speed_bias, residual_model=residual_model, physical_speed=physical_speed)
    k1, a1, b1 = continuous_model(x, u, config, **model_options)
    x2a, x2b = ident + dt / 2 * a1, dt / 2 * b1
    k2, a2, b2 = continuous_model(x + dt / 2 * k1, u, config, **model_options)
    a2, b2 = a2 @ x2a, a2 @ x2b + b2
    x3a, x3b = ident + dt / 2 * a2, dt / 2 * b2
    k3, a3, b3 = continuous_model(x + dt / 2 * k2, u, config, **model_options)
    a3, b3 = a3 @ x3a, a3 @ x3b + b3
    x4a, x4b = ident + dt * a3, dt * b3
    k4, a4, b4 = continuous_model(x + dt * k3, u, config, **model_options)
    a4, b4 = a4 @ x4a, a4 @ x4b + b4
    next_state = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    ad = ident + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    bd = dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
    return next_state, ad, bd, next_state - ad @ x - bd @ u


def batched_linearized_rk4(states, commands, config, *, speed_tau=0., speed_bias=0., physical_speed=None):
    """The same RK4 flow/Jacobians, evaluated at independent horizon stages.

    Residual-model callbacks use the original scalar implementation instead.
    No angles are wrapped, and no dynamics or integration steps are changed.
    """
    x, u = np.asarray(states, dtype=float), np.asarray(commands, dtype=float)
    if x.ndim != 2 or x.shape[1] != (5 if speed_tau > 0 else 4) or u.shape != (len(x), 2):
        raise ValueError("state/command dimensions do not match selected model")
    if physical_speed is not None:
        physical_speed = np.asarray(physical_speed)
        if speed_tau > 0 or physical_speed.shape != (len(x),) or not np.isfinite(physical_speed).all():
            raise ValueError("physical_speed must be finite and cannot combine with speed_tau")
    count, nx = x.shape
    dt = config.Ts
    ident = np.broadcast_to(np.eye(nx), (count, nx, nx))
    l1, lc, l2 = config.geom.L1, config.geom.L1c, config.geom.L2
    ratio = lc / l1

    def model(z):
        theta, gamma, delta = z[:, 2], z[:, 3], u[:, 0]
        v = physical_speed if physical_speed is not None else (z[:, 4] if nx == 5 else u[:, 1])
        sg, cg = np.sin(gamma), np.cos(gamma)
        st, ct, td = np.sin(theta), np.cos(theta), np.tan(delta)
        sec2 = 1 / np.cos(delta) ** 2
        factor = cg - ratio * td * sg
        yaw_factor = (sg + ratio * td * cg) / l2
        speed_gamma = -v * (sg + ratio * td * cg)
        speed_delta = -v * ratio * sec2 * sg
        yaw_gamma = v / l2 * factor
        yaw_delta = v * ratio / l2 * sec2 * cg
        f = np.zeros_like(z)
        f[:, 0], f[:, 1] = v * factor * ct, v * factor * st
        f[:, 2] = v * yaw_factor
        f[:, 3] = v / l1 * td - f[:, 2]
        a, b = np.zeros((count, nx, nx)), np.zeros((count, nx, 2))
        a[:, 0, 2], a[:, 1, 2] = -v * factor * st, v * factor * ct
        a[:, 0, 3], a[:, 1, 3] = speed_gamma * ct, speed_gamma * st
        a[:, 2, 3], a[:, 3, 3] = yaw_gamma, -yaw_gamma
        b[:, 0, 0], b[:, 1, 0] = speed_delta * ct, speed_delta * st
        b[:, 2, 0], b[:, 3, 0] = yaw_delta, v / l1 * sec2 - yaw_delta
        speed_jac = np.column_stack((factor * ct, factor * st, yaw_factor, td / l1 - yaw_factor))
        if nx == 5:
            a[:, :4, 4] = speed_jac
            f[:, 4] = (u[:, 1] + speed_bias - v) / speed_tau
            a[:, 4, 4], b[:, 4, 1] = -1 / speed_tau, 1 / speed_tau
        elif physical_speed is None:
            b[:, :, 1] = speed_jac
        return f, a, b

    k1, a1, b1 = model(x)
    k2, a2, b2 = model(x + dt / 2 * k1)
    a2, b2 = a2 @ (ident + dt / 2 * a1), a2 @ (dt / 2 * b1) + b2
    k3, a3, b3 = model(x + dt / 2 * k2)
    a3, b3 = a3 @ (ident + dt / 2 * a2), a3 @ (dt / 2 * b2) + b3
    k4, a4, b4 = model(x + dt * k3)
    a4, b4 = a4 @ (ident + dt * a3), a4 @ (dt * b3) + b4
    following = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    ad = ident + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    bd = dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
    offset = following - np.einsum('nij,nj->ni', ad, x) - np.einsum('nij,nj->ni', bd, u)
    return following, ad, bd, offset


def rk4_flow(state, command, config, *, speed_tau=0., speed_bias=0., physical_speed=None):
    """Nonlinear validation flow, avoiding unused Jacobians at every substep."""
    x, u, dt = np.asarray(state), np.asarray(command), config.Ts
    if physical_speed is not None and (speed_tau > 0 or not np.isfinite(physical_speed)):
        raise ValueError("physical_speed must be finite and cannot combine with speed_tau")
    l1, lc, l2 = config.geom.L1, config.geom.L1c, config.geom.L2
    steering = tan(float(u[0]))
    def derivative(z):
        v = physical_speed if physical_speed is not None else (z[4] if speed_tau else u[1])
        sg, cg = sin(z[3]), cos(z[3])
        speed = (v / l1) * (l1 * cg - lc * steering * sg)
        yaw = (v / l2) * sg + (lc / l2) * (v / l1) * steering * cg
        f = [speed * cos(z[2]), speed * sin(z[2]), yaw, (v / l1) * steering - yaw]
        if speed_tau:
            f.append((u[1] + speed_bias - v) / speed_tau)
        return np.array(f)
    k1 = derivative(x)
    k2 = derivative(x + dt / 2 * k1)
    k3 = derivative(x + dt / 2 * k2)
    k4 = derivative(x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def _positive_semidefinite(value, shape, name):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != shape or not np.all(np.isfinite(matrix))
            or not np.allclose(matrix, matrix.T)
            or np.min(np.linalg.eigvalsh(matrix)) < -1e-10):
        raise ValueError(f"{name} must be a finite symmetric positive-semidefinite {shape} matrix")
    return matrix


def steering_increment_terminal_value(state, steering, physical_speed, config, q):
    """Projected local kinematic infinite-horizon surrogate, not a stop proof.

    z=[lateral, heading, gamma, previous steering error], w=steering increment.
    Its stage cost is e'Qe + R*(r+w)^2 + P*w^2, so the DARE includes the exact
    state/input cross term. Signed speed is frozen. Along-track error is
    projected out; coupling discarded at curved references is reported.
    No tire, brake, residual, speed-lag or constrained-terminal-set guarantee.
    """
    info=dict(applied=False, model='projected_nominal_kinematic_steering_increment',
              physical_speed_mps=float(physical_speed), fallback_reason=None)
    if abs(physical_speed)<=1e-12:
        info['fallback_reason']='zero_speed_no_moving_terminal_surrogate'
        return None,info
    if abs(physical_speed)<TERMINAL_MIN_MOVING_SPEED_MPS:
        info['fallback_reason']='below_measured_stop_speed_moving_model_domain'
        return None,info
    state=np.asarray(state,dtype=float).reshape(4)
    command=np.array([steering,physical_speed])
    next_state,ad,bd,_=linearized_rk4(state,command,config)
    def normal_frame(theta):
        return np.array([[-np.sin(theta),np.cos(theta),0.,0.],
                         [0.,0.,1.,0.],[0.,0.,0.,1.]])
    current,following=normal_frame(state[2]),normal_frame(next_state[2])
    a3=following@ad@current.T
    b3=following@bd[:,0]
    a=np.zeros((4,4));a[:3,:3]=a3;a[:3,3]=b3;a[3,3]=1.
    b=np.r_[b3,1.].reshape(4,1)
    rdelta=float(config.R_v1[0,0]);pdelta=float(config.P_v1[0,0])
    qa=np.zeros((4,4));qa[:3,:3]=q;qa[3,3]=rdelta
    ru=np.array([[rdelta+pdelta]])
    cross=np.array([[0.],[0.],[0.],[rdelta]])
    controllability=np.column_stack([np.linalg.matrix_power(a,k)@b for k in range(4)])
    qe,qv=np.linalg.eigh(qa)
    output=np.diag(np.sqrt(np.maximum(qe,0.)))@qv.T
    observability=np.vstack([output@np.linalg.matrix_power(a,k) for k in range(4)])
    info.update(controllability_rank=int(np.linalg.matrix_rank(controllability)),
        observability_rank=int(np.linalg.matrix_rank(observability)),
        discarded_alongtrack_coupling=float(np.linalg.norm(following@ad@np.array([np.cos(state[2]),np.sin(state[2]),0.,0.]))))
    if ru[0,0]<=0 or info['controllability_rank']<4 or info['observability_rank']<4:
        info['fallback_reason']='uncontrollable_unobservable_or_nonpositive_increment_cost'
        return None,info
    try:
        value=solve_discrete_are(a,b,qa,ru,s=cross)
        value=.5*(value+value.T)
        gain=np.linalg.solve(ru+b.T@value@b,b.T@value@a+cross.T)
        residual=value-(a.T@value@a-(a.T@value@b+cross)@gain+qa)
        relative=float(np.linalg.norm(residual)/max(1.,np.linalg.norm(value)))
        eigenvalues=np.linalg.eigvalsh(value)
        poles=np.linalg.eigvals(a-b@gain)
        radius=float(np.max(np.abs(poles)))
        info.update(dare_relative_residual=relative,closed_loop_spectral_radius=radius,
            closed_loop_poles=[[float(z.real),float(z.imag)] for z in poles],
            value_min_eigenvalue=float(eigenvalues[0]),value_max_eigenvalue=float(eigenvalues[-1]))
        if (not np.isfinite(value).all() or not np.isfinite(relative) or relative>1e-8
                or eigenvalues[0]<-1e-9*max(1.,abs(eigenvalues[-1])) or not radius<1.-1e-10):
            info['fallback_reason']='invalid_dare_value_residual_or_closed_loop_poles'
            return None,info
    except (ValueError,np.linalg.LinAlgError) as error:
        info['fallback_reason']='dare_solver_failure:'+str(error)
        return None,info
    info['applied']=True
    return value,info


class ExperimentalKinematicMpc:
    """Sparse LTV MPC with bounded nonlinear feasibility correction.

    Reference: positions[N+1,4], controls[N,2], optional direction (+/-1),
    speed_transition[N] (allows slowing below configured minimum), and
    search_start_idx. No horizon may contain both forward and reverse speeds.
    A wholly stopped horizon requires explicit direction. All-zero speed
    references impose zero commands, so the caller must supply feasible ramps.

    Defaults preserve configured stage costs: Q is [lateral, heading, gamma],
    R_v1 is control-reference cost and P_v1 is command-increment cost. There is
    no special terminal weight. longitudinal_weight is explicit and defaults
    zero. Optional maximum_articulation adds a hard linearized prediction bound;
    nonlinear rollout is checked strictly, independently of QP residual tolerance.
    An unsafe candidate permits at most three relinearizations with the original
    reference objective, followed by rejection if physical feasibility is absent.
    Optional applied_first_step(state4, control2, dt)->state4 certifies the caller's
    actual first integration step. No state/command clipping or slack is used.
    """
    def __init__(self, config: FourStateMpcConfig | None = None, *, speed_tau=0.0, speed_bias=None,
                 maximum_articulation=None, longitudinal_weight=0.0,
                 constraint_tolerance=2e-6, residual_model=None,
                 solver_eps_abs=1e-8, solver_eps_rel=1e-8, cold_retry_on_solver_failure=True, qp_observer=None,
                 solver_rho=None, cold_retry_rho=10.0, cold_retry_polish=True,
                 solver_row_scaling=False, cold_retry_row_scaling=True, terminal_cost=None,
                 fast_assembly=False, qp_formulation="sparse", solver_reuse_workspace=False,
                 solver_backend="osqp",
                 applied_first_step=None):
        self.config = config or FourStateMpcConfig()
        if qp_formulation not in ("sparse", "condensed"):
            raise ValueError("unknown stagewise QP formulation")
        self.fast_assembly = bool(fast_assembly)
        self.qp_formulation = qp_formulation
        self._assembly_cache = {}
        self._terminal_cache = {}
        if terminal_cost not in (None, "dare_steering_increment"):
            raise ValueError("unknown terminal_cost")
        if terminal_cost is not None and speed_tau > 0:
            raise ValueError("steering terminal surrogate does not include speed_tau state")
        self.terminal_cost=terminal_cost
        self.speed_tau = float(speed_tau)
        self.speed_bias = 0.0 if speed_bias is None else float(speed_bias)
        self.maximum_articulation = maximum_articulation
        self.longitudinal_weight = float(longitudinal_weight)
        self.constraint_tolerance = float(constraint_tolerance)
        if applied_first_step is not None and not callable(applied_first_step):
            raise ValueError("applied_first_step must be callable or None")
        self.applied_first_step = applied_first_step
        # Optional frozen learned dynamics hook. The provider owns documented
        # bounds/support checks and returns zeros outside coverage. Exceptions
        # abort the solve; they are never silently converted to nominal motion.
        # Units: correction is continuous-time d[x2,y2,psi2,gamma]/dt.
        # Signature: (state4, physical_control2) -> (correction4, jac_x, jac_u).
        if residual_model is not None and not callable(residual_model):
            raise ValueError("residual_model must be callable or None")
        self.residual_model = residual_model
        values = [self.speed_tau, self.speed_bias, self.longitudinal_weight, self.constraint_tolerance]
        if not np.all(np.isfinite(values)) or min(self.speed_tau, self.longitudinal_weight, self.constraint_tolerance) < 0:
            raise ValueError("model parameters/weights/tolerance must be finite and nonnegative except signed bias")
        if self.speed_tau == 0 and self.speed_bias != 0:
            raise ValueError("speed_bias requires an identified speed response model")
        if self.speed_tau > 0 and self.speed_tau < self.config.Ts:
            raise ValueError("speed_tau must be at least Ts for the selected explicit integration")
        if maximum_articulation is not None and (not np.isfinite(maximum_articulation) or not 0 < maximum_articulation < np.pi):
            raise ValueError("maximum_articulation must be in (0, pi)")
        if self.config.Ts <= 0 or self.config.N < 1:
            raise ValueError("positive Ts and N required")
        # A separate numerical configuration makes the experimental default
        # compatible with the strict postsolve check without mutating caller
        # configuration or defaults of any existing controller.
        if not all(np.isfinite(v) and v > 0 for v in (solver_eps_abs, solver_eps_rel)):
            raise ValueError("experimental solver tolerances must be finite and positive")
        self.solver_config = replace(self.config, osqp_eps_abs=float(solver_eps_abs),
                                     osqp_eps_rel=float(solver_eps_rel))
        self._solver_options = dict(reuse_workspace=bool(solver_reuse_workspace),
            backend=solver_backend,
            condense_state_count=(self.config.N + 1) * (5 if speed_tau > 0 else 4)
            if qp_formulation == "condensed" else 0)
        self.solver = QpSolver.from_config(self.solver_config, rho=solver_rho,
            row_scaling=solver_row_scaling, **self._solver_options)
        self._primary_solver_fresh = True
        self.solver_row_scaling = self.solver.row_scaling
        self.cold_retry_row_scaling = bool(cold_retry_row_scaling)
        self.solver_rho = self.solver.rho
        if cold_retry_rho is not None and (not np.isfinite(cold_retry_rho) or float(cold_retry_rho) <= 0):
            raise ValueError("cold_retry_rho must be finite and positive, or None")
        self.cold_retry_rho = None if cold_retry_rho is None else float(cold_retry_rho)
        self.cold_retry_polish = bool(cold_retry_polish)
        self.cold_retry_on_solver_failure = bool(cold_retry_on_solver_failure)
        self._warm_history_ready = False
        if qp_observer is not None and not callable(qp_observer):
            raise ValueError("qp_observer must be callable or None")
        self.qp_observer = qp_observer
        self._sequence_index = 0

    def _fast_problem(self, x, previous, xr, ur, cfg, q, r, p, terminal_value,
                      physical_profile, direction, stage_reference):
        """Assemble the identical stagewise QP using cached sparse blocks."""
        n, nx = cfg.N, x.size
        ns, ni = (n + 1) * nx, 2 * n
        key = (n, nx, r.tobytes(), p.tobytes())
        if key not in self._assembly_cache:
            t = sp.eye(ni, format='csc') - sp.diags(np.ones(ni-2), -2, shape=(ni, ni), format='csc')
            pbar = sp.kron(sp.eye(n), p, format='csc')
            h_input = 2 * (sp.kron(sp.eye(n), r, format='csc') + t.T @ pbar @ t)
            identity = np.arange(ns)
            stage = np.arange(n)[:, None, None]
            i, j = np.indices((nx, nx))
            a_rows = np.broadcast_to((stage+1)*nx + i, (n, nx, nx)).ravel()
            a_cols = np.broadcast_to(stage*nx + j, (n, nx, nx)).ravel()
            i, j = np.indices((nx, 2))
            b_rows = np.broadcast_to((stage+1)*nx + i, (n, nx, 2)).ravel()
            b_cols = np.broadcast_to(ns+2*stage + j, (n, nx, 2)).ravel()
            rows, cols = np.r_[identity, a_rows, b_rows], np.r_[identity, a_cols, b_cols]
            zero = sp.csc_matrix((ni, ns))
            inputs = sp.hstack([zero, sp.eye(ni)], format='csc')
            rates = sp.hstack([zero, t], format='csc')
            gamma = sp.csc_matrix((np.ones(n+1), (np.arange(n+1), np.arange(n+1)*nx+3)), shape=(n+1, ns+ni))
            self._assembly_cache[key] = t, pbar, h_input, rows, cols, inputs, rates, gamma
        t, pbar, h_input, eq_rows, eq_cols, inputs, rates, gamma = self._assembly_cache[key]
        c = np.zeros((n, 3, nx))
        theta = xr[1:, 2]
        c[:, 0, 0], c[:, 0, 1] = -np.sin(theta), np.cos(theta)
        c[:, 1, 2], c[:, 2, 3] = 1., 1.
        qq = np.einsum('nai,ab,nbj->nij', c, q, c)
        if terminal_value is not None:
            qq[-1] = 0.
        tangent = np.zeros((n, nx))
        tangent[:, 0], tangent[:, 1] = np.cos(theta), np.sin(theta)
        qq += self.longitudinal_weight * np.einsum('ni,nj->nij', tangent, tangent)
        h = sp.block_diag((sp.csc_matrix((nx, nx)), sp.block_diag(list(2*qq)), h_input), format='csc')
        href = ur.ravel()
        prev_offset = np.r_[previous, np.zeros(ni-2)]
        rate_ref = t @ href - prev_offset
        f = np.r_[np.zeros(ns), 2 * t.T @ pbar @ rate_ref]
        if terminal_value is not None:
            transform = sp.csc_matrix((
                [-np.sin(xr[-1, 2]), np.cos(xr[-1, 2]), 1., 1., 1.],
                ([0, 0, 1, 2, 3], [n*nx, n*nx+1, n*nx+2, n*nx+3, ns+ni-2])), shape=(4, ns+ni))
            h = h + 2 * transform.T @ sp.csc_matrix(terminal_value) @ transform
        if self.residual_model is None:
            following, ads, bds, offsets = batched_linearized_rk4(
                xr[:-1], ur, cfg, speed_tau=self.speed_tau, speed_bias=self.speed_bias,
                physical_speed=physical_profile)
        else:
            results = [linearized_rk4(xr[k], ur[k], cfg, speed_tau=self.speed_tau,
                speed_bias=self.speed_bias, residual_model=self.residual_model,
                physical_speed=None if physical_profile is None else physical_profile[k]) for k in range(n)]
            following, ads, bds, offsets = (np.asarray(v) for v in zip(*results))
        defects = following - xr[1:]
        rhs = np.r_[x-xr[0], defects.ravel()]
        eq = sp.csc_matrix((np.r_[np.ones(ns), -ads.ravel(), -bds.ravel()],
                            (eq_rows, eq_cols)), shape=(ns, ns+ni))
        transition = np.asarray(stage_reference.get('speed_transition', np.zeros(n, dtype=bool)), dtype=bool)
        if transition.shape != (n,):
            raise ValueError('speed_transition must have shape [N]')
        vlo, vhi = compute_stagewise_directional_V1_bounds(ur[:, 1], direction, {'active': transition}, cfg)
        if physical_profile is not None:
            if np.any(ur[:, 1] < vlo-1e-12) or np.any(ur[:, 1] > vhi+1e-12):
                raise ValueError('fixed speed preview commands exceed existing directional bounds')
            vlo, vhi = ur[:, 1], ur[:, 1]
        ulo = np.column_stack([np.full(n, cfg.umin), vlo]).ravel()
        uhi = np.column_stack([np.full(n, cfg.umax), vhi]).ravel()
        increments = np.tile([cfg.Ts*cfg.max_steer_rate_radps, cfg.Ts*cfg.V1_rate_max_mps2], n)
        blocks = [eq, inputs, rates]
        lower = [rhs, ulo-href, -increments-rate_ref]
        upper = [rhs, uhi-href, increments-rate_ref]
        if self.maximum_articulation is not None:
            blocks.append(gamma)
            lower.append(-self.maximum_articulation-xr[:, 3])
            upper.append(self.maximum_articulation-xr[:, 3])
        for item in stage_reference.get('state_inequalities', ()):
            stage, coefficients, bound = item['stage'], np.asarray(item['A'], dtype=float), np.asarray(item['b'], dtype=float)
            if (not isinstance(stage, (int, np.integer)) or not 0 <= stage <= n
                or coefficients.ndim != 2 or coefficients.shape[1] != 4
                or bound.shape != (coefficients.shape[0],)
                or not np.isfinite(coefficients).all() or not np.isfinite(bound).all()):
                raise ValueError('state inequalities require stage in [0,N], finite A[m,4], b[m]')
            extra = sp.hstack([sp.csc_matrix((len(bound), stage*nx)), sp.csc_matrix(coefficients),
                              sp.csc_matrix((len(bound), ns+ni-stage*nx-4))], format='csc')
            blocks.append(extra)
            lower.append(np.full(len(bound), -np.inf))
            upper.append(bound-coefficients @ xr[stage, :4])
        problem = QpProblem(H=h.tocsc(), f=f, A=sp.vstack(blocks, format='csc'),
            lower=np.concatenate(lower), upper=np.concatenate(upper),
            Ax=np.empty((0, 0)), Bu=np.empty((0, 0)), D=np.empty(0),
            rate_operator=t, rate_offset=prev_offset)
        return problem, offsets, defects, t, prev_offset

    def step(self, state, previous_command, stage_reference: StageReference, *, measured_V1=None, observed_dt=None) -> ControllerOutput:
        started = time.perf_counter()
        sequence_index = self._sequence_index
        self._sequence_index += 1
        cfg, nstage = self.config, int(self.config.N)
        if observed_dt is not None and (not np.isfinite(observed_dt) or not np.isclose(observed_dt, cfg.Ts, rtol=0, atol=1e-9)):
            raise ValueError("observed_dt must equal the configured fixed controller period")
        x = np.asarray(state, dtype=float).reshape(4).copy()
        previous = np.asarray(previous_command, dtype=float).reshape(2)
        xr = np.asarray(stage_reference["positions"], dtype=float).copy()
        ur = np.asarray(stage_reference["controls"], dtype=float).copy()
        if xr.shape != (nstage + 1, 4) or ur.shape != (nstage, 2):
            raise ValueError("reference must contain positions[N+1,4] and controls[N,2]")
        if not all(np.all(np.isfinite(v)) for v in (x, previous, xr, ur)):
            raise ValueError("state, previous command, and reference must be finite")
        signs = np.unique(np.sign(ur[np.abs(ur[:, 1]) > 1e-12, 1]))
        direction = stage_reference.get("direction", float(signs[0]) if signs.size == 1 else None)
        if direction not in (-1, 1) or signs.size > 1 or (signs.size and signs[0] != direction):
            raise ValueError("explicit single direction required; horizons cannot cross a cusp")
        physical_profile = stage_reference.get("physical_speed_profile")
        physical_speed_kind = stage_reference.get("physical_speed_kind", "driving_interval_average")
        if physical_profile is None and "physical_speed_kind" in stage_reference:
            raise ValueError("physical_speed_kind requires physical_speed_profile")
        if physical_profile is not None:
            if physical_speed_kind not in ("driving_interval_average", "braking_interval_average"):
                raise ValueError("unknown physical_speed_kind")
            physical_profile = np.asarray(physical_profile, dtype=float).copy()
            if self.speed_tau > 0:
                raise ValueError("physical_speed_profile cannot combine with speed_tau")
            if (physical_profile.shape != (nstage,) or not np.all(np.isfinite(physical_profile))
                    or np.any(direction * physical_profile < -1e-12)):
                raise ValueError("physical_speed_profile requires finite same-gear interval averages[N]")
            # Only an explicit braking-domain declaration permits physical
            # motion at zero commanded speed. The caller owns neutral/pressure;
            # this flag neither supplies a brake model nor relaxes constraints.
            if (physical_speed_kind != "braking_interval_average" and
                    np.any((np.abs(ur[:, 1]) <= 1e-12) & (np.abs(physical_profile) > 1e-12))):
                raise ValueError("physical_speed_profile requires explicit zero-speed brake-domain fallback")
        xr[:, 2:4] = np.unwrap(xr[:, 2:4], axis=0)
        x[2:4] = xr[0, 2:4] + (x[2:4] - xr[0, 2:4] + np.pi) % (2 * np.pi) - np.pi
        nx = 5 if self.speed_tau > 0 else 4
        if nx == 5:
            if measured_V1 is None or not np.isfinite(measured_V1):
                raise ValueError("identified speed-response MPC requires measured rear-axle V1")
            x = np.r_[x, float(measured_V1)]
            speed_reference = np.asarray(stage_reference.get(
                "measured_speed_reference", np.r_[ur[:, 1], ur[-1, 1]]), dtype=float)
            if speed_reference.shape != (nstage + 1,) or not np.all(np.isfinite(speed_reference)):
                raise ValueError("measured_speed_reference must be finite with shape [N+1]")
            xr = np.column_stack([xr, speed_reference])
        elif measured_V1 is not None and not np.isfinite(measured_V1):
            raise ValueError("measured_V1 must be finite")
        q, mode = cfg.weights_for_mode(direction)
        q = _positive_semidefinite(q, (3, 3), "Q")
        r = _positive_semidefinite(cfg.R_v1, (2, 2), "R_v1")
        p = _positive_semidefinite(cfg.P_v1, (2, 2), "P_v1")
        terminal_value=None
        terminal_debug=dict(requested=self.terminal_cost,applied=False,fallback_reason="disabled")
        if self.terminal_cost is not None:
            terminal_speeds=physical_profile if physical_profile is not None else ur[:,1]
            moving=np.flatnonzero(np.abs(terminal_speeds)>=TERMINAL_MIN_MOVING_SPEED_MPS)
            stage=int(moving[-1]) if moving.size else nstage-1
            speed=float(terminal_speeds[stage])
            key = (cfg.Ts, cfg.geom.L1, cfg.geom.L1c, cfg.geom.L2,
                   *xr[-1, 2:4], ur[-1, 0], speed,
                   q.tobytes(), cfg.R_v1.tobytes(), cfg.P_v1.tobytes())
            if self.fast_assembly and key in self._terminal_cache:
                terminal_value, saved_debug = self._terminal_cache[key]
                terminal_debug = dict(saved_debug)
            else:
                terminal_value,terminal_debug=steering_increment_terminal_value(xr[-1,:4],ur[-1,0],speed,cfg,q)
                if self.fast_assembly:
                    if len(self._terminal_cache) >= 128:
                        self._terminal_cache.pop(next(iter(self._terminal_cache)))
                    self._terminal_cache[key] = terminal_value, dict(terminal_debug)
            terminal_debug.update(requested=self.terminal_cost,speed_source_stage=stage,
                minimum_moving_speed_mps=TERMINAL_MIN_MOVING_SPEED_MPS,
                speed_source="physical_profile" if physical_profile is not None else "command_reference",
                moving_surrogate_for_stopped_terminal=stage!=nstage-1)
        # z consists of local state errors e[0:N+1], input errors du[0:N].
        state_count, input_count = (nstage + 1) * nx, nstage * 2
        size = state_count + input_count
        href = ur.ravel()
        if self.fast_assembly:
            problem, affine_offsets, defects, t, prev_offset = self._fast_problem(
                x, previous, xr, ur, cfg, q, r, p, terminal_value,
                physical_profile, direction, stage_reference)
            a, lo, hi = problem.A, problem.lower, problem.upper
        else:
            h = sp.lil_matrix((size, size))
            f = np.zeros(size)
            for k in range(1, nstage + 1):
                theta = xr[k, 2]
                c = np.zeros((3, nx))
                c[0, :2] = [-np.sin(theta), np.cos(theta)]
                c[1, 2], c[2, 3] = 1.0, 1.0
                qq = np.zeros((nx,nx)) if k == nstage and terminal_value is not None else c.T @ q @ c
                tangent = np.zeros(nx)
                tangent[:2] = [np.cos(theta), np.sin(theta)]
                qq += self.longitudinal_weight * np.outer(tangent, tangent)
                h[k * nx:(k + 1) * nx, k * nx:(k + 1) * nx] = 2 * qq
            t = sp.eye(input_count, format="csc") - sp.diags(np.ones(input_count - 2), -2, shape=(input_count, input_count), format="csc")
            pbar, rbar = sp.kron(sp.eye(nstage), p), sp.kron(sp.eye(nstage), r)
            href = ur.ravel()
            prev_offset = np.zeros(input_count)
            prev_offset[:2] = previous
            rate_ref = t @ href - prev_offset
            h[state_count:, state_count:] = 2 * (rbar + t.T @ pbar @ t)
            f[state_count:] = 2 * t.T @ pbar @ rate_ref
            if terminal_value is not None:
                # Terminal previous-steering error is the last input-error decision.
                # Its cross terms with pose are part of the Riccati value, not an
                # extra input-increment penalty or a change to any command bound.
                transform=np.zeros((4,size))
                theta=xr[-1,2]
                transform[0,nstage*nx:nstage*nx+2]=[-np.sin(theta),np.cos(theta)]
                transform[1,nstage*nx+2]=1.
                transform[2,nstage*nx+3]=1.
                transform[3,state_count+input_count-2]=1.
                h=h+sp.csc_matrix(2.*transform.T@terminal_value@transform)
            eq = sp.lil_matrix(((nstage + 1) * nx, size))
            rhs = np.zeros((nstage + 1) * nx)
            eq[:nx, :nx] = np.eye(nx)
            rhs[:nx] = x - xr[0]
            affine_offsets, defects = [], []
            for k in range(nstage):
                next_x, ad, bd, offset = linearized_rk4(xr[k], ur[k], cfg, speed_tau=self.speed_tau, speed_bias=self.speed_bias, residual_model=self.residual_model,
                    physical_speed=None if physical_profile is None else float(physical_profile[k]))
                row = slice((k + 1) * nx, (k + 2) * nx)
                eq[row, k * nx:(k + 1) * nx] = -ad
                eq[row, (k + 1) * nx:(k + 2) * nx] = np.eye(nx)
                eq[row, state_count + 2 * k:state_count + 2 * k + 2] = -bd
                rhs[row] = next_x - xr[k + 1]
                affine_offsets.append(offset)
                defects.append(rhs[row].copy())
            transition = np.asarray(stage_reference.get("speed_transition", np.zeros(nstage, dtype=bool)), dtype=bool)
            if transition.shape != (nstage,):
                raise ValueError("speed_transition must have shape [N]")
            vlo, vhi = compute_stagewise_directional_V1_bounds(ur[:, 1], direction, {"active": transition}, cfg)
            if physical_profile is not None:
                if np.any(ur[:, 1] < vlo - 1e-12) or np.any(ur[:, 1] > vhi + 1e-12):
                    raise ValueError("fixed speed preview commands exceed existing directional bounds")
                vlo, vhi = ur[:, 1].copy(), ur[:, 1].copy()
            ulo = np.column_stack([np.full(nstage, cfg.umin), vlo]).ravel()
            uhi = np.column_stack([np.full(nstage, cfg.umax), vhi]).ravel()
            rates = np.tile([cfg.Ts * cfg.max_steer_rate_radps, cfg.Ts * cfg.V1_rate_max_mps2], nstage)
            zero = sp.csc_matrix((input_count, state_count))
            rows = [eq.tocsc(), sp.hstack([zero, sp.eye(input_count)], format="csc"), sp.hstack([zero, t], format="csc")]
            lower, upper = [rhs, ulo - href, -rates - rate_ref], [rhs, uhi - href, rates - rate_ref]
            if self.maximum_articulation is not None:
                gamma_rows = sp.lil_matrix((nstage + 1, size))
                for k in range(nstage + 1):
                    gamma_rows[k, k * nx + 3] = 1
                rows.append(gamma_rows.tocsc())
                lower.append(-self.maximum_articulation - xr[:, 3])
                upper.append(self.maximum_articulation - xr[:, 3])
            state_inequalities = stage_reference.get("state_inequalities", ())
            for item in state_inequalities:
                stage = item["stage"]
                coefficients = np.asarray(item["A"], dtype=float)
                bound = np.asarray(item["b"], dtype=float)
                if (not isinstance(stage, (int, np.integer)) or not 0 <= stage <= nstage
                        or coefficients.ndim != 2 or coefficients.shape[1] != 4
                        or bound.shape != (coefficients.shape[0],)
                        or not np.isfinite(coefficients).all() or not np.isfinite(bound).all()):
                    raise ValueError("state inequalities require stage in [0,N], finite A[m,4], b[m]")
                extra = sp.lil_matrix((len(bound), size))
                extra[:, stage*nx:stage*nx+4] = coefficients
                rows.append(extra.tocsc())
                lower.append(np.full(len(bound), -np.inf))
                upper.append(bound-coefficients @ xr[stage,:4])
            a = sp.vstack(rows, format="csc")
            lo, hi = np.concatenate(lower), np.concatenate(upper)
            problem = QpProblem(H=h.tocsc(), f=f, A=a, lower=lo, upper=hi,
                                Ax=np.empty((0, 0)), Bu=np.empty((0, 0)), D=np.empty(0),
                                rate_operator=t, rate_offset=prev_offset)
        if self.qp_observer is not None:
            # Detached arrays prevent a diagnostic observer from changing the QP.
            snapshot = replace(problem, H=problem.H.copy(), f=problem.f.copy(), A=problem.A.copy(),
                lower=problem.lower.copy(), upper=problem.upper.copy(),
                rate_operator=problem.rate_operator.copy(), rate_offset=problem.rate_offset.copy())
            self.qp_observer("assembled", dict(sequence_index=sequence_index, problem=snapshot,
                layout=dict(N=nstage, nx=nx, state_count=state_count, input_count=input_count),
                state=x.copy(), previous_command=previous.copy(), reference_positions=xr.copy(),
                reference_controls=ur.copy(), direction=direction))
        assembled = time.perf_counter()
        solver_attempts, cold_retry_seconds, warm_solver_failure = 1, 0.0, None
        conditioned_retry, conditioned_retry_seconds, cold_solver_failure = False, 0.0, None
        conditioned_retry_origin, cold_retry_used = None, False
        conditioned_retry_rho, conditioned_retry_attempts = None, []
        primary_was_cold = self._primary_solver_fresh
        can_retry = (self.cold_retry_on_solver_failure and self._warm_history_ready
                     and self.solver.warm_start)
        self._warm_history_ready = False

        def conditioned_solve(origin):
            nonlocal conditioned_retry, conditioned_retry_seconds, conditioned_retry_origin
            nonlocal conditioned_retry_rho, solver_attempts
            conditioned_retry, conditioned_retry_origin = True, origin
            # Fixed numerical initializations, not a change of QP/objective or
            # convergence tolerances. A non-iteration-limit failure is final.
            for index, rho in enumerate((100.0, 1000.0)):
                if index:
                    solver_attempts += 1
                conditioned_retry_rho = rho
                conditioned_solver = QpSolver.from_config(
                    replace(self.solver_config, osqp_warm_start=False, osqp_polish=self.cold_retry_polish),
                    rho=rho, row_scaling=self.cold_retry_row_scaling, **self._solver_options)
                if self.qp_observer is not None:
                    self.qp_observer("conditioned_retry", dict(sequence_index=sequence_index,
                        rho=rho, maximum_iterations=self.solver_config.osqp_max_iter,
                        identical_problem=True, origin=origin, warm_solver_failure=warm_solver_failure,
                        cold_solver_failure=cold_solver_failure))
                conditioned_started = time.perf_counter()
                attempt = dict(rho=rho, maximum_iterations=self.solver_config.osqp_max_iter)
                try:
                    value = conditioned_solver.solve(problem)
                except RuntimeError as error:
                    elapsed = time.perf_counter() - conditioned_started
                    conditioned_retry_seconds += elapsed
                    attempt.update(seconds=elapsed, error=str(error), solver_returned=False)
                    conditioned_retry_attempts.append(attempt)
                    if self.qp_observer is not None:
                        self.qp_observer("conditioned_retry_result", dict(sequence_index=sequence_index, **attempt))
                    if str(error) != "OSQP failed: maximum iterations reached" or index == 1:
                        raise
                else:
                    elapsed = time.perf_counter() - conditioned_started
                    conditioned_retry_seconds += elapsed
                    attempt.update(seconds=elapsed, error=None, solver_returned=True,
                        status=value.status, iterations=value.iterations)
                    conditioned_retry_attempts.append(attempt)
                    if self.qp_observer is not None:
                        self.qp_observer("conditioned_retry_result", dict(sequence_index=sequence_index, **attempt))
                    return value

        try:
            solution = self.solver.solve(problem)
            self._primary_solver_fresh = not self.solver.warm_start
        except RuntimeError as warm_error:
            warm_solver_failure = str(warm_error)
            iteration_limit = "OSQP failed: maximum iterations reached"
            known_cold_retry = (primary_was_cold and self.solver.warm_start
                and self.cold_retry_on_solver_failure and self.solver_rho == 10.0
                and self.cold_retry_rho == 10.0 and warm_solver_failure == iteration_limit
                and self.solver.polish == self.cold_retry_polish
                and self.solver.row_scaling == self.cold_retry_row_scaling)
            if known_cold_retry:
                # The primary is already a cold rho=10 solve (including the
                # fresh primary retained after an accepted cold failover).
                # Do not repeat that identical initialization before rho=100.
                solver_attempts = 2
                solution = conditioned_solve("known_cold_primary")
            else:
                if not can_retry:
                    raise
                solver_attempts, cold_retry_used = 2, True
                # Discard suspect warm history, independently of retry
                # eligibility on the following validated control tick.
                cold_solver = QpSolver.from_config(
                    replace(self.solver_config, osqp_warm_start=False, osqp_polish=self.cold_retry_polish),
                    rho=self.cold_retry_rho, row_scaling=self.cold_retry_row_scaling, **self._solver_options)
                self.solver = QpSolver.from_config(self.solver_config, rho=self.solver_rho,
                                                        row_scaling=self.solver_row_scaling, **self._solver_options)
                self._primary_solver_fresh = True
                cold_started = time.perf_counter()
                try:
                    solution = cold_solver.solve(problem)
                except RuntimeError as cold_error:
                    cold_retry_seconds = time.perf_counter() - cold_started
                    cold_solver_failure = str(cold_error)
                    if (warm_solver_failure != iteration_limit or cold_solver_failure != iteration_limit
                            or self.cold_retry_rho != 10.0):
                        raise
                    solver_attempts = 3
                    solution = conditioned_solve("warm_and_cold_exhausted")
                else:
                    cold_retry_seconds = time.perf_counter() - cold_started
        solver_seconds = time.perf_counter() - assembled
        # A solved linearized QP is a candidate, not a physical certificate.
        # Keep the original objective/error coordinates throughout correction;
        # only the dynamics linearization and numerical interior change.
        base_a, base_lo, base_hi = a, lo.copy(), hi.copy()
        equation_count = (nstage + 1) * nx
        gamma_start = equation_count + 2 * input_count
        corrections, candidates, inward = 0, [], 0.0
        maximum_corrections = 3
        linearization_offsets, linearization_defects = affine_offsets, defects

        def applied(command):
            value = np.asarray(self.applied_first_step(x[:4].copy(), command.copy(), cfg.Ts), dtype=float)
            if value.shape != (4,) or not np.all(np.isfinite(value)):
                raise ValueError("applied_first_step must return finite state[4]")
            return value.copy()

        while True:
            az = a @ solution.U
            violation = float(max(0.0, np.max(lo - az), np.max(az - hi)))
            if not np.all(np.isfinite(solution.U)) or violation > self.constraint_tolerance:
                if self.qp_observer is not None:
                    self.qp_observer("rejected", dict(sequence_index=sequence_index,
                        correction_index=corrections, reason="postsolve_residual", residual=violation))
                raise RuntimeError(f"experimental MPC postsolve bound/equality residual {violation:.6g}")
            controls = (solution.U[state_count:] + href).reshape(nstage, 2)
            predicted = solution.U[:state_count].reshape(nstage + 1, nx) + xr
            rollout = [x.copy()]
            for k, command in enumerate(controls):
                if self.fast_assembly and self.residual_model is None:
                    next_x = rk4_flow(rollout[-1], command, cfg,
                        speed_tau=self.speed_tau, speed_bias=self.speed_bias,
                        physical_speed=None if physical_profile is None else float(physical_profile[k]))
                else:
                    next_x, _, _, _ = linearized_rk4(rollout[-1], command, cfg,
                        speed_tau=self.speed_tau, speed_bias=self.speed_bias, residual_model=self.residual_model,
                        physical_speed=None if physical_profile is None else float(physical_profile[k]))
                rollout.append(next_x)
            rollout = np.asarray(rollout)
            if not np.all(np.isfinite(rollout)):
                raise RuntimeError("experimental MPC nonlinear rollout is nonfinite")
            applied_state = applied(controls[0]) if self.applied_first_step is not None else None
            nonlinear_max = float(np.max(np.abs(rollout[:, 3])))
            applied_max = 0.0 if applied_state is None else abs(float(applied_state[3]))
            unsafe = (self.maximum_articulation is not None
                and max(nonlinear_max, applied_max) > self.maximum_articulation)
            candidate = dict(correction_index=corrections, max_constraint_residual=violation,
                maximum_nonlinear_articulation=nonlinear_max, applied_first_step_articulation=(
                    None if applied_state is None else float(applied_state[3])),
                numerical_inward_allowance=inward, accepted=not unsafe)
            candidates.append(candidate)
            if self.qp_observer is not None:
                self.qp_observer("candidate", dict(sequence_index=sequence_index, **candidate,
                    solution=replace(solution, U=solution.U.copy()),
                    controls=controls.copy(), predicted_states=predicted.copy(),
                    nonlinear_rollout=rollout.copy(), applied_first_step=(
                        None if applied_state is None else applied_state.copy())))
            if not unsafe:
                break
            if corrections == maximum_corrections or abs(x[3]) > self.maximum_articulation:
                if self.qp_observer is not None:
                    self.qp_observer("rejected", dict(sequence_index=sequence_index,
                        reason="nonlinear_articulation", candidates=[dict(item) for item in candidates]))
                raise RuntimeError("experimental MPC nonlinear rollout/applied first step exceeds articulation bound; "
                    "bounded feasibility correction exhausted")
            # Numerical headroom is derived from the existing residual contract
            # and observed nonlinear excess, never added to the physical limit.
            roundoff = 64 * np.finfo(float).eps * max(1.0, self.maximum_articulation)
            inward = max(inward, self.constraint_tolerance, violation, roundoff)
            if corrections:
                inward += max(nonlinear_max, applied_max) - self.maximum_articulation
            eq = sp.lil_matrix((equation_count, size))
            rhs = np.zeros(equation_count)
            eq[:nx, :nx] = np.eye(nx)
            rhs[:nx] = x - xr[0]
            linearization_offsets, linearization_defects = [], []
            for k in range(nstage):
                _, ad, bd, offset = linearized_rk4(rollout[k], controls[k], cfg,
                    speed_tau=self.speed_tau, speed_bias=self.speed_bias, residual_model=self.residual_model,
                    physical_speed=None if physical_profile is None else float(physical_profile[k]))
                row = slice((k + 1) * nx, (k + 2) * nx)
                eq[row, k * nx:(k + 1) * nx] = -ad
                eq[row, (k + 1) * nx:(k + 2) * nx] = np.eye(nx)
                eq[row, state_count + 2 * k:state_count + 2 * k + 2] = -bd
                rhs[row] = ad @ xr[k] + bd @ ur[k] + offset - xr[k + 1]
                linearization_offsets.append(offset)
                linearization_defects.append(rhs[row].copy())
            a = sp.vstack([eq.tocsc(), base_a[equation_count:]], format="csc")
            lo = np.r_[rhs, base_lo[equation_count:]]
            hi = np.r_[rhs, base_hi[equation_count:]]
            # The measured stage zero is fixed, and may be exactly on the bound.
            lo[gamma_start + 1:gamma_start + nstage + 1] += inward
            hi[gamma_start + 1:gamma_start + nstage + 1] -= inward
            if self.applied_first_step is not None:
                gradient = np.empty(2)
                for index in range(2):
                    perturb = np.zeros(2)
                    perturb[index] = np.cbrt(np.finfo(float).eps) * max(1.0, abs(controls[0, index]))
                    gradient[index] = (applied(controls[0] + perturb)[3]
                        - applied(controls[0] - perturb)[3]) / (2 * perturb[index])
                row = sp.lil_matrix((1, size))
                row[0, state_count:state_count + 2] = gradient
                offset = float(applied_state[3] + gradient @ (ur[0] - controls[0]))
                a = sp.vstack([a, row.tocsc()], format="csc")
                lo = np.r_[lo, -self.maximum_articulation + inward - offset]
                hi = np.r_[hi, self.maximum_articulation - inward - offset]
            problem = replace(problem, A=a, lower=lo, upper=hi)
            corrections += 1
            if self.qp_observer is not None:
                snapshot = replace(problem, H=problem.H.copy(), f=problem.f.copy(), A=a.copy(),
                    lower=lo.copy(), upper=hi.copy(), rate_operator=t.copy(), rate_offset=prev_offset.copy())
                self.qp_observer("correction", dict(sequence_index=sequence_index,
                    correction_index=corrections, numerical_inward_allowance=inward,
                    problem=snapshot, linearization_states=rollout.copy(),
                    linearization_controls=controls.copy(), reference_positions=xr.copy(),
                    reference_controls=ur.copy()))
            # This is the same controller/solver and unchanged objective, not a
            # fallback controller. A failed correction yields no command.
            correction_started = time.perf_counter()
            try:
                solution = self.solver.solve(problem)
                self._primary_solver_fresh = not self.solver.warm_start
            except RuntimeError as error:
                if self.qp_observer is not None:
                    self.qp_observer("rejected", dict(sequence_index=sequence_index,
                        reason="correction_solver_failure", correction_index=corrections,
                        error=str(error), candidates=[dict(item) for item in candidates]))
                raise
            solver_seconds += time.perf_counter() - correction_started
            solver_attempts += 1
        validator = stage_reference.get("nonlinear_state_validator")
        if validator is not None:
            if not callable(validator):
                raise ValueError("nonlinear_state_validator must be callable")
            validator(rollout[:,:4].copy())
        self._warm_history_ready = solver_attempts == 1 and self.solver.warm_start
        debug = {"solver_status": solution.status, "solver_iterations": solution.iterations,
                 "solver_objective": solution.objective, "u_plan": controls.T,
                 "predicted_states": predicted, "nonlinear_rollout": rollout,
                 "affine_offsets": np.asarray(affine_offsets), "reference_defects": np.asarray(defects),
                 "initial_reference_affine_offsets": np.asarray(affine_offsets),
                 "initial_reference_defects": np.asarray(defects),
                 "linearization_affine_offsets": np.asarray(linearization_offsets),
                 "linearization_reference_defects": np.asarray(linearization_defects),
                 "prediction_linearization": "candidate_rollout" if corrections else "original_reference",
                 "max_constraint_residual": violation, "weight_mode": mode,
                 "feasibility_corrections": corrections, "feasibility_candidates": candidates,
                 "maximum_feasibility_corrections": maximum_corrections,
                 "applied_first_step": applied_state,
                 "speed_tau": self.speed_tau, "speed_bias": self.speed_bias,
                 "terminal_cost": terminal_debug,
                 "physical_speed_profile": None if physical_profile is None else physical_profile.copy(),
                 "command_speed_fixed": physical_profile is not None,
                 "physical_speed_kind": physical_speed_kind if physical_profile is not None else None,
                 "qualification": "experimental_unqualified",
                 "speed_response_model": "caller_supplied_unverified" if nx == 5 else "disabled",
                 "measured_speed_reference_source": (
                     "explicit" if "measured_speed_reference" in stage_reference else "command_reference_assumption")
                     if nx == 5 else "not_used",
                 "solver_eps_abs": self.solver_config.osqp_eps_abs,
                 "solver_eps_rel": self.solver_config.osqp_eps_rel,
                 "solver_rho": self.solver_rho,
                 "solver_backend": self.solver.backend,
                 "solver_row_scaling": self.solver_row_scaling,
                 "cold_retry_row_scaling": self.cold_retry_row_scaling if cold_retry_used else None,
                 "solver_polish": self.solver_config.osqp_polish,
                 "cold_retry_rho": self.cold_retry_rho if cold_retry_used else None,
                 "cold_retry_polish": self.cold_retry_polish if cold_retry_used else None,
                 "residual_model_active": self.residual_model is not None,
                 "fast_assembly": self.fast_assembly, "qp_formulation": self.qp_formulation,
                 "solver_timing": dict(self.solver.last_timing),
                 "assembly_seconds": assembled - started, "solver_call_seconds": solver_seconds,
                 "solver_attempts": solver_attempts, "cold_retry": cold_retry_used,
                 "warm_solver_failure": warm_solver_failure, "cold_retry_seconds": cold_retry_seconds,
                 "conditioned_retry": conditioned_retry,
                 "conditioned_retry_origin": conditioned_retry_origin,
                 "primary_solver_was_cold": primary_was_cold,
                 "conditioned_retry_rho": conditioned_retry_rho,
                 "conditioned_retry_attempts": conditioned_retry_attempts,
                 "maximum_conditioned_retry_attempts": 2,
                 "maximum_solver_attempts": 7,  # primary+cold+two conditioned+three corrections
                 "conditioned_retry_maximum_iterations": self.solver_config.osqp_max_iter if conditioned_retry else None,
                 "conditioned_retry_seconds": conditioned_retry_seconds,
                 "cold_solver_failure": cold_solver_failure,
                 "controller_seconds": time.perf_counter() - started,
                 "formulation": ("braking_speed_preview_lateral_mpc" if physical_profile is not None and physical_speed_kind == "braking_interval_average" else
                     "learned_speed_preview_lateral_mpc" if physical_profile is not None else
                     "stagewise_kinematic_speed_response" if nx == 5 else "stagewise_kinematic")}
        if self.qp_observer is not None:
            self.qp_observer("solved", dict(sequence_index=sequence_index,
                solution=replace(solution, U=solution.U.copy()),
                solver_attempts=solver_attempts, cold_retry=cold_retry_used))
        return ControllerOutput(ControllerCommand(float(controls[0, 0]), float(controls[0, 1])),
                                debug, int(stage_reference.get("search_start_idx", 0)))
