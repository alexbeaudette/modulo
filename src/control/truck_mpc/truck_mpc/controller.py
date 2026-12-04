"""Linear time-varying bicycle MPC. All angles are radians, lengths metres."""

from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse


@dataclass(frozen=True)
class MPCConfig:
    wheelbase: float
    dt: float = 0.1
    horizon: int = 20
    min_speed: float = -3.0
    max_speed: float = 3.0
    min_acceleration: float = -2.0
    max_acceleration: float = 2.0
    max_steering: float = np.deg2rad(21.0)
    max_steering_rate: float = np.deg2rad(20.0)
    state_weights: tuple = (8.0, 8.0, 4.0, 3.0)
    control_weights: tuple = (0.5, 0.3)
    control_change_weights: tuple = (4.0, 0.5)
    terminal_multiplier: float = 4.0
    max_iterations: int = 4000

    def __post_init__(self):
        scalars = (self.wheelbase, self.dt, self.min_speed, self.max_speed,
                   self.min_acceleration, self.max_acceleration,
                   self.max_steering, self.max_steering_rate,
                   self.terminal_multiplier)
        if not np.all(np.isfinite(scalars)):
            raise ValueError("Configuration values must be finite")
        if self.wheelbase <= 0 or self.dt <= 0:
            raise ValueError("wheelbase and dt must be positive")
        if (not isinstance(self.horizon, int) or isinstance(self.horizon, bool)
                or self.horizon < 1 or not isinstance(self.max_iterations, int)
                or isinstance(self.max_iterations, bool) or self.max_iterations < 1):
            raise ValueError("horizon and max_iterations must be positive integers")
        if not (self.min_speed <= 0 <= self.max_speed and self.min_speed < self.max_speed):
            raise ValueError("Speed limits must include zero and have positive width")
        if not self.min_acceleration < 0 < self.max_acceleration:
            raise ValueError("Acceleration limits must permit braking in both directions")
        if not 0 < self.max_steering < np.pi / 2 or self.max_steering_rate <= 0:
            raise ValueError("Invalid steering limits")
        if self.terminal_multiplier <= 0:
            raise ValueError("terminal_multiplier must be positive")
        for weights, size in ((self.state_weights, 4), (self.control_weights, 2),
                              (self.control_change_weights, 2)):
            values = np.asarray(weights, dtype=float)
            if values.shape != (size,) or not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("Cost weights must have the correct size and be finite/nonnegative")
        if np.any(np.asarray(self.control_weights) <= 0):
            raise ValueError("Control weights must be positive")


@dataclass(frozen=True)
class MPCResult:
    steering: float
    acceleration: float
    speed: float
    success: bool
    status: str
    predicted_states: np.ndarray
    controls: np.ndarray


def _array(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result.copy()


def propagate(state, control, dt, wheelbase):
    """One explicit Euler step: state [x,y,yaw,v], control [steering,a]."""
    z = _array(state, (4,), "state")
    u = _array(control, (2,), "control")
    if not np.isfinite(dt) or not np.isfinite(wheelbase) or dt <= 0 or wheelbase <= 0:
        raise ValueError("dt and wheelbase must be finite and positive")
    if abs(u[0]) >= np.pi / 2:
        raise ValueError("Steering magnitude must be below pi/2")
    x, y, yaw, speed = z
    return z + dt * np.array([speed * np.cos(yaw), speed * np.sin(yaw),
                              speed * np.tan(u[0]) / wheelbase, u[1]])


class TruckMPC:
    """Steering and acceleration MPC; speed output is the next-step setpoint.

    Reference rows are time-indexed [rear-axle x,y,body yaw,signed speed].
    Call at config.dt with measured state and the actually applied prior control.
    This low-speed kinematic model does not model tyre slip or actuator lag.
    """

    def __init__(self, config: MPCConfig):
        self.config = config
        self._plan = None

    def reset(self):
        """Discard the prior control plan after a discontinuity or new mission."""
        self._plan = None

    def _rollout(self, state, controls):
        c = self.config
        states = [state.copy()]
        for control in controls:
            states.append(propagate(states[-1], control, c.dt, c.wheelbase))
        return np.asarray(states)

    def _fallback(self, state, previous, status):
        c = self.config
        controls = np.zeros((c.horizon, 2))
        controls[:, 0] = previous[0]
        speed = state[3]
        for control in controls:
            control[1] = np.clip(-speed / c.dt, c.min_acceleration, c.max_acceleration)
            speed += c.dt * control[1]
        states = self._rollout(state, controls)
        self._plan = None
        return MPCResult(float(controls[0, 0]), float(controls[0, 1]),
                         float(states[1, 3]), False, status, states, controls)

    def step(self, state, reference, previous_control):
        """Solve once; on solver failure hold steering and brake towards zero.

        Invalid inputs raise ValueError. A fallback is constraint-feasible under
        this model, but is not an obstacle-aware or certified emergency stop.
        """
        c = self.config
        n = c.horizon
        state = _array(state, (4,), "state")
        ref = _array(reference, (n + 1, 4), "reference")
        previous = _array(previous_control, (2,), "previous_control")
        if not c.min_speed <= state[3] <= c.max_speed:
            raise ValueError("Current speed is outside configured limits")
        if abs(previous[0]) > c.max_steering or not c.min_acceleration <= previous[1] <= c.max_acceleration:
            raise ValueError("Previous applied control is outside configured limits")
        ref[:, 2] = np.unwrap(ref[:, 2])
        ref[:, 2] += 2 * np.pi * np.round((state[2] - ref[0, 2]) / (2 * np.pi))
        # Work in a translated frame to avoid large map coordinates in the QP.
        origin = state[:2].copy()
        local = state.copy()
        local[:2] -= origin
        ref[:, :2] -= origin
        controls = (np.tile(previous, (n, 1)) if self._plan is None
                    else np.vstack((self._plan[1:], self._plan[-1:])))
        nominal = [local]
        for u in controls:
            u[1] = np.clip(u[1], max(c.min_acceleration, (c.min_speed - nominal[-1][3]) / c.dt),
                           min(c.max_acceleration, (c.max_speed - nominal[-1][3]) / c.dt))
            nominal.append(propagate(nominal[-1], u, c.dt, c.wheelbase))
        nominal = np.asarray(nominal)
        nx = 4 * (n + 1)
        size = nx + 2 * n
        weights = np.tile(np.asarray(c.state_weights, dtype=float), (n + 1, 1))
        weights[-1] *= c.terminal_multiplier
        diagonal = np.r_[weights.ravel(), np.tile(c.control_weights, n)]
        p = sparse.diags(2 * diagonal, format="csc")
        q = np.r_[-2 * weights.ravel() * ref.ravel(), np.zeros(2 * n)]
        # Penalize input changes, including the first move from applied control.
        difference = sparse.lil_matrix((2 * n, size))
        for k in range(n):
            difference[2*k:2*k+2, nx+2*k:nx+2*k+2] = np.eye(2)
            if k:
                difference[2*k:2*k+2, nx+2*k-2:nx+2*k] = -np.eye(2)
        difference = difference.tocsc()
        change_weight = sparse.diags(np.tile(c.control_change_weights, n))
        target = np.r_[previous, np.zeros(2 * (n - 1))]
        p = p + 2 * difference.T @ change_weight @ difference
        q -= 2 * np.asarray(difference.T @ (change_weight @ target)).ravel()
        dynamics = sparse.lil_matrix((4 * (n + 1), size))
        rhs = np.zeros(4 * (n + 1))
        dynamics[:4, :4] = np.eye(4)
        rhs[:4] = local
        for k in range(n):
            yaw, speed = nominal[k, 2:]
            steer = controls[k, 0]
            a = np.eye(4)
            a[0, 2], a[0, 3] = -c.dt * speed * np.sin(yaw), c.dt * np.cos(yaw)
            a[1, 2], a[1, 3] = c.dt * speed * np.cos(yaw), c.dt * np.sin(yaw)
            a[2, 3] = c.dt * np.tan(steer) / c.wheelbase
            b = np.zeros((4, 2))
            b[2, 0] = c.dt * speed / (c.wheelbase * np.cos(steer)**2)
            b[3, 1] = c.dt
            row = slice(4 * (k + 1), 4 * (k + 2))
            dynamics[row, 4*k:4*k+4] = -a
            dynamics[row, 4*k+4:4*k+8] = np.eye(4)
            dynamics[row, nx+2*k:nx+2*k+2] = -b
            rhs[row] = nominal[k+1] - a @ nominal[k] - b @ controls[k]
        lower, upper = np.full(size, -np.inf), np.full(size, np.inf)
        lower[3:nx:4], upper[3:nx:4] = c.min_speed, c.max_speed
        lower[nx:], upper[nx:] = np.tile([-c.max_steering, c.min_acceleration], n), np.tile([c.max_steering, c.max_acceleration], n)
        rate = difference[::2]
        rate_lower = np.full(n, -c.max_steering_rate * c.dt)
        rate_upper = -rate_lower
        rate_lower[0] += previous[0]
        rate_upper[0] += previous[0]
        constraint = sparse.vstack((dynamics.tocsc(), sparse.eye(size), rate), format="csc")
        lower = np.r_[rhs, lower, rate_lower]
        upper = np.r_[rhs, upper, rate_upper]
        try:
            solver = osqp.OSQP()
            solver.setup(P=sparse.triu(p, format="csc"), q=q, A=constraint,
                         l=lower, u=upper, verbose=False, eps_abs=1e-6,
                         eps_rel=1e-6, max_iter=c.max_iterations, polishing=True)
            solution = solver.solve(raise_error=False)
            status = str(solution.info.status)
            candidate = solution.x
            if solution.info.status_val != 1 or candidate is None or not np.all(np.isfinite(candidate)):
                return self._fallback(state, previous, status)
            values = constraint @ candidate
            if np.any(values < lower - 2e-4) or np.any(values > upper + 2e-4):
                return self._fallback(state, previous, "solution failed feasibility check")
            applied = candidate[nx:].reshape(n, 2).copy()
            # Remove solver roundoff from command bounds and first slew limit.
            applied[:, 0] = np.clip(applied[:, 0], -c.max_steering, c.max_steering)
            applied[:, 1] = np.clip(applied[:, 1], c.min_acceleration, c.max_acceleration)
            applied[0, 0] = np.clip(applied[0, 0], previous[0] - c.max_steering_rate*c.dt,
                                     previous[0] + c.max_steering_rate*c.dt)
            applied[0, 1] = np.clip(applied[0, 1], (c.min_speed-state[3])/c.dt, (c.max_speed-state[3])/c.dt)
            states = candidate[:nx].reshape(n + 1, 4).copy()
            states[:, :2] += origin
            self._plan = applied.copy()
            return MPCResult(float(applied[0, 0]), float(applied[0, 1]),
                             float(state[3] + c.dt*applied[0, 1]), True, status, states, applied)
        except (osqp.OSQPException, ValueError, RuntimeError) as error:
            return self._fallback(state, previous, f"solver error: {error}")
