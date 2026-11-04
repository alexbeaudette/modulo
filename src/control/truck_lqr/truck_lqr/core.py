"""Discrete two-input rear-axle bicycle LQR; radians and signed truck speed."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import expm, solve_discrete_are


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


@dataclass(frozen=True)
class Limits:
    wheelbase: float = 0.65
    dt: float = 0.05
    max_speed: float = 0.5
    max_steering: float = np.deg2rad(25)
    max_steering_rate: float = 1.18
    max_acceleration: float = 0.5
    gain_floor: float = 0.05
    max_reverse_speed: float | None = None

    def __post_init__(self):
        if self.max_reverse_speed is None:
            object.__setattr__(self, "max_reverse_speed", self.max_speed)
        if not np.isfinite(list(vars(self).values())).all() or any(
            value <= 0 for value in vars(self).values()
        ):
            raise ValueError("all controller limits must be finite and positive")
        if self.max_steering >= np.pi / 2 or self.gain_floor > min(self.max_speed, self.max_reverse_speed):
            raise ValueError("invalid steering limit or gain scheduling floor")


def discrete_lqr(a, b, q, r, dt):
    """Exact zero-order hold and the stabilizing discrete Riccati solution."""
    n, m = b.shape
    z = np.zeros((n + m, n + m))
    z[:n, :n], z[:n, n:] = a, b
    z = expm(z * dt)
    ad, bd = z[:n, :n], z[:n, n:]
    p = solve_discrete_are(ad, bd, q, r)
    k = np.linalg.solve(r + bd.T @ p @ bd, bd.T @ p @ ad)
    return k, ad, bd, p


class TruckLQR:
    """Errors [longitudinal,lateral,body-heading], inputs [DeltaV1,DeltaSteer].

    Initial Q/R retain the thesis lateral/heading/input values; truck-only has
    no articulation state. These are explicit initial model settings, not a
    claim of Hunter hardware tuning. Curved trims retain speed/yaw coupling.
    """

    q = np.diag([1.0, 1.4, 0.18])
    r = np.diag([1.0, 4.0])

    def __init__(self, config=None):
        self.config = config or Limits()
        self.gain = lru_cache(maxsize=1024)(self._gain)

    def tracking_point(self, state):
        return np.asarray(state)[:2]

    def reference_position(self, row):
        return np.asarray(row)[:2]

    def _gain(self, speed, steering):
        v = np.copysign(max(abs(speed), self.config.gain_floor), speed)
        omega = v * np.tan(steering) / self.config.wheelbase
        a = np.array([[0, omega, 0], [-omega, 0, v], [0, 0, 0.0]])
        b = np.array(
            [
                [1, 0],
                [0, 0],
                [
                    np.tan(steering) / self.config.wheelbase,
                    v / self.config.wheelbase / np.cos(steering) ** 2,
                ],
            ]
        )
        return discrete_lqr(a, b, self.q, self.r, self.config.dt)[0]

    def errors(self, state, row):
        c, s = np.cos(row[2]), np.sin(row[2])
        dx, dy = np.asarray(state)[:2] - np.asarray(row)[:2]
        return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(state[2] - row[2])])

    def feedback(self, state, row, nominal_signed_speed):
        z = self.errors(state, row)
        # Round scheduling keys only: bounded cache and sub-millimetre/s trim grid.
        signed = np.copysign(
            max(abs(nominal_signed_speed), self.config.gain_floor), row[8]
        )
        k = self.gain(round(float(signed), 3), round(float(row[7]), 4))
        speed, steering = np.array([nominal_signed_speed, row[7]]) - k @ z
        cost = float(1.4 * z[1] ** 2 + 0.18 * z[2] ** 2)
        return float(speed), float(steering), cost
