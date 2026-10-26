"""Rear-hitch kinematics and moving-reference, two-input discrete LQR.

The speed/steering LQR structure originates in the thesis LQR/two_input_lqr.py.
This local implementation extends its straight front-hitch model to this robot's
rearward hitch and nonzero curved-reference articulation. No thesis imports.
"""

from functools import lru_cache
from math import cos, sin, tan

import numpy as np
from scipy.linalg import expm, solve_discrete_are
from truck_lqr.core import Limits


def wrap(angle):
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _rates(gamma, speed, steering, wheelbase, hitch_offset, trailer_length):
    k = tan(steering) / wheelbase
    trailer_speed = speed * (cos(gamma) + hitch_offset * k * sin(gamma))
    trailer_rate = speed / trailer_length * (sin(gamma) - hitch_offset * k * cos(gamma))
    return trailer_speed, trailer_rate, speed * k - trailer_rate


def plant_dynamics(
    state, controls, wheelbase=0.65, hitch_offset=0.28, trailer_length=2.75
):
    """x=[X2,Y2,psi2,gamma], u=[signed V1,physical front steering].

    hitch_offset is a positive distance BEHIND the truck rear axle.
    """
    _, _, psi2, gamma = np.asarray(state, dtype=float)
    speed, steering = np.asarray(controls, dtype=float)
    v2, r2, rg = _rates(gamma, speed, steering, wheelbase, hitch_offset, trailer_length)
    return np.array([v2 * cos(psi2), v2 * sin(psi2), r2, rg])


def error_dynamics(
    error,
    controls,
    reference_controls,
    reference_gamma,
    wheelbase=0.65,
    hitch_offset=0.28,
    trailer_length=2.75,
):
    """Exact instantaneous errors relative to a feasible moving trailer frame."""
    es, ey, epsi, egamma = np.asarray(error, dtype=float)
    geom = wheelbase, hitch_offset, trailer_length
    v2, r2, rg = _rates(reference_gamma + egamma, *controls, *geom)
    vref, rref, rgref = _rates(reference_gamma, *reference_controls, *geom)
    return np.array(
        [
            v2 * cos(epsi) - vref + rref * ey,
            v2 * sin(epsi) - rref * es,
            r2 - rref,
            rg - rgref,
        ]
    )


def moving_model(
    speed, steering, gamma, wheelbase=0.65, hitch_offset=0.28, trailer_length=2.75
):
    """Continuous Jacobian at arbitrary nonzero moving reference trim.

    Errors=[along-trailer, cross-trailer, trailer heading, articulation].
    Inputs=[speed correction, steering correction]; the frame rotates with psi2.
    """
    c, s, h, l, t = cos(gamma), sin(gamma), hitch_offset, wheelbase, trailer_length
    k = tan(steering) / l
    dk = 1.0 / (l * cos(steering) ** 2)
    v2, r2, _ = _rates(gamma, speed, steering, l, h, t)
    dv_gamma = speed * (-s + h * k * c)
    dr_gamma = speed / t * (c + h * k * s)
    a = np.array(
        [
            [0, r2, 0, dv_gamma],
            [-r2, 0, v2, 0],
            [0, 0, 0, dr_gamma],
            [0, 0, 0, -dr_gamma],
        ],
        dtype=float,
    )
    b = np.array(
        [
            [c + h * k * s, speed * h * dk * s],
            [0, 0],
            [(s - h * k * c) / t, -speed * h * dk * c / t],
            [k - (s - h * k * c) / t, speed * dk * (1 + h * c / t)],
        ]
    )
    return a, b


class TrailerLQR:
    """Pure controller backend used by truck_lqr's common execution supervisor."""

    def __init__(
        self,
        config=None,
        hitch_offset=0.28,
        trailer_length=2.75,
        q=(1.0, 1.4, 0.18, 2.2),
        r=(1.0, 4.0),
        max_articulation_rad=1.3962634015954636,
    ):
        self.config = config if config is not None else Limits()
        self.hitch_offset = float(hitch_offset)
        self.trailer_length = float(trailer_length)
        self.q, self.r = tuple(q), tuple(r)
        self.max_articulation_rad = float(max_articulation_rad)
        if not (
            np.isfinite(self.hitch_offset)
            and self.hitch_offset >= 0
            and np.isfinite(self.trailer_length)
            and self.trailer_length > 0
        ):
            raise ValueError(
                "rearward hitch offset must be nonnegative and trailer length positive"
            )
        if (
            not np.isfinite(self.max_articulation_rad)
            or not 0 < self.max_articulation_rad < np.pi / 2
        ):
            raise ValueError("articulation bound must be positive and below 90 degrees")
        if (
            len(self.q) != 4
            or len(self.r) != 2
            or not all(np.isfinite(v) and v > 0 for v in (*self.q, *self.r))
        ):
            raise ValueError("four Q and two R diagonal values must be positive finite")
        self.gain = lru_cache(maxsize=512)(self._gain)

    def tracking_point(self, state):
        x, y, psi1, psi2 = np.asarray(state, dtype=float)[:4]
        return np.array(
            [
                x - self.hitch_offset * cos(psi1) - self.trailer_length * cos(psi2),
                y - self.hitch_offset * sin(psi1) - self.trailer_length * sin(psi2),
            ]
        )

    @staticmethod
    def reference_position(row):
        return np.asarray(row, dtype=float)[3:5]

    def errors(self, state, row):
        row = np.asarray(row, dtype=float)
        dx, dy = self.tracking_point(state) - row[3:5]
        c, s = cos(row[5]), sin(row[5])
        return np.array(
            [
                c * dx + s * dy,
                -s * dx + c * dy,
                wrap(state[3] - row[5]),
                wrap(wrap(state[2] - state[3]) - wrap(row[2] - row[5])),
            ]
        )

    def station_speed(self, row, signed_speed):
        """Trailer arc speed differs from the commanded truck rear-axle speed."""
        return abs(
            _rates(
                wrap(row[2] - row[5]),
                signed_speed,
                row[7],
                self.config.wheelbase,
                self.hitch_offset,
                self.trailer_length,
            )[0]
        )

    def _gain(self, speed, steering, gamma):
        """Exact ZOH and DARE; cache only identical operating points."""
        if not np.isfinite([speed, steering, gamma]).all() or abs(speed) < 1e-9:
            raise ValueError("moving LQR requires nonzero finite design speed")
        a, b = moving_model(
            speed,
            steering,
            gamma,
            self.config.wheelbase,
            self.hitch_offset,
            self.trailer_length,
        )
        aug = np.zeros((6, 6))
        aug[:4, :4], aug[:4, 4:] = a, b
        discrete = expm(aug * self.config.dt)
        ad, bd = discrete[:4, :4], discrete[:4, 4:]
        q, r = np.diag(self.q), np.diag(self.r)
        p = solve_discrete_are(ad, bd, q, r)
        return np.linalg.solve(r + bd.T @ p @ bd, bd.T @ p @ ad)

    def feedback(self, state, reference_row, nominal_signed_speed):
        row = np.asarray(reference_row, dtype=float)
        if not np.isfinite(np.r_[state, row, nominal_signed_speed]).all():
            raise ValueError("LQR state and reference must be finite")
        if (
            max(abs(wrap(state[2] - state[3])), abs(wrap(row[2] - row[5])))
            > self.max_articulation_rad
        ):
            raise ValueError(
                "measured or planned articulation exceeds the physical limit"
            )
        errors = self.errors(state, row)
        speed = float(nominal_signed_speed)
        design_speed = np.copysign(
            max(abs(speed), self.config.gain_floor), speed or row[8]
        )
        steering, gamma = float(row[7]), wrap(row[2] - row[5])
        control = (
            np.array([speed, steering])
            - self.gain(design_speed, steering, gamma) @ errors
        )
        cost = float(np.dot(np.array(self.q[1:]) * errors[1:], errors[1:]))
        return float(control[0]), float(control[1]), cost
