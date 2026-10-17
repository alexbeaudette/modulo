"""Kinematic model helpers for the four-state truck-trailer MPC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from scipy.signal import cont2discrete
except ImportError:  # pragma: no cover - exercised on minimal installs
    cont2discrete = None

from .config import TruckTrailerMpcConfig
from .math_utils import wrap_to_pi_float


@dataclass(frozen=True)
class AffineModel:
    """Continuous and discrete affine model matrices."""

    A: np.ndarray
    B: np.ndarray
    W: np.ndarray
    Ad: np.ndarray
    Bd: np.ndarray
    Wd: np.ndarray


def signed_hitch_offset(geom) -> float:
    """Hitch offset in the sign convention the dynamics were derived in.

    These equations (and the symbolic A/B/W Jacobians) were derived with the
    hitch a distance `L1c` AHEAD of the tractor rear axle: substituting
    e = +L1c into the rigid-body kinematics reproduces them exactly.

    This robot hitches BEHIND the rear axle, which is also the convention used
    by `state_conversion.explicit_state_from_hitch_angle` and by the trailer
    path the planners publish (`hitch = rear_axle - base2hinge * [cos, sin]`).
    Geometry.L1c is stored as that positive rearward distance, so the dynamics
    need it negated.

    Verified numerically against an independent rigid-body model: with the
    negation, `continuous_dynamics` matches the hitch-behind truth; without it,
    it matched hitch-ahead (psi2_dot 0.0662 vs the true 0.0417 at
    psi2=0.3, gamma=0.25, delta=0.20, V1=0.6).
    """
    return -float(geom.L1c)


def build_affine_model(X0, delta0: float, V1: float, config: TruckTrailerMpcConfig) -> AffineModel:
    """Build continuous and discrete affine models around the operating point."""
    X0 = np.asarray(X0, dtype=float).reshape(4)
    psi2 = wrap_to_pi_float(float(X0[2]))
    gamma = wrap_to_pi_float(float(X0[3]))
    geom = config.geom
    hitch = signed_hitch_offset(geom)
    A = continuous_A_matrix(geom.L1, hitch, geom.L2, delta0, psi2, gamma, V1)
    B = continuous_B_matrix(geom.L1, hitch, geom.L2, delta0, psi2, gamma, V1)
    W = continuous_W_vector(geom.L1, hitch, geom.L2, delta0, psi2, gamma, V1)
    Ad, Bd, Wd = discretize_affine_model(A, B, W, config.Ts)
    return AffineModel(A=A, B=B, W=W, Ad=Ad, Bd=Bd, Wd=Wd)


def discretize_affine_model(A, B, W, Ts: float):
    """Discretize `xdot = A*x + B*u + W` with zero-order hold."""
    if cont2discrete is None:
        raise RuntimeError("SciPy is required for truck-trailer MPC model discretization.")
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float).reshape(A.shape[0], -1)
    W = np.asarray(W, dtype=float).reshape(A.shape[0], 1)
    B_aug = np.hstack([B, W])
    C = np.eye(A.shape[0])
    D = np.zeros((A.shape[0], B_aug.shape[1]))
    Ad, Bd_aug, _, _, _ = cont2discrete((A, B_aug, C, D), Ts)
    return Ad, Bd_aug[:, : B.shape[1]], Bd_aug[:, B.shape[1] :].reshape(A.shape[0])


def continuous_A_matrix(L1, L1c, L2, delta0, psi20, gamma0, V1):
    """Generated symbolic Jacobian d(f)/d(x) from the MATLAB prototype."""
    t2 = np.cos(gamma0)
    t3 = np.cos(psi20)
    t4 = np.tan(delta0)
    t5 = np.sin(gamma0)
    t6 = np.sin(psi20)
    t9 = 1.0 / L1
    t10 = 1.0 / L2
    t7 = L1 * t2
    t8 = L1 * t5
    t11 = L1c * t2 * t4
    t12 = L1c * t4 * t5
    t13 = -t12
    t14 = t8 + t11
    t15 = t7 + t13
    t16 = t9 * t10 * t15 * V1
    values = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -t6 * t9 * t15 * V1,
        t3 * t9 * t15 * V1,
        0.0,
        0.0,
        -t3 * t9 * t14 * V1,
        -t6 * t9 * t14 * V1,
        t16,
        -t16,
    ]
    return np.array(values, dtype=float).reshape((4, 4), order="F")


def continuous_B_matrix(L1, L1c, L2, delta0, psi20, gamma0, V1):
    """Generated symbolic Jacobian d(f)/d(u) from the MATLAB prototype."""
    t2 = np.cos(delta0)
    t3 = np.cos(gamma0)
    t4 = np.sin(gamma0)
    t5 = 1.0 / L1
    t6 = 1.0 / L2
    t7 = 1.0 / t2**2
    return np.array(
        [
            -L1c * t4 * t5 * t7 * V1 * np.cos(psi20),
            (L1c * t4 * t5 * V1 * np.sin(psi20)) / (np.sin(delta0) ** 2 - 1.0),
            L1c * t3 * t5 * t6 * t7 * V1,
            t5 * t6 * t7 * V1 * (L2 - L1c * t3),
        ],
        dtype=float,
    ).reshape(4, 1)


def continuous_W_vector(L1, L1c, L2, delta0, psi20, gamma0, V1):
    """Generated symbolic affine offset from the MATLAB prototype."""
    t2 = np.cos(delta0)
    t3 = np.cos(gamma0)
    t4 = np.cos(psi20)
    t5 = np.sin(delta0)
    t6 = np.tan(delta0)
    t7 = np.sin(gamma0)
    t8 = np.sin(psi20)
    t12 = 1.0 / L1
    t13 = 1.0 / L2
    t9 = t2**2
    t10 = L1 * t3
    t11 = L1 * t7
    t15 = L1c * delta0 * t3
    t16 = L1c * t3 * t6
    t17 = L1c * t6 * t7
    t19 = L1c * t2 * t3 * t5
    t23 = L1c * gamma0 * t2 * t5 * t7
    t14 = 1.0 / t9
    t18 = -t15
    t20 = -t17
    t21 = t9 * t11
    t22 = gamma0 * t9 * t10
    t25 = t11 + t16
    t24 = -t22
    t26 = t10 + t20
    return np.array(
        [
            t4 * t12 * t26 * V1
            + gamma0 * t4 * t12 * t25 * V1
            + psi20 * t8 * t12 * t26 * V1
            + L1c * delta0 * t4 * t7 * t12 * t14 * V1,
            t8 * t12 * t26 * V1
            + gamma0 * t8 * t12 * t25 * V1
            - psi20 * t4 * t12 * t26 * V1
            - (L1c * delta0 * t7 * t8 * t12 * V1) / (t5**2 - 1.0),
            t12 * t13 * t14 * V1 * (t18 + t19 + t21 + t23 + t24),
            -t12 * t13 * t14 * V1 * (t18 + t19 + t21 + t23 + t24 + L2 * delta0 - L2 * t2 * t5),
        ],
        dtype=float,
    )


def continuous_dynamics(X, delta: float, V1: float, config: TruckTrailerMpcConfig):
    """Evaluate the nonlinear four-state trailer dynamics."""
    X = np.asarray(X, dtype=float).reshape(4)
    x2, y2 = float(X[0]), float(X[1])
    psi2 = wrap_to_pi_float(float(X[2]))
    gamma = wrap_to_pi_float(float(X[3]))
    geom = config.geom
    hitch = signed_hitch_offset(geom)
    trailer_speed = (V1 / geom.L1) * (geom.L1 * np.cos(gamma) - hitch * np.tan(delta) * np.sin(gamma))
    x2_dot = trailer_speed * np.cos(psi2)
    y2_dot = trailer_speed * np.sin(psi2)
    psi2_dot = (V1 / geom.L2) * np.sin(gamma) + (hitch / geom.L2) * (V1 / geom.L1) * np.tan(delta) * np.cos(gamma)
    gamma_dot = (V1 / geom.L1) * np.tan(delta) - psi2_dot
    return np.array([x2_dot, y2_dot, psi2_dot, gamma_dot], dtype=float)


def propagate_state(X, delta: float, V1: float, config: TruckTrailerMpcConfig):
    """Propagate the nonlinear plant one sample with forward Euler."""
    X_next = np.asarray(X, dtype=float).reshape(4) + config.Ts * continuous_dynamics(X, delta, V1, config)
    X_next[2] = wrap_to_pi_float(float(X_next[2]))
    X_next[3] = wrap_to_pi_float(float(X_next[3]))
    return X_next


def predict_states(X, u_plan, config: TruckTrailerMpcConfig):
    """Roll the nonlinear plant through a planned ``[delta; V1]`` input sequence."""
    states = [np.asarray(X, dtype=float).reshape(4)]
    for delta, V1 in np.asarray(u_plan, dtype=float).T:
        states.append(propagate_state(states[-1], float(delta), float(V1), config))
    return np.array(states)
