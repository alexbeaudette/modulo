"""Source-preserving trailer rear-axle LQR, independent of experiment runners.

Angles and steering are radians; speed is signed truck rear-axle speed.
Geometry is always explicit. See SOURCE_AUDIT.md for the model and limitations.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm, solve_discrete_are


def _finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def wrap_angle(angle: float) -> float:
    """Match the supplied MATLAB difference wrapping to [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class VehicleGeometry:
    L1: float
    L1c: float
    L2: float

    def __post_init__(self) -> None:
        for name in ("L1", "L1c", "L2"):
            value = getattr(self, name)
            _finite(name, value)
            if value <= 0:
                raise ValueError(f"{name} must be positive for the front-hitch model")
        if self.L1c >= self.L2:
            raise ValueError("source feedforward requires L1c < L2")


@dataclass(frozen=True)
class LQRConfig:
    sample_time: float = 0.02
    q_diagonal: tuple[float, float, float] = (1.4, 0.18, 2.2)
    r: float = 4.0
    speed_min: float = 0.1
    speed_max: float = 2.0
    speed_step: float = 0.1
    lookahead: float = 2.0
    steering_limit: float = math.radians(25.0)
    steering_rate_limit: float = math.radians(20.0)
    gamma_reference_limit: float = math.radians(45.0)

    def __post_init__(self) -> None:
        for name in (
            "sample_time",
            "r",
            "speed_min",
            "speed_max",
            "speed_step",
            "lookahead",
            "steering_limit",
            "steering_rate_limit",
            "gamma_reference_limit",
        ):
            value = getattr(self, name)
            _finite(name, value)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.speed_min > self.speed_max:
            raise ValueError("speed_min must not exceed speed_max")
        if len(self.q_diagonal) != 3 or any(
            not math.isfinite(q) or q <= 0 for q in self.q_diagonal
        ):
            raise ValueError("q_diagonal must contain three finite positive weights")
        steps = (self.speed_max - self.speed_min) / self.speed_step
        if not math.isclose(steps, round(steps), abs_tol=1e-9):
            raise ValueError("speed range must contain a whole number of grid steps")


@dataclass(frozen=True)
class TrailerState:
    """Trailer rear-axle position and truck/trailer body headings."""

    x: float
    y: float
    psi1: float
    psi2: float

    def __post_init__(self) -> None:
        for name in ("x", "y", "psi1", "psi2"):
            _finite(name, getattr(self, name))


@dataclass(frozen=True)
class TrackingReference:
    """Points selected by the runner using the source station/direction policy."""

    closest_x: float
    closest_y: float
    closest_heading: float
    target_x: float
    target_y: float
    target_heading: float
    remaining_distance: float

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _finite(name, getattr(self, name))
        if self.remaining_distance < 0:
            raise ValueError("remaining_distance must be nonnegative")


@dataclass(frozen=True)
class SteeringCommand:
    delta: float
    delta_raw: float
    delta_saturated: float
    delta_feedforward: float
    delta_feedback: float
    e_y: float
    e_psi: float
    gamma: float
    gamma_ref: float
    e_gamma: float
    gain: np.ndarray = field(repr=False)
    gain_speed: float
    saturated: bool
    rate_limited: bool


def continuous_state_space(geometry: VehicleGeometry, signed_speed: float):
    """Straight-path model for [e_y, e_psi2, gamma] and physical delta_f."""
    _finite("signed_speed", signed_speed)
    v = signed_speed
    A = np.array(
        [[0.0, v, 0.0], [0.0, 0.0, v / geometry.L2], [0.0, 0.0, -v / geometry.L2]]
    )
    B = np.array(
        [
            [0.0],
            [geometry.L1c / geometry.L2 * v / geometry.L1],
            [(1.0 - geometry.L1c / geometry.L2) * v / geometry.L1],
        ]
    )
    return A, B


def discretize_state_space(A: np.ndarray, B: np.ndarray, sample_time: float):
    """Exact zero-order-hold discretization (MATLAB c2d default)."""
    _finite("sample_time", sample_time)
    if sample_time <= 0:
        raise ValueError("sample_time must be positive")
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if A.shape != (3, 3) or B.shape != (3, 1):
        raise ValueError("A and B must have shapes (3,3) and (3,1)")
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError("A and B must be finite")
    augmented = np.zeros((4, 4))
    augmented[:3, :3], augmented[:3, 3:] = A, B
    discrete = expm(augmented * sample_time)
    return discrete[:3, :3], discrete[:3, 3:]


_DEFAULT_CONFIG = LQRConfig()


def discrete_lqr_gain(
    geometry: VehicleGeometry, signed_speed: float, config: LQRConfig = _DEFAULT_CONFIG
) -> np.ndarray:
    """Return K in delta=-K@errors; zero-speed regulation is undefined."""
    if signed_speed == 0:
        raise ValueError("LQR gain requires nonzero signed speed")
    Ad, Bd = discretize_state_space(
        *continuous_state_space(geometry, signed_speed), config.sample_time
    )
    P = solve_discrete_are(Ad, Bd, np.diag(config.q_diagonal), [[config.r]])
    K = np.linalg.solve([[config.r]] + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K.reshape(3)


class LQRController:
    """Signed gain scheduling and literal active steering law from the source."""

    def __init__(self, geometry: VehicleGeometry, config: LQRConfig = _DEFAULT_CONFIG):
        self.geometry, self.config = geometry, config
        count = round((config.speed_max - config.speed_min) / config.speed_step) + 1
        positive = np.linspace(config.speed_min, config.speed_max, count)
        self.speed_grid = np.concatenate((-positive[::-1], positive))
        self.gain_grid = np.array(
            [discrete_lqr_gain(geometry, float(v), config) for v in self.speed_grid]
        )
        self._delta_previous = 0.0

    def reset(self, delta: float = 0.0) -> None:
        _finite("delta", delta)
        if abs(delta) > self.config.steering_limit:
            raise ValueError("reset steering exceeds steering limit")
        self._delta_previous = float(delta)

    def _gain_speed(self, signed_speed: float, motion_sign: int | None) -> float:
        _finite("signed_speed", signed_speed)
        if motion_sign is None:
            if signed_speed == 0:
                raise ValueError("motion_sign is required at zero speed")
            motion_sign = 1 if signed_speed > 0 else -1
        if motion_sign not in (-1, 1):
            raise ValueError("motion_sign must be -1 or +1")
        if abs(signed_speed) < self.config.speed_min:
            return self.config.speed_min * motion_sign
        return float(
            np.clip(signed_speed, -self.config.speed_max, self.config.speed_max)
        )

    def gain_at(
        self, signed_speed: float, motion_sign: int | None = None
    ) -> np.ndarray:
        speed = self._gain_speed(signed_speed, motion_sign)
        return np.array(
            [np.interp(speed, self.speed_grid, self.gain_grid[:, i]) for i in range(3)]
        )

    def feedback(
        self, errors, signed_speed: float, motion_sign: int | None = None
    ) -> float:
        """Low-level -K@errors, separate from source lookahead/feedforward/limits."""
        errors = np.asarray(errors, dtype=float)
        if errors.shape != (3,) or not np.isfinite(errors).all():
            raise ValueError("errors must contain three finite values")
        return float(-self.gain_at(signed_speed, motion_sign) @ errors)

    def command(
        self,
        state: TrailerState,
        reference: TrackingReference,
        signed_speed: float,
        motion_sign: int | None = None,
        *,
        reference_policy: str = "source",
    ) -> SteeringCommand:
        """Physical steering using the preserved source or approved straight LQR.

        straight_lqr uses gamma_ref=0 and feedforward=0 for a zero-curvature
        reference. It is not a curved-path or mixed-direction reference policy.
        """
        if reference_policy not in ("source", "straight_lqr"):
            raise ValueError("reference_policy must be source or straight_lqr")
        cfg, geom = self.config, self.geometry
        gain_speed = self._gain_speed(signed_speed, motion_sign)
        K = self.gain_at(signed_speed, motion_sign)
        ey = -math.sin(reference.closest_heading) * (
            state.x - reference.closest_x
        ) + math.cos(reference.closest_heading) * (state.y - reference.closest_y)
        epsi = wrap_angle(state.psi2 - reference.target_heading)
        gamma = wrap_angle(state.psi1 - state.psi2)
        theta_goal = math.atan2(
            reference.target_y - state.y, reference.target_x - state.x
        )
        theta_h = wrap_angle(theta_goal - state.psi2)
        gamma_ref = (
            0.0
            if reference.remaining_distance < cfg.lookahead
            else math.atan2(2 * geom.L1 * math.sin(theta_h), cfg.lookahead)
        )
        gamma_ref = float(
            np.clip(gamma_ref, -cfg.gamma_reference_limit, cfg.gamma_reference_limit)
        )
        egamma = wrap_angle(gamma - gamma_ref)
        feedforward = math.atan2(
            geom.L1 * math.sin(gamma_ref), geom.L2 - geom.L1c * math.cos(gamma_ref)
        )
        if reference_policy == "straight_lqr":
            gamma_ref = 0.0
            egamma = gamma
            feedforward = 0.0
        feedback = float(-K @ [ey, epsi, egamma])
        raw = feedforward + feedback
        saturated = float(np.clip(raw, -cfg.steering_limit, cfg.steering_limit))
        step = saturated - self._delta_previous
        max_step = cfg.steering_rate_limit * cfg.sample_time
        delta = self._delta_previous + float(np.clip(step, -max_step, max_step))
        self._delta_previous = delta
        return SteeringCommand(
            delta,
            raw,
            saturated,
            feedforward,
            feedback,
            ey,
            epsi,
            gamma,
            gamma_ref,
            egamma,
            K,
            gain_speed,
            abs(raw) > cfg.steering_limit,
            abs(step) >= max_step - 1e-12,
        )
