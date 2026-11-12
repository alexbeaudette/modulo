"""Moving-reference, speed-command/steering LQR and explicit speed governor.

The initial model is a straight, nonzero-speed trim. It does not model speed
actuator dynamics or solve zero-speed/cusp tracking. The nonlinear plant remains
the installed authoritative truck_trailer_sim model.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm, solve_discrete_are

if __package__:
    from .lqr_controller import LQRConfig, TrailerState, VehicleGeometry, wrap_angle
    from .lqr_controller import continuous_state_space as lateral_state_space
else:
    # Preserve the original standalone Python runner/test imports.
    from lqr_controller import LQRConfig, TrailerState, VehicleGeometry, wrap_angle
    from lqr_controller import continuous_state_space as lateral_state_space


@dataclass(frozen=True)
class TwoInputConfig:
    """New longitudinal weights are required; lateral design remains explicit."""

    q_longitudinal: float
    r_speed: float
    lateral: LQRConfig = field(default_factory=LQRConfig)

    def __post_init__(self):
        for value in (self.q_longitudinal, self.r_speed):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    "longitudinal state and speed effort weights must be positive finite"
                )

    @property
    def Q(self):
        return np.diag((self.q_longitudinal, *self.lateral.q_diagonal))

    @property
    def R(self):
        return np.diag((self.r_speed, self.lateral.r))


@dataclass(frozen=True)
class TimedReferenceState:
    x: float
    y: float
    heading: float
    signed_speed: float

    def __post_init__(self):
        if not all(
            math.isfinite(v) for v in (self.x, self.y, self.heading, self.signed_speed)
        ):
            raise ValueError("reference fields must be finite")
        if self.signed_speed == 0:
            raise ValueError("moving-reference LQR requires nonzero reference speed")


@dataclass(frozen=True)
class TimedStraightReference:
    origin_x: float
    origin_y: float
    heading: float
    signed_speed: float

    def at(self, time_s):
        if not math.isfinite(time_s) or time_s < 0:
            raise ValueError("reference time must be finite and nonnegative")
        return TimedReferenceState(
            self.origin_x + self.signed_speed * time_s * math.cos(self.heading),
            self.origin_y + self.signed_speed * time_s * math.sin(self.heading),
            self.heading,
            self.signed_speed,
        )


def errors(state: TrailerState, reference: TimedReferenceState):
    dx, dy = state.x - reference.x, state.y - reference.y
    c, s = math.cos(reference.heading), math.sin(reference.heading)
    return np.array(
        [
            c * dx + s * dy,
            -s * dx + c * dy,
            wrap_angle(state.psi2 - reference.heading),
            wrap_angle(state.psi1 - state.psi2),
        ]
    )


def continuous_state_space(geometry: VehicleGeometry, signed_speed: float):
    """z=[es,ey,epsi2,egamma]; u=[DeltaV1,DeltaDelta_f], straight trim."""
    a_lateral, b_lateral = lateral_state_space(geometry, signed_speed)
    a, b = np.zeros((4, 4)), np.zeros((4, 2))
    a[1:, 1:] = a_lateral
    b[0, 0] = 1.0
    b[1:, 1:] = b_lateral
    return a, b


def discretize_state_space(a, b, sample_time):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (
        a.shape != (4, 4)
        or b.shape != (4, 2)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("expected finite A(4,4), B(4,2)")
    if not math.isfinite(sample_time) or sample_time <= 0:
        raise ValueError("sample time must be positive finite")
    augmented = np.zeros((6, 6))
    augmented[:4, :4], augmented[:4, 4:] = a, b
    discrete = expm(augmented * sample_time)
    return discrete[:4, :4], discrete[:4, 4:]


def discrete_lqr_gain(geometry, signed_speed, config: TwoInputConfig):
    if signed_speed == 0:
        raise ValueError("straight lateral trim is not stabilizable at zero speed")
    ad, bd = discretize_state_space(
        *continuous_state_space(geometry, signed_speed), config.lateral.sample_time
    )
    p = solve_discrete_are(ad, bd, config.Q, config.R)
    return np.linalg.solve(config.R + bd.T @ p @ bd, bd.T @ p @ ad)


def speed_ceiling(nominal_speed, lateral_errors, config: TwoInputConfig):
    """Explicit governor, not an emergent property of the LQR.

    Use the existing lateral quadratic cost as difficulty: |v_nom|/(1+cost).
    Keep the existing nonzero gain-grid minimum; hard articulation guard remains
    the runner's responsibility. These settings are initial design, not tuned
    or qualified safety thresholds.
    """
    values = np.asarray(lateral_errors, dtype=float)
    cfg = config.lateral
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("three finite lateral errors required")
    if (
        not math.isfinite(nominal_speed)
        or not cfg.speed_min <= abs(nominal_speed) <= cfg.speed_max
    ):
        raise ValueError(
            "nominal speed magnitude must be inside the existing gain-grid range"
        )
    cost = float(np.dot(cfg.q_diagonal, values**2))
    return float(
        np.clip(abs(nominal_speed) / (1.0 + cost), cfg.speed_min, abs(nominal_speed))
    )


@dataclass(frozen=True)
class TwoInputCommand:
    speed_mps: float
    delta: float
    speed_raw: float
    delta_raw: float
    e_s: float
    e_y: float
    e_psi: float
    gamma: float
    gain: np.ndarray = field(repr=False)
    speed_limited: bool
    steering_limited: bool
    rate_limited: bool


@dataclass(frozen=True)
class GovernedReference:
    reference: TimedReferenceState
    speed_ceiling_mps: float
    lateral_cost: float
    longitudinal_lag_m: float


class StraightReferenceGovernor:
    """Independent virtual progress slowed by tracking errors, not wall time.

    The speed ceiling uses the existing lateral quadratic cost. A lagging
    vehicle additionally slows reference advance, leaving correction headroom.
    This is an explicit reference policy outside the LQR, not optimal control
    of the coupled nonlinear speed/lateral dynamics.
    """

    def __init__(
        self, origin_x, origin_y, heading, nominal_speed, config: TwoInputConfig
    ):
        self.origin = TimedReferenceState(origin_x, origin_y, heading, nominal_speed)
        speed_ceiling(nominal_speed, [0.0, 0.0, 0.0], config)
        self.config = config
        self.progress_m = 0.0
        self._last_speed = None

    def reference(self, state: TrailerState):
        origin = self.origin
        candidate = TimedReferenceState(
            origin.x + self.progress_m * math.cos(origin.heading),
            origin.y + self.progress_m * math.sin(origin.heading),
            origin.heading,
            origin.signed_speed,
        )
        z = errors(state, candidate)
        ceiling = speed_ceiling(origin.signed_speed, z[1:], self.config)
        direction = 1.0 if origin.signed_speed > 0 else -1.0
        lag = max(0.0, -direction * float(z[0]))
        magnitude = float(
            np.clip(
                ceiling / (1.0 + self.config.q_longitudinal * lag**2),
                self.config.lateral.speed_min,
                ceiling,
            )
        )
        self._last_speed = direction * magnitude
        reference = TimedReferenceState(
            candidate.x, candidate.y, candidate.heading, self._last_speed
        )
        return GovernedReference(
            reference,
            ceiling,
            float(np.dot(self.config.lateral.q_diagonal, z[1:] ** 2)),
            lag,
        )

    def advance(self, duration_s):
        if self._last_speed is None:
            raise ValueError("select a governed reference before advancing it")
        if not math.isfinite(duration_s) or duration_s < 0:
            raise ValueError("advance duration must be finite and nonnegative")
        self.progress_m += self._last_speed * duration_s

    def current_reference(self):
        origin = self.origin
        return TimedReferenceState(
            origin.x + self.progress_m * math.cos(origin.heading),
            origin.y + self.progress_m * math.sin(origin.heading),
            origin.heading,
            self._last_speed or origin.signed_speed,
        )


class TwoInputLQRController:
    def __init__(self, geometry: VehicleGeometry, config: TwoInputConfig):
        self.geometry, self.config = geometry, config
        cfg = config.lateral
        count = round((cfg.speed_max - cfg.speed_min) / cfg.speed_step) + 1
        positive = np.linspace(cfg.speed_min, cfg.speed_max, count)
        self.speed_grid = np.r_[-positive[::-1], positive]
        self.gain_grid = np.array(
            [discrete_lqr_gain(geometry, float(v), config) for v in self.speed_grid]
        )
        self._delta_previous = 0.0

    def gain_at(self, signed_speed):
        cfg = self.config.lateral
        if not math.isfinite(signed_speed) or signed_speed == 0:
            raise ValueError("gain requires nonzero finite signed reference speed")
        speed = math.copysign(
            np.clip(abs(signed_speed), cfg.speed_min, cfg.speed_max), signed_speed
        )
        return np.array(
            [
                [
                    np.interp(speed, self.speed_grid, self.gain_grid[:, i, j])
                    for j in range(4)
                ]
                for i in range(2)
            ]
        )

    def command(
        self,
        state: TrailerState,
        reference: TimedReferenceState,
        *,
        speed_magnitude_limit=None,
    ):
        cfg = self.config.lateral
        if not cfg.speed_min <= abs(reference.signed_speed) <= cfg.speed_max:
            raise ValueError(
                "reference speed outside configured nonzero gain-grid range"
            )
        limit = (
            cfg.speed_max
            if speed_magnitude_limit is None
            else float(speed_magnitude_limit)
        )
        if not math.isfinite(limit) or not cfg.speed_min <= limit <= cfg.speed_max:
            raise ValueError(
                "speed magnitude limit must be within the existing nonzero speed-grid range"
            )
        z = errors(state, reference)
        gain = self.gain_at(reference.signed_speed)
        raw_speed, raw_delta = np.array([reference.signed_speed, 0.0]) - gain @ z
        sign = 1.0 if reference.signed_speed > 0 else -1.0
        # This controller regulates a moving trim. Stopping/gear transitions
        # require a separate policy; do not enter an unqualified zero-speed
        # regime as a side effect of longitudinal-error feedback.
        speed = sign * float(np.clip(sign * raw_speed, cfg.speed_min, limit))
        saturated = float(np.clip(raw_delta, -cfg.steering_limit, cfg.steering_limit))
        maximum_step = cfg.steering_rate_limit * cfg.sample_time
        delta = self._delta_previous + float(
            np.clip(saturated - self._delta_previous, -maximum_step, maximum_step)
        )
        rate_limited = abs(saturated - self._delta_previous) > maximum_step + 1e-12
        self._delta_previous = delta
        return TwoInputCommand(
            speed,
            delta,
            float(raw_speed),
            float(raw_delta),
            *map(float, z),
            gain,
            not math.isclose(speed, raw_speed, abs_tol=1e-12),
            bool(abs(raw_delta) > cfg.steering_limit),
            rate_limited,
        )
