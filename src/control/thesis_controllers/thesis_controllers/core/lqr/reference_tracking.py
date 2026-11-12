"""Two-input LQR about a supplied feasible articulated reference.

The same core is used by CarSim experiments and the robot adapter. Reference
selection, measured stopping, direction changes and hardware command limits
belong to their runtime. This controller has no planner or plant dependency.
"""

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_discrete_are

if __package__:
    from .lqr_controller import TrailerState, wrap_angle
    from .two_input_lqr import TwoInputConfig, discretize_state_space
else:
    from lqr_controller import TrailerState, wrap_angle
    from two_input_lqr import TwoInputConfig, discretize_state_space


@dataclass(frozen=True)
class TrackingGeometry:
    """Explicit geometry; L1c is signed, positive for a forward hitch.

    The original source-preserving VehicleGeometry remains front-hitch only.
    This profile also supports the measured rearward-hitch robot, without
    changing the canonical simulation geometry or using gains from it.
    """

    L1: float
    L1c: float
    L2: float

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.L1, self.L1c, self.L2)):
            raise ValueError("geometry must be finite")
        if self.L1 <= 0 or self.L2 <= 0 or abs(self.L1c) >= self.L2:
            raise ValueError("require L1>0, L2>0 and abs(L1c)<L2")


@dataclass(frozen=True)
class ArticulatedReferenceState:
    """Trailer axle pose, signed truck speed, articulation and physical steer."""

    x: float
    y: float
    heading: float
    signed_speed: float
    gamma: float
    delta: float

    def __post_init__(self):
        if not all(
            math.isfinite(getattr(self, name)) for name in self.__dataclass_fields__
        ):
            raise ValueError("reference fields must be finite")
        if abs(self.delta) >= math.pi / 2:
            raise ValueError("reference steering must be strictly inside +/-pi/2")


def tracking_errors(state: TrailerState, reference: ArticulatedReferenceState):
    dx, dy = state.x - reference.x, state.y - reference.y
    c, s = math.cos(reference.heading), math.sin(reference.heading)
    return np.array(
        [
            c * dx + s * dy,
            -s * dx + c * dy,
            wrap_angle(state.psi2 - reference.heading),
            wrap_angle((state.psi1 - state.psi2) - reference.gamma),
        ]
    )


@dataclass(frozen=True)
class GovernedArticulatedReference:
    reference: ArticulatedReferenceState
    speed_ceiling_mps: float
    lateral_cost: float
    longitudinal_lag_m: float


def govern_reference(state, reference, config: TwoInputConfig):
    """The existing two-input governor, applied to errors about the curved path.

    This is an explicit external reference policy, rather than an additional
    LQR objective. Below speed_min the saved ramp remains an upper bound; the
    gain scheduler alone uses the nonzero-speed floor. Stop references are
    supervised separately and are rejected here.
    """
    nominal = abs(reference.signed_speed)
    if nominal == 0 or nominal > config.lateral.speed_max:
        raise ValueError(
            "governor requires a nonzero reference within configured maximum"
        )
    z = tracking_errors(state, reference)
    floor = min(config.lateral.speed_min, nominal)
    cost = float(np.dot(config.lateral.q_diagonal, z[1:] ** 2))
    ceiling = float(np.clip(nominal / (1.0 + cost), floor, nominal))
    sign = math.copysign(1.0, reference.signed_speed)
    lag = max(0.0, -sign * float(z[0]))
    speed = sign * float(
        np.clip(ceiling / (1.0 + config.q_longitudinal * lag**2), floor, ceiling)
    )
    return GovernedArticulatedReference(
        replace(reference, signed_speed=speed), ceiling, cost, lag
    )


def advance_reference_station(
    station_m,
    end_station_m,
    reference,
    geometry,
    duration_s,
    measured_trailer_displacement_m,
    *,
    maximum_progress_per_measured_distance=2.0,
):
    """Advance a virtual trailer-distance clock, bounded by observed movement.

    Station increases in traversal order for either gear. The reference is
    never reset to a closest measured pose. The bound is the frozen tracking
    executor's 2x measured-displacement policy; zero displacement cannot advance.
    """
    values = (
        station_m,
        end_station_m,
        duration_s,
        measured_trailer_displacement_m,
        maximum_progress_per_measured_distance,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("station advancement inputs must be finite")
    if (
        not 0 <= station_m <= end_station_m
        or duration_s < 0
        or measured_trailer_displacement_m < 0
    ):
        raise ValueError("require 0<=station<=end, nonnegative duration/displacement")
    if maximum_progress_per_measured_distance <= 0:
        raise ValueError("measured-displacement multiplier must be positive")
    TrackingGeometry(geometry.L1, geometry.L1c, geometry.L2)
    h = math.cos(reference.gamma) - geometry.L1c / geometry.L1 * math.tan(
        reference.delta
    ) * math.sin(reference.gamma)
    planned_distance = abs(reference.signed_speed * h) * duration_s
    observed_bound = (
        maximum_progress_per_measured_distance * measured_trailer_displacement_m
    )
    return float(min(end_station_m, station_m + min(planned_distance, observed_bound)))


def reference_state_space(geometry, signed_speed, gamma, delta):
    """Continuous local A/B for z=[es,ey,epsi2,egamma], du=[dV1,ddelta].

    This is a frozen-time linearization about the supplied feasible moving
    reference, including rotation of its trailer-body frame. Variable gamma
    is allowed: its nominal derivative cancels against the reference dynamics.
    No constant-curvature/equilibrium gamma is inferred or substituted.
    """
    TrackingGeometry(geometry.L1, geometry.L1c, geometry.L2)
    if not all(math.isfinite(v) for v in (signed_speed, gamma, delta)):
        raise ValueError("linearization point must be finite")
    if abs(delta) >= math.pi / 2:
        raise ValueError("steering singularity")
    ratio = geometry.L1c / geometry.L1
    c, s, td = math.cos(gamma), math.sin(gamma), math.tan(delta)
    sec2 = 1.0 + td * td
    h = c - ratio * td * s
    j = (s + ratio * td * c) / geometry.L2
    k = td / geometry.L1 - j
    hg = -s - ratio * td * c
    hd = -ratio * sec2 * s
    jg = h / geometry.L2
    jd = ratio * sec2 * c / geometry.L2
    omega = signed_speed * j
    a = np.array(
        [
            [0.0, omega, 0.0, signed_speed * hg],
            [-omega, 0.0, signed_speed * h, 0.0],
            [0.0, 0.0, 0.0, signed_speed * jg],
            [0.0, 0.0, 0.0, -signed_speed * jg],
        ]
    )
    b = np.array(
        [
            [h, signed_speed * hd],
            [0.0, 0.0],
            [j, signed_speed * jd],
            [k, signed_speed * (sec2 / geometry.L1 - jd)],
        ]
    )
    return a, b


@dataclass(frozen=True)
class ArticulatedTrackingCommand:
    speed_mps: float
    delta: float
    speed_raw: float
    delta_raw: float
    e_s: float
    e_y: float
    e_psi: float
    e_gamma: float
    gain: np.ndarray = field(repr=False)
    reference_gamma: float
    reference_delta: float
    debug: dict = field(repr=False)

    @property
    def V1(self):
        return self.speed_mps


class ArticulatedLQRController:
    """Frozen-time signed LQR using exact reference articulation/feedforward.

    DARE gains are recomputed for distinct local reference operating points;
    the bounded cache uses exact keys, with no undocumented quantization.
    Existing straight Q/R and magnitude/rate limits remain caller-configured.
    """

    def __init__(self, geometry, config: TwoInputConfig):
        self.geometry = TrackingGeometry(geometry.L1, geometry.L1c, geometry.L2)
        self.config = config
        self._delta_previous = 0.0
        # Keep the bounded cache local to this controller's lifetime.
        self._gain = lru_cache(maxsize=4096)(self._compute_gain)

    def reset(self, delta=0.0):
        if not math.isfinite(delta) or abs(delta) > self.config.lateral.steering_limit:
            raise ValueError(
                "reset steering must be finite and within configured limits"
            )
        self._delta_previous = float(delta)

    def _compute_gain(self, speed, gamma, delta):
        cfg = self.config
        ad, bd = discretize_state_space(
            *reference_state_space(self.geometry, speed, gamma, delta),
            cfg.lateral.sample_time,
        )
        p = solve_discrete_are(ad, bd, cfg.Q, cfg.R)
        gain = np.linalg.solve(cfg.R + bd.T @ p @ bd, bd.T @ p @ ad)
        residual = ad.T @ p @ ad - p - ad.T @ p @ bd @ gain + cfg.Q
        relative_residual = float(
            np.linalg.norm(residual) / max(1.0, np.linalg.norm(p))
        )
        radius = float(max(abs(np.linalg.eigvals(ad - bd @ gain))))
        if not np.isfinite(gain).all() or radius >= 1 or relative_residual > 1e-8:
            raise ValueError("local LQR gain failed finite/stability/DARE checks")
        gain.flags.writeable = False
        return gain, relative_residual, radius

    def gain_at(self, reference: ArticulatedReferenceState):
        if reference.signed_speed == 0:
            raise ValueError("zero speed requires the runtime's stop/gear supervisor")
        cfg = self.config.lateral
        speed = math.copysign(
            np.clip(abs(reference.signed_speed), cfg.speed_min, cfg.speed_max),
            reference.signed_speed,
        )
        return self._gain(float(speed), float(reference.gamma), float(reference.delta))[
            0
        ].copy()

    def command(
        self,
        state: TrailerState,
        reference: ArticulatedReferenceState,
        *,
        speed_magnitude_limit=None,
        previous_delta=None,
        gain_speed_mps=None,
    ):
        cfg = self.config.lateral
        if reference.signed_speed == 0 and gain_speed_mps is None:
            raise ValueError("zero speed requires the runtime's stop/gear supervisor")
        if abs(reference.signed_speed) > cfg.speed_max:
            raise ValueError("reference speed exceeds configured maximum")
        limit = (
            cfg.speed_max
            if speed_magnitude_limit is None
            else float(speed_magnitude_limit)
        )
        if not math.isfinite(limit) or not 0 < limit <= cfg.speed_max:
            raise ValueError(
                "speed limit must be positive and within configured maximum"
            )
        if previous_delta is not None:
            self.reset(previous_delta)
        z = tracking_errors(state, reference)
        scheduled_speed = (
            reference.signed_speed if gain_speed_mps is None else float(gain_speed_mps)
        )
        if not math.isfinite(scheduled_speed) or scheduled_speed == 0:
            raise ValueError("explicit gain speed must be finite and nonzero")
        if reference.signed_speed != 0 and reference.signed_speed * scheduled_speed < 0:
            raise ValueError("gain speed must have the reference motion sign")
        gain_speed = math.copysign(
            np.clip(abs(scheduled_speed), cfg.speed_min, cfg.speed_max), scheduled_speed
        )
        gain, residual, radius = self._gain(
            float(gain_speed), float(reference.gamma), float(reference.delta)
        )
        raw_speed, raw_delta = (
            np.array([reference.signed_speed, reference.delta]) - gain @ z
        )
        sign = math.copysign(1.0, scheduled_speed)
        # A caller may taper a moving reference below speed_min on departure or
        # stop approach. Preserve its bound, while only the gain uses the floor.
        floor = min(cfg.speed_min, abs(reference.signed_speed), limit)
        speed = sign * float(np.clip(sign * raw_speed, floor, limit))
        saturated = float(np.clip(raw_delta, -cfg.steering_limit, cfg.steering_limit))
        previous = self._delta_previous
        max_step = cfg.steering_rate_limit * cfg.sample_time
        delta = previous + float(np.clip(saturated - previous, -max_step, max_step))
        self._delta_previous = delta
        debug = {
            "formulation": "articulated_reference_zoh_dare_v1",
            "state_order": ["e_s", "e_y", "e_psi2", "e_gamma"],
            "input_order": ["DeltaV1", "DeltaDelta_f"],
            "gain_speed_mps": float(gain_speed),
            "gain_speed_floor_applied": abs(scheduled_speed) < cfg.speed_min,
            "explicit_gain_speed": gain_speed_mps is not None,
            "reference_speed_mps": reference.signed_speed,
            "reference_gamma_rad": reference.gamma,
            "reference_steering_rad": reference.delta,
            "speed_limit_mps": limit,
            "relative_dare_residual": residual,
            "local_spectral_radius": radius,
            "speed_limited": not math.isclose(speed, raw_speed, abs_tol=1e-12),
            "steering_limited": abs(raw_delta) > cfg.steering_limit,
            "rate_limited": abs(saturated - previous) > max_step + 1e-12,
        }
        return ArticulatedTrackingCommand(
            speed,
            delta,
            float(raw_speed),
            float(raw_delta),
            *map(float, z),
            gain.copy(),
            reference.gamma,
            reference.delta,
            debug,
        )
