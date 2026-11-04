"""Kinematic truck + trailer model with the Hunter's measured actuator dynamics.

Kept free of ROS so it can be unit tested and reused offline. ``sim_node``
wraps it with topics.

Why each piece is here:

* **Truck:** a kinematic bicycle about the rear axle (``base_link``), using
  the same 0.65 m wheelbase as the planner, MPC and CAN interface. The CAN
  interface converts its original steering calibration through curvature.
* **Trailer:** an off-axle hitch ``hitch_offset`` behind the rear axle, with
  ``trailer_wheelbase`` from the hitch to the trailer rear axle. The
  non-holonomic constraint on the trailer axle gives
  ``yaw2_dot = (v/L2) sin(gamma) - (M1/L2) yaw1_dot cos(gamma)`` with
  ``gamma = yaw1 - yaw2``, the ``TrailerState`` convention.
* **Steering:** dead time, then a first-order lag, then a rate limit, all
  measured on the real Hunter on 2026-08-03. The dead time is modelled
  explicitly rather than folded into the lag, because a lumped lag
  under-predicts phase loss. With it lumped, a sim that oscillated stably
  became unstable on hardware.
* **Speed:** a first-order lag and the chassis cap. The command timeout
  matches the vehicle node's watchdog: a controller that stops publishing makes
  the robot coast to a stop, not keep driving.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import asin, atan, atan2, cos, exp, isfinite, sin, tan


@dataclass
class ModelParams:
    wheel_base: float = 0.65
    trailer_enabled: bool = True
    hitch_offset: float = 0.28  # rear axle -> hitch, positive = hitch BEHIND the axle
    trailer_wheelbase: float = 2.75
    max_hitch_angle: float = 1.3963  # 80 deg
    steer_delay_s: float = 0.09
    steer_time_constant_s: float = 0.11
    steer_rate_limit: float = 1.18  # rad/s
    max_steer: float = 0.4363323129985824  # rad, 25 degrees (planner/MPC limit)
    speed_time_constant_s: float = 0.1
    max_speed: float = 0.5  # m/s, the chassis cap
    command_timeout_s: float = 0.3
    max_reverse_speed: float | None = None

    def __post_init__(self):
        if self.max_reverse_speed is None:
            self.max_reverse_speed = self.max_speed
        if any(not isfinite(v) or v <= 0 for v in (self.max_speed, self.max_reverse_speed)):
            raise ValueError("Speed limits must be finite and positive")


@dataclass
class State:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0  # truck heading
    gamma: float = 0.0  # hitch angle = yaw_truck - yaw_trailer
    velocity: float = 0.0  # signed, m/s
    steer: float = 0.0  # actual tire angle, rad
    yaw_rate: float = 0.0
    hitch_rate: float = 0.0

    @property
    def trailer_yaw(self) -> float:
        return wrap_to_pi(self.yaw - self.gamma)


def wrap_to_pi(angle: float) -> float:
    return atan2(sin(angle), cos(angle))


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


class TruckTrailerModel:
    """Fixed-step integrator. Call :meth:`command` on arrival, :meth:`advance` on a timer."""

    def __init__(self, params: ModelParams, step_s: float = 0.01) -> None:
        if not isfinite(params.steer_delay_s) or params.steer_delay_s < 0:
            raise ValueError("steer_delay_s must be finite and nonnegative")
        self.params = params
        self.step_s = step_s
        self.state = State()
        self.time_s = 0.0
        self.jackknifed = False
        self._steer_queue: deque[tuple[float, float]] = deque()
        self._delayed_steer_target = 0.0
        self._speed_target = 0.0
        self._last_command_s: float | None = None

    def reset(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> None:
        """Teleport, straighten the trailer and clear all actuator state."""
        self.state = State(x=x, y=y, yaw=wrap_to_pi(yaw))
        self.jackknifed = False
        self._steer_queue.clear()
        self._delayed_steer_target = 0.0
        self._speed_target = 0.0
        self._last_command_s = None

    def command(self, speed: float, steer: float, now_s: float | None = None) -> None:
        """Latch a command. ``now_s`` defaults to the model's own clock."""
        t = self.time_s if now_s is None else now_s
        self._speed_target = max(-self.params.max_reverse_speed, min(self.params.max_speed, speed))
        self._steer_queue.append((t, _clamp(steer, self.params.max_steer)))
        self._last_command_s = t

    def command_fresh(self) -> bool:
        return (
            self._last_command_s is not None
            and self.time_s - self._last_command_s <= self.params.command_timeout_s
        )

    def advance(self, duration_s: float) -> None:
        """Integrate ``duration_s`` forward in steps no longer than ``step_s``."""
        remaining = duration_s
        while remaining > 1e-12:
            dt = min(self.step_s, remaining)
            self._step(dt)
            remaining -= dt

    def _step(self, dt: float) -> None:
        p = self.params
        s = self.state

        # Steering dead time: the target is the newest command at least the delay
        # old at the *start* of this step, so the wheels first move in the step
        # that begins exactly one delay after the command.
        cutoff = self.time_s - p.steer_delay_s
        self.time_s += dt
        while self._steer_queue and self._steer_queue[0][0] <= cutoff + 1e-9:
            self._delayed_steer_target = self._steer_queue.popleft()[1]

        # First-order lag, then the rate limit.
        lag_step = (self._delayed_steer_target - s.steer) * (1.0 - exp(-dt / p.steer_time_constant_s))
        s.steer = _clamp(s.steer + _clamp(lag_step, p.steer_rate_limit * dt), p.max_steer)

        speed_target = self._speed_target if self.command_fresh() else 0.0
        s.velocity += (speed_target - s.velocity) * (1.0 - exp(-dt / p.speed_time_constant_s))

        # Midpoint (RK2) on the pose and the hitch angle.
        def rates(yaw: float, gamma: float) -> tuple[float, float, float, float]:
            yaw1_dot = s.velocity * tan(s.steer) / p.wheel_base
            if p.trailer_enabled:
                yaw2_dot = (s.velocity / p.trailer_wheelbase) * sin(gamma) - (
                    p.hitch_offset / p.trailer_wheelbase
                ) * yaw1_dot * cos(gamma)
                gamma_dot = yaw1_dot - yaw2_dot
            else:
                gamma_dot = 0.0
            return s.velocity * cos(yaw), s.velocity * sin(yaw), yaw1_dot, gamma_dot

        dx1, dy1, dyaw1, dgamma1 = rates(s.yaw, s.gamma)
        dx2, dy2, dyaw2, dgamma2 = rates(s.yaw + 0.5 * dt * dyaw1, s.gamma + 0.5 * dt * dgamma1)
        s.x += dt * dx2
        s.y += dt * dy2
        s.yaw = wrap_to_pi(s.yaw + dt * dyaw2)
        s.yaw_rate = dyaw2
        s.hitch_rate = dgamma2

        if p.trailer_enabled:
            gamma = s.gamma + dt * dgamma2
            if abs(gamma) >= p.max_hitch_angle:
                gamma = _clamp(gamma, p.max_hitch_angle)
                s.hitch_rate = 0.0
                self.jackknifed = True
            s.gamma = gamma

    def trailer_pose(self) -> tuple[float, float, float]:
        """Trailer rear-axle pose: the hitch, then ``trailer_wheelbase`` back along the trailer heading."""
        p = self.params
        s = self.state
        yaw2 = s.trailer_yaw
        hitch_x = s.x - p.hitch_offset * cos(s.yaw)
        hitch_y = s.y - p.hitch_offset * sin(s.yaw)
        return (
            hitch_x - p.trailer_wheelbase * cos(yaw2),
            hitch_y - p.trailer_wheelbase * sin(yaw2),
            yaw2,
        )


def steady_state_hitch_angle(radius: float, hitch_offset: float, trailer_wheelbase: float) -> float | None:
    """Hitch angle the trailer settles to while the truck drives a circle forward.

    At steady state the trailer turns at the truck's rate, so
    ``yaw2_dot = yaw1_dot = v/R``. Substituting into the hitch equation gives
    ``sin(gamma) - (M1/R) cos(gamma) = L2/R``, i.e.
    ``sqrt(1 + (M1/R)^2) sin(gamma - phi) = L2/R`` with ``phi = atan(M1/R)``.
    ``radius`` is signed (positive turning left). Returns None when ``|L2/R|``
    exceeds the left side's amplitude: then no steady state exists, and the
    trailer folds until it jackknifes. That happens for any forward circle
    tighter than ``sqrt(L2^2 - M1^2)``, about 2.74 m on this rig, i.e. a steady
    tire angle above about 0.23 rad.
    """
    a = hitch_offset / radius
    c = trailer_wheelbase / radius
    amplitude = (1.0 + a * a) ** 0.5
    if abs(c) > amplitude:
        return None
    return asin(c / amplitude) + atan(a)
