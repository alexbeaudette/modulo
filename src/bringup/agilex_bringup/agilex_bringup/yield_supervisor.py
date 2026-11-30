"""Sensor-independent slowdown, measured-stop and clear-space yield policy.

Decisions are advisory speed envelopes, never vehicle commands. A runtime
adapter must retain the route, enforce bounded braking/acceleration, keep the
controller's applied-command history consistent, and preserve manual/e-stop
priority. This module neither engages hardware nor certifies collision freedom.
"""

from dataclasses import dataclass
import math
from numbers import Real


def _number(name, value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")


def _derived(name, value):
    if not math.isfinite(value):
        raise ValueError(f"derived {name} is not representable as a finite number")
    return value


@dataclass(frozen=True)
class YieldConfig:
    """Explicit application settings; no robot braking values are assumed."""

    max_deceleration_mps2: float
    reaction_time_s: float
    stopping_margin_m: float
    clear_hold_s: float
    stopped_speed_mps: float

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            _number(name, getattr(self, name), positive=name in (
                "max_deceleration_mps2", "clear_hold_s"))


@dataclass(frozen=True)
class YieldDecision:
    """Speed limit is an unsigned magnitude; route direction stays with its owner.

    ``braking_distance_m`` includes reaction travel and the stopping margin.
    ``stop_requested`` requires a stop even if the limit was already zero.
    """

    state: str
    speed_limit_mps: float
    stop_requested: bool
    reason: str
    braking_distance_m: float


class YieldSupervisor:
    """Retain a yield until measured rest and sustained fresh clearance.

    ``obstacle_distance_m`` is nonnegative travel distance to obstruction of
    the complete vehicle swept corridor, not object-to-axle centre distance.
    ``None`` means that corridor is observed clear only when ``available`` is
    true. The monitor must keep forecasting the continuing route while held;
    a stationary footprint alone cannot establish permission to resume.

    Initial engagement permission belongs to the runtime owner. A first clear
    available step may enter CRUISE directly; this policy only gates resumption
    after a slowdown, stop, observation loss or explicit disable.
    """

    def __init__(self, config: YieldConfig):
        if not isinstance(config, YieldConfig):
            raise TypeError("config must be YieldConfig")
        self.config = config
        self.state = "CRUISE"
        self._last_time = None
        self._must_stop = False
        self._clear_since = None
        self._slow_limit = None

    def step(self, now_s, measured_speed_mps, requested_speed_mps, *,
             available, obstacle_distance_m, predicted_conflict=False, enabled=True):
        """Evaluate a fresh monotone clock tick without consuming route progress.

        Disabling forces a stop and latches the same fresh-clear release gate
        on re-enable. It never authorizes CAN re-engagement after a takeover.
        """
        _number("now_s", now_s)
        for name, value in (("measured_speed_mps", measured_speed_mps),
                            ("requested_speed_mps", requested_speed_mps)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        for name, value in (("available", available), ("predicted_conflict", predicted_conflict),
                            ("enabled", enabled)):
            if type(value) is not bool:
                raise ValueError(f"{name} must be bool")
        if obstacle_distance_m is not None:
            _number("obstacle_distance_m", obstacle_distance_m)
        if self._last_time is not None and now_s < self._last_time:
            raise ValueError("now_s must not move backwards")
        c = self.config
        speed, requested = abs(measured_speed_mps), abs(requested_speed_mps)
        # Avoid squaring physical speed before dividing by deceleration. Reject
        # any still-unrepresentable combination before advancing policy state.
        scaled_speed = _derived("scaled braking speed", speed / math.sqrt(c.max_deceleration_mps2))
        braking_only = _derived("braking distance", scaled_speed * (scaled_speed * 0.5))
        braking_distance = _derived("stopping envelope", speed * c.reaction_time_s
                                    + braking_only + c.stopping_margin_m)
        cap = None
        if obstacle_distance_m is not None:
            distance = max(0, obstacle_distance_m - c.stopping_margin_m)
            reaction_speed = _derived("reaction speed", c.max_deceleration_mps2 * c.reaction_time_s)
            distance_term = _derived("distance root", math.sqrt(c.max_deceleration_mps2)
                                     * math.sqrt(distance) * math.sqrt(2))
            root = _derived("speed root", math.hypot(reaction_speed, distance_term))
            denominator = _derived("speed denominator", root + reaction_speed)
            # Stable positive root of v*t + v^2/(2*a) <= distance;
            # (sqrt(2*a*d))^2 / denominator avoids an overflowing numerator.
            cap = _derived("speed limit", distance_term * (distance_term / denominator)
                           if denominator else 0.0)
        self._last_time = now_s

        def decision(state, limit, stop, reason):
            self.state = state
            return YieldDecision(state, float(limit), stop, reason, float(braking_distance))

        if not enabled:
            self._must_stop, self._clear_since, self._slow_limit = True, None, None
            return decision("DISABLED", 0, True, "execution_disabled")
        stopped = speed <= c.stopped_speed_mps
        blocked = obstacle_distance_m is not None or predicted_conflict
        if not available:
            self._must_stop, self._clear_since, self._slow_limit = True, None, None
            return decision("HOLD" if stopped else "BRAKING", 0, True,
                            "observations_unavailable")
        immediate_stop = predicted_conflict or (
            obstacle_distance_m is not None
            and obstacle_distance_m <= braking_distance + 1e-12)
        if immediate_stop:
            self._must_stop, self._clear_since, self._slow_limit = True, None, None
        if self._must_stop:
            if not stopped:
                self._clear_since = None
                return decision("BRAKING", 0, True, "committed_measured_stop")
            if blocked:
                self._clear_since = None
                return decision("HOLD", 0, True, "route_obstructed")
            if self._clear_since is None:
                self._clear_since = now_s
            if now_s - self._clear_since < c.clear_hold_s - 1e-12:
                return decision("CLEARING", 0, True, "confirming_clear_route")
            self._must_stop, self._clear_since = False, None
            return decision("CRUISE", requested, False, "clear_route_confirmed")
        if obstacle_distance_m is not None:
            self._clear_since = None
            if cap < requested:
                self._slow_limit = cap
                return decision("SLOWING", cap, False, "obstruction_approach_limit")
            self._slow_limit = None
            return decision("CRUISE", requested, False, "obstruction_beyond_speed_envelope")
        if self._slow_limit is not None:
            if self._clear_since is None:
                self._clear_since = now_s
            if now_s - self._clear_since < c.clear_hold_s - 1e-12:
                return decision("CLEARING", min(requested, self._slow_limit), False,
                                "confirming_clear_route")
            self._slow_limit, self._clear_since = None, None
            return decision("CRUISE", requested, False, "clear_route_confirmed")
        return decision("CRUISE", requested, False, "route_clear")
