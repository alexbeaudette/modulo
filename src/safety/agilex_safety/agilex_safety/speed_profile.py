"""Shared speed supervision and approach targets for autonomous controllers."""

from math import isfinite, sqrt


class OverspeedGuard:
    """Correct brief excursions in either gear, latch larger ones until rest.

    Keep this object across replans and solver resets. The returned magnitude
    is a target for the normal command ramp. Zero requires an immediate hold.
    """

    robot_limit_mps = 0.50
    tolerance_mps = 0.02
    timeout_s = 0.20

    def __init__(self, max_speed, stopped_speed, period):
        if not all(isfinite(x) and x > 0 for x in (max_speed, stopped_speed, period)):
            raise ValueError("speed thresholds and period must be finite and positive")
        self.cap = max_speed
        self.stopped_speed = stopped_speed
        self.stop_mps = min(self.robot_limit_mps, max_speed + min(0.04, 0.15 * max_speed))
        self.stop_reason = None
        self.elapsed_s = 0.0
        self._since = None
        self._period = period
        self._time = 0.0

    @property
    def holding(self):
        return self.stop_reason is not None

    def ceiling(self, measured, previous, now_s=None):
        """Use the ROS clock when supplied, or fixed control steps in simulation."""
        self._time = self._time + self._period if now_s is None else float(now_s)
        if not isfinite(measured) or not isfinite(self._time):
            raise ValueError("invalid measured speed or time")
        speed = abs(measured)
        if self.holding and speed <= self.stopped_speed:
            self.stop_reason = None
            self._since = None
        if not self.holding and speed <= self.cap + self.tolerance_mps + 1e-6:
            self._since = None
        elif self._since is None:
            self._since = self._time
        self.elapsed_s = 0.0 if self._since is None else self._time - self._since
        if self.holding:
            return 0.0
        if speed <= min(self.cap, self.robot_limit_mps) + 1e-6:
            return self.cap
        if (speed > self.stop_mps + 1e-6
                or self.elapsed_s < 0 or self.elapsed_s >= self.timeout_s - 1e-6
                or previous is None or previous == 0 or not isfinite(previous)):
            self.stop_reason = (
                f"overspeed: waiting for measured stop (measured {measured:.3f} m/s, "
                f"limit {self.cap:.3f} m/s)"
            )
            return 0.0
        # Back off by the measured excess without raising an already lower command.
        return min(abs(previous), self.cap - (speed - self.cap))


def approach_speed(remaining, stop_distance, braking, period, response_time=0.1):
    """Bound speed by distance to the stop gate, allowing for actuator lag.

    Solve d = v * (lag + one control period) + v² / (2 * braking).
    Keep a small approach speed until the measured stop gate takes over, so
    spatial interpolation and discretization cannot strand the rig just short.
    This is an upper bound only. Never raise a lower target or a safety limit.
    """
    distance = max(0., remaining - stop_distance)
    lag_speed = braking * (response_time + period)
    return max(0.04, sqrt(lag_speed**2 + 2 * braking * distance) - lag_speed)
