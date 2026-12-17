"""Speed targets for planned stops. Safety commands bypass this profile."""

from math import sqrt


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
