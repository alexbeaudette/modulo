"""Angle helpers used by the ROS adapter."""

from math import atan2, cos, sin


def wrap_to_pi(angle_rad: float) -> float:
    """Wrap an angle to [-pi, pi] using atan2 for numerical stability."""
    return atan2(sin(angle_rad), cos(angle_rad))
