"""Planner-independent planar angle utilities."""

from __future__ import annotations

import math


def wrap_to_pi(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""

    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def angle_difference(a: float, b: float) -> float:
    """Return the absolute wrapped difference between two angles."""

    return abs(wrap_to_pi(a - b))
