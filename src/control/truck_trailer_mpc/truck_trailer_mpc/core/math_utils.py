"""Small numerical helpers used by the truck-trailer MPC package."""

from __future__ import annotations

import math

import numpy as np


def wrap_to_pi(angle):
    """Wrap an angle or array of angles to [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def wrap_to_pi_float(angle: float) -> float:
    """Wrap a scalar angle to [-pi, pi)."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def align_angle_to_reference(angle: float, reference: float) -> float:
    """Return an equivalent angle representation nearest to a reference angle."""
    return float(reference + wrap_to_pi_float(angle - reference))


def clamp(value: float, lower: float, upper: float) -> float:
    """Clamp a scalar to inclusive bounds."""
    return float(min(max(value, lower), upper))


def sign_nonzero(value: float) -> float:
    """Return sign(value), using +1 for zero."""
    sign = float(np.sign(value))
    return sign if sign != 0.0 else 1.0
