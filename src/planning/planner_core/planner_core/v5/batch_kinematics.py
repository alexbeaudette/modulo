"""Vectorised transcription of ``planner_core.common.propagate_curvature``.

Used only inside the direct connector's least-squares residual, where many
parameter vectors (the Jacobian columns) are rolled out together. It is the
same exact truck arc and the same four-iteration implicit-midpoint
articulation step; ``tests/planner_core/test_v5_goal_out_shooting.py`` pins
parity with the scalar function. Acceptance never uses this module: every
candidate is rebuilt and replayed with the authoritative scalar propagation.
"""

from __future__ import annotations

import math

import numpy as np

_TWO_PI = 2.0 * math.pi


def wrap_to_pi_array(angle):
    """Array form of ``common.angles.wrap_to_pi`` (``[-pi, pi)``)."""

    return np.mod(angle + math.pi, _TWO_PI) - math.pi


def batch_propagate_curvature(x1, y1, psi1, psi2, curvature, distance, geometry):
    """Propagate arrays of states by signed truck distances at constant curvature."""

    straight = np.abs(curvature) <= 1.0e-9
    safe_curvature = np.where(straight, 1.0, curvature)
    arc_psi1 = wrap_to_pi_array(psi1 + distance * curvature)
    new_x1 = np.where(
        straight,
        x1 + distance * np.cos(psi1),
        x1 + (np.sin(arc_psi1) - np.sin(psi1)) / safe_curvature,
    )
    new_y1 = np.where(
        straight,
        y1 + distance * np.sin(psi1),
        y1 - (np.cos(arc_psi1) - np.cos(psi1)) / safe_curvature,
    )
    new_psi1 = np.where(straight, psi1, arc_psi1)

    gamma = wrap_to_pi_array(psi1 - psi2)
    trailer_wheelbase = max(geometry.trailer_wheelbase, 1.0e-6)
    hitch = geometry.hitch_offset
    half = 0.5 * distance
    midpoint = gamma + half * (
        curvature - (np.sin(gamma) + hitch * curvature * np.cos(gamma)) / trailer_wheelbase
    )
    for _ in range(4):
        sine = np.sin(midpoint)
        cosine = np.cos(midpoint)
        residual = midpoint - gamma - half * (
            curvature - (sine + hitch * curvature * cosine) / trailer_wheelbase
        )
        derivative = 1.0 + half * (cosine - hitch * curvature * sine) / trailer_wheelbase
        midpoint = midpoint - residual / derivative
    trailer_rate = (np.sin(midpoint) + hitch * curvature * np.cos(midpoint)) / trailer_wheelbase
    unwrapped = psi2 + distance * trailer_rate
    inside = (unwrapped >= -math.pi) & (unwrapped < math.pi)
    new_psi2 = np.where(inside, unwrapped, wrap_to_pi_array(unwrapped))
    return new_x1, new_y1, new_psi1, new_psi2


__all__ = ["batch_propagate_curvature", "wrap_to_pi_array"]
