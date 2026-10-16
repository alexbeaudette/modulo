"""Geometry reconstruction helpers for the four-state controller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Geometry
from .math_utils import wrap_to_pi_float


@dataclass(frozen=True)
class Measurement:
    """Reconstructed truck-trailer measurements from the four-state vector."""

    x1: float
    y1: float
    x2: float
    y2: float
    xh: float
    yh: float
    psi1: float
    psi2: float
    gamma: float
    V1: float
    X: np.ndarray


def measurement_from_state(X, V1: float, geom: Geometry) -> Measurement:
    """Reconstruct tractor pose, hitch pose, and angles from `[X2,Y2,psi2,gamma]`."""
    X = np.asarray(X, dtype=float).reshape(4)
    x2 = float(X[0])
    y2 = float(X[1])
    psi2 = wrap_to_pi_float(float(X[2]))
    gamma = wrap_to_pi_float(float(X[3]))
    psi1 = wrap_to_pi_float(psi2 + gamma)
    xh = x2 + geom.L2 * np.cos(psi2)
    yh = y2 + geom.L2 * np.sin(psi2)
    # The hitch sits L1c BEHIND the tractor rear axle (see
    # models.signed_hitch_offset), so the axle is that far AHEAD of the hitch.
    x1 = xh + geom.L1c * np.cos(psi1)
    y1 = yh + geom.L1c * np.sin(psi1)
    return Measurement(
        x1=float(x1),
        y1=float(y1),
        x2=x2,
        y2=y2,
        xh=float(xh),
        yh=float(yh),
        psi1=psi1,
        psi2=psi2,
        gamma=gamma,
        V1=float(V1),
        X=np.array([x2, y2, psi2, gamma], dtype=float),
    )
