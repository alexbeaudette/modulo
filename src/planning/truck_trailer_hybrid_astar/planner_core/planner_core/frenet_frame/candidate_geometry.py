"""Cartesian trailer geometry for generated Frenet candidates."""

from __future__ import annotations

import math

import numpy as np

from ..common import wrap_to_pi
from .candidate import FrenetCandidate
from .reference import FORWARD, REVERSE

_MINIMUM_PATH_SPACING = 1.0e-9


def calculate_candidate_geometry(candidate: FrenetCandidate) -> FrenetCandidate:
    """Attach arc length, motion yaw, curvature, and physical trailer yaw."""

    x2 = np.asarray(candidate.x2, dtype=float)
    y2 = np.asarray(candidate.y2, dtype=float)
    if x2.ndim != 1 or y2.shape != x2.shape or len(x2) < 3:
        return _invalidate(
            candidate, "invalid candidate geometry: at least three points are required"
        )
    if candidate.direction not in (FORWARD, REVERSE):
        return _invalidate(
            candidate, "invalid candidate geometry: direction must be +1.0 or -1.0"
        )
    if not np.all(np.isfinite(x2)) or not np.all(np.isfinite(y2)):
        return _invalidate(
            candidate, "invalid candidate geometry: coordinates must be finite"
        )

    spacing = np.hypot(np.diff(x2), np.diff(y2))
    if np.any(~np.isfinite(spacing)) or np.any(spacing <= _MINIMUM_PATH_SPACING):
        return _invalidate(
            candidate,
            "invalid candidate geometry: duplicate or effectively zero-spaced points",
        )
    path_station = np.concatenate(([0.0], np.cumsum(spacing)))
    edge_order = 2 if len(x2) >= 3 else 1
    x2_prime = np.gradient(x2, path_station, edge_order=edge_order)
    y2_prime = np.gradient(y2, path_station, edge_order=edge_order)
    x2_second = np.gradient(x2_prime, path_station, edge_order=edge_order)
    y2_second = np.gradient(y2_prime, path_station, edge_order=edge_order)
    speed_squared = x2_prime * x2_prime + y2_prime * y2_prime
    if np.any(speed_squared <= _MINIMUM_PATH_SPACING**2):
        return _invalidate(
            candidate, "invalid candidate geometry: Cartesian derivative vanished"
        )
    motion_yaw = np.arctan2(y2_prime, x2_prime)
    curvature = (
        x2_prime * y2_second - y2_prime * x2_second
    ) / np.power(speed_squared, 1.5)
    psi2 = np.asarray(
        [
            wrap_to_pi(yaw + (math.pi if candidate.direction == REVERSE else 0.0))
            for yaw in motion_yaw
        ],
        dtype=float,
    )
    if not (
        np.all(np.isfinite(path_station))
        and np.all(np.isfinite(motion_yaw))
        and np.all(np.isfinite(curvature))
        and np.all(np.isfinite(psi2))
    ):
        return _invalidate(
            candidate, "invalid candidate geometry: non-finite yaw or curvature"
        )
    candidate.path_station = path_station
    candidate.motion_yaw = motion_yaw
    candidate.psi2 = psi2
    candidate.x2_curvature = curvature
    return candidate


def _invalidate(candidate: FrenetCandidate, reason: str) -> FrenetCandidate:
    candidate.feasible = False
    candidate.invalid_reason = reason
    candidate.cost = float("inf")
    return candidate
