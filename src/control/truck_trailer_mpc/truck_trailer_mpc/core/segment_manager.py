"""Nearest path-sample helpers for the truck-trailer MPC controller."""

from __future__ import annotations

import numpy as np

from .path_reference import PathReference


def closest_point_on_segment(x_point: float, y_point: float, label: float, path: PathReference):
    """Return nearest discrete path sample on the requested label."""
    idx = np.flatnonzero(path.label == label)
    if idx.size == 0:
        return 0.0, float("inf"), np.array([x_point, y_point], dtype=float), 0
    dx = path.x[idx] - x_point
    dy = path.y[idx] - y_point
    distances = np.hypot(dx, dy)
    local = int(np.argmin(distances))
    global_idx = int(idx[local])
    return (
        float(path.theta[global_idx]),
        float(distances[local]),
        np.array([path.x[global_idx], path.y[global_idx]], dtype=float),
        global_idx,
    )
