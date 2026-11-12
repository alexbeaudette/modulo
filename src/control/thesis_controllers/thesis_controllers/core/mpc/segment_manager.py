"""Nearest path-segment helpers for the four-state MPC controller."""

from __future__ import annotations

import numpy as np

from .math_utils import wrap_to_pi_float
from .path_reference import PathReference


def closest_point_on_segment(x_point: float, y_point: float, label: float, path: PathReference):
    """Return the closest continuous projection on the requested path label."""
    idx = np.flatnonzero(path.label == label)
    if idx.size == 0:
        return 0.0, float("inf"), np.array([x_point, y_point], dtype=float), 0
    if idx.size == 1:
        global_idx = int(idx[0])
        dx = float(path.x[global_idx]) - float(x_point)
        dy = float(path.y[global_idx]) - float(y_point)
        return (
            float(path.theta[global_idx]),
            float(np.hypot(dx, dy)),
            np.array([path.x[global_idx], path.y[global_idx]], dtype=float),
            global_idx,
        )

    x_values = np.asarray(path.x, dtype=float)
    y_values = np.asarray(path.y, dtype=float)
    theta_values = np.unwrap(np.asarray(path.theta, dtype=float))
    best_distance = float("inf")
    best_point = np.array([x_values[int(idx[0])], y_values[int(idx[0])]], dtype=float)
    best_theta = float(path.theta[int(idx[0])])
    best_idx = int(idx[0])

    for local in range(idx.size - 1):
        i0 = int(idx[local])
        i1 = int(idx[local + 1])
        if i1 != i0 + 1:
            continue
        x0 = float(x_values[i0])
        y0 = float(y_values[i0])
        dx = float(x_values[i1]) - x0
        dy = float(y_values[i1]) - y0
        length_sq = dx * dx + dy * dy
        t = 0.0 if length_sq <= np.finfo(float).eps else float(np.clip(((float(x_point) - x0) * dx + (float(y_point) - y0) * dy) / length_sq, 0.0, 1.0))
        point = np.array([x0 + t * dx, y0 + t * dy], dtype=float)
        distance = float(np.hypot(point[0] - float(x_point), point[1] - float(y_point)))
        if distance < best_distance:
            best_distance = distance
            best_point = point
            best_theta = wrap_to_pi_float(float(theta_values[i0] + t * (theta_values[i1] - theta_values[i0])))
            best_idx = i0 if t < 1.0 else i1

    return float(best_theta), float(best_distance), best_point, int(best_idx)
