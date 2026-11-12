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

    # Project all adjacent pairs together. This runs for every horizon stage
    # (and the gamma-source isolation check), so a Python loop over a recorded
    # path's hundreds of samples can dominate the entire control period.
    starts = idx[:-1][np.diff(idx) == 1]
    if starts.size:
        ends = starts + 1
        x0, y0 = x_values[starts], y_values[starts]
        dx, dy = x_values[ends] - x0, y_values[ends] - y0
        length_sq = dx * dx + dy * dy
        t = np.zeros_like(length_sq)
        np.divide(
            (float(x_point) - x0) * dx + (float(y_point) - y0) * dy,
            length_sq,
            out=t,
            where=length_sq > np.finfo(float).eps,
        )
        t = np.clip(t, 0.0, 1.0)
        px, py = x0 + t * dx, y0 + t * dy
        distances = np.hypot(px - float(x_point), py - float(y_point))
        # The original strict comparison selects the first finite minimum,
        # including at shared vertices and repeated points.
        candidates = np.flatnonzero(distances < best_distance)
        if candidates.size:
            nearest = int(candidates[np.argmin(distances[candidates])])
            i0, i1 = int(starts[nearest]), int(ends[nearest])
            fraction = float(t[nearest])
            best_distance = float(distances[nearest])
            best_point = np.array([px[nearest], py[nearest]], dtype=float)
            best_theta = wrap_to_pi_float(float(theta_values[i0] + fraction * (theta_values[i1] - theta_values[i0])))
            best_idx = i0 if fraction < 1.0 else i1

    return float(best_theta), float(best_distance), best_point, int(best_idx)
