"""Prototype Frenet feasibility checks, costs, and selection."""

from __future__ import annotations

import numpy as np

from .candidate import FrenetCandidate


def _trapezoidal_integral(values: np.ndarray, station: np.ndarray) -> float:
    """Integrate with either the ROS NumPy 1.x baseline or current NumPy 2.x."""

    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(values, station))
    return float(np.trapz(values, station))


def check_candidate_circle_collision(
    candidate: FrenetCandidate,
    obstacle_x: float,
    obstacle_y: float,
    obstacle_radius: float,
    safety_margin: float = 0.0,
) -> FrenetCandidate:
    """Retain prototype point-vs-circle checking; this is not production collision."""

    distances = np.hypot(candidate.x2 - obstacle_x, candidate.y2 - obstacle_y)
    candidate.collision = bool(
        np.any(distances <= float(obstacle_radius) + float(safety_margin))
    )
    candidate.minimum_clearance = float(np.min(distances) - obstacle_radius)
    if candidate.collision:
        candidate.feasible = False
        candidate.invalid_reason = "prototype circular-obstacle collision"
    return candidate


def calculate_candidate_cost(
    candidate: FrenetCandidate,
    offset_weight: float = 1.0,
    smoothness_weight: float = 10.0,
    terminal_weight: float = 5.0,
) -> FrenetCandidate:
    """Apply the original complete-trajectory Frenet cost."""

    if not candidate.feasible or candidate.collision:
        candidate.cost = float("inf")
        candidate.cost_components = {
            "offset": float("inf"),
            "smoothness": float("inf"),
            "terminal": float("inf"),
        }
        return candidate
    offset_cost = _trapezoidal_integral(candidate.d**2, candidate.s)
    smoothness_cost = _trapezoidal_integral(
        candidate.d_double_prime**2, candidate.s
    )
    terminal_cost = candidate.terminal_offset**2
    candidate.cost = float(
        offset_weight * offset_cost
        + smoothness_weight * smoothness_cost
        + terminal_weight * terminal_cost
    )
    candidate.cost_components = {
        "offset": float(offset_cost),
        "smoothness": float(smoothness_cost),
        "terminal": float(terminal_cost),
    }
    return candidate


def select_best_candidate(candidates: list[FrenetCandidate]) -> FrenetCandidate:
    """Return the lowest-cost feasible candidate."""

    valid = [
        candidate
        for candidate in candidates
        if candidate.feasible
        and not candidate.collision
        and np.isfinite(candidate.cost)
    ]
    if not valid:
        raise RuntimeError("No valid candidate was found")
    return min(valid, key=lambda candidate: candidate.cost)
