"""Frenet lateral polynomial generation."""

from __future__ import annotations

import numpy as np


def generate_quintic_lateral_path(
    d0: float,
    d0_prime: float,
    d0_double_prime: float,
    df: float,
    sf: float,
    num_points: int,
):
    """Sample the prototype quintic with zero terminal slope and acceleration."""

    if not np.isfinite(sf) or sf <= 0.0:
        raise ValueError("longitudinal horizon must be finite and positive")
    if isinstance(num_points, bool) or int(num_points) != num_points or num_points < 2:
        raise ValueError("num_points must be an integer of at least two")
    a0 = float(d0)
    a1 = float(d0_prime)
    a2 = 0.5 * float(d0_double_prime)
    coefficient_matrix = np.array(
        [
            [sf**3, sf**4, sf**5],
            [3.0 * sf**2, 4.0 * sf**3, 5.0 * sf**4],
            [6.0 * sf, 12.0 * sf**2, 20.0 * sf**3],
        ]
    )
    right_hand_side = np.array(
        [
            df - (a0 + a1 * sf + a2 * sf**2),
            -(a1 + 2.0 * a2 * sf),
            -(2.0 * a2),
        ]
    )
    a3, a4, a5 = np.linalg.solve(coefficient_matrix, right_hand_side)
    s = np.linspace(0.0, sf, int(num_points))
    d = a0 + a1 * s + a2 * s**2 + a3 * s**3 + a4 * s**4 + a5 * s**5
    d_prime = (
        a1 + 2.0 * a2 * s + 3.0 * a3 * s**2 + 4.0 * a4 * s**3 + 5.0 * a5 * s**4
    )
    d_double_prime = (
        2.0 * a2 + 6.0 * a3 * s + 12.0 * a4 * s**2 + 20.0 * a5 * s**3
    )
    return s, d, d_prime, d_double_prime
