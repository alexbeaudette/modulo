"""Frenet terminal-offset candidate generation."""

from __future__ import annotations

import numpy as np

from .candidate import FrenetCandidate
from .candidate_geometry import calculate_candidate_geometry
from .coordinate_transform import frenet_to_cartesian
from .polynomials import generate_quintic_lateral_path
from .reference import FrenetReference


def generate_candidate_set(
    start_s,
    start_d,
    start_d_prime,
    planning_horizon,
    terminal_offsets,
    reference: FrenetReference,
    num_points=201,
) -> list[FrenetCandidate]:
    """Generate the same terminal-offset family as the original prototype."""

    available_distance = float(reference.station[-1]) - float(start_s)
    actual_horizon = min(float(planning_horizon), available_distance)
    if actual_horizon <= 0.0:
        return []
    candidates: list[FrenetCandidate] = []
    for terminal_offset in terminal_offsets:
        local_s, lateral, slope, second_derivative = generate_quintic_lateral_path(
            d0=start_d,
            d0_prime=start_d_prime,
            d0_double_prime=0.0,
            df=float(terminal_offset),
            sf=actual_horizon,
            num_points=num_points,
        )
        station = float(start_s) + local_s
        cartesian = np.asarray(
            [
                frenet_to_cartesian(s, d, reference)
                for s, d in zip(station, lateral)
            ],
            dtype=float,
        )
        candidate = FrenetCandidate(
            terminal_offset=float(terminal_offset),
            direction=reference.direction,
            reference_station=station,
            lateral_offset=lateral,
            d_prime=slope,
            d_double_prime=second_derivative,
            x2=cartesian[:, 0],
            y2=cartesian[:, 1],
        )
        candidates.append(calculate_candidate_geometry(candidate))
    return candidates
