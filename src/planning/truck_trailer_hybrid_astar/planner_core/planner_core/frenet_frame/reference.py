"""Validated, vectorized Frenet views of global-path points."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..common import wrap_to_pi

FORWARD = 1.0
REVERSE = -1.0


@dataclass(frozen=True)
class FrenetReference:
    """NumPy adapter for a constant-direction ``GlobalPathPoint`` segment."""

    x2: np.ndarray
    y2: np.ndarray
    station: np.ndarray
    psi2: np.ndarray
    motion_yaw: np.ndarray
    curvature: np.ndarray
    direction: float
    x1: np.ndarray | None = None
    y1: np.ndarray | None = None
    front_steering: np.ndarray | None = None
    truck_heading: np.ndarray | None = None
    articulation: np.ndarray | None = None


@dataclass(frozen=True)
class ReferenceSample:
    """Smoothly interpolated reference geometry at one station."""

    x2: float
    y2: float
    station: float
    motion_yaw: float
    psi2: float
    curvature: float
    direction: float
    x1: float | None = None
    y1: float | None = None
    front_steering: float | None = None
    truck_heading: float | None = None
    articulation: float | None = None


def _wrapped_interpolation(left: float, right: float, fraction: float) -> float:
    return wrap_to_pi(left + fraction * wrap_to_pi(right - left))


def build_frenet_reference(global_path: Sequence[object]) -> FrenetReference:
    """Validate and adapt authoritative global-path points for Frenet use."""

    if len(global_path) < 2:
        raise ValueError("invalid global reference: at least two points are required")
    try:
        x2 = np.asarray([float(point.x2) for point in global_path], dtype=float)
        y2 = np.asarray([float(point.y2) for point in global_path], dtype=float)
        station = np.asarray(
            [float(point.station) for point in global_path], dtype=float
        )
        psi2 = np.asarray(
            [float(point.psi2) for point in global_path], dtype=float
        )
        directions = np.asarray(
            [float(point.direction) for point in global_path], dtype=float
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "invalid global reference: points must provide finite x2, y2, station, "
            "psi2, and direction values"
        ) from exc

    values = (x2, y2, station, psi2, directions)
    if not all(np.all(np.isfinite(value)) for value in values):
        raise ValueError("invalid global reference: all point values must be finite")
    if np.any(np.diff(station) <= 0.0):
        raise ValueError(
            "invalid global reference: station must be strictly increasing"
        )
    coordinates = np.column_stack((x2, y2))
    if len(np.unique(coordinates, axis=0)) != len(coordinates):
        raise ValueError(
            "invalid global reference: duplicate Cartesian points are not allowed"
        )
    if np.any(~np.isin(directions, (FORWARD, REVERSE))):
        raise ValueError(
            "invalid global reference: direction must be +1.0 or -1.0"
        )
    if np.any(directions != directions[0]):
        raise ValueError("mixed global-path directions are not supported")

    direction = float(directions[0])
    motion_yaw = np.asarray(
        [
            wrap_to_pi(yaw + (math.pi if direction == REVERSE else 0.0))
            for yaw in psi2
        ],
        dtype=float,
    )
    unwrapped_motion_yaw = np.unwrap(motion_yaw)
    edge_order = 2 if len(station) >= 3 else 1
    curvature = np.gradient(
        unwrapped_motion_yaw, station, edge_order=edge_order
    )
    if not np.all(np.isfinite(curvature)):
        raise ValueError(
            "invalid global reference: motion curvature could not be calculated"
        )
    return FrenetReference(
        x2=x2,
        y2=y2,
        station=station,
        psi2=psi2,
        motion_yaw=motion_yaw,
        curvature=np.asarray(curvature, dtype=float),
        direction=direction,
        x1=None,
        y1=None,
        front_steering=None,
        truck_heading=None,
        articulation=None,
    )


def sample_reference_at_station(
    station: float, reference: FrenetReference
) -> ReferenceSample:
    """Interpolate reference position, wrapped yaws, and curvature."""

    requested = float(station)
    if not math.isfinite(requested):
        raise ValueError("reference station must be finite")
    if requested < reference.station[0] or requested > reference.station[-1]:
        raise ValueError("reference station is outside the available range")

    if requested == reference.station[-1]:
        left = len(reference.station) - 2
        fraction = 1.0
    else:
        left = int(np.searchsorted(reference.station, requested, side="right") - 1)
        left = max(0, left)
        span = reference.station[left + 1] - reference.station[left]
        fraction = (requested - reference.station[left]) / span
    right = left + 1

    def linear(values: np.ndarray) -> float:
        return float(values[left] + fraction * (values[right] - values[left]))

    steering = (
        None
        if reference.front_steering is None
        else linear(reference.front_steering)
    )
    truck_x = None if reference.x1 is None else linear(reference.x1)
    truck_y = None if reference.y1 is None else linear(reference.y1)
    truck_heading = (
        None
        if reference.truck_heading is None
        else _wrapped_interpolation(
            reference.truck_heading[left],
            reference.truck_heading[right],
            fraction,
        )
    )
    articulation = (
        None
        if reference.articulation is None
        else _wrapped_interpolation(
            reference.articulation[left],
            reference.articulation[right],
            fraction,
        )
    )
    return ReferenceSample(
        x2=linear(reference.x2),
        y2=linear(reference.y2),
        station=requested,
        motion_yaw=_wrapped_interpolation(
            reference.motion_yaw[left], reference.motion_yaw[right], fraction
        ),
        psi2=_wrapped_interpolation(
            reference.psi2[left], reference.psi2[right], fraction
        ),
        curvature=linear(reference.curvature),
        direction=reference.direction,
        x1=truck_x,
        y1=truck_y,
        front_steering=steering,
        truck_heading=truck_heading,
        articulation=articulation,
    )
