"""Conversion utilities from AgileX trajectories to truck-trailer MPC path inputs."""

from dataclasses import dataclass
from math import atan2, hypot
from typing import Iterable, Sequence

import numpy as np

from .angle import wrap_to_pi


@dataclass(frozen=True)
class TrajectoryPoint2D:
    x: float
    y: float
    yaw: float
    longitudinal_velocity_mps: float


def cumulative_station(points: Sequence[TrajectoryPoint2D]) -> np.ndarray:
    """Return strictly cumulative planar station values for trajectory points."""
    if len(points) < 2:
        raise ValueError("At least two trajectory points are required.")
    station = np.zeros(len(points), dtype=float)
    for idx in range(1, len(points)):
        ds = hypot(points[idx].x - points[idx - 1].x, points[idx].y - points[idx - 1].y)
        station[idx] = station[idx - 1] + ds
    if np.any(np.diff(station) <= 0.0):
        raise ValueError("Trajectory points must produce strictly increasing station values.")
    return station


def direction_profile(points: Sequence[TrajectoryPoint2D]) -> np.ndarray:
    """Convert signed longitudinal velocity into AgileX-independent path direction."""
    directions = np.array([np.sign(point.longitudinal_velocity_mps) for point in points], dtype=float)
    nonzero = directions[directions != 0.0]
    fallback = float(nonzero[0]) if nonzero.size else 1.0
    directions[directions == 0.0] = fallback
    return directions


def nearest_velocity_reference(points: Sequence[TrajectoryPoint2D], nearest_idx: int) -> float:
    """Return a signed reference speed near the current path projection."""
    if not points:
        raise ValueError("Trajectory points are required.")
    idx = int(np.clip(nearest_idx, 0, len(points) - 1))
    velocity = float(points[idx].longitudinal_velocity_mps)
    if velocity != 0.0:
        return velocity
    for point in points[idx:]:
        if point.longitudinal_velocity_mps != 0.0:
            return float(point.longitudinal_velocity_mps)
    for point in reversed(points[:idx]):
        if point.longitudinal_velocity_mps != 0.0:
            return float(point.longitudinal_velocity_mps)
    return 0.0


def curvature_profile(points: Sequence[TrajectoryPoint2D], station: np.ndarray) -> np.ndarray:
    """Estimate path curvature from unwrapped trajectory yaw over station."""
    theta = np.unwrap(np.array([wrap_to_pi(point.yaw) for point in points], dtype=float))
    return np.gradient(theta, station)


def segment_labels(directions: np.ndarray) -> np.ndarray:
    """Create one-based labels for contiguous forward/reverse path segments."""
    labels = np.ones(directions.size, dtype=float)
    for idx in range(1, directions.size):
        labels[idx] = labels[idx - 1] + (1.0 if directions[idx] != directions[idx - 1] else 0.0)
    return labels


def planned_hitch_angles(
    truck_points: Sequence[TrajectoryPoint2D], trailer_points: Sequence[TrajectoryPoint2D]
) -> np.ndarray:
    """Planned hitch angle psi_truck - psi_trailer per sample of a reference pair."""
    if len(truck_points) != len(trailer_points):
        raise ValueError("Truck and trailer reference points must pair one to one.")
    return np.array(
        [wrap_to_pi(truck.yaw - trailer.yaw) for truck, trailer in zip(truck_points, trailer_points)],
        dtype=float,
    )


def build_path_reference(
    points: Sequence[TrajectoryPoint2D],
    tracking_point: str = "trailer_rear_axle",
    gamma: Iterable[float] | None = None,
):
    """Build truck_trailer_mpc.core.PathReference from plain trajectory points.

    ``gamma`` is the planned hitch angle per point (see ``planned_hitch_angles``),
    used when the controller's ``gamma_reference_mode`` is ``planned``.
    """
    from truck_trailer_mpc.core import PathReference

    station = cumulative_station(points)
    directions = direction_profile(points)
    return PathReference(
        x=np.array([point.x for point in points], dtype=float),
        y=np.array([point.y for point in points], dtype=float),
        theta=np.array([wrap_to_pi(point.yaw) for point in points], dtype=float),
        s=station,
        kappa=curvature_profile(points, station),
        direction=directions,
        label=segment_labels(directions),
        velocity=np.array([point.longitudinal_velocity_mps for point in points], dtype=float),
        gamma=None if gamma is None else np.asarray(list(gamma), dtype=float),
    )


def remaining_distance_to_path_end(
    path,
    x: float,
    y: float,
    nearest_idx: int,
    window_m: float = 0.5,
    tangent_chord_m: float = 0.05,
) -> float | None:
    """Distance [m] still to travel to the end of ``path`` from point ``(x, y)``.

    Measured along the path's travel direction at its last sample, so a
    lateral offset does not count and an overshoot is negative. ``None`` while
    the nearest sample is more than ``window_m`` of arc length before the end:
    on a path that turns back on itself, the start can already lie "past" the
    end along that direction.
    """
    last = path.length - 1
    index = int(np.clip(nearest_idx, 0, last))
    if last < 1 or float(path.s[last] - path.s[index]) > window_m:
        return None
    # Sample order is travel order in either gear, so the chord back from the
    # last sample points along the direction of travel.
    for back in range(last - 1, -1, -1):
        dx = float(path.x[last] - path.x[back])
        dy = float(path.y[last] - path.y[back])
        length = hypot(dx, dy)
        if length >= tangent_chord_m or back == 0:
            break
    if length <= 0.0:
        return None
    return ((float(path.x[last]) - x) * dx + (float(path.y[last]) - y) * dy) / length


def yaw_from_points(x0: float, y0: float, x1: float, y1: float) -> float:
    """Recover a yaw angle from two planar points."""
    return atan2(y1 - y0, x1 - x0)
