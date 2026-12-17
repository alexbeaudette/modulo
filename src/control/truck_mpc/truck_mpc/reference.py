"""Convert signed, distance-spaced planner paths to timed truck MPC references.

Yaw is body heading in either direction. Zero-speed cusps separate driving
segments: each segment must stop before the next one can be selected.
"""
from dataclasses import dataclass

import numpy as np
from agilex_safety.speed_profile import approach_speed


@dataclass
class Segment:
    points: np.ndarray
    station: np.ndarray
    speeds: np.ndarray
    direction: float
    start_steering: float | None = None

    def sample(self, station):
        return np.array([np.interp(station, self.station, self.points[:, i])
                         for i in range(3)])

    def project(self, position, previous=None):
        starts = self.points[:-1, :2]
        vectors = np.diff(self.points[:, :2], axis=0)
        fraction = np.clip(np.sum((position - starts) * vectors, axis=1) /
                           np.sum(vectors * vectors, axis=1), 0.0, 1.0)
        station = self.station[:-1] + fraction * np.diff(self.station)
        distances = np.linalg.norm(starts + fraction[:, None] * vectors - position, axis=1)
        if previous is not None:
            # Keep local progress at crossings and never wind backwards along a mission.
            distances[(station < previous - 0.1) | (station > previous + 1.0)] = np.inf
        index = int(np.argmin(distances))
        if not np.isfinite(distances[index]):
            raise ValueError("vehicle is outside the local reference window")
        result = float(station[index])
        return result if previous is None else max(previous, result)


def split_path(points, max_speed, braking):
    """Split [x,y,body yaw,signed speed], optionally with [tire angle,gear]."""
    points = np.asarray(points, dtype=float).copy()
    if points.ndim != 2 or points.shape[1] not in (4, 6) or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("reference must contain at least two finite [x,y,yaw,v] points")
    if np.any(np.abs(points[:, 3]) > max_speed + 1e-6):
        raise ValueError("reference speed exceeds the configured vehicle limit")
    if points.shape[1] == 6:
        if not np.isin(points[:, 5], [-1, 1]).all():
            raise ValueError("reference direction must be +1 or -1")
        moving = points[:, 3] != 0
        if np.any(np.sign(points[moving, 3]) != points[moving, 5]):
            raise ValueError("reference velocity and direction disagree")
    signs = np.sign(points[:, 3])
    nonzero = np.flatnonzero(signs)
    if not len(nonzero):
        return []
    # A run ends at a stop or direction change. Reversals require an explicit stop.
    groups = np.split(nonzero, np.flatnonzero(
        (np.diff(nonzero) != 1) | (np.diff(signs[nonzero]) != 0)) + 1)
    segments = []
    previous_end = None
    for group in groups:
        first, last = int(group[0]), int(group[-1])
        if first > 0 and signs[first - 1] != 0:
            raise ValueError("direction changes require a zero-speed cusp")
        start = first - 1 if first > 0 else first
        end = last + 1 if last + 1 < len(points) and signs[last + 1] == 0 else last
        start_steering = None
        if points.shape[1] == 6:
            steering_index = start if points[start, 5] == signs[first] else first
            start_steering = float(points[steering_index, 4])
        part = points[start:end + 1, :4].copy()
        if previous_end is not None and np.linalg.norm(part[0, :2] - previous_end) > 1e-6:
            raise ValueError("stop segments must join at the same position")
        previous_end = part[-1, :2]
        keep = np.r_[True, np.linalg.norm(np.diff(part[:, :2], axis=0), axis=1) > 1e-8]
        part = part[keep]
        if len(part) < 2:
            raise ValueError("driving segment has no length")
        part[:, 2] = np.unwrap(part[:, 2])
        station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(part[:, :2], axis=0), axis=1))]
        speeds = np.abs(part[:, 3])
        # A starting zero denotes rest, not a permanently zero spatial speed cap.
        if speeds[0] == 0:
            speeds[0] = abs(points[first, 3])
        speeds[-1] = 0.0  # hold at the end even if the publisher omitted a stop
        for i in range(len(speeds) - 2, -1, -1):
            speeds[i] = min(speeds[i], np.sqrt(speeds[i + 1]**2 +
                                              2 * braking * (station[i + 1] - station[i])))
        segments.append(Segment(part, station, speeds, float(signs[first]), start_steering))
    return segments


def timed_reference(segment, station, measured_speed, config, speed_limit_mps=None,
                    stop_distance=0.0, response_time=0.1):
    """Roll a speed ramp along the path at config.dt, ending in a fixed stop."""
    result = []
    speed = max(0.0, measured_speed * segment.direction)
    acceleration = config.max_acceleration if segment.direction > 0 else -config.min_acceleration
    braking = -config.min_acceleration if segment.direction > 0 else config.max_acceleration
    for k in range(config.horizon + 1):
        result.append(np.r_[segment.sample(station), speed * segment.direction])
        remaining = max(0.0, segment.station[-1] - station)
        desired = float(np.interp(station, segment.station, segment.speeds))
        # Keep an endpoint zero from tapering an entire two-point path to zero.
        if len(segment.points) == 2:
            desired = segment.speeds[0]
        desired = min(desired, approach_speed(remaining, stop_distance, braking, config.dt, response_time))
        if speed_limit_mps is not None:
            desired = min(desired, speed_limit_mps)
        next_speed = float(np.clip(desired, max(0.0, speed - braking * config.dt),
                                   speed + acceleration * config.dt))
        station = min(segment.station[-1], station + (speed + next_speed) * 0.5 * config.dt)
        speed = next_speed if station < segment.station[-1] else 0.0
    return np.asarray(result)
