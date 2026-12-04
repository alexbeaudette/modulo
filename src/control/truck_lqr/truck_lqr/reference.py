"""Canonical references: [x1,y1,psi1,x2,y2,psi2,V1,delta_f,direction]."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Segment:
    rows: np.ndarray
    positions: np.ndarray
    station: np.ndarray
    speeds: np.ndarray
    direction: float

    def sample(self, station):
        row = np.array(
            [np.interp(station, self.station, self.rows[:, i]) for i in range(9)]
        )
        row[8] = self.direction
        return row

    def project(self, position, previous=None):
        vectors = np.diff(self.positions, axis=0)
        fraction = np.clip(
            np.sum((position - self.positions[:-1]) * vectors, axis=1)
            / np.sum(vectors * vectors, axis=1),
            0,
            1,
        )
        station = self.station[:-1] + fraction * np.diff(self.station)
        distance = np.linalg.norm(
            self.positions[:-1] + fraction[:, None] * vectors - position, axis=1
        )
        if previous is not None:
            distance[(station < previous - 0.1) | (station > previous + 1.0)] = np.inf
        index = int(np.argmin(distance))
        if not np.isfinite(distance[index]):
            raise ValueError("vehicle is outside the local reference window")
        return max(previous or 0.0, float(station[index]))


def split_path(rows, backend):
    rows = np.asarray(rows, dtype=float).copy()
    cfg = backend.config
    if (
        rows.ndim != 2
        or rows.shape[1] != 9
        or len(rows) < 2
        or not np.isfinite(rows).all()
    ):
        raise ValueError("reference requires at least two finite canonical rows")
    if np.any(np.abs(rows[:, 6]) > cfg.max_speed + 1e-6):
        raise ValueError("reference speed exceeds the configured limit")
    if np.any(np.abs(rows[:, 7]) > cfg.max_steering + 1e-6):
        raise ValueError("reference steering exceeds the configured limit")
    if not np.isin(rows[:, 8], [-1, 1]).all():
        raise ValueError("reference direction must be +1 or -1")
    signs = np.sign(rows[:, 6])
    moving = np.flatnonzero(signs)
    if np.any(signs[moving] != rows[moving, 8]):
        raise ValueError("reference speed and direction disagree")
    if not len(moving):
        return []
    groups = np.split(
        moving,
        np.flatnonzero((np.diff(moving) != 1) | (np.diff(signs[moving]) != 0)) + 1,
    )
    result = []
    previous_end = None
    for group in groups:
        first, last = int(group[0]), int(group[-1])
        if first and signs[first - 1] != 0:
            raise ValueError("direction changes require an explicit zero-speed cusp")
        start = first - 1 if first else first
        end = last + 1 if last + 1 < len(rows) and signs[last + 1] == 0 else last
        part = rows[start : end + 1].copy()
        direction = float(signs[first])
        if part[0, 8] != direction:
            part[0, 7] = rows[first, 7]  # cusp still carries incoming steering/gear
        part[:, 8] = direction
        positions = np.asarray([backend.reference_position(row) for row in part])
        if (
            previous_end is not None
            and np.linalg.norm(positions[0] - previous_end) > 1e-6
        ):
            raise ValueError("stop segments must join at the same tracking point")
        previous_end = positions[-1].copy()
        keep = np.r_[True, np.linalg.norm(np.diff(positions, axis=0), axis=1) > 1e-8]
        part, positions = part[keep], positions[keep]
        if len(part) < 2:
            raise ValueError("driving segment has no length")
        part[:, 2], part[:, 5] = np.unwrap(part[:, 2]), np.unwrap(part[:, 5])
        station = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
        ]
        speeds = np.abs(part[:, 6])
        if speeds[0] == 0:
            speeds[0] = abs(rows[first, 6])
        speeds[-1] = 0.0
        result.append(Segment(part, positions, station, speeds, direction))
    return result


def truck_rows(points, config):
    """Decode [x,y,body-yaw,V1], optionally [delta_f,direction].

    Standard AgileX trajectory lacks steering; derive physical tire angle from
    body-heading change per signed truck distance within each moving leg.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] not in (4, 6) or len(points) < 2:
        raise ValueError("truck reference requires [x,y,yaw,V1] or six native fields")
    rows = np.column_stack(
        [
            points[:, :3],
            points[:, :3],
            points[:, 3],
            np.zeros(len(points)),
            np.ones(len(points)),
        ]
    )
    if points.shape[1] == 6:
        rows[:, 7:] = points[:, 4:]
    else:
        nonzero = np.flatnonzero(points[:, 3])
        if len(nonzero):
            rows[:, 8] = np.sign(points[nonzero[0], 3])
            for i in range(len(rows)):
                if points[i, 3] != 0:
                    rows[i, 8] = np.sign(points[i, 3])
                elif i:
                    rows[i, 8] = rows[i - 1, 8]
            ds = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
            dyaw = np.arctan2(
                np.sin(np.diff(points[:, 2])), np.cos(np.diff(points[:, 2]))
            )
            edge_direction = np.where(points[:-1, 3] != 0, rows[:-1, 8], rows[1:, 8])
            curvature = np.divide(
                2 * np.sin(dyaw / 2), ds * edge_direction,
                out=np.zeros_like(ds), where=ds > 1e-8
            )
            # ds is the chord between sampled poses, not travelled arc length.
            # dyaw/ds overestimates curvature and rejects valid full-lock arcs
            # as exceeding the physical steering limit (including short replans).
            steering = np.arctan(config.wheelbase * curvature)
            rows[:-1, 7], rows[-1, 7] = steering, steering[-1]
    return rows
