"""Session-local occupancy evidence from real LiDAR rays; no time-based clearing."""
from math import ceil, cos, sin
import numpy as np


class LiveGrid:
    def __init__(self, grid, max_range=8., min_range=.35, bins=720):
        self.grid, self.max_range, self.min_range, self.bins = grid, max_range, min_range, bins
        self.baseline = grid.blocked.copy()
        self.evidence = np.where(grid.blocked, 2., -2.)

    def reset(self):
        self.grid.blocked[:] = self.baseline
        self.evidence[:] = np.where(self.baseline, 2., -2.)

    def observe(self, sensor, points, obstacle):
        """Use nearest returns for visibility, and obstacle-classified endpoints.

        Floor and self returns still occlude rays; filtering an endpoint must
        never turn the space behind it into observed free space.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        obstacle = np.asarray(obstacle, dtype=bool)
        if obstacle.shape != (len(points),) or not np.isfinite(sensor).all():
            raise ValueError("Invalid scan geometry")
        finite = np.isfinite(points).all(axis=1)
        points, obstacle = points[finite], obstacle[finite]
        if not len(points):
            return False
        delta = points - sensor
        ranges = np.linalg.norm(delta, axis=1)
        hits, clear = np.zeros_like(self.baseline), np.zeros_like(self.baseline)
        for endpoint in points[obstacle & (ranges >= self.min_range) & (ranges <= self.max_range)]:
            x, y = self.grid.cell(endpoint)
            if 0 <= y < hits.shape[0] and 0 <= x < hits.shape[1]:
                hits[y, x] = True
        # Select before range filtering so a close return blocks clearing in
        # the blind zone, rather than exposing a more distant return.
        angles = ((np.arctan2(delta[:, 1], delta[:, 0]) + np.pi) / (2 * np.pi) * self.bins).astype(int) % self.bins
        order = np.argsort(ranges)
        _, first = np.unique(angles[order], return_index=True)
        for index in order[first]:
            distance = min(ranges[index], self.max_range)
            if distance <= self.min_range:
                continue
            count = max(2, ceil((distance - self.min_range) / (self.grid.resolution / 3)))
            # Stop before the actual return, including unclassified returns.
            ray = sensor + np.linspace(self.min_range, distance, count, endpoint=False)[:, None] * delta[index] / ranges[index]
            ray -= self.grid.origin[:2]
            c, s = cos(self.grid.origin[2]), sin(self.grid.origin[2])
            cells = np.floor(ray @ np.array([[c, -s], [s, c]]) / self.grid.resolution).astype(int)
            valid = ((cells[:, 0] >= 0) & (cells[:, 0] < clear.shape[1])
                     & (cells[:, 1] >= 0) & (cells[:, 1] < clear.shape[0]))
            cells = cells[valid]
            blocked = np.flatnonzero(hits[cells[:, 1], cells[:, 0]])
            if len(blocked):
                cells = cells[:blocked[0]]
            clear[cells[:, 1], cells[:, 0]] = True
        before = self.grid.blocked.copy()
        self.evidence += hits * 2 - (clear & ~hits)
        np.clip(self.evidence, -6, 6, out=self.evidence)
        self.grid.blocked[self.evidence >= 2] = True
        self.grid.blocked[self.evidence <= -2] = False
        return not np.array_equal(before, self.grid.blocked)

    def changes(self):
        return np.where(self.grid.blocked == self.baseline, -1,
                        np.where(self.grid.blocked, 100, 0)).astype(np.int8)
