"""Obstacle-aware grid cost-to-go for articulated state-space search."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from ..common import GridMap
from ..common.occupancy import world_to_grid


@dataclass(frozen=True)
class ObstacleCostField:
    """Eight-connected Dijkstra distance from every free cell to one goal."""

    grid: GridMap
    costs: np.ndarray

    @classmethod
    def build(
        cls,
        grid: GridMap,
        occupied: np.ndarray,
        goal_x: float,
        goal_y: float,
    ) -> "ObstacleCostField":
        if occupied.shape != (grid.height, grid.width):
            raise ValueError("occupied array shape does not match grid")
        goal_cell = world_to_grid(grid, goal_x, goal_y)
        if goal_cell is None:
            raise ValueError("goal tractor rear axle is outside the occupancy grid")
        goal_column, goal_row = goal_cell
        if bool(occupied[goal_row, goal_column]):
            raise ValueError("goal tractor rear axle lies in an occupied cell")

        costs = np.full((grid.height, grid.width), math.inf, dtype=float)
        costs[goal_row, goal_column] = 0.0
        queue = [(0.0, goal_row, goal_column)]
        straight = grid.resolution
        diagonal = math.sqrt(2.0) * straight
        neighbours = (
            (-1, -1, diagonal),
            (-1, 0, straight),
            (-1, 1, diagonal),
            (0, -1, straight),
            (0, 1, straight),
            (1, -1, diagonal),
            (1, 0, straight),
            (1, 1, diagonal),
        )
        while queue:
            cost, row, column = heapq.heappop(queue)
            if cost > costs[row, column] + 1.0e-12:
                continue
            for row_step, column_step, increment in neighbours:
                next_row = row + row_step
                next_column = column + column_step
                if not (
                    0 <= next_row < grid.height
                    and 0 <= next_column < grid.width
                ):
                    continue
                if bool(occupied[next_row, next_column]):
                    continue
                candidate = cost + increment
                if candidate + 1.0e-12 < costs[next_row, next_column]:
                    costs[next_row, next_column] = candidate
                    heapq.heappush(queue, (candidate, next_row, next_column))
        costs.setflags(write=False)
        return cls(grid, costs)

    def query(self, x: float, y: float) -> float:
        cell = world_to_grid(self.grid, x, y)
        if cell is None:
            return math.inf
        column, row = cell
        return float(self.costs[row, column])


__all__ = ["ObstacleCostField"]
