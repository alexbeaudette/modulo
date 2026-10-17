"""Occupancy-grid data and coordinate conversion."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GridMap:
    """ROS-independent occupancy grid."""

    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    origin_yaw: float
    data: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("occupancy grid dimensions must be positive")
        if self.resolution <= 0.0:
            raise ValueError("occupancy grid resolution must be positive")
        if len(self.data) != self.width * self.height:
            raise ValueError("occupancy grid data length does not match its dimensions")


def world_to_grid(grid: GridMap, x: float, y: float) -> tuple[int, int] | None:
    """Convert a world point into a cell, including a rotated map origin."""

    dx = x - grid.origin_x
    dy = y - grid.origin_y
    cosine = math.cos(grid.origin_yaw)
    sine = math.sin(grid.origin_yaw)
    local_x = cosine * dx + sine * dy
    local_y = -sine * dx + cosine * dy
    grid_x = math.floor(local_x / grid.resolution)
    grid_y = math.floor(local_y / grid.resolution)
    if 0 <= grid_x < grid.width and 0 <= grid_y < grid.height:
        return grid_x, grid_y
    return None
