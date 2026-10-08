"""Report-style 16-point footprint clearance sampling."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from planner_core.common.collision import articulated_footprint_corners


def _corners_and_midpoints(corners):
    points = list(corners)
    points.extend(
        (
            0.5 * (corners[index][0] + corners[(index + 1) % 4][0]),
            0.5 * (corners[index][1] + corners[(index + 1) % 4][1]),
        )
        for index in range(4)
    )
    return points


def sampled_body_clearances(state, geometry, collision_checker):
    """Return four corners plus four edge midpoints for each body."""

    footprint = articulated_footprint_corners(state, geometry)
    points = _corners_and_midpoints(footprint.truck)
    points += _corners_and_midpoints(footprint.trailer)
    grid = collision_checker.grid
    field = getattr(collision_checker, "_v2_signed_clearance_array", None)
    if field is None:
        occupied = collision_checker.occupied_array
        field = distance_transform_edt(
            ~occupied, sampling=grid.resolution
        ) - distance_transform_edt(occupied, sampling=grid.resolution)
        collision_checker._v2_signed_clearance_array = np.asarray(field, dtype=float)
    cosine, sine = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
    output = []
    for world_x, world_y in points:
        dx, dy = world_x-grid.origin_x, world_y-grid.origin_y
        gx = (cosine*dx + sine*dy)/grid.resolution - 0.5
        gy = (-sine*dx + cosine*dy)/grid.resolution - 0.5
        if gx < 0.0 or gy < 0.0 or gx > grid.width-1 or gy > grid.height-1:
            output.append(-10.0)
            continue
        x0, y0 = int(math.floor(gx)), int(math.floor(gy))
        x1, y1 = min(x0+1, grid.width-1), min(y0+1, grid.height-1)
        tx, ty = gx-x0, gy-y0
        value = (
            (1.0-tx)*(1.0-ty)*field[y0, x0]
            + tx*(1.0-ty)*field[y0, x1]
            + (1.0-tx)*ty*field[y1, x0]
            + tx*ty*field[y1, x1]
        )
        output.append(float(value))
    return np.asarray(output, dtype=float)


__all__ = ["sampled_body_clearances"]
