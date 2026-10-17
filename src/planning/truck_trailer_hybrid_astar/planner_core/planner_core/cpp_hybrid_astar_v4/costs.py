"""Soft traversal cost layers for the V4 native search (no map changes).

The map already declares its parking spots. Unoccupied spots other than the
target are drivable, but a truck-trailer should use them only for its final
manoeuvre, so the native search pays an extra cost per metre there. Occupied
spots are obstacles in the occupancy grid already. Final manoeuvres are
solved by the V4 connectors, which do not pay this cost.
"""

from __future__ import annotations

import math

import numpy as np


def polygon_cell_mask(grid, polygon) -> np.ndarray:
    """Boolean (height, width) mask of cells whose centres lie in a convex polygon."""

    points = np.asarray(polygon, dtype=float)
    mask = np.zeros((grid.height, grid.width), dtype=bool)
    cosine, sine = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
    dx, dy = points[:, 0] - grid.origin_x, points[:, 1] - grid.origin_y
    local_x = (cosine * dx + sine * dy) / grid.resolution
    local_y = (-sine * dx + cosine * dy) / grid.resolution
    x0 = max(0, int(math.floor(local_x.min())))
    x1 = min(grid.width - 1, int(math.ceil(local_x.max())))
    y0 = max(0, int(math.floor(local_y.min())))
    y1 = min(grid.height - 1, int(math.ceil(local_y.max())))
    if x0 > x1 or y0 > y1:
        return mask
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    inside = np.ones(xs.shape, dtype=bool)
    sign = None
    count = len(local_x)
    for index in range(count):
        ax, ay = local_x[index], local_y[index]
        bx, by = local_x[(index + 1) % count], local_y[(index + 1) % count]
        cross = (bx - ax) * (ys - ay) - (by - ay) * (xs - ax)
        if sign is None:
            area = sum(
                local_x[i] * local_y[(i + 1) % count] - local_x[(i + 1) % count] * local_y[i]
                for i in range(count)
            )
            sign = 1.0 if area >= 0.0 else -1.0
        inside &= sign * cross >= 0.0
    mask[y0:y1 + 1, x0:x1 + 1] = inside
    return mask


def parking_spot_traversal_cost(
    grid, spot_polygons, cost_per_metre: float, *, minimum_lane_width_m: float = 0.0,
    exclude_polygons=(),
) -> np.ndarray:
    """Flat float32 cost grid (costmap order) with ``cost_per_metre`` in the spots.

    Gaps between costed spots narrower than ``minimum_lane_width_m`` (e.g. the
    painted lines between adjacent bays) are costed too: a vehicle cannot
    drive along them, so they must not appear as free lanes through a block
    of spots. Outer spot edges and wider gaps are unchanged (morphological
    closing). Cells of ``exclude_polygons`` are never costed.
    """

    mask = np.zeros((grid.height, grid.width), dtype=bool)
    for polygon in spot_polygons:
        mask |= polygon_cell_mask(grid, polygon)
    if minimum_lane_width_m > 0.0 and mask.any():
        from scipy.ndimage import binary_closing

        radius = int(math.ceil(0.5 * minimum_lane_width_m / grid.resolution))
        offsets = np.arange(-radius, radius + 1)
        disk = offsets[:, None] ** 2 + offsets[None, :] ** 2 <= radius * radius
        # Pad so the closing does not erode spots near the grid border.
        padded = np.pad(mask, radius)
        mask = binary_closing(padded, structure=disk)[radius:-radius, radius:-radius]
    for polygon in exclude_polygons:
        mask &= ~polygon_cell_mask(grid, polygon)
    cost = np.zeros((grid.height, grid.width), dtype=np.float32)
    cost[mask] = float(cost_per_metre)
    return cost.ravel()


def yard_spot_traversal_cost(
    yard, grid, target_spot: str | None, cost_per_metre: float, *, minimum_lane_width_m: float = 0.0,
) -> np.ndarray:
    """Cost grid for a distribution-yard model: every unoccupied spot except
    the target (occupied spots are already obstacles in the grid)."""

    polygons = [
        spot.polygon
        for spot_id, spot in yard.spots.items()
        if spot_id != target_spot and spot_id not in yard.occupied_spots
    ]
    excluded = [yard.spots[target_spot].polygon] if target_spot in yard.spots else []
    return parking_spot_traversal_cost(
        grid, polygons, cost_per_metre, minimum_lane_width_m=minimum_lane_width_m,
        exclude_polygons=excluded,
    )


def v4_yard_traversal_cost(yard, request, target_spot: str | None, config) -> np.ndarray:
    """The V4 empty-spot cost for a yard request: the configured cost per
    metre, with inter-bay gaps narrower than the rig closed."""

    geometry = request.geometry
    return yard_spot_traversal_cost(
        yard, request.collision_checker.grid, target_spot,
        config.entry_gate.empty_spot_cost_per_metre,
        minimum_lane_width_m=max(geometry.truck_width, geometry.trailer_width),
    )


__all__ = [
    "parking_spot_traversal_cost", "polygon_cell_mask", "v4_yard_traversal_cost",
    "yard_spot_traversal_cost",
]
