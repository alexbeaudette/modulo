"""LiDAR points that are neither the floor nor the rig itself. numpy only.

Coordinates are ``base_link``: truck rear-axle centre on the ground, x forward,
y left. The hitch angle follows ``TrailerState``: ``yaw_truck - yaw_trailer``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np


@dataclass(frozen=True)
class RigGeometry:
    """Body outlines in metres, as in v5_planner.param.yaml."""

    truck_wheelbase: float = 0.65
    truck_front_overhang: float = 0.30
    truck_rear_overhang: float = 0.15
    truck_width: float = 0.74
    hitch_offset: float = 0.28            # rear axle -> hitch, hitch behind
    trailer_wheelbase: float = 2.75       # hitch -> trailer rear axle
    trailer_front_overhang: float = 0.395  # trailer body ahead of the hitch
    trailer_rear_overhang: float = 0.51
    trailer_width: float = 0.62


@dataclass(frozen=True)
class ObstacleFilter:
    window_m: float = 5.0          # keep points within this of the rear axle, in x and y
    min_height_m: float = 0.08     # floor returns end below this
    max_height_m: float = 1.4      # nothing above the rig can be hit
    self_margin_m: float = 0.05    # removed around the truck and trailer bodies
    hitch_tolerance_deg: float = 6.0  # trailer removed at every angle this close to the measured one


def obstacle_points(points: np.ndarray, rig: RigGeometry, config: ObstacleFilter,
                    hitch_angle: float | None, *, ground_plane: tuple[float, float, float, float] | None = None,
                    self_return_boxes: tuple[tuple[float, float, float, float, float, float], ...] = ()) -> np.ndarray:
    """``points`` (N, 3) in base_link without the floor, the truck and, unless ``hitch_angle`` is None, the trailer."""

    window, margin = config.window_m, config.self_margin_m
    # A calibrated floor plane handles mounting-angle error that can make
    # distant floor returns appear above a fixed base_link z cutoff.
    height = points[:, 2] if ground_plane is None else points @ np.asarray(ground_plane[:3]) + ground_plane[3]
    keep = ((np.abs(points[:, 0]) <= window) & (np.abs(points[:, 1]) <= window)
            & (height >= config.min_height_m) & (height <= config.max_height_m))
    points = points[keep]
    for x0, x1, y0, y1, z0, z1 in self_return_boxes:
        fixed = ((x0 <= points[:, 0]) & (points[:, 0] <= x1)
                 & (y0 <= points[:, 1]) & (points[:, 1] <= y1)
                 & (z0 <= points[:, 2]) & (points[:, 2] <= z1))
        points = points[~fixed]
    front = rig.truck_wheelbase + rig.truck_front_overhang + margin
    rear = -(rig.truck_rear_overhang + margin)
    half = 0.5 * rig.truck_width + margin
    truck = (points[:, 0] <= front) & (points[:, 0] >= rear) & (np.abs(points[:, 1]) <= half)
    points = points[~truck]
    if hitch_angle is None:
        return points
    # The trailer at the measured hitch angle and at every angle within the
    # tolerance: the estimate lags in turns, and a trailer edge left in the
    # cloud would read as an obstacle beside the trailer.
    relative = points[:, :2] - np.array([-rig.hitch_offset, 0.0])
    front = rig.trailer_front_overhang + margin
    back = -(rig.trailer_wheelbase + rig.trailer_rear_overhang + margin)
    half = 0.5 * rig.trailer_width + margin
    trailer = np.zeros(len(points), dtype=bool)
    tolerance = radians(config.hitch_tolerance_deg)
    for offset in np.linspace(-tolerance, tolerance, 7):
        heading = -(hitch_angle + offset)       # trailer yaw in base_link
        along = relative[:, 0] * cos(heading) + relative[:, 1] * sin(heading)
        across = -relative[:, 0] * sin(heading) + relative[:, 1] * cos(heading)
        trailer |= (along <= front) & (along >= back) & (np.abs(across) <= half)
    return points[~trailer]
