"""Dataset-side input features for V4 imitation learning.

This module is deliberately independent of search and collision decisions.  It
samples the existing occupancy grid categorically at its native resolution and
does not change planner map or collision semantics.

The local frame is centred at the trailer rear axle.  ``+x`` points along the
trailer body heading ``psi2`` and ``+y`` points to its left.  Positions and
distances are metres; headings, articulation, and steering are radians wrapped
to ``[-pi, pi)`` where applicable; directions are signed integers ``+1``
(forward) and ``-1`` (reverse).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from ..common import OccupancyGridCollisionChecker, PlannerState
from ..common.angles import wrap_to_pi
from ..common.parking_goal import ParkingGoalRegion
from ..common.state import trailer_rear_axle_position


@dataclass(frozen=True)
class V4LocalMapFeatureSpec:
    """Fixed physical extent for one native-resolution local map crop."""

    longitudinal_half_extent_m: float = 20.0
    lateral_half_extent_m: float = 20.0

    def __post_init__(self) -> None:
        values = (
            self.longitudinal_half_extent_m,
            self.lateral_half_extent_m,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError("local map half extents must be finite and positive")


@dataclass(frozen=True)
class V4LocalMapFeatures:
    """Categorical occupancy channels in the trailer-centred local frame."""

    hard_occupancy: tuple[tuple[bool, ...], ...]
    known: tuple[tuple[bool, ...], ...]
    out_of_map: tuple[tuple[bool, ...], ...]
    metadata: dict


@dataclass(frozen=True)
class V4LearningFeatures:
    """One model-input observation at an actual V4 decision boundary."""

    full_articulated_state: dict
    scalar_features: dict
    parking_region: dict
    local_map: V4LocalMapFeatures
    conventions: dict


def _dimension(half_extent: float, resolution: float) -> int:
    cells = 2.0 * half_extent / resolution
    rounded = round(cells)
    if not math.isclose(cells, rounded, rel_tol=0.0, abs_tol=1.0e-9):
        raise ValueError("local map extent must be an integer multiple of map resolution")
    return int(rounded)


def _vector_to_trailer_frame(
    dx: float, dy: float, trailer_yaw: float
) -> tuple[float, float]:
    cosine = math.cos(trailer_yaw)
    sine = math.sin(trailer_yaw)
    return cosine * dx + sine * dy, -sine * dx + cosine * dy


def _point_to_trailer_frame(
    point: tuple[float, float], origin: tuple[float, float], trailer_yaw: float
) -> tuple[float, float]:
    return _vector_to_trailer_frame(
        point[0] - origin[0], point[1] - origin[1], trailer_yaw
    )


def extract_local_map_features(
    state: PlannerState,
    goal: ParkingGoalRegion,
    collision_checker: OccupancyGridCollisionChecker,
    *,
    map_id: str,
    map_sha256: str | None = None,
    spec: V4LocalMapFeatureSpec | None = None,
) -> V4LocalMapFeatures:
    """Sample hard occupancy and observability masks without rescaling the map."""

    if not isinstance(state, PlannerState):
        raise TypeError("state must be PlannerState")
    if not isinstance(goal, ParkingGoalRegion):
        raise TypeError("goal must be ParkingGoalRegion")
    if not isinstance(collision_checker, OccupancyGridCollisionChecker):
        raise TypeError("collision_checker must be OccupancyGridCollisionChecker")
    if not map_id.strip():
        raise ValueError("map_id must be non-empty")
    crop = spec or V4LocalMapFeatureSpec()
    grid = collision_checker.grid
    width = _dimension(crop.longitudinal_half_extent_m, grid.resolution)
    height = _dimension(crop.lateral_half_extent_m, grid.resolution)
    origin = trailer_rear_axle_position(state, goal.geometry)
    cosine = math.cos(state.psi2)
    sine = math.sin(state.psi2)
    threshold = collision_checker.config.obstacle_threshold

    hard_rows: list[tuple[bool, ...]] = []
    known_rows: list[tuple[bool, ...]] = []
    out_rows: list[tuple[bool, ...]] = []
    map_cosine = math.cos(grid.origin_yaw)
    map_sine = math.sin(grid.origin_yaw)
    for row in range(height):
        local_y = -crop.lateral_half_extent_m + (row + 0.5) * grid.resolution
        hard_row: list[bool] = []
        known_row: list[bool] = []
        out_row: list[bool] = []
        for column in range(width):
            local_x = (
                -crop.longitudinal_half_extent_m
                + (column + 0.5) * grid.resolution
            )
            world_x = origin[0] + cosine * local_x - sine * local_y
            world_y = origin[1] + sine * local_x + cosine * local_y
            map_dx = world_x - grid.origin_x
            map_dy = world_y - grid.origin_y
            grid_x = math.floor(
                (map_cosine * map_dx + map_sine * map_dy) / grid.resolution
            )
            grid_y = math.floor(
                (-map_sine * map_dx + map_cosine * map_dy) / grid.resolution
            )
            outside = not (
                0 <= grid_x < grid.width and 0 <= grid_y < grid.height
            )
            if outside:
                value = -1
                cell_known = False
                hard = True
            else:
                value = grid.data[grid_y * grid.width + grid_x]
                cell_known = value >= 0
                hard = value < 0 or value >= threshold
            hard_row.append(hard)
            known_row.append(cell_known)
            out_row.append(outside)
        hard_rows.append(tuple(hard_row))
        known_rows.append(tuple(known_row))
        out_rows.append(tuple(out_row))

    return V4LocalMapFeatures(
        hard_occupancy=tuple(hard_rows),
        known=tuple(known_rows),
        out_of_map=tuple(out_rows),
        metadata={
            "map_id": map_id,
            "map_sha256": map_sha256,
            "source_grid": {
                "width_cells": grid.width,
                "height_cells": grid.height,
                "resolution_m_per_cell": grid.resolution,
                "origin_x_m": grid.origin_x,
                "origin_y_m": grid.origin_y,
                "origin_yaw_rad": grid.origin_yaw,
            },
            "crop": {
                "width_cells": width,
                "height_cells": height,
                "longitudinal_half_extent_m": crop.longitudinal_half_extent_m,
                "lateral_half_extent_m": crop.lateral_half_extent_m,
                "resolution_m_per_cell": grid.resolution,
                "row_axis": "local_y_increasing_from_minus_left_to_plus_left",
                "column_axis": "local_x_increasing_from_rear_to_forward",
                "sample_location": "cell_centres",
                "sampling": "categorical_nearest_source_cell_no_rescaling",
            },
            "hard_occupancy_semantics": (
                "out_of_map_or_unknown_or_value_at_least_obstacle_threshold"
            ),
            "obstacle_threshold": threshold,
            "mask_semantics": {
                "known": "in_source_map_and_occupancy_value_nonnegative",
                "out_of_map": "sample_centre_outside_source_grid",
                "unknown_in_map": "not_known_and_not_out_of_map",
            },
        },
    )


def extract_v4_learning_features(
    state: PlannerState,
    *,
    steering: float,
    direction: int,
    distance_since_switch: float,
    goal: ParkingGoalRegion,
    collision_checker: OccupancyGridCollisionChecker,
    map_id: str,
    map_sha256: str | None = None,
    map_spec: V4LocalMapFeatureSpec | None = None,
) -> V4LearningFeatures:
    """Build state, goal, parking-region, and local-map input features."""

    if direction not in (-1, 1):
        raise ValueError("direction must be +1 or -1")
    values = (steering, distance_since_switch)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("steering and distance_since_switch must be finite")
    if distance_since_switch < 0.0:
        raise ValueError("distance_since_switch must be nonnegative")
    if goal.geometry != collision_checker_geometry(goal):
        raise ValueError("goal geometry is invalid")

    geometry = goal.geometry
    x2, y2 = trailer_rear_axle_position(state, geometry)
    goal_x2, goal_y2 = trailer_rear_axle_position(goal.nominal_state, geometry)
    goal_x, goal_y = _vector_to_trailer_frame(
        goal_x2 - x2, goal_y2 - y2, state.psi2
    )
    envelope = tuple(
        _point_to_trailer_frame(point, (x2, y2), state.psi2)
        for point in goal.envelope_polygon
    )
    full_state = {
        **asdict(state),
        "x2": x2,
        "y2": y2,
        "gamma": state.gamma,
    }
    scalar_features = {
        "signed_articulation_rad": state.gamma,
        "steering_rad": float(steering),
        "current_direction": int(direction),
        "distance_since_last_direction_switch_m": float(distance_since_switch),
        "goal_relative_x_m": goal_x,
        "goal_relative_y_m": goal_y,
        "goal_relative_trailer_heading_rad": wrap_to_pi(
            goal.nominal_state.psi2 - state.psi2
        ),
        "required_arrival_direction": goal.requested_arrival_direction,
    }
    parking = goal.to_dict()
    parking["envelope_polygon_in_current_trailer_frame_m"] = [
        list(point) for point in envelope
    ]
    local_map = extract_local_map_features(
        state,
        goal,
        collision_checker,
        map_id=map_id,
        map_sha256=map_sha256,
        spec=map_spec,
    )
    return V4LearningFeatures(
        full_articulated_state=full_state,
        scalar_features=scalar_features,
        parking_region=parking,
        local_map=local_map,
        conventions={
            "planning_point": "trailer_rear_axle",
            "local_frame_origin": "current_trailer_rear_axle",
            "local_x_axis": "forward_along_current_trailer_heading_psi2",
            "local_y_axis": "left_of_current_trailer_heading_psi2",
            "linear_units": "metres",
            "angular_units": "radians",
            "angle_interval": "[-pi, pi)",
            "signed_articulation": "wrap_to_pi(psi1-psi2)",
            "direction_values": {"forward": 1, "reverse": -1},
            "goal_heading_error": "wrap_to_pi(goal_psi2-current_psi2)",
        },
    )


def collision_checker_geometry(goal: ParkingGoalRegion):
    """Return goal geometry; retained as an explicit dataset contract seam."""

    return goal.geometry


__all__ = [
    "V4LearningFeatures",
    "V4LocalMapFeatureSpec",
    "V4LocalMapFeatures",
    "extract_local_map_features",
    "extract_v4_learning_features",
]
