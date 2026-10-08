"""Conservative orientation-indexed footprint collision acceleration.

The lookup proves that a complete rectangular footprint is free for every
origin position in one occupancy cell and every yaw in one yaw bin.  Entries
which cannot be proved free remain uncertain and use the established exact
filled-footprint checker.  This makes quantisation incapable of turning an
authoritative collision into a lookup-safe result.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .collision import OccupancyGridCollisionChecker
from .geometry import PlannerGeometry
from .state import PlannerState, trailer_rear_axle_position


class ConfigurationClassification(IntEnum):
    """Conservative lookup result; collision is reserved for future proofs."""

    UNCERTAIN = 0
    DEFINITELY_SAFE = 1
    DEFINITELY_COLLIDING = 2


@dataclass(frozen=True)
class ConfigurationLookupStatistics:
    preprocessing_seconds: float
    memory_bytes: int
    queries: int
    definitely_safe: int
    definitely_colliding: int
    uncertain: int
    exact_fallbacks: int


class OrientationIndexedFootprintLookup:
    """Precomputed conservative free-space proofs for one rectangle."""

    def __init__(
        self,
        checker: OccupancyGridCollisionChecker,
        *,
        front: float,
        rear: float,
        width: float,
        yaw_resolution: float = math.radians(5.0),
    ) -> None:
        if not all(math.isfinite(value) and value > 0.0 for value in (
            front, rear, width, yaw_resolution
        )):
            raise ValueError("footprint dimensions and yaw_resolution must be positive")
        if yaw_resolution > math.pi:
            raise ValueError("yaw_resolution must not exceed pi")
        self.grid = checker.grid
        self.front = float(front)
        self.rear = float(rear)
        self.width = float(width)
        self.yaw_bin_count = max(2, math.ceil(2.0 * math.pi / yaw_resolution))
        self.yaw_bin_width = 2.0 * math.pi / self.yaw_bin_count
        started = time.perf_counter()
        self._safe = self._build_safe_table(checker)
        self.preprocessing_seconds = time.perf_counter() - started

    @property
    def memory_bytes(self) -> int:
        return int(self._safe.nbytes)

    def classify(self, origin_x: float, origin_y: float, yaw: float) -> ConfigurationClassification:
        map_dx = origin_x - self.grid.origin_x
        map_dy = origin_y - self.grid.origin_y
        cosine = math.cos(self.grid.origin_yaw)
        sine = math.sin(self.grid.origin_yaw)
        map_x = cosine * map_dx + sine * map_dy
        map_y = -sine * map_dx + cosine * map_dy
        column = math.floor(map_x / self.grid.resolution)
        row = math.floor(map_y / self.grid.resolution)
        if not (0 <= column < self.grid.width and 0 <= row < self.grid.height):
            return ConfigurationClassification.UNCERTAIN
        relative_yaw = (yaw - self.grid.origin_yaw + math.pi) % (2.0 * math.pi)
        yaw_bin = min(self.yaw_bin_count - 1, int(relative_yaw / self.yaw_bin_width))
        if bool(self._safe[yaw_bin, row, column]):
            return ConfigurationClassification.DEFINITELY_SAFE
        return ConfigurationClassification.UNCERTAIN

    def _build_safe_table(self, checker: OccupancyGridCollisionChecker) -> np.ndarray:
        clearance = checker._occupancy_clearance_array()  # shared immutable EDT
        resolution = self.grid.resolution
        rows, columns = np.indices((self.grid.height, self.grid.width))
        origin_x = (columns + 0.5) * resolution
        origin_y = (rows + 0.5) * resolution
        table = np.ones(
            (self.yaw_bin_count, self.grid.height, self.grid.width), dtype=bool
        )

        length = self.front + self.rear
        slab_count = max(1, math.ceil(length / 1.0))
        slab_length = length / slab_count
        local_centres = tuple(
            -self.rear + (index + 0.5) * slab_length
            for index in range(slab_count)
        )
        slab_radius = math.hypot(0.5 * slab_length, 0.5 * self.width)
        position_allowance = resolution / math.sqrt(2.0)
        occupied_cell_allowance = resolution / math.sqrt(2.0) + 1.0e-12
        half_bin = 0.5 * self.yaw_bin_width

        for yaw_bin in range(self.yaw_bin_count):
            yaw = -math.pi + (yaw_bin + 0.5) * self.yaw_bin_width
            cosine, sine = math.cos(yaw), math.sin(yaw)
            safe = table[yaw_bin]
            for local_x in local_centres:
                query_x = origin_x + local_x * cosine
                query_y = origin_y + local_x * sine
                query_column = np.floor(query_x / resolution).astype(np.int64)
                query_row = np.floor(query_y / resolution).astype(np.int64)
                in_bounds = (
                    (query_column >= 0)
                    & (query_column < self.grid.width)
                    & (query_row >= 0)
                    & (query_row < self.grid.height)
                )
                safe &= in_bounds
                if not np.any(safe):
                    break
                clipped_column = np.clip(query_column, 0, self.grid.width - 1)
                clipped_row = np.clip(query_row, 0, self.grid.height - 1)
                cell_x = (query_column + 0.5) * resolution
                cell_y = (query_row + 0.5) * resolution
                yaw_allowance = 2.0 * abs(local_x) * math.sin(0.5 * half_bin)
                threshold = (
                    slab_radius
                    + position_allowance
                    + yaw_allowance
                    + np.hypot(query_x - cell_x, query_y - cell_y)
                    + occupied_cell_allowance
                )
                safe &= clearance[clipped_row, clipped_column] > threshold
        return table


class OrientationIndexedCollisionChecker:
    """Truck/trailer lookup front-end with authoritative uncertain fallback."""

    def __init__(
        self,
        authoritative: OccupancyGridCollisionChecker,
        geometry: PlannerGeometry,
        *,
        yaw_resolution: float = math.radians(5.0),
    ) -> None:
        self.authoritative = authoritative
        self.geometry = geometry
        margin = geometry.collision_margin
        self.truck = OrientationIndexedFootprintLookup(
            authoritative,
            front=geometry.truck_wheelbase + geometry.truck_front_overhang + margin,
            rear=geometry.truck_rear_overhang + margin,
            width=geometry.truck_width + 2.0 * margin,
            yaw_resolution=yaw_resolution,
        )
        self.trailer = OrientationIndexedFootprintLookup(
            authoritative,
            front=geometry.trailer_wheelbase + geometry.trailer_front_overhang + margin,
            rear=geometry.trailer_rear_overhang + margin,
            width=geometry.trailer_width + 2.0 * margin,
            yaw_resolution=yaw_resolution,
        )
        self.reset_collision_statistics()

    def reset_collision_statistics(self) -> None:
        self._queries = 0
        self._safe = 0
        self._colliding = 0
        self._uncertain = 0
        self._fallbacks = 0

    def collision_statistics(self) -> ConfigurationLookupStatistics:
        return ConfigurationLookupStatistics(
            preprocessing_seconds=(
                self.truck.preprocessing_seconds + self.trailer.preprocessing_seconds
            ),
            memory_bytes=self.truck.memory_bytes + self.trailer.memory_bytes,
            queries=self._queries,
            definitely_safe=self._safe,
            definitely_colliding=self._colliding,
            uncertain=self._uncertain,
            exact_fallbacks=self._fallbacks,
        )

    def _collides(self, lookup, x, y, yaw, front, rear, width) -> bool:
        self._queries += 1
        classification = lookup.classify(x, y, yaw)
        if classification == ConfigurationClassification.DEFINITELY_SAFE:
            self._safe += 1
            return False
        if classification == ConfigurationClassification.DEFINITELY_COLLIDING:
            self._colliding += 1
            return True
        self._uncertain += 1
        self._fallbacks += 1
        return self.authoritative.footprint_collides(x, y, yaw, front, rear, width)

    def state_invalid_reason(self, state: PlannerState, geometry: PlannerGeometry | None = None) -> str | None:
        if geometry is not None and geometry != self.geometry:
            raise ValueError("lookup was precomputed for a different PlannerGeometry")
        if abs(state.gamma) > self.authoritative.config.max_abs_gamma:
            return "absolute gamma exceeds the configured limit"
        g = self.geometry
        margin = g.collision_margin
        truck_front = g.truck_wheelbase + g.truck_front_overhang + margin
        truck_rear = g.truck_rear_overhang + margin
        truck_width = g.truck_width + 2.0 * margin
        if self._collides(
            self.truck, state.x1, state.y1, state.psi1,
            truck_front, truck_rear, truck_width,
        ):
            return "truck footprint collides with occupied or out-of-bounds map cells"
        x2, y2 = trailer_rear_axle_position(state, g)
        trailer_front = g.trailer_wheelbase + g.trailer_front_overhang + margin
        trailer_rear = g.trailer_rear_overhang + margin
        trailer_width = g.trailer_width + 2.0 * margin
        if self._collides(
            self.trailer, x2, y2, state.psi2,
            trailer_front, trailer_rear, trailer_width,
        ):
            return "trailer footprint collides with occupied or out-of-bounds map cells"
        return None

    def is_state_collision_free(self, state: PlannerState, geometry: PlannerGeometry | None = None) -> bool:
        return self.state_invalid_reason(state, geometry) is None
