"""Optional rasterized parking-bay preference costs for V4.

The layer is deliberately independent of ROS and physical occupancy.  It
samples the same collision-margin-inflated truck and trailer rectangles at
the states already produced by physical edge rollout; it never changes hard
validity.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..common import GridMap, PlannerGeometry, PlannerState


@dataclass(frozen=True)
class SemanticParkingBay:
    bay_id: str
    family: str
    center: tuple[float, float]
    polygon: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class SemanticParkingPolicy:
    enabled: bool = False
    normal_bay_cost_per_metre: float = 2.0
    neighbour_boundary_cost_per_metre: float = 0.5
    neighbour_strip_width: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be bool")
        values = (
            self.normal_bay_cost_per_metre,
            self.neighbour_boundary_cost_per_metre,
            self.neighbour_strip_width,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError("semantic parking policy values must be positive")
        if self.neighbour_boundary_cost_per_metre > self.normal_bay_cost_per_metre:
            raise ValueError("neighbour boundary cost must not exceed normal bay cost")


@dataclass(frozen=True)
class SemanticTrajectoryExposure:
    weighted_cost: float = 0.0
    overlap_weighted_exposure_m: float = 0.0
    non_target_overlap_distance_m: float = 0.0
    neighbouring_strip_exposure_m: float = 0.0


@dataclass(frozen=True)
class SemanticCostStatistics:
    trajectory_evaluations: int
    state_evaluations: int
    elapsed_seconds: float
    cache_hits: int = 0
    cache_misses: int = 0
    zero_cost_early_outs: int = 0
    cache_entries: int = 0
    cache_capacity: int = 0

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total else 0.0

    @property
    def zero_cost_early_out_rate(self) -> float:
        return (
            self.zero_cost_early_outs / self.state_evaluations
            if self.state_evaluations
            else 0.0
        )


class SemanticParkingCostMap:
    """Precomputed semantic raster with full-body exposure integration."""

    def __init__(
        self,
        grid: GridMap,
        geometry: PlannerGeometry,
        bays: Sequence[SemanticParkingBay],
        *,
        target_bay_id: str,
        occupied_bay_ids: Sequence[str] = (),
        policy: SemanticParkingPolicy | None = None,
        state_cache_capacity: int = 32_768,
    ) -> None:
        self.grid = grid
        self.geometry = geometry
        self.policy = policy or SemanticParkingPolicy()
        self.target_bay_id = str(target_bay_id)
        self.occupied_bay_ids = frozenset(map(str, occupied_bay_ids))
        self.bays = tuple(bays)
        if not isinstance(state_cache_capacity, int) or state_cache_capacity < 0:
            raise ValueError("state_cache_capacity must be a nonnegative integer")
        self.state_cache_capacity = state_cache_capacity
        by_id = {bay.bay_id: bay for bay in self.bays}
        if len(by_id) != len(self.bays):
            raise ValueError("semantic bay IDs must be unique")
        if self.target_bay_id not in by_id:
            raise ValueError("target bay is absent from semantic bay geometry")
        if self.target_bay_id in self.occupied_bay_ids:
            raise ValueError("target bay is occupied")
        self.geometric_neighbour_bay_ids = self._derive_neighbours(
            by_id[self.target_bay_id]
        )
        self.neighbour_bay_ids = tuple(
            bay_id
            for bay_id in self.geometric_neighbour_bay_ids
            if bay_id not in self.occupied_bay_ids
        )
        self.cost_array, self.non_target_mask, self.neighbour_strip_mask = self._rasterize(
            by_id[self.target_bay_id]
        )
        self._local_samples: dict[tuple[float, float, float], tuple[np.ndarray, np.ndarray]] = {}
        self._map_cosine = math.cos(self.grid.origin_yaw)
        self._map_sine = math.sin(self.grid.origin_yaw)
        self._raster_channels = tuple(
            array.ravel()
            for array in (
                self.cost_array,
                self.non_target_mask,
                self.neighbour_strip_mask,
            )
        )
        support = self.non_target_mask.astype(np.int64)
        self._support_integral = np.pad(
            support.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0))
        )
        margin = geometry.collision_margin
        self._body_shapes = (
            (
                geometry.truck_wheelbase + geometry.truck_front_overhang + margin,
                geometry.truck_rear_overhang + margin,
                geometry.truck_width + 2.0 * margin,
            ),
            (
                geometry.trailer_wheelbase + geometry.trailer_front_overhang + margin,
                geometry.trailer_rear_overhang + margin,
                geometry.trailer_width + 2.0 * margin,
            ),
        )
        self._body_samples = tuple(
            self._local_footprint_samples(*shape) for shape in self._body_shapes
        )
        self._state_cache: OrderedDict[
            tuple[float, float, float, float], tuple[float, float, float]
        ] = OrderedDict()
        self.reset_statistics()

    def reset_statistics(self, *, clear_cache: bool = False) -> None:
        if clear_cache:
            self._state_cache.clear()
        self._trajectory_evaluations = 0
        self._state_evaluations = 0
        self._elapsed_seconds = 0.0
        self._cache_hits = 0
        self._cache_misses = 0
        self._zero_cost_early_outs = 0

    def statistics(self) -> SemanticCostStatistics:
        return SemanticCostStatistics(
            self._trajectory_evaluations,
            self._state_evaluations,
            self._elapsed_seconds,
            self._cache_hits,
            self._cache_misses,
            self._zero_cost_early_outs,
            len(self._state_cache),
            self.state_cache_capacity,
        )

    def trajectory_exposure(
        self,
        states: Sequence[PlannerState],
        travel_increments: Sequence[float],
    ) -> SemanticTrajectoryExposure:
        states = tuple(states)
        increments = tuple(travel_increments)
        if len(states) != len(increments) + 1:
            raise ValueError("states must contain one more item than travel increments")
        if any(not math.isfinite(value) for value in increments):
            raise ValueError("travel increments must be finite")
        if not self.policy.enabled or not increments:
            return SemanticTrajectoryExposure()
        started = time.perf_counter()
        active = [
            (state, abs(increment))
            for state, increment in zip(states[1:], increments)
            if abs(increment) > 0.0
        ]
        exposures, hits, misses, early_outs = self._cached_states_exposure(
            tuple(state for state, _ in active)
        )
        weighted = overlap = overlap_distance = neighbour = 0.0
        for (_, distance), (rate, fraction, neighbour_fraction) in zip(
            active, exposures
        ):
            weighted += rate * distance
            overlap += fraction * distance
            neighbour += neighbour_fraction * distance
            if fraction > 0.0:
                overlap_distance += distance
        self._trajectory_evaluations += 1
        self._state_evaluations += len(active)
        self._cache_hits += hits
        self._cache_misses += misses
        self._zero_cost_early_outs += early_outs
        self._elapsed_seconds += time.perf_counter() - started
        return SemanticTrajectoryExposure(weighted, overlap, overlap_distance, neighbour)

    def state_exposure(self, state: PlannerState) -> tuple[float, float, float]:
        """Return max truck/trailer rate, bay fraction, and strip fraction."""

        return self._cached_states_exposure((state,))[0][0]

    @staticmethod
    def _state_key(state: PlannerState) -> tuple[float, float, float, float]:
        return state.x1, state.y1, state.psi1, state.psi2

    def _cached_states_exposure(self, states: Sequence[PlannerState]):
        results: list[tuple[float, float, float] | None] = [None] * len(states)
        missing_states = []
        missing_positions: dict[tuple[float, float, float, float], list[int]] = {}
        hits = 0
        for position, state in enumerate(states):
            key = self._state_key(state)
            cached = self._state_cache.get(key)
            if cached is not None:
                self._state_cache.move_to_end(key)
                results[position] = cached
                hits += 1
            elif key in missing_positions:
                missing_positions[key].append(position)
                hits += 1
            else:
                missing_positions[key] = [position]
                missing_states.append(state)
        evaluated, early_outs = self._states_exposure(tuple(missing_states))
        for state, value in zip(missing_states, evaluated):
            key = self._state_key(state)
            for position in missing_positions[key]:
                results[position] = value
            if self.state_cache_capacity:
                self._state_cache[key] = value
                self._state_cache.move_to_end(key)
                if len(self._state_cache) > self.state_cache_capacity:
                    self._state_cache.popitem(last=False)
        return results, hits, len(missing_states), early_outs

    def _states_exposure(
        self, states: Sequence[PlannerState]
    ) -> tuple[list[tuple[float, float, float]], int]:
        if not states:
            return [], 0
        x1 = np.asarray([state.x1 for state in states], dtype=float)
        y1 = np.asarray([state.y1 for state in states], dtype=float)
        psi1 = np.asarray([state.psi1 for state in states], dtype=float)
        psi2 = np.asarray([state.psi2 for state in states], dtype=float)
        cos1 = np.asarray([math.cos(value) for value in psi1])
        sin1 = np.asarray([math.sin(value) for value in psi1])
        cos2 = np.asarray([math.cos(value) for value in psi2])
        sin2 = np.asarray([math.sin(value) for value in psi2])
        x2 = x1 + self.geometry.hitch_offset * cos1
        x2 = x2 - self.geometry.trailer_wheelbase * cos2
        y2 = y1 + self.geometry.hitch_offset * sin1
        y2 = y2 - self.geometry.trailer_wheelbase * sin2

        truck_candidates = self._semantic_overlap_candidates(
            x1, y1, psi1, self._body_shapes[0]
        )
        trailer_candidates = self._semantic_overlap_candidates(
            x2, y2, psi2, self._body_shapes[1]
        )
        truck_values = self._body_exposures(
            x1, y1, cos1, sin1, self._body_samples[0], truck_candidates
        )
        trailer_values = self._body_exposures(
            x2, y2, cos2, sin2, self._body_samples[1], trailer_candidates
        )
        combined = np.maximum(truck_values, trailer_values)
        early_outs = int(np.count_nonzero(~truck_candidates & ~trailer_candidates))
        return [tuple(map(float, row)) for row in combined], early_outs

    def _semantic_overlap_candidates(self, origin_x, origin_y, yaw, shape):
        """Conservatively retain bodies whose map AABB contains semantic cells."""

        if not np.any(self.non_target_mask):
            return np.zeros(len(origin_x), dtype=bool)
        front, rear, width = shape
        dx = origin_x - self.grid.origin_x
        dy = origin_y - self.grid.origin_y
        map_x = self._map_cosine * dx + self._map_sine * dy
        map_y = -self._map_sine * dx + self._map_cosine * dy
        relative = yaw - self.grid.origin_yaw
        cosine = np.abs(np.asarray([math.cos(value) for value in relative]))
        sine = np.abs(np.asarray([math.sin(value) for value in relative]))
        longitudinal = max(front, rear)
        half_width = 0.5 * width
        # One raster cell of padding makes this proof deliberately conservative
        # at floor/index boundaries; false positives only cost time.
        padding = self.grid.resolution
        half_x = longitudinal * cosine + half_width * sine + padding
        half_y = longitudinal * sine + half_width * cosine + padding
        resolution = self.grid.resolution
        column0 = np.floor((map_x - half_x) / resolution).astype(np.int64)
        column1 = np.floor((map_x + half_x) / resolution).astype(np.int64)
        row0 = np.floor((map_y - half_y) / resolution).astype(np.int64)
        row1 = np.floor((map_y + half_y) / resolution).astype(np.int64)
        intersects = (
            (column1 >= 0)
            & (row1 >= 0)
            & (column0 < self.grid.width)
            & (row0 < self.grid.height)
        )
        column0 = np.clip(column0, 0, self.grid.width - 1)
        column1 = np.clip(column1, 0, self.grid.width - 1)
        row0 = np.clip(row0, 0, self.grid.height - 1)
        row1 = np.clip(row1, 0, self.grid.height - 1)
        integral = self._support_integral
        counts = (
            integral[row1 + 1, column1 + 1]
            - integral[row0, column1 + 1]
            - integral[row1 + 1, column0]
            + integral[row0, column0]
        )
        return intersects & (counts > 0)

    def _body_exposures(
        self, origin_x, origin_y, cosine, sine, samples, candidates
    ) -> np.ndarray:
        values = np.zeros((len(origin_x), 3), dtype=float)
        selected = np.flatnonzero(candidates)
        if len(selected) == 0:
            return values
        local_x, local_y = samples
        body_cosine = cosine[selected, None]
        body_sine = sine[selected, None]
        world_x = (
            origin_x[selected, None]
            + local_x[None, :] * body_cosine
            - local_y[None, :] * body_sine
        )
        world_y = (
            origin_y[selected, None]
            + local_x[None, :] * body_sine
            + local_y[None, :] * body_cosine
        )
        dx = world_x - self.grid.origin_x
        dy = world_y - self.grid.origin_y
        columns = np.floor(
            (self._map_cosine * dx + self._map_sine * dy) / self.grid.resolution
        ).astype(np.int64)
        rows = np.floor(
            (-self._map_sine * dx + self._map_cosine * dy) / self.grid.resolution
        ).astype(np.int64)
        inside = (
            (columns >= 0)
            & (columns < self.grid.width)
            & (rows >= 0)
            & (rows < self.grid.height)
        )
        safe_indices = np.clip(
            rows * self.grid.width + columns,
            0,
            self.grid.width * self.grid.height - 1,
        )
        denominators = np.count_nonzero(inside, axis=1)
        nonempty = denominators > 0
        for channel_index, raster in enumerate(self._raster_channels):
            sums = np.sum(raster[safe_indices] * inside, axis=1)
            body_values = np.zeros(len(selected), dtype=float)
            body_values[nonempty] = sums[nonempty] / denominators[nonempty]
            values[selected, channel_index] = body_values
        return values

    def _local_footprint_samples(self, front, rear, width):
        key = (front, rear, width)
        samples = self._local_samples.get(key)
        if samples is None:
            length = front + rear
            nx = max(1, math.ceil(length / self.grid.resolution))
            ny = max(1, math.ceil(width / self.grid.resolution))
            local_x = -rear + (np.arange(nx) + 0.5) * length / nx
            local_y = -0.5 * width + (np.arange(ny) + 0.5) * width / ny
            samples = tuple(
                array.ravel()
                for array in np.meshgrid(local_x, local_y, indexing="ij")
            )
            self._local_samples[key] = samples
        return samples

    def _derive_neighbours(self, target: SemanticParkingBay) -> tuple[str, ...]:
        same_family = [
            bay for bay in self.bays
            if bay.family == target.family and bay.bay_id != target.bay_id
        ]
        if not same_family:
            return ()
        across_x, across_y = self._target_across_axis(target)
        candidates = []
        for bay in same_family:
            dx, dy = bay.center[0] - target.center[0], bay.center[1] - target.center[1]
            candidates.append((dx * across_x + dy * across_y, bay.bay_id))
        neighbours = []
        negative = [item for item in candidates if item[0] < -1.0e-9]
        positive = [item for item in candidates if item[0] > 1.0e-9]
        if negative:
            neighbours.append(max(negative)[1])
        if positive:
            neighbours.append(min(positive)[1])
        return tuple(sorted(neighbours))

    @staticmethod
    def _target_across_axis(target: SemanticParkingBay) -> tuple[float, float]:
        p0, p1 = target.polygon[0], target.polygon[1]
        dx, dy = p0[0] - p1[0], p0[1] - p1[1]
        length = math.hypot(dx, dy)
        if length <= 0.0:
            raise ValueError("target bay polygon has a degenerate side")
        return dx / length, dy / length

    def _rasterize(self, target: SemanticParkingBay):
        height, width = self.grid.height, self.grid.width
        costs = np.zeros((height, width), dtype=float)
        bay_mask = np.zeros((height, width), dtype=bool)
        strip_mask = np.zeros((height, width), dtype=bool)
        across_x, across_y = self._target_across_axis(target)
        target_half_width = max(
            abs((x-target.center[0])*across_x + (y-target.center[1])*across_y)
            for x, y in target.polygon
        )
        neighbour_ids = frozenset(self.neighbour_bay_ids)
        for row in range(height):
            for column in range(width):
                point = self._cell_center(row, column)
                for bay in self.bays:
                    if (
                        bay.bay_id == self.target_bay_id
                        or bay.bay_id in self.occupied_bay_ids
                        or not _point_in_polygon(point, bay.polygon)
                    ):
                        continue
                    bay_mask[row, column] = True
                    rate = self.policy.normal_bay_cost_per_metre
                    if bay.bay_id in neighbour_ids:
                        signed = ((point[0]-target.center[0])*across_x
                                  + (point[1]-target.center[1])*across_y)
                        depth = abs(signed) - target_half_width
                        if -1.0e-9 <= depth <= self.policy.neighbour_strip_width + 1.0e-9:
                            fraction = max(0.0, min(1.0, depth / self.policy.neighbour_strip_width))
                            rate = self.policy.neighbour_boundary_cost_per_metre + fraction * (
                                self.policy.normal_bay_cost_per_metre
                                - self.policy.neighbour_boundary_cost_per_metre
                            )
                            strip_mask[row, column] = True
                    costs[row, column] = max(costs[row, column], rate)
        return costs, bay_mask, strip_mask

    def _cell_center(self, row: int, column: int) -> tuple[float, float]:
        local_x = (column + 0.5) * self.grid.resolution
        local_y = (row + 0.5) * self.grid.resolution
        cosine, sine = math.cos(self.grid.origin_yaw), math.sin(self.grid.origin_yaw)
        return (
            self.grid.origin_x + cosine * local_x - sine * local_y,
            self.grid.origin_y + sine * local_x + cosine * local_y,
        )

    def _rectangle_indices(self, rectangle):
        local_x, local_y = self._local_footprint_samples(
            rectangle.front, rectangle.rear, rectangle.width
        )
        cosine, sine = math.cos(rectangle.yaw), math.sin(rectangle.yaw)
        world_x = rectangle.origin_x + local_x * cosine - local_y * sine
        world_y = rectangle.origin_y + local_x * sine + local_y * cosine
        dx, dy = world_x - self.grid.origin_x, world_y - self.grid.origin_y
        columns = np.floor((self._map_cosine * dx + self._map_sine * dy) / self.grid.resolution).astype(np.int64)
        rows = np.floor((-self._map_sine * dx + self._map_cosine * dy) / self.grid.resolution).astype(np.int64)
        inside = (columns >= 0) & (columns < self.grid.width) & (rows >= 0) & (rows < self.grid.height)
        return rows[inside], columns[inside]


def _point_in_polygon(point, polygon) -> bool:
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = previous
        x2, y2 = current
        cross = (x-x1)*(y2-y1) - (y-y1)*(x2-x1)
        if abs(cross) <= 1.0e-10 and min(x1,x2)-1.0e-10 <= x <= max(x1,x2)+1.0e-10 and min(y1,y2)-1.0e-10 <= y <= max(y1,y2)+1.0e-10:
            return True
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y-y1)*(x2-x1)/(y2-y1)
            if x < crossing_x:
                inside = not inside
        previous = current
    return inside


__all__ = [
    "SemanticCostStatistics", "SemanticParkingBay", "SemanticParkingCostMap",
    "SemanticParkingPolicy", "SemanticTrajectoryExposure",
]
