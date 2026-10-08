"""Planner-independent articulated footprint collision checking."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import PlannerGeometry
from .occupancy import GridMap
from .state import PlannerState, trailer_rear_axle_position


@dataclass(frozen=True)
class CollisionConfig:
    """Sampling and occupancy semantics used by footprint checks."""

    body_sample_resolution: float
    obstacle_threshold: int
    max_abs_gamma: float


@dataclass(frozen=True)
class ArticulatedClearance:
    """Separate sampled occupancy clearance for each articulated body."""

    truck: float
    trailer: float

    @property
    def minimum(self) -> float:
        return min(self.truck, self.trailer)


@dataclass(frozen=True)
class CollisionCheckStatistics:
    """Per-footprint broad-phase and authoritative-check counters."""

    broad_phase_queries: int
    broad_phase_hits: int
    broad_phase_misses: int
    broad_phase_circle_queries: int
    exact_footprint_checks: int
    exact_collisions: int


@dataclass(frozen=True)
class ArticulatedFootprintCorners:
    """Authoritative collision-margin-inflated body rectangles."""

    truck: tuple[tuple[float, float], ...]
    trailer: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class OrientedFootprintRectangle:
    """Pose and dimensions of one authoritative body footprint."""

    origin_x: float
    origin_y: float
    yaw: float
    front: float
    rear: float
    width: float


def articulated_footprint_rectangles(
    state: PlannerState,
    geometry: PlannerGeometry,
) -> tuple[OrientedFootprintRectangle, OrientedFootprintRectangle]:
    """Return the exact rectangles consumed by articulated collision checks."""

    margin = geometry.collision_margin
    truck = OrientedFootprintRectangle(
        state.x1,
        state.y1,
        state.psi1,
        geometry.truck_wheelbase + geometry.truck_front_overhang + margin,
        geometry.truck_rear_overhang + margin,
        geometry.truck_width + 2.0 * margin,
    )
    x2, y2 = trailer_rear_axle_position(state, geometry)
    trailer = OrientedFootprintRectangle(
        x2,
        y2,
        state.psi2,
        geometry.trailer_wheelbase + geometry.trailer_front_overhang + margin,
        geometry.trailer_rear_overhang + margin,
        geometry.trailer_width + 2.0 * margin,
    )
    return truck, trailer


def oriented_rectangle_corners(
    origin_x: float,
    origin_y: float,
    yaw: float,
    front: float,
    rear: float,
    width: float,
) -> tuple[tuple[float, float], ...]:
    """Return rectangle corners in front-left, front-right, rear-right order."""

    cosine, sine = math.cos(yaw), math.sin(yaw)
    half_width = 0.5 * width
    return tuple(
        (
            origin_x + local_x * cosine - local_y * sine,
            origin_y + local_x * sine + local_y * cosine,
        )
        for local_x, local_y in (
            (front, half_width),
            (front, -half_width),
            (-rear, -half_width),
            (-rear, half_width),
        )
    )


def articulated_footprint_corners(
    state: PlannerState,
    geometry: PlannerGeometry,
) -> ArticulatedFootprintCorners:
    """Construct the two rectangles used by authoritative collision checks."""

    truck_rectangle, trailer_rectangle = articulated_footprint_rectangles(
        state, geometry
    )
    truck = oriented_rectangle_corners(
        truck_rectangle.origin_x,
        truck_rectangle.origin_y,
        truck_rectangle.yaw,
        truck_rectangle.front,
        truck_rectangle.rear,
        truck_rectangle.width,
    )
    trailer = oriented_rectangle_corners(
        trailer_rectangle.origin_x,
        trailer_rectangle.origin_y,
        trailer_rectangle.yaw,
        trailer_rectangle.front,
        trailer_rectangle.rear,
        trailer_rectangle.width,
    )
    return ArticulatedFootprintCorners(truck=truck, trailer=trailer)


class OccupancyGridCollisionChecker:
    """Check supplied articulated states against one supplied occupancy grid."""

    def __init__(
        self,
        grid: GridMap,
        config: CollisionConfig,
        *,
        use_broad_phase: bool = True,
    ):
        if not isinstance(use_broad_phase, bool):
            raise TypeError("use_broad_phase must be bool")
        self.grid = grid
        self.config = config
        self.use_broad_phase = use_broad_phase
        occupied = tuple(
            value < 0 or value >= config.obstacle_threshold for value in grid.data
        )
        self.occupied = occupied
        self.occupied_array = np.asarray(occupied, dtype=bool).reshape(
            grid.height, grid.width
        )
        self._map_cosine = math.cos(grid.origin_yaw)
        self._map_sine = math.sin(grid.origin_yaw)
        self._clearance_array: np.ndarray | None = None
        self._footprint_samples: dict[
            tuple[float, float, float], tuple[np.ndarray, np.ndarray]
        ] = {}
        self._broad_phase_covers: dict[
            tuple[float, float, float], tuple[tuple[float, ...], float]
        ] = {}
        self.reset_collision_statistics()

    def footprint_collides(
        self,
        origin_x: float,
        origin_y: float,
        yaw: float,
        front: float,
        rear: float,
        width: float,
    ) -> bool:
        """Return true when a filled oriented rectangle touches blocked space."""

        if self.use_broad_phase:
            self._broad_phase_queries += 1
            proven_free, circle_queries = self._broad_phase_proves_free(
                origin_x, origin_y, yaw, front, rear, width
            )
            self._broad_phase_circle_queries += circle_queries
            if proven_free:
                self._broad_phase_hits += 1
                return False
            self._broad_phase_misses += 1
        return self._footprint_collides_exact(
            origin_x, origin_y, yaw, front, rear, width
        )

    def _footprint_collides_exact(
        self,
        origin_x: float,
        origin_y: float,
        yaw: float,
        front: float,
        rear: float,
        width: float,
    ) -> bool:
        """Run the established filled-footprint implementation unchanged."""

        self._exact_footprint_checks += 1
        local_x, local_y = self._local_footprint_samples(front, rear, width)
        cosine, sine = math.cos(yaw), math.sin(yaw)
        world_x = origin_x + local_x * cosine - local_y * sine
        world_y = origin_y + local_x * sine + local_y * cosine
        grid_x, grid_y, in_bounds = self._grid_indices(world_x, world_y)
        if not np.all(in_bounds):
            self._exact_collisions += 1
            return True
        collides = bool(np.any(self.occupied_array[grid_y, grid_x]))
        self._exact_collisions += int(collides)
        return collides

    def _broad_phase_proves_free(
        self, origin_x, origin_y, yaw, front, rear, width
    ) -> tuple[bool, int]:
        """Conservatively prove the entire rectangle clear with circle covers.

        The padded EDT measures cell-centre distance to occupied cells and the
        map exterior.  Each circle covers a complete longitudinal slab of the
        rectangle.  For circle centre ``p`` in cell-centre ``c``, an occupied
        cell containing any covered point must be no farther than
        ``radius + |p-c| + resolution/sqrt(2)`` from ``c``.  A strictly larger
        EDT value therefore proves every authoritative footprint sample in the
        slab free; otherwise the exact checker remains authoritative.
        """

        local_centres, radius = self._broad_phase_cover(front, rear, width)
        cosine, sine = math.cos(yaw), math.sin(yaw)
        resolution = self.grid.resolution
        cell_allowance = resolution / math.sqrt(2.0) + 1.0e-12
        clearance = self._occupancy_clearance_array()
        query_count = 0
        for local_x in local_centres:
            query_count += 1
            world_x = origin_x + local_x * cosine
            world_y = origin_y + local_x * sine
            map_dx = world_x - self.grid.origin_x
            map_dy = world_y - self.grid.origin_y
            map_x = self._map_cosine * map_dx + self._map_sine * map_dy
            map_y = -self._map_sine * map_dx + self._map_cosine * map_dy
            grid_x = math.floor(map_x / resolution)
            grid_y = math.floor(map_y / resolution)
            if not (
                0 <= grid_x < self.grid.width
                and 0 <= grid_y < self.grid.height
            ):
                return False, query_count
            cell_x = (grid_x + 0.5) * resolution
            cell_y = (grid_y + 0.5) * resolution
            threshold = (
                radius
                + math.hypot(map_x - cell_x, map_y - cell_y)
                + cell_allowance
            )
            if float(clearance[grid_y, grid_x]) <= threshold:
                return False, query_count
        return True, query_count

    def _broad_phase_cover(self, front, rear, width):
        key = (front, rear, width)
        cover = self._broad_phase_covers.get(key)
        if cover is None:
            length = front + rear
            slab_count = max(1, math.ceil(length / 1.0))
            slab_length = length / slab_count
            centres = tuple(
                -rear + (index + 0.5) * slab_length
                for index in range(slab_count)
            )
            radius = math.hypot(0.5 * slab_length, 0.5 * width)
            cover = (centres, radius)
            self._broad_phase_covers[key] = cover
        return cover

    def reset_collision_statistics(self) -> None:
        self._broad_phase_queries = 0
        self._broad_phase_hits = 0
        self._broad_phase_misses = 0
        self._broad_phase_circle_queries = 0
        self._exact_footprint_checks = 0
        self._exact_collisions = 0

    def collision_statistics(self) -> CollisionCheckStatistics:
        return CollisionCheckStatistics(
            broad_phase_queries=self._broad_phase_queries,
            broad_phase_hits=self._broad_phase_hits,
            broad_phase_misses=self._broad_phase_misses,
            broad_phase_circle_queries=self._broad_phase_circle_queries,
            exact_footprint_checks=self._exact_footprint_checks,
            exact_collisions=self._exact_collisions,
        )

    def footprint_occupancy_clearance(
        self,
        origin_x: float,
        origin_y: float,
        yaw: float,
        front: float,
        rear: float,
        width: float,
    ) -> float:
        """Return sampled footprint clearance without changing hard validity."""

        local_x, local_y = self._local_footprint_samples(front, rear, width)
        cosine, sine = math.cos(yaw), math.sin(yaw)
        world_x = origin_x + local_x * cosine - local_y * sine
        world_y = origin_y + local_x * sine + local_y * cosine
        grid_x, grid_y, in_bounds = self._grid_indices(world_x, world_y)
        if not np.all(in_bounds):
            return 0.0
        return float(np.min(self._occupancy_clearance_array()[grid_y, grid_x]))

    def state_occupancy_clearance(
        self, state: PlannerState, geometry: PlannerGeometry
    ) -> float:
        """Return minimum truck/trailer sampled occupancy clearance in metres."""

        return self.state_body_occupancy_clearances(state, geometry).minimum

    def state_body_occupancy_clearances(
        self, state: PlannerState, geometry: PlannerGeometry
    ) -> ArticulatedClearance:
        """Return truck and trailer sampled occupancy clearances separately."""

        truck_rectangle, trailer_rectangle = articulated_footprint_rectangles(
            state, geometry
        )
        truck = self.footprint_occupancy_clearance(
            truck_rectangle.origin_x,
            truck_rectangle.origin_y,
            truck_rectangle.yaw,
            truck_rectangle.front,
            truck_rectangle.rear,
            truck_rectangle.width,
        )
        trailer = self.footprint_occupancy_clearance(
            trailer_rectangle.origin_x,
            trailer_rectangle.origin_y,
            trailer_rectangle.yaw,
            trailer_rectangle.front,
            trailer_rectangle.rear,
            trailer_rectangle.width,
        )
        return ArticulatedClearance(truck=truck, trailer=trailer)

    def _local_footprint_samples(self, front, rear, width):
        sample_key = (front, rear, width)
        samples = self._footprint_samples.get(sample_key)
        if samples is None:
            half_width = 0.5 * width
            step = max(self.config.body_sample_resolution, 0.05)
            longitudinal_steps = max(1, math.ceil((front + rear) / step))
            lateral_steps = max(1, math.ceil(width / step))
            longitudinal = np.linspace(-rear, front, longitudinal_steps + 1)
            lateral = np.linspace(-half_width, half_width, lateral_steps + 1)
            local_x, local_y = np.meshgrid(longitudinal, lateral, indexing="ij")
            samples = (local_x.ravel(), local_y.ravel())
            self._footprint_samples[sample_key] = samples
        return samples

    def _grid_indices(self, world_x, world_y):
        map_dx = world_x - self.grid.origin_x
        map_dy = world_y - self.grid.origin_y
        grid_x = np.floor(
            (self._map_cosine * map_dx + self._map_sine * map_dy)
            / self.grid.resolution
        ).astype(np.int64)
        grid_y = np.floor(
            (-self._map_sine * map_dx + self._map_cosine * map_dy)
            / self.grid.resolution
        ).astype(np.int64)
        in_bounds = (
            (grid_x >= 0)
            & (grid_x < self.grid.width)
            & (grid_y >= 0)
            & (grid_y < self.grid.height)
        )
        return grid_x, grid_y, in_bounds

    def _occupancy_clearance_array(self) -> np.ndarray:
        if self._clearance_array is None:
            from scipy.ndimage import distance_transform_edt

            padded_free = np.pad(
                ~self.occupied_array,
                pad_width=1,
                mode="constant",
                constant_values=False,
            )
            padded_distance = distance_transform_edt(
                padded_free, sampling=self.grid.resolution
            )
            self._clearance_array = np.asarray(
                padded_distance[1:-1, 1:-1], dtype=float
            )
        return self._clearance_array

    def state_invalid_reason(
        self, state: PlannerState, geometry: PlannerGeometry
    ) -> str | None:
        """Return the existing Hybrid A* invalidity diagnostic, or ``None``."""

        if abs(state.gamma) > self.config.max_abs_gamma:
            return "absolute gamma exceeds the configured limit"
        return self.state_map_collision_reason(state, geometry)

    def state_map_collision_reason(
        self, state: PlannerState, geometry: PlannerGeometry
    ) -> str | None:
        """Return a body/map collision reason without applying articulation limits."""

        truck_rectangle, trailer_rectangle = articulated_footprint_rectangles(
            state, geometry
        )
        if self.footprint_collides(
            truck_rectangle.origin_x,
            truck_rectangle.origin_y,
            truck_rectangle.yaw,
            truck_rectangle.front,
            truck_rectangle.rear,
            truck_rectangle.width,
        ):
            return "truck footprint collides with occupied or out-of-bounds map cells"
        if self.footprint_collides(
            trailer_rectangle.origin_x,
            trailer_rectangle.origin_y,
            trailer_rectangle.yaw,
            trailer_rectangle.front,
            trailer_rectangle.rear,
            trailer_rectangle.width,
        ):
            return "trailer footprint collides with occupied or out-of-bounds map cells"
        return None

    def is_state_collision_free(
        self, state: PlannerState, geometry: PlannerGeometry
    ) -> bool:
        """Return whether a supplied articulated state satisfies shared limits."""

        return self.state_invalid_reason(state, geometry) is None


def is_state_collision_free(
    state: PlannerState,
    geometry: PlannerGeometry,
    occupancy_grid: GridMap,
    collision_config: CollisionConfig,
) -> bool:
    """Stateless convenience API for checking one supplied articulated state."""

    return OccupancyGridCollisionChecker(
        occupancy_grid, collision_config
    ).is_state_collision_free(state, geometry)
