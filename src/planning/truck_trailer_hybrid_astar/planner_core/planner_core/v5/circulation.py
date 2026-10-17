"""Forward circulation driving from the start to the approach region.

Three pieces, all derived from the map geometry (no scenario waypoints):

``CirculationMap``/``build_transit_checker``
    The mission occupancy plus every parking space as a hard obstacle, except
    spaces the start footprint already overlaps. The result is the same
    ``OccupancyGridCollisionChecker`` type, so the shared search and footprint
    checks apply unchanged; the lane stage simply cannot enter a bay.

``RouteField``
    A heading-aware, forward-only cost-to-go over a coarse (cell, heading)
    lattice of straights and arcs (radius from the trailer wheelbase),
    computed backwards from the approach setup poses with a C Dijkstra. It is
    the lane heuristic and yields the displayed lane route. It models the
    truck rear axle only; it is guidance, never a feasibility claim.

``run_lane_stage``
    The shared ``ArticulatedStateSpacePlanner`` restricted to forward motion,
    with adaptive 2/1/0.5 m primitives chosen from the route distance-to-go,
    clearance, articulation and steering, and the approach region as goal.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from planner_core.articulated_state_space import (
    FORWARD,
    ArticulatedSearchRoot,
    ArticulatedStateSpaceParameters,
    ArticulatedStateSpacePlanner,
)
from planner_core.articulated_state_space.types import OpenPriorityComponents
from planner_core.common import (
    GridMap,
    OccupancyGridCollisionChecker,
    PlannerState,
    articulated_footprint_corners,
    trailer_rear_axle_position,
    wrap_to_pi,
)
from planner_core.cpp_hybrid_astar_v4.costs import polygon_cell_mask
from planner_core.full_mission_repair.types import MissionTrajectory

from .approach import ApproachMatch, ApproachRegion


@dataclass(frozen=True)
class ParkingSpace:
    space_id: str
    polygon: tuple[tuple[float, float], ...]
    family: str = ""


@dataclass(frozen=True)
class CirculationMap:
    """Map-neutral parking-space registry used to restrict transit."""

    spaces: tuple[ParkingSpace, ...]
    target_space_id: str | None = None

    def target_polygon(self):
        for space in self.spaces:
            if space.space_id == self.target_space_id:
                return space.polygon
        return None


def circulation_map_from_yard(yard, target_space_id: str | None = None) -> CirculationMap:
    """Adapter for ``truck_trailer_maps.distribution_yard.DistributionYard``."""

    target = target_space_id if target_space_id is not None else yard.target.spot_id
    kinds = {group["id"]: group.get("type", "")
             for group in getattr(yard, "map_data", {}).get("parking_groups", ())}
    spaces = tuple(
        ParkingSpace(str(space_id), tuple((float(x), float(y)) for x, y in spot.polygon),
                     kinds.get(getattr(spot, "family", ""), ""))
        for space_id, spot in sorted(yard.spots.items())
    )
    return CirculationMap(spaces, target)


def _convex_polygons_overlap(first, second) -> bool:
    """Separating-axis test for two convex polygons."""

    for polygon in (first, second):
        count = len(polygon)
        for index in range(count):
            ax, ay = polygon[index]
            bx, by = polygon[(index + 1) % count]
            normal = (ay - by, bx - ax)
            left = [normal[0] * x + normal[1] * y for x, y in first]
            right = [normal[0] * x + normal[1] * y for x, y in second]
            if max(left) < min(right) or max(right) < min(left):
                return False
    return True


@dataclass(frozen=True)
class TransitMap:
    checker: OccupancyGridCollisionChecker
    blocked_space_ids: tuple[str, ...]
    exempt_space_ids: tuple[str, ...]
    build_seconds: float


def _segment_point_distance(ax, ay, bx, by, px, py) -> float:
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    t = 0.0 if length <= 0.0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length))
    return math.hypot(ax + t * dx - px, ay + t * dy - py)


def convex_polygon_distance(first, second) -> float:
    """Minimum distance between two convex polygons (0 when they overlap)."""

    if _convex_polygons_overlap(first, second):
        return 0.0
    best = math.inf
    for polygon, other in ((first, second), (second, first)):
        count = len(polygon)
        for index in range(count):
            ax, ay = polygon[index]
            bx, by = polygon[(index + 1) % count]
            for px, py in other:
                best = min(best, _segment_point_distance(ax, ay, bx, by, px, py))
    return best


def build_transit_checker(checker, circulation: CirculationMap | None, start: PlannerState, geometry, *,
                          block_target: bool = True, exempt_radius_m: float | None = None) -> TransitMap:
    """Mark parking spaces occupied; exempt spaces holding the start.

    ``exempt_radius_m`` (parking map) also leaves free every space within that
    distance of the target space, where the final manoeuvre may swing.
    """

    begun = time.perf_counter()
    if circulation is None or not circulation.spaces:
        return TransitMap(checker, (), (), time.perf_counter() - begun)
    footprint = articulated_footprint_corners(start, geometry)
    target_polygon = circulation.target_polygon()
    blocked, exempt = [], []
    grid = checker.grid
    mask = np.zeros((grid.height, grid.width), dtype=bool)
    for space in circulation.spaces:
        if space.space_id == circulation.target_space_id and not block_target:
            continue
        if _convex_polygons_overlap(space.polygon, footprint.truck) or _convex_polygons_overlap(
            space.polygon, footprint.trailer
        ):
            exempt.append(space.space_id)
            continue
        if (
            exempt_radius_m is not None and target_polygon is not None
            and convex_polygon_distance(space.polygon, target_polygon) <= exempt_radius_m
        ):
            exempt.append(space.space_id)
            continue
        mask |= polygon_cell_mask(grid, space.polygon)
        blocked.append(space.space_id)
    data = np.asarray(grid.data, dtype=np.int64).reshape(grid.height, grid.width)
    data = np.where(mask, np.maximum(data, 100), data)
    transit_grid = GridMap(
        grid.width, grid.height, grid.resolution, grid.origin_x, grid.origin_y, grid.origin_yaw,
        tuple(int(value) for value in data.ravel()),
    )
    transit = OccupancyGridCollisionChecker(
        transit_grid, checker.config, use_broad_phase=checker.use_broad_phase
    )
    return TransitMap(transit, tuple(blocked), tuple(exempt), time.perf_counter() - begun)


@dataclass(frozen=True)
class _Motion:
    di: int
    dj: int
    dk: int
    cost: float
    samples: tuple[tuple[int, int], ...]


class RouteField:
    """Forward-only (cell, heading) cost-to-go to the nearest setup pose."""

    def __init__(self, grid, cell, width, height, bins, values, free, motions, sources, build_seconds):
        self.grid = grid
        self.cell = cell
        self.width = width
        self.height = height
        self.bins = bins
        self.values = values
        self.free = free
        self.motions = motions
        self.sources = sources
        self.build_seconds = build_seconds
        self._cosine = math.cos(grid.origin_yaw)
        self._sine = math.sin(grid.origin_yaw)

    def _index(self, x: float, y: float) -> tuple[int, int] | None:
        dx, dy = x - self.grid.origin_x, y - self.grid.origin_y
        i = int(math.floor((self._cosine * dx + self._sine * dy) / self.cell))
        j = int(math.floor((-self._sine * dx + self._cosine * dy) / self.cell))
        if 0 <= i < self.width and 0 <= j < self.height:
            return i, j
        return None

    def _heading(self, psi: float) -> int:
        return int(round((psi - self.grid.origin_yaw) / (2.0 * math.pi / self.bins))) % self.bins

    def _world(self, i: int, j: int) -> tuple[float, float]:
        lx, ly = (i + 0.5) * self.cell, (j + 0.5) * self.cell
        return (
            self.grid.origin_x + self._cosine * lx - self._sine * ly,
            self.grid.origin_y + self._sine * lx + self._cosine * ly,
        )

    def query(self, x: float, y: float, psi: float) -> float:
        index = self._index(x, y)
        if index is None:
            return math.inf
        i, j = index
        k = self._heading(psi)
        value = float(self.values[j, i, k])
        if math.isfinite(value):
            return value
        best = math.inf
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                jj, ii = j + dj, i + di
                if not (0 <= ii < self.width and 0 <= jj < self.height):
                    continue
                for dk in (-1, 0, 1):
                    candidate = float(self.values[jj, ii, (k + dk) % self.bins])
                    if math.isfinite(candidate):
                        best = min(best, candidate + self.cell * (abs(di) + abs(dj) + abs(dk)))
        return best

    def trace(self, x: float, y: float, psi: float, maximum_steps: int = 2000) -> tuple[tuple[float, float, float], ...]:
        """Greedy descent along the lattice: the displayed lane route."""

        index = self._index(x, y)
        if index is None:
            return ()
        i, j = index
        k = self._heading(psi)
        points = [(x, y, psi)]
        for _ in range(maximum_steps):
            current = float(self.values[j, i, k])
            if not math.isfinite(current):
                break
            best = None
            for motion in self.motions[k]:
                ii, jj, kk = i + motion.di, j + motion.dj, (k + motion.dk) % self.bins
                if not (0 <= ii < self.width and 0 <= jj < self.height):
                    continue
                if not self.free[jj, ii]:
                    continue
                value = motion.cost + float(self.values[jj, ii, kk])
                if best is None or value < best[0]:
                    best = (value, ii, jj, kk)
            # Setups carry start-up costs, so stop where no motion descends.
            if best is None or not math.isfinite(best[0]) or best[0] > current + 1e-9:
                break
            _, i, j, k = best
            wx, wy = self._world(i, j)
            points.append((wx, wy, self.grid.origin_yaw + k * 2.0 * math.pi / self.bins))
        return tuple(points)


def _motions(bins, cell, straight_cells, radius, turn_cost_factor=1.0):
    step = 2.0 * math.pi / bins
    table = []
    for k in range(bins):
        theta = k * step
        motions = []
        length = straight_cells * cell
        di = int(round(length * math.cos(theta) / cell))
        dj = int(round(length * math.sin(theta) / cell))
        count = max(2, 2 * max(abs(di), abs(dj)))
        samples = tuple(
            (int(round(di * t / count)), int(round(dj * t / count))) for t in range(1, count + 1)
        )
        motions.append(_Motion(di, dj, 0, math.hypot(di, dj) * cell, samples))
        for sign in (1.0, -1.0):
            curvature = sign / radius
            arc = radius * step
            pieces = max(2, int(math.ceil(arc / (0.5 * cell))))
            sample_points = []
            for t in range(1, pieces + 1):
                s = arc * t / pieces
                sx = (math.sin(theta + s * curvature) - math.sin(theta)) / curvature
                sy = -(math.cos(theta + s * curvature) - math.cos(theta)) / curvature
                sample_points.append((int(round(sx / cell)), int(round(sy / cell))))
            end_i, end_j = sample_points[-1]
            motions.append(_Motion(end_i, end_j, int(sign), arc * turn_cost_factor, tuple(sample_points)))
        table.append(tuple(motions))
    return tuple(table)


def route_turning_radius(geometry, lane_config, maximum_steering) -> float:
    """Steady-state trailer-axle radius for the configured truck radius."""

    minimum_radius = geometry.truck_wheelbase / math.tan(maximum_steering)
    truck_radius = max(lane_config.route_turn_radius_wheelbases * geometry.trailer_wheelbase, minimum_radius)
    hitch_squared = truck_radius ** 2 + geometry.hitch_offset ** 2
    return math.sqrt(max(hitch_squared - geometry.trailer_wheelbase ** 2, (0.25 * geometry.trailer_wheelbase) ** 2))


def build_route_field(checker, sources, geometry, lane_config, maximum_steering) -> RouteField:
    """Backward Dijkstra from trailer-axle setup poses over forward motions."""

    begun = time.perf_counter()
    grid = checker.grid
    cell = float(lane_config.route_cell_m)
    width = int(math.ceil(grid.width * grid.resolution / cell))
    height = int(math.ceil(grid.height * grid.resolution / cell))
    fine = checker.occupied_array
    rows, columns = np.nonzero(fine)
    occupied = np.zeros((height, width), dtype=bool)
    occupied[
        np.minimum(((rows + 0.5) * grid.resolution / cell).astype(int), height - 1),
        np.minimum(((columns + 0.5) * grid.resolution / cell).astype(int), width - 1),
    ] = True
    inflation = 0.5 * max(geometry.truck_width, geometry.trailer_width) + lane_config.route_clearance_m
    padded = np.pad(~occupied, 1, constant_values=False)
    clearance = distance_transform_edt(padded)[1:-1, 1:-1] * cell
    free = clearance > inflation
    bins = int(lane_config.route_heading_bins)
    radius = route_turning_radius(geometry, lane_config, maximum_steering)
    motions = _motions(bins, cell, int(lane_config.route_straight_cells), radius,
                       lane_config.route_turn_cost_factor)
    pad = 1 + max(
        max(abs(di), abs(dj)) for table in motions for motion in table for di, dj in motion.samples
    )
    free_padded = np.pad(free, pad, constant_values=False)
    jj, ii = np.nonzero(free)
    edge_rows, edge_columns, edge_costs = [], [], []
    node = lambda j, i, k: (j * width + i) * bins + k  # noqa: E731
    for k in range(bins):
        for motion in motions[k]:
            valid = np.ones(ii.shape, dtype=bool)
            for di, dj in motion.samples:
                valid &= free_padded[jj + dj + pad, ii + di + pad]
            source_j, source_i = jj[valid], ii[valid]
            target_j, target_i = source_j + motion.dj, source_i + motion.di
            target_k = (k + motion.dk) % bins
            # Reversed edge (successor -> predecessor) gives cost-to-go.
            edge_rows.append(node(target_j, target_i, target_k))
            edge_columns.append(node(source_j, source_i, k))
            edge_costs.append(np.full(source_j.shape, motion.cost))
    total = width * height * bins
    field = RouteField(grid, cell, width, height, bins, None, free, motions, (), 0.0)
    source_nodes, source_costs = [], []
    for source in sources:
        x, y, psi = source[:3]
        offset = float(source[3]) if len(source) > 3 else 0.0
        index = field._index(x, y)
        if index is None:
            continue
        i, j = index
        if not free[j, i]:
            candidates = [
                (abs(di) + abs(dj), i + di, j + dj)
                for dj in range(-3, 4) for di in range(-3, 4)
                if 0 <= i + di < width and 0 <= j + dj < height and free[j + dj, i + di]
            ]
            if not candidates:
                continue
            _, i, j = min(candidates)
        source_nodes.append(node(j, i, field._heading(psi)))
        source_costs.append(offset)
    if source_nodes:
        # A virtual super-source reaches each setup at its start-up cost.
        rows = np.concatenate(edge_rows + [np.full(len(source_nodes), total)])
        columns = np.concatenate(edge_columns + [np.asarray(source_nodes)])
        costs = np.concatenate(edge_costs + [np.maximum(np.asarray(source_costs), 1e-9)])
        graph = csr_matrix((costs, (rows, columns)), shape=(total + 1, total + 1))
        distances = dijkstra(graph, directed=True, indices=total)[:total]
    else:
        distances = np.full(total, np.inf)
    values = np.asarray(distances, dtype=float).reshape(height, width, bins)
    return RouteField(grid, cell, width, height, bins, values, free, motions, tuple(sources),
                      time.perf_counter() - begun)


@dataclass(frozen=True)
class ApproachRegionGoal:
    """Goal object for the forward lane search: any approach setup box."""

    region: ApproachRegion
    state: PlannerState
    requested_direction: int = FORWARD
    terminal_steering: float = 0.0
    require_terminal_steering: bool = False
    position_tolerance: float = 3.0
    truck_yaw_tolerance: float = math.radians(10.0)
    trailer_yaw_tolerance: float = math.radians(10.0)
    steering_tolerance: float = math.radians(30.0)
    articulation_tolerance: float | None = None


class LanePlanner(ArticulatedStateSpacePlanner):
    """Shared Hybrid A* with route-field guidance and an approach-region goal."""

    def __init__(self, geometry, parameters, *, route_field: RouteField, lane_config):
        super().__init__(geometry, parameters)
        self.route_field = route_field
        self.lane_config = lane_config

    def _build_obstacle_cost_field(self, collision_checker, goal):
        return self.route_field

    def _validate_common_inputs(self, goal, checker) -> None:
        if not isinstance(goal, ApproachRegionGoal):
            raise TypeError("lane goal must be ApproachRegionGoal")
        if not isinstance(checker, OccupancyGridCollisionChecker):
            raise TypeError("collision_checker must be OccupancyGridCollisionChecker")

    def _route_value(self, state: PlannerState) -> float:
        x2, y2 = trailer_rear_axle_position(state, self.geometry)
        return self.route_field.query(x2, y2, state.psi2)

    def _distance_to_go(self, state: PlannerState, goal: ApproachRegionGoal) -> float:
        value = self._route_value(state)
        if math.isfinite(value):
            return value
        x2, y2 = trailer_rear_axle_position(state, self.geometry)
        gx2, gy2 = trailer_rear_axle_position(goal.state, self.geometry)
        return math.hypot(x2 - gx2, y2 - gy2)

    def _alignment(self, state: PlannerState, goal: ApproachRegionGoal) -> float:
        """Blended trailer-frame pose error to the nearest setup (metres)."""

        config = self.lane_config
        if config.alignment_weight <= 0.0:
            return 0.0
        x2, y2 = trailer_rear_axle_position(state, self.geometry)
        wheelbase = self.geometry.trailer_wheelbase
        best = 0.0
        for setup in goal.region.setups:
            sx2, sy2 = trailer_rear_axle_position(setup.state, self.geometry)
            distance = math.hypot(x2 - sx2, y2 - sy2)
            if distance >= config.alignment_range_m:
                continue
            yaw = abs(wrap_to_pi(state.psi2 - setup.state.psi2))
            if yaw > config.alignment_heading_window_rad:
                # A forward rig cannot reverse its heading near the goal; only
                # heading-compatible setups guide the final alignment.
                continue
            cosine, sine = math.cos(setup.state.psi2), math.sin(setup.state.psi2)
            lateral = -sine * (x2 - sx2) + cosine * (y2 - sy2)
            error = abs(lateral) + wheelbase * yaw
            blend = 1.0 - distance / config.alignment_range_m
            value = blend * error
            best = value if best == 0.0 else min(best, value)
        return config.alignment_weight * best

    def _heuristic_components(self, node, goal, obstacle_cost, reeds_shepp, profiler=None,
                              reeds_shepp_cache=None) -> OpenPriorityComponents:
        state = node.state
        x2, y2 = trailer_rear_axle_position(state, self.geometry)
        gx2, gy2 = trailer_rear_axle_position(goal.state, self.geometry)
        euclidean = math.hypot(x2 - gx2, y2 - gy2)
        route = self._route_value(state)
        # Off-lattice states (e.g. inside the inflation band) rank after every
        # on-route state but stay ordered by distance.
        selected = route if math.isfinite(route) else 1.0e6 + euclidean
        alignment = self._alignment(state, goal)
        weighted = self.parameters.heuristic_weight * selected
        p = self.parameters
        return OpenPriorityComponents(
            euclidean_heuristic=euclidean,
            obstacle_heuristic=route,
            reeds_shepp_heuristic=math.inf,
            selected_heuristic=selected,
            weighted_selected_heuristic=weighted,
            trailer_position_distance=euclidean,
            truck_yaw_error=0.0,
            trailer_yaw_error=0.0,
            articulation_magnitude=abs(state.gamma),
            articulation_reserve=max(0.0, p.maximum_articulation - abs(state.gamma)),
            steering_error=abs(node.steering),
            steering_reserve=max(0.0, p.maximum_steering - abs(node.steering)),
            terminal_direction_mismatch=node.direction != goal.requested_direction,
            weighted_trailer_position=0.0,
            weighted_truck_yaw=0.0,
            weighted_trailer_yaw=alignment,
            weighted_articulation=0.0,
            weighted_steering=0.0,
            weighted_terminal_direction=0.0,
            articulated_guidance=alignment,
            total_priority=node.cost + weighted + alignment,
        )

    def _goal_reached(self, node, goal, checker) -> bool:
        return (
            node.direction == FORWARD
            and abs(node.steering) <= self.parameters.maximum_steering
            and abs(node.state.gamma) <= self.parameters.maximum_articulation
            and goal.region.contains(node.state)
            and checker.state_invalid_reason(node.state, self.geometry) is None
        )

    def _primitive_length(self, node, goal, collision_checker) -> float:
        config = self.lane_config
        far, middle, near = config.primitive_lengths
        far_threshold, near_threshold = config.primitive_distance_thresholds
        distance = self._distance_to_go(node.state, goal)
        if distance > far_threshold:
            length = far
        elif distance > near_threshold:
            length = middle
        else:
            length = near
        constrained = (
            collision_checker.state_occupancy_clearance(node.state, self.geometry) < config.clearance_threshold_m
            or abs(node.state.gamma) >= config.articulation_threshold_rad
            or abs(node.steering) >= config.turn_steering_threshold_rad
        )
        if constrained:
            length = middle if length == far else near
        return length


def lane_search_parameters(lane_config, limits, time_limit: float) -> ArticulatedStateSpaceParameters:
    return ArticulatedStateSpaceParameters(
        steering_targets=tuple(lane_config.steering_targets),
        steering_action_policy="adaptive_coarse_local",
        maximum_steering=limits.maximum_steering,
        maximum_steering_change_per_metre=limits.maximum_steering_change_per_metre,
        maximum_articulation=limits.maximum_articulation,
        minimum_direction_switch_distance=limits.minimum_direction_switch_distance,
        stationary_steering_rate=limits.stationary_steering_rate,
        propagation_resolution=lane_config.propagation_resolution,
        use_adaptive_primitive_length=True,
        adaptive_primitive_lengths=tuple(lane_config.primitive_lengths),
        adaptive_primitive_distance_thresholds=tuple(lane_config.primitive_distance_thresholds),
        adaptive_primitive_clearance_threshold=lane_config.clearance_threshold_m,
        adaptive_primitive_articulation_threshold=lane_config.articulation_threshold_rad,
        heuristic_weight=lane_config.heuristic_weight,
        steering_change_weight=lane_config.steering_change_weight,
        truck_yaw_bin_width=lane_config.yaw_bin_width_rad,
        trailer_yaw_bin_width=lane_config.yaw_bin_width_rad,
        time_limit_seconds=max(time_limit, 1e-3),
        maximum_expansions=lane_config.maximum_expansions,
        maximum_trace_states=2000,
        collect_winning_ancestry_audit=False,
    )


@dataclass(frozen=True)
class LaneStageResult:
    success: bool
    failure_reason: str
    trajectory: MissionTrajectory | None
    match: ApproachMatch | None
    primary_setup_id: int | None
    route: tuple[tuple[float, float, float], ...]
    expansions: int
    generated: int
    search_seconds: float
    route_field_seconds: float
    already_in_region: bool = False
    termination_kind: str = ""
    # On failure: end of the search's best retained branch and its normalized
    # pose score to the nearest setup (1.0 = on the tolerance boundary).
    closest_state: PlannerState | None = None
    closest_score: float | None = None
    # Raw search output when ``trajectory`` holds the refined lane segment.
    search_trajectory: MissionTrajectory | None = None

    @property
    def handoff_state(self) -> PlannerState | None:
        return None if self.trajectory is None else self.trajectory.states[-1]

    @property
    def handoff_steering(self) -> float | None:
        if self.trajectory is None:
            return None
        return self.trajectory.steering[-1] if self.trajectory.steering else self.trajectory.initial_steering


def route_sources(region, geometry, lane_config) -> list[tuple[float, float, float, float]]:
    """Trailer-axle route sources (x2, y2, psi2, start-up cost) for every approach setup."""

    sources = []
    for setup in region.setups:
        sx2, sy2 = trailer_rear_axle_position(setup.state, geometry)
        offset = lane_config.route_setup_articulation_cost_wheelbases * geometry.trailer_wheelbase * abs(
            setup.state.gamma
        )
        sources.append((sx2, sy2, setup.state.psi2, offset))
    return sources


def route_field_for_region(region, transit_checker, geometry, lane_config, limits) -> RouteField:
    """The lane stage's route field toward an approach region."""

    return build_route_field(transit_checker, route_sources(region, geometry, lane_config), geometry, lane_config,
                             limits.maximum_steering)


def run_lane_stage(start, initial_steering, initial_distance_since_switch, transit_checker, region,
                   geometry, lane_config, limits, *, deadline, cancel_requested=None) -> LaneStageResult:
    """Forward-only search from the start into the approach region."""

    begun = time.perf_counter()
    if region.empty:
        return LaneStageResult(False, "approach_region_empty", None, None, None, (), 0, 0, 0.0, 0.0)
    match = region.match(start)
    if match is not None and transit_checker.state_invalid_reason(start, geometry) is None:
        trajectory = MissionTrajectory((start,), (), (), (), float(initial_steering), ())
        return LaneStageResult(True, "", trajectory, match, match.setup_id, (), 0, 0, 0.0, 0.0, True, "already_in_region")
    sources = route_sources(region, geometry, lane_config)
    field = build_route_field(transit_checker, sources, geometry, lane_config, limits.maximum_steering)
    start_x2, start_y2 = trailer_rear_axle_position(start, geometry)
    route = field.trace(start_x2, start_y2, start.psi2)
    primary = region.setups[0]
    if route:
        end_x, end_y, _ = route[-1]
        primary = min(
            region.setups,
            key=lambda s: (math.hypot(sources[s.setup_id][0] - end_x, sources[s.setup_id][1] - end_y),
                                       s.setup_id),
        )
    if not math.isfinite(field.query(start_x2, start_y2, start.psi2)):
        return LaneStageResult(False, "start_not_connected_to_approach_region", None, None, primary.setup_id,
                               route, 0, 0, time.perf_counter() - begun, field.build_seconds)
    remaining = deadline - time.perf_counter()
    if remaining <= 0.0:
        return LaneStageResult(False, "lane_budget_exhausted", None, None, primary.setup_id, route, 0, 0,
                               time.perf_counter() - begun, field.build_seconds)
    parameters = lane_search_parameters(lane_config, limits, min(lane_config.time_limit_seconds, remaining))
    goal = ApproachRegionGoal(
        region, primary.state,
        position_tolerance=region.longitudinal_tolerance,
        truck_yaw_tolerance=region.trailer_yaw_tolerance + region.maximum_articulation,
        trailer_yaw_tolerance=region.trailer_yaw_tolerance,
    )
    planner = LanePlanner(geometry, parameters, route_field=field, lane_config=lane_config)
    result = planner.plan_multi(
        (ArticulatedSearchRoot(start, float(initial_steering),
                               initial_distance_since_switch=initial_distance_since_switch),),
        goal, collision_checker=transit_checker, cancel_requested=cancel_requested,
        allowed_directions=(FORWARD,) if lane_config.forward_only else None,
    )
    diagnostics = result.diagnostics
    elapsed = time.perf_counter() - begun
    if not diagnostics.goal_reached:
        closest = result.states[-1] if result.states else None
        score = region.nearest(closest)[1] if closest is not None else None
        return LaneStageResult(False, diagnostics.failure_reason or "lane_search_failed", None, None,
                               primary.setup_id, route, diagnostics.expanded_states,
                               diagnostics.generated_states, elapsed, field.build_seconds,
                               termination_kind=result.termination_kind, closest_state=closest,
                               closest_score=score)
    trajectory = MissionTrajectory(
        tuple(result.states), tuple(result.steering_profile), tuple(result.travel_increments),
        tuple(result.directions), float(initial_steering), tuple(result.stationary_steering_durations),
    )
    final_match = region.match(trajectory.states[-1])
    return LaneStageResult(True, "", trajectory, final_match,
                           final_match.setup_id if final_match else primary.setup_id, route,
                           diagnostics.expanded_states, diagnostics.generated_states, elapsed,
                           field.build_seconds, termination_kind=result.termination_kind)


__all__ = [
    "ApproachRegionGoal", "CirculationMap", "LanePlanner", "LaneStageResult", "ParkingSpace", "RouteField",
    "TransitMap", "build_route_field", "build_transit_checker", "circulation_map_from_yard", "convex_polygon_distance",
    "lane_search_parameters", "route_field_for_region", "route_sources", "run_lane_stage",
]
