"""Configuration-driven lane-graph global planning for trailer axle poses."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from .common import wrap_to_pi
from .common.baseline_authority import T_INTERSECTION_REFERENCE_TURN_RADIUS_M


@dataclass(frozen=True)
class TrailerPose:
    """Planar trailer-rear-axle pose selected by an operator."""

    x2: float
    y2: float
    psi2: float


@dataclass(frozen=True)
class GlobalPathPoint:
    """One trailer-rear-axle global path sample."""

    x2: float
    y2: float
    psi2: float
    station: float
    direction: float


@dataclass(frozen=True)
class TopologyPathPoint:
    """One motion-ordered sample of a lane-topology route.

    ``motion_yaw`` is the tangent in increasing-station order.  It is not a
    truck gear or body heading.  ``lane_traversal`` records whether the route
    traverses the configured lane geometry from start to end (+1) or end to
    start (-1).  Connector samples have no single owning lane.
    """

    x2: float
    y2: float
    motion_yaw: float
    station: float
    lane_id: str | None = None
    lane_traversal: int | None = None


@dataclass(frozen=True)
class TopologyRegion:
    """One continuous, motion-ordered directional Frenet seed region."""

    points: tuple[TopologyPathPoint, ...]
    lanes: tuple[tuple[str, int], ...]

    @property
    def end_station(self) -> float:
        return self.points[-1].station


@dataclass(frozen=True)
class TopologyRoute:
    """Endpoint-compatible topology regions with an explicit optional gap.

    If ``connected`` is true, both fields reference the same continuous
    region.  Otherwise ``start_region`` runs outward from the selected start
    and ``goal_region`` runs toward the selected goal.  They must not be
    silently concatenated; the interval between them requires physical local
    planning.
    """

    start_region: TopologyRegion
    goal_region: TopologyRegion
    connected: bool
    gap_reason: str = ""

    @property
    def continuous_path(self) -> tuple[TopologyPathPoint, ...] | None:
        return self.start_region.points if self.connected else None

    @property
    def prefix_gap_station(self) -> float:
        return self.start_region.end_station

    @property
    def suffix_rejoin_station(self) -> float:
        return self.goal_region.points[0].station


@dataclass(frozen=True)
class LaneGraphParameters:
    """Planner behavior which is independent of a particular lane graph."""

    path_spacing_m: float = 0.25
    direction_mode: str = "auto"
    heading_tolerance_rad: float = math.radians(20.0)
    endpoint_position_tolerance_m: float = 0.05
    endpoint_connector_length_m: float = 5.0
    corridor_tolerance_m: float = 1.0e-6

    def __post_init__(self) -> None:
        if not math.isfinite(self.path_spacing_m) or self.path_spacing_m <= 0.0:
            raise ValueError("lane-graph path spacing must be finite and positive")
        mode = self.direction_mode.strip().lower()
        if mode not in ("auto", "forward", "reverse"):
            raise ValueError("lane-graph direction_mode must be auto, forward, or reverse")
        if not math.isfinite(self.heading_tolerance_rad) or self.heading_tolerance_rad < 0.0:
            raise ValueError("lane-graph heading tolerance must be finite and non-negative")
        if self.endpoint_connector_length_m <= 0.0:
            raise ValueError("endpoint connector length must be positive")


@dataclass(frozen=True)
class _Lane:
    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    width: float

    @property
    def vector(self) -> tuple[float, float]:
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        length = math.hypot(dx, dy)
        return dx / length, dy / length

    @property
    def length(self) -> float:
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])

    def project(self, point: tuple[float, float]) -> tuple[float, float, float]:
        tx, ty = self.vector
        station = (point[0] - self.start[0]) * tx + (point[1] - self.start[1]) * ty
        clamped = min(self.length, max(0.0, station))
        x = self.start[0] + clamped * tx
        y = self.start[1] + clamped * ty
        return clamped, x, y


@dataclass(frozen=True)
class _Connection:
    source: str
    target: str
    kind: str
    radius: float


@dataclass(frozen=True)
class _RouteLane:
    """A configured lane traversed in one of its two geometric directions."""

    name: str
    traversal: int


class LaneGraphGlobalPlanner:
    """Match trailer poses to lanes and sample a smooth lane-graph route."""

    def __init__(self, config: str | Path | dict[str, Any], parameters: LaneGraphParameters | None = None):
        self.params = parameters or LaneGraphParameters()
        data = self._load_config(config)
        self._lanes = self._parse_lanes(data)
        self._connections = self._parse_connections(data)
        self._corridors = self._parse_corridors(data)
        self.last_error = ""

    @staticmethod
    def _load_config(config: str | Path | dict[str, Any]) -> dict[str, Any]:
        if isinstance(config, dict):
            return config
        path = Path(config)
        if not path.is_file():
            raise ValueError(f"lane-graph configuration not found: {path}")
        with path.open("r", encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        if not isinstance(data, dict):
            raise ValueError("lane-graph configuration must contain a YAML mapping")
        return data

    @staticmethod
    def _parse_lanes(data: dict[str, Any]) -> dict[str, _Lane]:
        lanes: dict[str, _Lane] = {}
        for item in data.get("lanes", []):
            lane = _Lane(
                str(item["id"]),
                tuple(float(value) for value in item["start"]),
                tuple(float(value) for value in item["end"]),
                float(item["width"]),
            )
            if lane.name in lanes or lane.length <= 0.0 or lane.width <= 0.0:
                raise ValueError(f"invalid or duplicate lane '{lane.name}'")
            lanes[lane.name] = lane
        if not lanes:
            raise ValueError("lane-graph configuration contains no lanes")
        return lanes

    @staticmethod
    def _parse_connections(data: dict[str, Any]) -> tuple[_Connection, ...]:
        default_radius = float(
            data.get("turn_parameters", {}).get(
                "default_radius_m", T_INTERSECTION_REFERENCE_TURN_RADIUS_M
            )
        )
        result = []
        for item in data.get("connections", []):
            kind = str(item.get("type", "turn")).strip().lower()
            if kind not in ("straight", "turn"):
                raise ValueError(f"unknown lane connection type '{kind}'")
            result.append(
                _Connection(
                    str(item["from"]),
                    str(item["to"]),
                    kind,
                    float(item.get("turn_radius_m", default_radius)),
                )
            )
        return tuple(result)

    @staticmethod
    def _parse_corridors(data: dict[str, Any]) -> tuple[tuple[float, float, float, float], ...]:
        corridors = []
        for item in data.get("road_corridors", []):
            x_min, x_max = (float(value) for value in item["x"])
            y_min, y_max = (float(value) for value in item["y"])
            if x_max <= x_min or y_max <= y_min:
                raise ValueError("road corridor bounds must be increasing")
            corridors.append((x_min, x_max, y_min, y_max))
        if not corridors:
            raise ValueError("lane-graph configuration contains no road corridors")
        return tuple(corridors)

    def plan(self, start: TrailerPose, goal: TrailerPose) -> list[GlobalPathPoint] | None:
        """Return a constant-direction global path or ``None`` with a diagnostic."""

        self.last_error = ""
        if not all(
            math.isfinite(value)
            for value in (
                start.x2,
                start.y2,
                start.psi2,
                goal.x2,
                goal.y2,
                goal.psi2,
            )
        ):
            return self._fail("start and goal trailer poses must be finite")

        candidates = []
        modes = (self.params.direction_mode.strip().lower(),)
        if modes == ("auto",):
            modes = ("forward", "reverse")
        rejection_reasons: list[str] = []
        for mode in modes:
            direction = 1.0 if mode == "forward" else -1.0
            starts = self._lane_matches(start, direction)
            goals = self._lane_matches(goal, direction)
            if not starts:
                if self._position_lane_matches(start):
                    rejection_reasons.append(f"start pose heading is incompatible with {mode} lane travel")
                else:
                    rejection_reasons.append("start pose lies outside every configured lane corridor")
                continue
            if not goals:
                if self._position_lane_matches(goal):
                    rejection_reasons.append(f"goal pose heading is incompatible with {mode} lane travel")
                else:
                    rejection_reasons.append("goal pose lies outside every configured lane corridor")
                continue
            route_found = False
            for start_score, start_lane, start_station in starts:
                for goal_score, goal_lane, goal_station in goals:
                    route = self._find_route(start_lane.name, goal_lane.name, start_station, goal_station)
                    if route is not None:
                        route_found = True
                        candidates.append(
                            (
                                self._route_turn_count(route),
                                start_score + goal_score,
                                direction,
                                route,
                                start_station,
                                goal_station,
                            )
                        )
            if not route_found:
                rejection_reasons.append(
                    f"no permitted lane-graph route connects the selected lanes for {mode} motion"
                )

        if not candidates:
            if self.params.direction_mode.strip().lower() == "auto":
                start_forward = bool(self._lane_matches(start, 1.0))
                start_reverse = bool(self._lane_matches(start, -1.0))
                goal_forward = bool(self._lane_matches(goal, 1.0))
                goal_reverse = bool(self._lane_matches(goal, -1.0))
                if (start_forward and goal_reverse) or (start_reverse and goal_forward):
                    return self._fail("mixed-direction start and goal requests are not supported")
            detail = "; ".join(dict.fromkeys(rejection_reasons))
            if not detail:
                detail = "no permitted lane-graph route connects the selected poses"
            return self._fail(detail)

        candidates.sort(key=lambda item: item[0])
        _, _, direction, route, start_station, goal_station = candidates[0]
        dense = self._build_route(start, goal, direction, route, start_station, goal_station)
        if dense is None:
            return None
        if not all(self._inside_road(x, y) for x, y, _ in dense):
            return self._fail(
                "selected endpoint poses cannot be connected smoothly while remaining within the configured road corridor"
            )
        return self._uniform_path(dense, direction, start.psi2, goal.psi2)

    def plan_topology(
        self,
        start: TrailerPose,
        goal: TrailerPose,
        *,
        start_direction: int | float,
        goal_direction: int | float,
    ) -> TopologyRoute | None:
        """Return motion-ordered lane geometry for independent endpoint gears.

        Endpoint pose yaws are body headings.  Forward (+1) uses the body
        heading as travel heading; reverse (-1) uses body heading + pi.  Gear
        is deliberately absent from the returned topology route: a hybrid
        coordinator may use different fixed-direction Frenet regions at the
        two ends and leave any physical direction change to local search.

        Unlike :meth:`plan`, configured lane centrelines may be traversed in
        either geometric direction.  A configured connection is a physical
        topology edge, so its inverse is also available when both lanes are
        traversed backwards.
        """

        self.last_error = ""
        if not all(
            math.isfinite(value)
            for value in (start.x2, start.y2, start.psi2, goal.x2, goal.y2, goal.psi2)
        ):
            return self._fail("start and goal trailer poses must be finite")
        try:
            start_gear = self._physical_direction(start_direction)
            goal_gear = self._physical_direction(goal_direction)
        except ValueError as exc:
            return self._fail(str(exc))

        starts = self._topology_lane_matches(start, start_gear)
        goals = self._topology_lane_matches(goal, goal_gear)
        if not starts:
            if self._position_lane_matches(start):
                return self._fail(
                    "start pose effective travel heading is incompatible with every configured lane"
                )
            return self._fail("start pose lies outside every configured lane corridor")
        if not goals:
            if self._position_lane_matches(goal):
                return self._fail(
                    "goal pose effective travel heading is incompatible with every configured lane"
                )
            return self._fail("goal pose lies outside every configured lane corridor")

        candidates = []
        for start_score, start_lane, start_station in starts:
            for goal_score, goal_lane, goal_station in goals:
                route = self._find_topology_route(
                    start_lane, goal_lane, start_station, goal_station
                )
                if route is None:
                    continue
                candidates.append(
                    (
                        self._topology_turn_count(route),
                        len(route),
                        start_score + goal_score,
                        route,
                        start_station,
                        goal_station,
                    )
                )
        if not candidates:
            return self._disconnected_topology_route(
                start,
                goal,
                starts[0][1],
                starts[0][2],
                goals[0][1],
                goals[0][2],
                self._effective_travel_yaw(start.psi2, start_gear),
                self._effective_travel_yaw(goal.psi2, goal_gear),
            )
        candidates.sort(key=lambda item: item[:3])
        _, _, _, route, start_station, goal_station = candidates[0]
        dense = self._build_topology_route(
            start,
            goal,
            route,
            start_station,
            goal_station,
            self._effective_travel_yaw(start.psi2, start_gear),
            self._effective_travel_yaw(goal.psi2, goal_gear),
        )
        if dense is None:
            return None
        if not all(self._inside_road(x, y) for x, y, _ in dense):
            return self._fail(
                "selected endpoint poses cannot be connected smoothly while remaining within the configured road corridor"
            )
        region = self._topology_region(dense, route)
        return TopologyRoute(region, region, True)

    @staticmethod
    def _physical_direction(value: int | float) -> int:
        direction = int(value)
        if float(value) != float(direction) or direction not in (-1, 1):
            raise ValueError("endpoint direction must be +1 (forward) or -1 (reverse)")
        return direction

    @staticmethod
    def _effective_travel_yaw(body_yaw: float, direction: int) -> float:
        return wrap_to_pi(body_yaw + (math.pi if direction < 0 else 0.0))

    def _topology_lane_matches(
        self, pose: TrailerPose, direction: int
    ) -> list[tuple[float, _RouteLane, float]]:
        motion_yaw = self._effective_travel_yaw(pose.psi2, direction)
        result = []
        for lane in self._lanes.values():
            configured_station, x, y = lane.project((pose.x2, pose.y2))
            distance = math.hypot(pose.x2 - x, pose.y2 - y)
            if distance > lane.width / 2.0 + self.params.corridor_tolerance_m:
                continue
            configured_yaw = self._lane_yaw(lane)
            for traversal in (1, -1):
                lane_yaw = wrap_to_pi(
                    configured_yaw + (math.pi if traversal < 0 else 0.0)
                )
                heading_error = abs(wrap_to_pi(motion_yaw - lane_yaw))
                if heading_error <= self.params.heading_tolerance_rad:
                    route_station = (
                        configured_station
                        if traversal > 0
                        else lane.length - configured_station
                    )
                    result.append(
                        (
                            distance + heading_error,
                            _RouteLane(lane.name, traversal),
                            route_station,
                        )
                    )
        return sorted(result, key=lambda item: item[0])

    def _find_topology_route(
        self,
        start: _RouteLane,
        goal: _RouteLane,
        start_station: float,
        goal_station: float,
    ) -> tuple[_RouteLane, ...] | None:
        if start == goal:
            return (start,) if goal_station > start_station + 1.0e-6 else None
        queue: list[tuple[int, int, tuple[_RouteLane, ...]]] = [(0, 0, (start,))]
        while queue:
            queue.sort(key=lambda item: (item[0], item[1]))
            turn_count, _, route = queue.pop(0)
            if route[-1] == goal:
                return route
            for target, connection in self._topology_neighbors(route[-1]):
                if target in route:
                    continue
                candidate = route + (target,)
                queue.append(
                    (
                        turn_count + (1 if connection.kind == "turn" else 0),
                        len(candidate),
                        candidate,
                    )
                )
        return None

    def _topology_neighbors(
        self, source: _RouteLane
    ) -> tuple[tuple[_RouteLane, _Connection], ...]:
        result = []
        if source.traversal > 0:
            for connection in self._connections:
                if connection.source == source.name:
                    result.append((_RouteLane(connection.target, 1), connection))
        else:
            for connection in self._connections:
                if connection.target == source.name:
                    result.append((_RouteLane(connection.source, -1), connection))
        return tuple(result)

    def _topology_turn_count(self, route: tuple[_RouteLane, ...]) -> int:
        return sum(
            1
            for source, target in zip(route, route[1:])
            if self._topology_connection(source, target).kind == "turn"
        )

    def _topology_connection(
        self, source: _RouteLane, target: _RouteLane
    ) -> _Connection:
        if source.traversal > 0 and target.traversal > 0:
            return self._connection(source.name, target.name)
        if source.traversal < 0 and target.traversal < 0:
            return self._connection(target.name, source.name)
        raise ValueError("lane-topology edge changes geometric traversal unexpectedly")

    def _oriented_lane(self, route_lane: _RouteLane) -> _Lane:
        lane = self._lanes[route_lane.name]
        if route_lane.traversal > 0:
            return lane
        return _Lane(lane.name, lane.end, lane.start, lane.width)

    def _build_topology_route(
        self,
        start: TrailerPose,
        goal: TrailerPose,
        route: tuple[_RouteLane, ...],
        start_station: float,
        goal_station: float,
        start_motion_yaw: float,
        goal_motion_yaw: float,
    ) -> list[tuple[float, float, float]] | None:
        lanes = tuple(self._oriented_lane(item) for item in route)
        first, last = lanes[0], lanes[-1]
        start_projection = self._point_on_lane(first, start_station)
        goal_projection = self._point_on_lane(last, goal_station)
        pieces: list[list[tuple[float, float, float]]] = []
        current = start_projection
        needs_start_connector = (
            math.hypot(start.x2 - current[0], start.y2 - current[1])
            > self.params.endpoint_position_tolerance_m
            or abs(wrap_to_pi(start_motion_yaw - self._lane_yaw(first))) > 1.0e-6
        )
        if needs_start_connector:
            merge_station = min(
                first.length, start_station + self.params.endpoint_connector_length_m
            )
            merge = self._point_on_lane(first, merge_station)
            pieces.append(
                self._cubic(
                    (start.x2, start.y2),
                    start_motion_yaw,
                    merge,
                    self._lane_yaw(first),
                )
            )
            current = merge
        else:
            current = (start.x2, start.y2)

        for source_item, target_item, source, target in zip(
            route, route[1:], lanes, lanes[1:]
        ):
            connection = self._topology_connection(source_item, target_item)
            if connection.kind == "straight":
                straight = self._straight_connection(current, source, target)
                if straight is None:
                    return self._fail(
                        "configured straight connection does not join one continuous physical lane"
                    )
                pieces.append(straight)
                current = straight[-1][:2]
            else:
                turn = self._line_arc_line(current, source, target, connection.radius)
                if turn is None:
                    return self._fail(
                        "configured lane connection cannot form a tangent-continuous line-arc-line turn"
                    )
                pieces.append(turn)
                current = turn[-1][:2]

        needs_goal_connector = (
            math.hypot(goal.x2 - goal_projection[0], goal.y2 - goal_projection[1])
            > self.params.endpoint_position_tolerance_m
            or abs(wrap_to_pi(goal_motion_yaw - self._lane_yaw(last))) > 1.0e-6
        )
        goal_merge = goal_projection
        if needs_goal_connector:
            merge_station = max(
                0.0, goal_station - self.params.endpoint_connector_length_m
            )
            goal_merge = self._point_on_lane(last, merge_station)
        pieces.append(self._line(current, goal_merge, self._lane_yaw(last)))
        if needs_goal_connector:
            pieces.append(
                self._cubic(
                    goal_merge,
                    self._lane_yaw(last),
                    (goal.x2, goal.y2),
                    goal_motion_yaw,
                )
            )
        dense = self._join(pieces)
        if not dense:
            return self._fail("failed to construct lane-topology route geometry")
        dense[0] = (start.x2, start.y2, start_motion_yaw)
        dense[-1] = (goal.x2, goal.y2, goal_motion_yaw)
        return dense

    def _topology_region(
        self,
        dense: list[tuple[float, float, float]],
        route: tuple[_RouteLane, ...],
    ) -> TopologyRegion:
        points = tuple(self._uniform_topology_path(dense))
        lanes = tuple((item.name, item.traversal) for item in route)
        return TopologyRegion(points, lanes)

    def _disconnected_topology_route(
        self,
        start: TrailerPose,
        goal: TrailerPose,
        start_lane: _RouteLane,
        start_station: float,
        goal_lane: _RouteLane,
        goal_station: float,
        start_motion_yaw: float,
        goal_motion_yaw: float,
    ) -> TopologyRoute | None:
        """Expose independent endpoint regions when their motions do not join."""

        if not self._weakly_connected(start_lane.name, goal_lane.name):
            return self._fail(
                "selected poses lie in disconnected lane-topology components"
            )

        first = self._oriented_lane(start_lane)
        last = self._oriented_lane(goal_lane)
        start_boundary = TrailerPose(first.end[0], first.end[1], self._lane_yaw(first))
        goal_boundary = TrailerPose(last.start[0], last.start[1], self._lane_yaw(last))
        start_dense = self._build_topology_route(
            start,
            start_boundary,
            (start_lane,),
            start_station,
            first.length,
            start_motion_yaw,
            self._lane_yaw(first),
        )
        goal_dense = self._build_topology_route(
            goal_boundary,
            goal,
            (goal_lane,),
            0.0,
            goal_station,
            self._lane_yaw(last),
            goal_motion_yaw,
        )
        if start_dense is None or goal_dense is None:
            return None
        if not all(
            self._inside_road(x, y)
            for dense in (start_dense, goal_dense)
            for x, y, _ in dense
        ):
            return self._fail(
                "directional endpoint regions leave the configured road corridor"
            )
        return TopologyRoute(
            self._topology_region(start_dense, (start_lane,)),
            self._topology_region(goal_dense, (goal_lane,)),
            False,
            "endpoint effective travel headings require a physical direction-changing gap",
        )

    def _weakly_connected(self, start: str, goal: str) -> bool:
        if start == goal:
            return True
        visited = {start}
        queue = [start]
        while queue:
            current = queue.pop(0)
            for connection in self._connections:
                neighbor = None
                if connection.source == current:
                    neighbor = connection.target
                elif connection.target == current:
                    neighbor = connection.source
                if neighbor is None or neighbor in visited:
                    continue
                if neighbor == goal:
                    return True
                visited.add(neighbor)
                queue.append(neighbor)
        return False

    def _lane_matches(self, pose: TrailerPose, direction: float) -> list[tuple[float, _Lane, float]]:
        result = []
        for lane in self._lanes.values():
            station, x, y = lane.project((pose.x2, pose.y2))
            distance = math.hypot(pose.x2 - x, pose.y2 - y)
            tangent = math.atan2(lane.vector[1], lane.vector[0])
            expected_yaw = tangent if direction > 0.0 else wrap_to_pi(tangent + math.pi)
            heading_error = abs(wrap_to_pi(pose.psi2 - expected_yaw))
            if distance <= lane.width / 2.0 + self.params.corridor_tolerance_m and heading_error <= self.params.heading_tolerance_rad:
                result.append((distance + heading_error, lane, station))
        return sorted(result, key=lambda item: item[0])

    def _position_lane_matches(self, pose: TrailerPose) -> list[_Lane]:
        result = []
        for lane in self._lanes.values():
            _, x, y = lane.project((pose.x2, pose.y2))
            if (
                math.hypot(pose.x2 - x, pose.y2 - y)
                <= lane.width / 2.0 + self.params.corridor_tolerance_m
            ):
                result.append(lane)
        return result

    def _find_route(
        self, start: str, goal: str, start_station: float, goal_station: float
    ) -> tuple[str, ...] | None:
        if start == goal:
            return (start,) if goal_station > start_station + 1.0e-6 else None
        queue: list[tuple[int, int, tuple[str, ...]]] = [(0, 0, (start,))]
        while queue:
            queue.sort(key=lambda item: (item[0], item[1]))
            turn_count, _, route = queue.pop(0)
            if route[-1] == goal:
                return route
            for connection in self._connections:
                if connection.source != route[-1] or connection.target in route:
                    continue
                candidate = route + (connection.target,)
                queue.append(
                    (
                        turn_count + (1 if connection.kind == "turn" else 0),
                        len(candidate),
                        candidate,
                    )
                )
        return None

    def _route_turn_count(self, route: tuple[str, ...]) -> int:
        return sum(
            1
            for source, target in zip(route, route[1:])
            if self._connection(source, target).kind == "turn"
        )

    def _connection(self, source: str, target: str) -> _Connection:
        return next(
            item
            for item in self._connections
            if item.source == source and item.target == target
        )

    def _build_route(
        self,
        start: TrailerPose,
        goal: TrailerPose,
        direction: float,
        route: tuple[str, ...],
        start_station: float,
        goal_station: float,
    ) -> list[tuple[float, float, float]] | None:
        first = self._lanes[route[0]]
        last = self._lanes[route[-1]]
        start_projection = self._point_on_lane(first, start_station)
        goal_projection = self._point_on_lane(last, goal_station)
        pieces: list[list[tuple[float, float, float]]] = []

        current = start_projection
        start_motion_yaw = (
            start.psi2 if direction > 0.0 else wrap_to_pi(start.psi2 + math.pi)
        )
        needs_start_connector = (
            math.hypot(start.x2 - current[0], start.y2 - current[1])
            > self.params.endpoint_position_tolerance_m
            or abs(wrap_to_pi(start_motion_yaw - self._lane_yaw(first))) > 1.0e-6
        )
        if needs_start_connector:
            merge_station = min(first.length, start_station + self.params.endpoint_connector_length_m)
            merge = self._point_on_lane(first, merge_station)
            pieces.append(
                self._cubic(
                    (start.x2, start.y2),
                    start_motion_yaw,
                    merge,
                    self._lane_yaw(first),
                )
            )
            current = merge
        else:
            current = (start.x2, start.y2)

        for source_name, target_name in zip(route, route[1:]):
            source = self._lanes[source_name]
            target = self._lanes[target_name]
            connection = self._connection(source_name, target_name)
            if connection.kind == "straight":
                straight = self._straight_connection(current, source, target)
                if straight is None:
                    return self._fail(
                        "configured straight connection does not join one continuous physical lane"
                    )
                pieces.append(straight)
                current = straight[-1][:2]
            else:
                turn = self._line_arc_line(current, source, target, connection.radius)
                if turn is None:
                    return self._fail("configured lane connection cannot form a tangent-continuous line-arc-line turn")
                pieces.append(turn)
                current = turn[-1][:2]

        goal_merge = goal_projection
        goal_motion_yaw = (
            goal.psi2 if direction > 0.0 else wrap_to_pi(goal.psi2 + math.pi)
        )
        needs_goal_connector = (
            math.hypot(goal.x2 - goal_projection[0], goal.y2 - goal_projection[1])
            > self.params.endpoint_position_tolerance_m
            or abs(wrap_to_pi(goal_motion_yaw - self._lane_yaw(last))) > 1.0e-6
        )
        if needs_goal_connector:
            merge_station = max(0.0, goal_station - self.params.endpoint_connector_length_m)
            goal_merge = self._point_on_lane(last, merge_station)
        pieces.append(self._line(current, goal_merge, self._lane_yaw(last)))
        if needs_goal_connector:
            pieces.append(
                self._cubic(
                    goal_merge,
                    self._lane_yaw(last),
                    (goal.x2, goal.y2),
                    goal_motion_yaw,
                )
            )

        dense = self._join(pieces)
        if (
            not dense
            or math.hypot(dense[0][0] - start.x2, dense[0][1] - start.y2)
            > 1.0e-8
        ):
            return self._fail("failed to preserve the selected start endpoint")
        dense[-1] = (goal.x2, goal.y2, dense[-1][2])
        return dense

    def _straight_connection(
        self, current: tuple[float, float], source: _Lane, target: _Lane
    ) -> list[tuple[float, float, float]] | None:
        source_tangent = source.vector
        target_tangent = target.vector
        cross = source_tangent[0] * target_tangent[1] - source_tangent[1] * target_tangent[0]
        dot = source_tangent[0] * target_tangent[0] + source_tangent[1] * target_tangent[1]
        join_dx = target.start[0] - source.end[0]
        join_dy = target.start[1] - source.end[1]
        lateral_gap = abs(join_dx * source_tangent[1] - join_dy * source_tangent[0])
        if abs(cross) > 1.0e-8 or dot < 1.0 - 1.0e-8 or lateral_gap > 1.0e-6:
            return None
        return self._line(current, target.start, self._lane_yaw(source))

    def _line_arc_line(
        self, current: tuple[float, float], source: _Lane, target: _Lane, radius: float
    ) -> list[tuple[float, float, float]] | None:
        t1, t2 = source.vector, target.vector
        cross = t1[0] * t2[1] - t1[1] * t2[0]
        if abs(cross) < 1.0e-8 or radius <= 0.0:
            return None
        intersection = self._line_intersection(source.start, t1, target.start, t2)
        if intersection is None:
            return None
        dot = max(-1.0, min(1.0, t1[0] * t2[0] + t1[1] * t2[1]))
        angle = math.acos(dot)
        offset = radius * math.tan(angle / 2.0)
        entry = (intersection[0] - offset * t1[0], intersection[1] - offset * t1[1])
        exit_point = (intersection[0] + offset * t2[0], intersection[1] + offset * t2[1])
        sign = 1.0 if cross > 0.0 else -1.0
        center = (entry[0] - sign * radius * t1[1], entry[1] + sign * radius * t1[0])
        result = self._line(current, entry, self._lane_yaw(source))
        result.extend(self._arc(entry, exit_point, center, sign)[1:])
        return result

    @staticmethod
    def _line_intersection(p, t, q, u):
        cross = t[0] * u[1] - t[1] * u[0]
        if abs(cross) < 1.0e-12:
            return None
        dx, dy = q[0] - p[0], q[1] - p[1]
        scale = (dx * u[1] - dy * u[0]) / cross
        return p[0] + scale * t[0], p[1] + scale * t[1]

    def _line(self, start, end, yaw) -> list[tuple[float, float, float]]:
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        count = max(1, math.ceil(length / (self.params.path_spacing_m * 0.2)))
        return [
            (start[0] + (end[0] - start[0]) * i / count, start[1] + (end[1] - start[1]) * i / count, yaw)
            for i in range(count + 1)
        ]

    def _arc(self, start, end, center, sign) -> list[tuple[float, float, float]]:
        radius = math.hypot(start[0] - center[0], start[1] - center[1])
        a0 = math.atan2(start[1] - center[1], start[0] - center[0])
        a1 = math.atan2(end[1] - center[1], end[0] - center[0])
        delta = wrap_to_pi(a1 - a0)
        if sign > 0.0 and delta < 0.0:
            delta += 2.0 * math.pi
        if sign < 0.0 and delta > 0.0:
            delta -= 2.0 * math.pi
        count = max(2, math.ceil(abs(delta) * radius / (self.params.path_spacing_m * 0.2)))
        result = []
        for i in range(count + 1):
            angle = a0 + delta * i / count
            tangent = angle + sign * math.pi / 2.0
            result.append((center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle), wrap_to_pi(tangent)))
        return result

    def _cubic(self, start, start_yaw, end, end_yaw) -> list[tuple[float, float, float]]:
        distance = math.hypot(end[0] - start[0], end[1] - start[1])
        handle = max(distance * 0.45, self.params.path_spacing_m)
        p1 = (start[0] + handle * math.cos(start_yaw), start[1] + handle * math.sin(start_yaw))
        p2 = (end[0] - handle * math.cos(end_yaw), end[1] - handle * math.sin(end_yaw))
        count = max(12, math.ceil(max(distance, handle) / (self.params.path_spacing_m * 0.15)))
        result = []
        for i in range(count + 1):
            t = i / count
            u = 1.0 - t
            x = u**3 * start[0] + 3 * u*u*t * p1[0] + 3*u*t*t * p2[0] + t**3 * end[0]
            y = u**3 * start[1] + 3 * u*u*t * p1[1] + 3*u*t*t * p2[1] + t**3 * end[1]
            dx = 3*u*u*(p1[0]-start[0]) + 6*u*t*(p2[0]-p1[0]) + 3*t*t*(end[0]-p2[0])
            dy = 3*u*u*(p1[1]-start[1]) + 6*u*t*(p2[1]-p1[1]) + 3*t*t*(end[1]-p2[1])
            result.append((x, y, math.atan2(dy, dx)))
        return result

    @staticmethod
    def _join(pieces: Iterable[list[tuple[float, float, float]]]) -> list[tuple[float, float, float]]:
        result = []
        for piece in pieces:
            for sample in piece:
                if result and math.hypot(sample[0] - result[-1][0], sample[1] - result[-1][1]) <= 1.0e-9:
                    result[-1] = sample
                else:
                    result.append(sample)
        return result

    def _uniform_path(
        self, dense, direction, start_psi2, goal_psi2
    ) -> list[GlobalPathPoint]:
        cumulative = [0.0]
        for left, right in zip(dense, dense[1:]):
            cumulative.append(cumulative[-1] + math.hypot(right[0] - left[0], right[1] - left[1]))
        total = cumulative[-1]
        if total <= 1.0e-8:
            return self._fail("start and goal do not define a non-zero route")
        intervals = max(1, round(total / self.params.path_spacing_m))
        stations = [total * index / intervals for index in range(intervals + 1)]
        output = []
        segment = 0
        for station in stations:
            while segment + 1 < len(cumulative) - 1 and cumulative[segment + 1] < station:
                segment += 1
            span = cumulative[segment + 1] - cumulative[segment]
            alpha = 0.0 if span <= 1.0e-12 else (station - cumulative[segment]) / span
            left, right = dense[segment], dense[segment + 1]
            x = left[0] + alpha * (right[0] - left[0])
            y = left[1] + alpha * (right[1] - left[1])
            motion_yaw = wrap_to_pi(left[2] + alpha * wrap_to_pi(right[2] - left[2]))
            psi2 = wrap_to_pi(
                motion_yaw + (math.pi if direction < 0.0 else 0.0)
            )
            output.append(GlobalPathPoint(x, y, psi2, station, direction))
        output[0] = GlobalPathPoint(
            dense[0][0], dense[0][1], wrap_to_pi(start_psi2), 0.0, direction
        )
        output[-1] = GlobalPathPoint(
            dense[-1][0], dense[-1][1], wrap_to_pi(goal_psi2), total, direction
        )
        return output

    def _uniform_topology_path(
        self, dense: list[tuple[float, float, float]]
    ) -> list[TopologyPathPoint]:
        cumulative = [0.0]
        for left, right in zip(dense, dense[1:]):
            cumulative.append(
                cumulative[-1]
                + math.hypot(right[0] - left[0], right[1] - left[1])
            )
        total = cumulative[-1]
        if total <= 1.0e-8:
            return self._fail("start and goal do not define a non-zero topology region")
        intervals = max(1, round(total / self.params.path_spacing_m))
        stations = [total * index / intervals for index in range(intervals + 1)]
        output = []
        segment = 0
        for station in stations:
            while (
                segment + 1 < len(cumulative) - 1
                and cumulative[segment + 1] < station
            ):
                segment += 1
            span = cumulative[segment + 1] - cumulative[segment]
            alpha = (
                0.0
                if span <= 1.0e-12
                else (station - cumulative[segment]) / span
            )
            left, right = dense[segment], dense[segment + 1]
            x = left[0] + alpha * (right[0] - left[0])
            y = left[1] + alpha * (right[1] - left[1])
            motion_yaw = wrap_to_pi(
                left[2] + alpha * wrap_to_pi(right[2] - left[2])
            )
            output.append(TopologyPathPoint(x, y, motion_yaw, station))
        output[0] = TopologyPathPoint(
            dense[0][0], dense[0][1], wrap_to_pi(dense[0][2]), 0.0
        )
        output[-1] = TopologyPathPoint(
            dense[-1][0], dense[-1][1], wrap_to_pi(dense[-1][2]), total
        )
        return output

    def _inside_road(self, x: float, y: float) -> bool:
        tolerance = self.params.corridor_tolerance_m
        return any(x0 - tolerance <= x <= x1 + tolerance and y0 - tolerance <= y <= y1 + tolerance for x0, x1, y0, y1 in self._corridors)

    @staticmethod
    def _lane_yaw(lane: _Lane) -> float:
        return math.atan2(lane.vector[1], lane.vector[0])

    @staticmethod
    def _point_on_lane(lane: _Lane, station: float) -> tuple[float, float]:
        tx, ty = lane.vector
        return lane.start[0] + station * tx, lane.start[1] + station * ty

    def _fail(self, message: str):
        self.last_error = message
        return None
