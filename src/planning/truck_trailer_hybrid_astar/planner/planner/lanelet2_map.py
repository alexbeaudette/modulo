"""Read an AgileX lanelet2 map (.osm) into the geometry the V5 planner needs.

The planner reads the same ``lanelet2_map.osm`` that AgileX's map loader
loads from ``map_path``. It uses only standard AgileX lanelet2 primitives
(agilex_lanelet2_extension), so a map drawn in Vector Map Builder or JOSM
works unchanged:

* ``type=lanelet`` relations: drivable area (left bound + reversed right bound).
* ``type=parking_lot`` polygons (ways): drivable area.
* ``type=parking_space`` ways with a ``width`` tag: one parking bay. As in
  ``lineStringWithWidthToPolygon`` (agilex_lanelet2_extension), the line is
  the bay centreline and ``width`` its full width. A closed parking_space way
  is used as the bay polygon directly.
* ``type=obstacle`` polygons (ways): hard obstacles (pillars, walls, ...).

Everything outside the drivable area (lanelets, parking lots and bays) is an
obstacle, the same rule AgileX's costmap generator applies outside parking
lots.

Optional tags on a ``parking_space`` way (ignored by AgileX itself):

* ``occupied=yes``: a parked trailer fills the bay; it becomes a hard obstacle.
* ``parking_type=test``: a taped box on open floor. Empty boxes can be crossed
  when manoeuvring to another destination. Occupancy still applies.
* ``parking_type=parallel``: V5's parallel-bay policy (either facing, either
  arrival gear) is used when this bay is the target.
* ``arrival_direction=forward|reverse``: fixes the final gear for this bay
  (overrides the planner's ``arrival_direction``, by default either gear).
* ``entry_yaw_rad``: direction of travel into a bay from the aisle. The
  requested parked heading determines whether the rig drives or backs in.

Node coordinates come from the ``local_x``/``local_y`` tags, which AgileX's
Local projector uses and Vector Map Builder writes for MGRS maps as well.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Point = tuple[float, float]
Polygon = tuple[Point, ...]

FREE = 0
OCCUPIED = 100
_NON_DRIVABLE_LANELET_SUBTYPES = frozenset({"crosswalk", "walkway"})


@dataclass(frozen=True)
class MapParkingSpace:
    """One lanelet2 ``parking_space`` bay."""

    space_id: str
    polygon: Polygon
    occupied: bool = False
    parking_type: str = ""
    arrival_direction: int | None = None
    entry_yaw_rad: float | None = None

    def arrival_for_heading(self, yaw, default):
        if self.entry_yaw_rad is not None:
            return 1 if math.cos(yaw - self.entry_yaw_rad) > 0 else -1
        return self.arrival_direction if self.arrival_direction is not None else default

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, self.polygon)


@dataclass(frozen=True)
class LaneletYardMap:
    """Planner view of a lanelet2 map: free space, bays and obstacles."""

    drivable: tuple[Polygon, ...]
    parking_spaces: tuple[MapParkingSpace, ...]
    obstacles: tuple[Polygon, ...]
    source: str = ""

    def space(self, space_id: str) -> MapParkingSpace:
        for space in self.parking_spaces:
            if space.space_id == space_id:
                return space
        raise KeyError(f"no parking_space with id {space_id!r}")

    def space_containing(self, x: float, y: float) -> MapParkingSpace | None:
        for space in self.parking_spaces:
            if space.contains(x, y):
                return space
        return None

    def bounds(self) -> tuple[float, float, float, float]:
        points = [point for polygon in self.drivable for point in polygon]
        points += [point for space in self.parking_spaces for point in space.polygon]
        if not points:
            raise ValueError("lanelet2 map has no drivable area (no lanelets, parking lots or parking spaces)")
        xs, ys = zip(*points)
        return min(xs), min(ys), max(xs), max(ys)


@dataclass(frozen=True)
class RasterGrid:
    """Row-major occupancy raster (``nav_msgs/OccupancyGrid`` layout)."""

    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    data: np.ndarray  # int8, shape (height, width), FREE or OCCUPIED


def load_lanelet2_map(path: str | Path) -> LaneletYardMap:
    """Parse a lanelet2 OSM file."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"lanelet2 map not found: {path}")
    root = ElementTree.parse(path).getroot()
    return parse_lanelet2_osm(root, source=str(path))


def parse_lanelet2_osm(root, source: str = "") -> LaneletYardMap:
    nodes: dict[str, Point] = {}
    for node in root.iter("node"):
        tags = _tags(node)
        if "local_x" not in tags or "local_y" not in tags:
            raise ValueError(
                f"lanelet2 node {node.get('id')} has no local_x/local_y tags; the planner reads map "
                "coordinates from them (AgileX Local projector / Vector Map Builder maps)"
            )
        nodes[node.get("id")] = (float(tags["local_x"]), float(tags["local_y"]))

    ways: dict[str, tuple[tuple[Point, ...], dict[str, str]]] = {}
    for way in root.iter("way"):
        refs = [nd.get("ref") for nd in way.iter("nd")]
        missing = [ref for ref in refs if ref not in nodes]
        if missing:
            raise ValueError(f"lanelet2 way {way.get('id')} references missing nodes {missing[:3]}")
        ways[way.get("id")] = (tuple(nodes[ref] for ref in refs), _tags(way))

    drivable: list[Polygon] = []
    for relation in root.iter("relation"):
        tags = _tags(relation)
        if tags.get("type") != "lanelet" or tags.get("subtype", "road") in _NON_DRIVABLE_LANELET_SUBTYPES:
            continue
        members = {member.get("role"): member.get("ref") for member in relation.iter("member")
                   if member.get("type") == "way"}
        if "left" not in members or "right" not in members:
            raise ValueError(f"lanelet {relation.get('id')} lacks a left or right bound")
        left = ways[members["left"]][0]
        right = ways[members["right"]][0]
        drivable.append(_open_ring(left + tuple(reversed(right))))

    spaces: list[MapParkingSpace] = []
    obstacles: list[Polygon] = []
    for way_id, (points, tags) in sorted(ways.items(), key=lambda item: int(item[0])):
        kind = tags.get("type", "")
        if kind == "parking_lot":
            drivable.append(_open_ring(points))
        elif kind == "obstacle":
            obstacles.append(_open_ring(points))
        elif kind == "parking_space":
            spaces.append(_parking_space(way_id, points, tags))
    for polygon in (*drivable, *obstacles):
        if len(polygon) < 3:
            raise ValueError("lanelet2 polygons need at least three distinct points")
    return LaneletYardMap(tuple(drivable), tuple(spaces), tuple(obstacles), source)


def _tags(element) -> dict[str, str]:
    return {tag.get("k"): tag.get("v") for tag in element.iter("tag")}


def _open_ring(points) -> Polygon:
    ring = [(float(x), float(y)) for x, y in points]
    if len(ring) > 1 and math.dist(ring[0], ring[-1]) < 1e-9:
        ring.pop()
    return tuple(ring)


def _parking_space(way_id: str, points, tags) -> MapParkingSpace:
    closed = len(points) > 3 and math.dist(points[0], points[-1]) < 1e-9
    if closed:
        polygon = _open_ring(points)
    else:
        if "width" not in tags:
            raise ValueError(f"parking_space {way_id} is an open linestring without a width tag")
        polygon = _linestring_with_width(points, float(tags["width"]))
    polygon = _convex_hull(polygon)
    arrival = tags.get("arrival_direction", "").strip().lower()
    if arrival not in {"", "forward", "reverse"}:
        raise ValueError(f"parking_space {way_id}: arrival_direction must be forward or reverse")
    kind = tags.get("parking_type", "").strip().lower()
    entry = float(tags["entry_yaw_rad"]) if tags.get("entry_yaw_rad") else None
    if entry is not None and (arrival or kind == "parallel" or not math.isfinite(entry)):
        raise ValueError(f"parking_space {way_id}: invalid or conflicting entry direction")
    return MapParkingSpace(
        space_id=str(way_id),
        polygon=polygon,
        occupied=tags.get("occupied", "no").strip().lower() in {"yes", "true", "1"},
        parking_type=kind,
        entry_yaw_rad=entry,
        arrival_direction={"": None, "forward": 1, "reverse": -1}[arrival],
    )


def _linestring_with_width(points, width: float) -> Polygon:
    """Offset a centreline by +-width/2 (agilex lineStringWithWidthToPolygon)."""

    if len(points) < 2 or width <= 0.0:
        raise ValueError("a parking_space linestring needs two points and a positive width")
    left, right = [], []
    for index, (x, y) in enumerate(points):
        ax, ay = points[max(0, index - 1)]
        bx, by = points[min(len(points) - 1, index + 1)]
        heading = math.atan2(by - ay, bx - ax)
        nx, ny = -math.sin(heading) * 0.5 * width, math.cos(heading) * 0.5 * width
        left.append((x + nx, y + ny))
        right.append((x - nx, y - ny))
    return tuple(right + list(reversed(left)))


def _convex_hull(points) -> Polygon:
    """Counter-clockwise convex hull (V5 treats parking spaces as convex)."""

    unique = sorted(set((round(x, 9), round(y, 9)) for x, y in points))
    if len(unique) < 3:
        raise ValueError("parking space polygon is degenerate")

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return tuple(lower[:-1] + upper[:-1])


def point_in_polygon(x: float, y: float, polygon: Polygon) -> bool:
    return bool(_inside_mask(np.array([x]), np.array([y]), polygon)[0])


def _inside_mask(xs: np.ndarray, ys: np.ndarray, polygon: Polygon) -> np.ndarray:
    """Even-odd point-in-polygon test for arbitrary (also non-convex) rings."""

    inside = np.zeros(xs.shape, dtype=bool)
    count = len(polygon)
    for index in range(count):
        ax, ay = polygon[index]
        bx, by = polygon[(index + 1) % count]
        if ay == by:
            continue
        crosses = (ay > ys) != (by > ys)
        x_cross = ax + (ys - ay) * (bx - ax) / (by - ay)
        inside ^= crosses & (xs < x_cross)
    return inside


def rasterize(yard_map: LaneletYardMap, resolution: float, *, padding: float = 1.0,
              occupied_space_ids=()) -> RasterGrid:
    """Occupancy raster: free inside the drivable area, occupied elsewhere.

    Cell centres decide membership. Occupied bays (``occupied=yes`` or listed in
    ``occupied_space_ids``) and obstacle polygons are occupied.
    """

    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("grid resolution must be finite and positive")
    x_min, y_min, x_max, y_max = yard_map.bounds()
    origin_x, origin_y = x_min - padding, y_min - padding
    width = int(math.ceil((x_max + padding - origin_x) / resolution))
    height = int(math.ceil((y_max + padding - origin_y) / resolution))
    free = np.zeros((height, width), dtype=bool)
    blocked = np.zeros((height, width), dtype=bool)
    occupied_ids = {str(value) for value in occupied_space_ids}
    unknown = occupied_ids - {space.space_id for space in yard_map.parking_spaces}
    if unknown:
        raise ValueError(f"occupied parking spaces not in the map: {sorted(unknown)}")
    for polygon in yard_map.drivable:
        _paint(free, polygon, origin_x, origin_y, resolution)
    for space in yard_map.parking_spaces:
        target = blocked if (space.occupied or space.space_id in occupied_ids) else free
        _paint(target, space.polygon, origin_x, origin_y, resolution)
    for polygon in yard_map.obstacles:
        _paint(blocked, polygon, origin_x, origin_y, resolution)
    data = np.where(free & ~blocked, FREE, OCCUPIED).astype(np.int8)
    return RasterGrid(width, height, float(resolution), origin_x, origin_y, data)


def _paint(mask: np.ndarray, polygon: Polygon, origin_x: float, origin_y: float, resolution: float) -> None:
    xs, ys = zip(*polygon)
    height, width = mask.shape
    c0 = max(0, int(math.floor((min(xs) - origin_x) / resolution)))
    c1 = min(width - 1, int(math.ceil((max(xs) - origin_x) / resolution)))
    r0 = max(0, int(math.floor((min(ys) - origin_y) / resolution)))
    r1 = min(height - 1, int(math.ceil((max(ys) - origin_y) / resolution)))
    if c0 > c1 or r0 > r1:
        return
    cx, cy = np.meshgrid(origin_x + (np.arange(c0, c1 + 1) + 0.5) * resolution,
                         origin_y + (np.arange(r0, r1 + 1) + 0.5) * resolution)
    mask[r0:r1 + 1, c0:c1 + 1] |= _inside_mask(cx, cy, polygon)


__all__ = [
    "FREE", "OCCUPIED", "LaneletYardMap", "MapParkingSpace", "RasterGrid", "load_lanelet2_map",
    "parse_lanelet2_osm", "point_in_polygon", "rasterize",
]
