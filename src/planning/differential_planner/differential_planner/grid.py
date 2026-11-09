"""Conservative circular-footprint maps; unknown and out-of-map space is blocked."""
from dataclasses import dataclass
from math import atan2, ceil, cos, floor, hypot, isfinite, sin
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass
class Grid:
    blocked: np.ndarray
    resolution: float
    origin: tuple = (0., 0., 0.)

    def __post_init__(self):
        self.blocked = np.asarray(self.blocked, dtype=bool)
        if (self.blocked.ndim != 2 or not self.blocked.size or not isfinite(self.resolution)
                or self.resolution <= 0 or len(self.origin) != 3 or not all(map(isfinite, self.origin))):
            raise ValueError("Invalid occupancy grid")

    def cell(self, point):
        x, y = point[0] - self.origin[0], point[1] - self.origin[1]
        c, s = cos(self.origin[2]), sin(self.origin[2])
        return floor((c * x + s * y) / self.resolution), floor((-s * x + c * y) / self.resolution)

    def point(self, cell):
        x, y = (cell[0] + .5) * self.resolution, (cell[1] + .5) * self.resolution
        c, s = cos(self.origin[2]), sin(self.origin[2])
        return self.origin[0] + c * x - s * y, self.origin[1] + s * x + c * y

    def free_cell(self, cell):
        x, y = cell
        return 0 <= y < self.blocked.shape[0] and 0 <= x < self.blocked.shape[1] and not self.blocked[y, x]

    def free(self, point):
        return all(map(isfinite, point[:2])) and self.free_cell(self.cell(point))

    def line_free(self, start, end):
        # Inflation includes a full cell diagonal, covering the small gap
        # between these samples as well as obstacle cell area.
        count = max(1, ceil(hypot(end[0] - start[0], end[1] - start[1]) / (self.resolution / 3)))
        return all(self.free((start[0] + (end[0] - start[0]) * i / count,
                              start[1] + (end[1] - start[1]) * i / count)) for i in range(count + 1))

    def inflated(self, radius):
        if not isfinite(radius) or radius < 0:
            raise ValueError("Invalid footprint radius")
        # Pad explicitly: map boundaries are obstacles even on all-free maps.
        distance = distance_transform_edt(np.pad(~self.blocked, 1))[1:-1, 1:-1] * self.resolution
        return Grid(distance <= radius + self.resolution * 2 ** .5, self.resolution, self.origin)

    def refined(self, resolution):
        """Subdivide without inventing free space; live rays can refine it later."""
        if not isfinite(resolution) or resolution <= 0:
            raise ValueError("Invalid grid resolution")
        factor = max(1, ceil(self.resolution / resolution))
        return Grid(np.repeat(np.repeat(self.blocked, factor, axis=0), factor, axis=1),
                    self.resolution / factor, self.origin)


class FootprintGrid:
    """Uninflated physical occupancy checked against an oriented body and wheels."""
    def __init__(self, grid, geometry, margin=.08):
        if not isfinite(margin) or margin < 0:
            raise ValueError("Invalid collision margin")
        self.grid, self.geometry, self.margin = grid, geometry, margin
        self.resolution, self.origin, self.blocked = grid.resolution, grid.origin, grid.blocked
        self.front = max(geometry.length - geometry.rear_overhang, geometry.wheel_radius) + margin
        self.rear = max(geometry.rear_overhang, geometry.wheel_radius) + margin
        self.half_width = max(geometry.width, geometry.track_width + geometry.wheel_width) / 2 + margin
        self.radius = hypot(max(self.front, self.rear), self.half_width)

    def free(self, pose):
        if len(pose) != 3 or not all(map(isfinite, pose)):
            return False
        # Transform to grid coordinates, including rotated occupancy origins.
        x, y = pose[0] - self.origin[0], pose[1] - self.origin[1]
        c, s = cos(self.origin[2]), sin(self.origin[2])
        x, y = c * x + s * y, -s * x + c * y
        yaw = pose[2] - self.origin[2]
        c, s = cos(yaw), sin(yaw)
        corners = np.array([[-self.rear, -self.half_width], [self.front, -self.half_width],
                            [self.front, self.half_width], [-self.rear, self.half_width]])
        corners = corners @ np.array([[c, s], [-s, c]]) + [x, y]
        if (np.any(corners.min(0) < 0) or
                np.any(corners.max(0) >= np.array(self.blocked.shape[::-1]) * self.resolution)):
            return False
        # Separating-axis test against each complete square cell. Include
        # obstacle area without adding a circular raster margin to the body.
        half_cell = self.resolution / 2
        padding = half_cell * (abs(c) + abs(s))
        lo = np.maximum(np.floor((corners.min(0) - padding) / self.resolution).astype(int), 0)
        hi = np.minimum(np.floor((corners.max(0) + padding) / self.resolution).astype(int) + 1,
                        self.blocked.shape[::-1])
        rows, columns = np.nonzero(self.blocked[lo[1]:hi[1], lo[0]:hi[0]])
        dx, dy = (columns + lo[0] + .5) * self.resolution - x, (rows + lo[1] + .5) * self.resolution - y
        longitudinal, lateral = c * dx + s * dy, -s * dx + c * dy
        return not np.any((longitudinal >= -self.rear - padding) & (longitudinal <= self.front + padding)
                          & (np.abs(lateral) <= self.half_width + padding)
                          & (dx >= corners[:, 0].min() - x - half_cell)
                          & (dx <= corners[:, 0].max() - x + half_cell)
                          & (dy >= corners[:, 1].min() - y - half_cell)
                          & (dy <= corners[:, 1].max() - y + half_cell))

    def motion_free(self, start, end):
        angle = atan2(sin(end[2] - start[2]), cos(end[2] - start[2]))
        travel = hypot(end[0] - start[0], end[1] - start[1]) + self.radius * abs(angle)
        count = max(1, ceil(travel / (self.resolution / 3)))
        return all(self.free((start[0] + (end[0] - start[0]) * i / count,
                              start[1] + (end[1] - start[1]) * i / count,
                              start[2] + angle * i / count)) for i in range(count + 1))

    def leg_free(self, start, end, final_yaw=None):
        yaw = atan2(end[1] - start[1], end[0] - start[0]) if hypot(end[0] - start[0], end[1] - start[1]) > 1e-9 else start[2]
        departure, arrival = (*start[:2], yaw), (*end[:2], yaw)
        return (self.motion_free(start, departure) and self.motion_free(departure, arrival)
                and (final_yaw is None or self.motion_free(arrival, (*end[:2], final_yaw))))


def _fill(grid, polygon, value):
    if len(polygon) < 3:
        return
    points = np.asarray(polygon, dtype=float)
    low = np.floor((points.min(axis=0) - grid.origin[:2]) / grid.resolution).astype(int)
    high = np.ceil((points.max(axis=0) - grid.origin[:2]) / grid.resolution).astype(int)
    x0, y0 = np.maximum(low, 0)
    x1, y1 = np.minimum(high + 1, grid.blocked.shape[::-1])
    if x1 <= x0 or y1 <= y0:
        return
    x, y = np.meshgrid(grid.origin[0] + (np.arange(x0, x1) + .5) * grid.resolution,
                       grid.origin[1] + (np.arange(y0, y1) + .5) * grid.resolution)
    inside = np.zeros(x.shape, dtype=bool)
    previous = points[-1]
    for current in points:
        ax, ay = previous
        bx, by = current
        if abs(by - ay) > 1e-12:
            inside ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
        previous = current
    view = grid.blocked[y0:y1, x0:x1]
    view[inside] = value


def load_osm(path, resolution=.05):
    root = ET.parse(path).getroot()
    tags = lambda element: {tag.attrib["k"]: tag.attrib["v"] for tag in element.findall("tag")}
    nodes = {}
    for node in root.findall("node"):
        t = tags(node)
        if "local_x" in t and "local_y" in t:
            nodes[node.attrib["id"]] = float(t["local_x"]), float(t["local_y"])
    ways = {}
    for way in root.findall("way"):
        refs = [node.attrib["ref"] for node in way.findall("nd")]
        if refs and all(ref in nodes for ref in refs):
            ways[way.attrib["id"]] = [nodes[ref] for ref in refs], tags(way), refs[0] == refs[-1]
    areas, obstacles, lines = [], [], []
    for relation in root.findall("relation"):
        t = tags(relation)
        if t.get("type") != "lanelet" or t.get("subtype") in ("crosswalk", "walkway"):
            continue
        bounds = {member.attrib.get("role"): ways.get(member.attrib.get("ref"))
                  for member in relation.findall("member") if member.attrib.get("type") == "way"}
        if bounds.get("left") and bounds.get("right"):
            left, right = bounds["left"][0], bounds["right"][0]
            # Accept opposite digitization directions too.
            if hypot(left[0][0] - right[0][0], left[0][1] - right[0][1]) > hypot(
                    left[0][0] - right[-1][0], left[0][1] - right[-1][1]):
                right = right[::-1]
            areas.append(left + right[::-1])
    for points, t, closed in ways.values():
        kind = t.get("type")
        if kind in ("parking_lot", "parking_space"):
            if not closed and kind == "parking_space" and "width" in t:
                # A width-tagged parking centreline is a sequence of rectangles.
                polygons = []
                for a, b in zip(points, points[1:]):
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    length = hypot(dx, dy)
                    if length > 0:
                        nx, ny = -dy / length * float(t["width"]) / 2, dx / length * float(t["width"]) / 2
                        polygons.append([(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny),
                                         (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)])
            else:
                polygons = [points]
            areas.extend(polygons)
            if t.get("occupied") in ("yes", "true", "1"):
                obstacles.extend(polygons)
        elif kind == "obstacle":
            (obstacles if closed else lines).append(points)
    if not areas:
        raise ValueError(f"No reviewed drivable areas in {path}")
    all_points = np.asarray([point for area in areas for point in area])
    if not np.isfinite(all_points).all():
        raise ValueError("Nonfinite map coordinates")
    low, high = all_points.min(axis=0) - 1., all_points.max(axis=0) + 1.
    width, height = np.ceil((high - low) / resolution).astype(int)
    if width * height > 10_000_000:
        raise ValueError("Map exceeds 10 million cells; increase resolution")
    grid = Grid(np.ones((height, width), dtype=bool), resolution, (*map(float, low), 0.))
    for area in areas:
        _fill(grid, area, False)
    for area in obstacles:
        _fill(grid, area, True)
    for line in lines:
        for a, b in zip(line, line[1:]):
            count = max(1, ceil(hypot(b[0] - a[0], b[1] - a[1]) / (resolution / 3)))
            for i in range(count + 1):
                cell = grid.cell((a[0] + (b[0] - a[0]) * i / count, a[1] + (b[1] - a[1]) * i / count))
                x, y = cell
                if 0 <= y < height and 0 <= x < width:
                    grid.blocked[y, x] = True
    return grid


def load_map(path, resolution=.05):
    path = Path(path)
    if path.suffix == ".osm":
        return load_osm(path, resolution)
    import yaml
    from PIL import Image
    data = yaml.safe_load(path.read_text())
    pixels = np.asarray(Image.open(path.parent / data["image"]).convert("L"), dtype=float)[::-1] / 255
    probability = pixels if data.get("negate", 0) else 1 - pixels
    # Both unknown and occupied cells are blocked.
    return Grid(probability >= float(data.get("free_thresh", .196)), float(data["resolution"]),
                tuple(map(float, data.get("origin", [0, 0, 0]))))
