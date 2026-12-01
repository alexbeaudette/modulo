"""Sensor-neutral, map-frame obstacle snapshots for execution supervision.

Adapters must transform observations at acquisition time and convert their
timestamps to one monotonic clock. Coverage means *verified detection coverage*,
including occlusion handling, not a sensor's nominal field of view. This module
does not infer free space from silence or an unqualified empty detection list.
"""
from dataclasses import dataclass
from math import cos, floor, isfinite, sin


def finite(name, value, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


@dataclass(frozen=True)
class Bounds:
    """Conservative axis-aligned enclosure, metres in the fixed map frame."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def __post_init__(self):
        for name in ("xmin", "ymin", "xmax", "ymax"):
            finite(name, getattr(self, name))
        if self.xmin >= self.xmax or self.ymin >= self.ymax:
            raise ValueError("Bounds must have positive width and height")

    def contains(self, other):
        return (self.xmin <= other.xmin and self.ymin <= other.ymin
                and self.xmax >= other.xmax and self.ymax >= other.ymax)

    def intersects(self, other):
        if isinstance(other, Circle):
            return other.intersects(self)
        return not (self.xmax < other.xmin or other.xmax < self.xmin
                    or self.ymax < other.ymin or other.ymax < self.ymin)

    def expanded(self, margin):
        finite("margin", margin, minimum=0)
        return Bounds(self.xmin-margin, self.ymin-margin, self.xmax+margin, self.ymax+margin)

    def translated(self, dx, dy):
        finite("dx", dx)
        finite("dy", dy)
        return Bounds(self.xmin+dx, self.ymin+dy, self.xmax+dx, self.ymax+dy)

    def union(self, other):
        return Bounds(min(self.xmin, other.xmin), min(self.ymin, other.ymin),
                      max(self.xmax, other.xmax), max(self.ymax, other.ymax))


@dataclass(frozen=True)
class Circle:
    """Map-frame disk; rectangle intersection excludes its bounding-box corners."""

    x: float
    y: float
    radius_m: float

    def __post_init__(self):
        finite('circle x', self.x)
        finite('circle y', self.y)
        finite('circle radius', self.radius_m, minimum=0)
        if self.radius_m == 0:
            raise ValueError('circle radius must be positive')

    @property
    def bounds(self):
        r = self.radius_m
        return Bounds(self.x-r, self.y-r, self.x+r, self.y+r)

    def intersects(self, bounds):
        dx = self.x-max(bounds.xmin, min(self.x, bounds.xmax))
        dy = self.y-max(bounds.ymin, min(self.y, bounds.ymax))
        return dx*dx+dy*dy <= self.radius_m*self.radius_m+1e-12

    def enclosing_strips(self, count=16):
        """Tight outer approximation for existing rectangular planner packets.

        Each strip encloses its portion of the disk. All planners can rasterize
        the circular occupancy without filling the corners of one large box.
        """
        r = self.radius_m
        for index in range(count):
            low = -r+2*r*index/count
            high = -r+2*r*(index+1)/count
            nearest = max(low, min(0., high))
            half_width = (max(0., r*r-nearest*nearest))**.5
            yield Bounds(self.x-half_width, self.y+low, self.x+half_width, self.y+high)


@dataclass(frozen=True)
class Obstacle:
    """Observed enclosure and constant velocity; uncertainty expands with time."""

    id: str
    bounds: Bounds
    vx: float = 0.0
    vy: float = 0.0
    uncertainty_m: float = 0.0
    uncertainty_rate_mps: float = 0.0

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id or not isinstance(self.bounds, Bounds):
            raise ValueError("Obstacle requires an ID and Bounds")
        for name in ("vx", "vy"):
            finite(name, getattr(self, name))
        for name in ("uncertainty_m", "uncertainty_rate_mps"):
            finite(name, getattr(self, name), minimum=0)

    def predicted(self, elapsed_s):
        finite("prediction elapsed time", elapsed_s, minimum=0)
        return self.bounds.translated(self.vx*elapsed_s, self.vy*elapsed_s).expanded(
            self.uncertainty_m+self.uncertainty_rate_mps*elapsed_s)


@dataclass(frozen=True)
class ObservationFrame:
    """Complete source snapshot over explicitly verified rectangular coverage.

    Missing IDs clear only where their predicted enclosure is wholly visible.
    Outside that coverage they remain unresolved until observed again or cleared
    by that same source. Other sources cannot erase them. All times are seconds
    in the execution clock; raw ROS/remote timestamps must be mapped by adapters.
    """

    source: str
    observed_at_s: float
    obstacles: tuple[Obstacle, ...]
    coverage: tuple[Bounds, ...]
    frame_id: str = "map"

    def __post_init__(self):
        if not isinstance(self.source, str) or not self.source or self.frame_id != "map":
            raise ValueError("Observations require a source and the map frame")
        finite("observation timestamp", self.observed_at_s, minimum=0)
        if not isinstance(self.obstacles, tuple) or not all(isinstance(o, Obstacle) for o in self.obstacles):
            raise ValueError("obstacles must be an immutable tuple of Obstacle")
        if len({o.id for o in self.obstacles}) != len(self.obstacles):
            raise ValueError("Duplicate obstacle IDs in source frame")
        if not isinstance(self.coverage, tuple) or not all(isinstance(b, Bounds) for b in self.coverage):
            raise ValueError("coverage must be an immutable tuple of Bounds")


@dataclass(frozen=True)
class TrackedObstacle:
    source: str
    obstacle: Obstacle
    observed_at_s: float

    def at(self, timestamp_s):
        return self.obstacle.predicted(timestamp_s-self.observed_at_s)


@dataclass(frozen=True)
class OccupancySnapshot:
    timestamp_s: float
    revision: int
    obstacles: tuple[TrackedObstacle, ...]
    coverage: tuple[Bounds, ...]
    issues: tuple[str, ...]

    @property
    def available(self):
        return not self.issues


class ObstacleLayer:
    """Union independent required sources without guessing object associations.

    Every registered source is required. Its timeout must bound acquisition age
    as well as receipt age. Never remove a required source to release a hold.
    All validation precedes mutation, so rejected frames cannot refresh health.
    """

    def __init__(self, source_timeouts_s):
        if not source_timeouts_s or any(not isinstance(s, str) or not s for s in source_timeouts_s):
            raise ValueError("Configure at least one named required source")
        for timeout in source_timeouts_s.values():
            finite("source timeout", timeout, minimum=0)
            if timeout == 0:
                raise ValueError("Source timeout must be positive")
        self.timeouts = dict(source_timeouts_s)
        self._frames = {}
        self._tracks = {}
        self._unresolved = {}
        self._clock = 0.0
        self.revision = 0

    def update(self, frame, *, received_at_s):
        if not isinstance(frame, ObservationFrame) or frame.source not in self.timeouts:
            raise ValueError("Observation source is not registered")
        finite("receipt timestamp", received_at_s, minimum=0)
        if received_at_s < self._clock or frame.observed_at_s > received_at_s:
            raise ValueError("Observation uses a future timestamp or reversed receipt clock")
        previous = self._frames.get(frame.source)
        if previous is not None and frame.observed_at_s <= previous[0].observed_at_s:
            raise ValueError("Source observation timestamps must increase")
        if received_at_s-frame.observed_at_s > self.timeouts[frame.source]:
            raise ValueError("Observation already stale at receipt")
        tracks = {o.id: TrackedObstacle(frame.source, o, frame.observed_at_s) for o in frame.obstacles}
        unresolved = set()
        for oid, old in self._tracks.get(frame.source, {}).items():
            if oid not in tracks and not any(b.contains(old.at(frame.observed_at_s)) for b in frame.coverage):
                tracks[oid] = old
                unresolved.add(oid)
        self._frames[frame.source] = frame, received_at_s
        self._tracks[frame.source] = tracks
        self._unresolved[frame.source] = unresolved
        self._clock = received_at_s
        self.revision += 1

    def snapshot(self, now_s):
        finite("snapshot timestamp", now_s, minimum=0)
        if now_s < self._clock:
            raise ValueError("Execution clock moved backwards")
        issues, coverage, obstacles = [], [], []
        for source, timeout in sorted(self.timeouts.items()):
            entry = self._frames.get(source)
            if entry is None:
                issues.append(f"missing:{source}")
                continue
            frame, received = entry
            if now_s-frame.observed_at_s > timeout or now_s-received > timeout:
                issues.append(f"stale:{source}")
            else:
                coverage.extend(frame.coverage)
            issues.extend(f"unresolved:{source}:{oid}" for oid in sorted(self._unresolved[source]))
            obstacles.extend(self._tracks[source][oid] for oid in sorted(self._tracks[source]))
        self._clock = now_s
        return OccupancySnapshot(now_s, self.revision, tuple(obstacles), tuple(coverage), tuple(issues))


@dataclass(frozen=True)
class GridSpec:
    """Fixed static grid registration; unknown and static occupancy are retained."""

    width: int
    height: int
    resolution_m: float
    origin_x: float
    origin_y: float
    origin_yaw: float = 0.0

    def __post_init__(self):
        for name in ("width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("Grid dimensions must be positive integers")
        finite("resolution", self.resolution_m, minimum=0)
        if self.resolution_m == 0:
            raise ValueError("Grid resolution must be positive")
        for name in ("origin_x", "origin_y", "origin_yaw"):
            finite(name, getattr(self, name))


def overlay_grid(static_data, grid, snapshot):
    """Return a conservative occupancy union without changing the static input.

    A fresh overlay does not certify free space; consumers must also inspect
    snapshot.available and coverage. Prediction/uncertainty enclosures may be
    larger than physical objects. AABB rasterization intentionally overfills.
    """
    if len(static_data) != grid.width*grid.height:
        raise ValueError("Static grid data size does not match registration")
    if any(isinstance(v, bool) or not isinstance(v, int) or not -1 <= v <= 100 for v in static_data):
        raise ValueError("Occupancy values must be integers in [-1, 100]")
    result = list(static_data)
    c, s, r = cos(grid.origin_yaw), sin(grid.origin_yaw), grid.resolution_m
    for track in snapshot.obstacles:
        box = track.at(snapshot.timestamp_s)
        corners = [(x-grid.origin_x, y-grid.origin_y)
                   for x in (box.xmin, box.xmax) for y in (box.ymin, box.ymax)]
        local = [((c*x+s*y)/r, (-s*x+c*y)/r) for x, y in corners]
        xs, ys = zip(*local)
        # Include both cells touching an exact boundary, including negative
        # world coordinates. Extra cells are conservative, never free evidence.
        left, right = floor(min(xs)-1e-10), floor(max(xs)+1e-10)
        bottom, top = floor(min(ys)-1e-10), floor(max(ys)+1e-10)
        for row in range(max(0, bottom), min(grid.height-1, top)+1):
            for column in range(max(0, left), min(grid.width-1, right)+1):
                result[row*grid.width+column] = 100
    return tuple(result)
