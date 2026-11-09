"""ROS-free forward path follower; all velocities use the axle midpoint."""
from dataclasses import dataclass
from bisect import bisect_right
from math import atan2, ceil, cos, hypot, isfinite, sin, sqrt

from differential_drive.kinematics import integrate, wrap


@dataclass(frozen=True)
class Parameters:
    max_speed: float = .5
    max_yaw_rate: float = 1.5707963267948966
    acceleration: float = .5
    angular_acceleration: float = 2.
    lookahead: float = .35
    heading_gain: float = 2.
    position_tolerance: float = .04
    yaw_tolerance: float = .04
    align_tolerance: float = .10
    realign_angle: float = 1.75
    stop_at_corners: bool = False

    def __post_init__(self):
        if (type(self.stop_at_corners) is not bool or
                not all(isfinite(v) and v > 0 for key, v in self.__dict__.items() if key != "stop_at_corners")):
            raise ValueError("Controller parameters must be finite and positive")


class Follower:
    def __init__(self, parameters=Parameters()):
        self.p = parameters
        self.path = ()
        self.index = 0
        self.phase = "idle"
        self.identity = None
        self.progress, self.stations = 0., ()
        self.last_command = (0., 0.)

    def clear(self):
        self.path, self.identity = (), None
        self.phase = "idle"
        self.progress, self.stations = 0., ()
        self.last_command = (0., 0.)

    def set_path(self, points):
        identity = tuple(tuple(point) for point in points)
        if not identity:
            self.clear()
            return
        if any(len(point) != 3 or not all(map(isfinite, point)) for point in identity):
            self.clear()
            raise ValueError("Invalid path")
        if identity == self.identity:
            return
        self.identity = identity
        # Remove duplicate positions, retaining the last orientation.
        path = []
        for point in identity:
            if path and hypot(point[0] - path[-1][0], point[1] - path[-1][1]) < 1e-6:
                path[-1] = point
            else:
                path.append(point)
        self.path = tuple(path)
        stations = [0.]
        for start, end in zip(path, path[1:]):
            stations.append(stations[-1] + hypot(end[0] - start[0], end[1] - start[1]))
        self.progress, self.stations = 0., tuple(stations)
        self.index = min(1, len(path) - 1)
        self.phase = "align"
        self.last_command = (0., 0.)

    def _rotate(self, error, velocity, yaw_rate, dt):
        if abs(velocity) > .025:
            return 0., 0.
        p = self.p
        target = max(-p.max_yaw_rate, min(p.max_yaw_rate, p.heading_gain * error))
        change = p.angular_acceleration * dt
        previous = self.last_command[1]
        return 0., previous + max(-change, min(change, target - previous))

    def _project(self, pose):
        """Advance locally along the route without jumping across a loop."""
        best = None
        for index in range(max(1, self.index - 1), len(self.path)):
            if self.stations[index - 1] > self.progress + max(2 * self.p.lookahead, .5):
                break
            a, b = self.path[index - 1], self.path[index]
            length = self.stations[index] - self.stations[index - 1]
            dx, dy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
            along = max(0., min(length, (pose[0] - a[0]) * dx + (pose[1] - a[1]) * dy))
            station = self.stations[index - 1] + along
            if station < self.progress - .1:
                continue
            distance = hypot(pose[0] - a[0] - along * dx, pose[1] - a[1] - along * dy)
            candidate = distance, station
            if best is None or candidate < best:
                best = candidate
        if best is not None:
            self.progress = max(self.progress, best[1])
        self.index = min(max(1, bisect_right(self.stations, self.progress)), len(self.path) - 1)

    def _target(self, lookahead):
        station = min(self.stations[-1], self.progress + lookahead)
        index = min(max(1, bisect_right(self.stations, station)), len(self.path) - 1)
        if index == 0:
            return self.path[0][:2]
        start, end = self.path[index - 1], self.path[index]
        fraction = (station - self.stations[index - 1]) / (self.stations[index] - self.stations[index - 1])
        return start[0] + fraction * (end[0] - start[0]), start[1] + fraction * (end[1] - start[1])

    def command(self, pose, velocity=0., yaw_rate=0., dt=.05, collision_check=None):
        # Slew the request across control ticks. Encoder feedback can remain
        # zero for several ticks (10 Hz alternating centimetre positions).
        # Restarting from that measurement pins startup to acceleration * dt.
        self.last_command = self._command(pose, velocity, yaw_rate, dt, collision_check)
        return self.last_command

    def _command(self, pose, velocity, yaw_rate, dt, collision_check):
        if self.p.stop_at_corners:
            return self._stopped_command(pose, velocity, yaw_rate, dt)
        if not all(map(isfinite, (*pose, velocity, yaw_rate, dt))) or dt <= 0:
            self.clear()
            return 0., 0.
        if not self.path or self.phase == "done":
            return 0., 0.
        p = self.p
        self._project(pose)
        x, y, yaw = pose
        end = self.path[-1]
        distance = hypot(end[0] - x, end[1] - y)
        if distance <= p.position_tolerance and self.progress >= self.stations[-1] - p.lookahead:
            if abs(velocity) > .025:
                return 0., 0.
            self.phase = "finish"
            error = wrap(end[2] - yaw)
            if abs(error) <= p.yaw_tolerance:
                if abs(yaw_rate) < .05:
                    self.phase = "done"
                return 0., 0.
            return self._rotate(error, velocity, yaw_rate, dt)
        tx, ty = self._target(p.lookahead)
        error = wrap(atan2(ty - y, tx - x) - yaw)
        # Ordinary bends and initial misalignment are tracked with v and omega
        # together. A target substantially behind the robot still needs a pivot.
        if abs(error) > p.realign_angle:
            self.phase = "align"
            return self._rotate(error, velocity, yaw_rate, dt)
        self.phase = "track"
        remaining = max(distance, self.stations[-1] - self.progress) - p.position_tolerance / 2
        stopping_speed = p.acceleration / 2 * (sqrt(.3 ** 2 + 4 * max(0., remaining) / p.acceleration) - .3)
        for speed_scale in (1., .5, .25, .1):
            for lookahead_scale in (1., .5, .25, .125):
                tx, ty = self._target(p.lookahead * lookahead_scale)
                tx, ty = tx - x, ty - y
                lateral = -sin(yaw) * tx + cos(yaw) * ty
                curvature = 2 * lateral / max(tx * tx + ty * ty, 1e-8)
                desired = min(p.max_speed, stopping_speed,
                              p.max_yaw_rate / max(abs(curvature), 1e-8),
                              p.max_speed / (1 + abs(curvature) * .5))
                v = max(0., min(desired * speed_scale, self.last_command[0] + p.acceleration * dt))
                angular_change = p.angular_acceleration * dt
                previous = self.last_command[1]
                w = previous + max(-angular_change, min(angular_change, v * curvature - previous))
                w = max(-p.max_yaw_rate, min(p.max_yaw_rate, w))
                if collision_check is None or collision_check(v, w):
                    return v, w
        self.phase = "blocked"
        return 0., 0.

    def _stopped_command(self, pose, velocity=0., yaw_rate=0., dt=.05):
        if not all(map(isfinite, (*pose, velocity, yaw_rate, dt))) or dt <= 0:
            self.clear()
            return 0., 0.
        if not self.path or self.phase == "done":
            return 0., 0.
        p = self.p
        x, y, yaw = pose
        end = self.path[self.index]
        distance = hypot(end[0] - x, end[1] - y)
        if distance <= p.position_tolerance:
            if abs(velocity) > .025:
                return 0., 0.
            if self.index < len(self.path) - 1:
                if abs(yaw_rate) > .05:
                    return 0., 0.
                self.index += 1
                self.phase = "align"
                return 0., 0.
            self.phase = "finish"
            error = wrap(end[2] - yaw)
            if abs(error) <= p.yaw_tolerance:
                if abs(yaw_rate) < .05:
                    self.phase = "done"
                return 0., 0.
            return self._rotate(error, velocity, yaw_rate, dt)
        start = self.path[max(0, self.index - 1)]
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = hypot(dx, dy)
        if length > 1e-6:
            projection = max(0., min(length, ((x - start[0]) * dx + (y - start[1]) * dy) / length))
            station = min(length, projection + p.lookahead)
            target = start[0] + station * dx / length, start[1] + station * dy / length
        else:
            target = end[:2]
        tx, ty = target[0] - x, target[1] - y
        error = wrap(atan2(ty, tx) - yaw)
        if self.phase == "finish" or abs(error) > p.realign_angle:
            self.phase = "align"
        if self.phase == "align":
            if abs(error) > p.align_tolerance or abs(yaw_rate) > .10 or abs(velocity) > .025:
                return self._rotate(error, velocity, yaw_rate, dt)
            self.phase = "track"
        # The lookahead never crosses a corner: each line ends at a measured stop.
        lateral = -sin(yaw) * tx + cos(yaw) * ty
        curvature = 2 * lateral / max(tx * tx + ty * ty, 1e-8)
        remaining = max(0., distance - p.position_tolerance / 2)
        # Keep the entire reaction/braking sweep on this segment, including
        # when the path turns just before an obstacle.
        stopping_speed = p.acceleration / 2 * (sqrt(.3 ** 2 + 4 * remaining / p.acceleration) - .3)
        desired = min(p.max_speed, stopping_speed,
                      p.max_yaw_rate / max(abs(curvature), 1e-8),
                      p.max_speed / (1 + abs(curvature) * .5))
        # Increase speed gradually; reductions and stopping take precedence.
        velocity_command = max(0., min(desired, self.last_command[0] + p.acceleration * dt))
        angular_change = p.angular_acceleration * dt
        previous = self.last_command[1]
        angular_command = previous + max(-angular_change, min(angular_change, velocity_command * curvature - previous))
        return velocity_command, max(-p.max_yaw_rate, min(p.max_yaw_rate, angular_command))


def sweep(pose, velocity, yaw_rate, acceleration=.5, resolution=.05, angular_acceleration=2.):
    """Conservative constant-speed sweep covering reaction + braking distance."""
    horizon = .3 + max(abs(velocity) / acceleration, abs(yaw_rate) / angular_acceleration)
    count = max(1, ceil(max(abs(velocity) * horizon / (resolution / 3), horizon / .05)))
    return [integrate(pose, velocity * horizon * i / count, yaw_rate * horizon * i / count)
            for i in range(count + 1)]


def collision_source(grid, pose, velocity, yaw_rate, *, acceleration=.5, angular_acceleration=2., obstacles=(), radius=0.):
    """Blocking input for the reaction/braking sweep, or None when clear."""
    points = sweep(pose, velocity, yaw_rate, acceleration, grid.resolution, angular_acceleration)
    if not all(grid.free(point) for point in points):
        return "map"
    if hasattr(grid, "motion_free"):
        if not all(grid.motion_free(a, b) for a, b in zip(points, points[1:])):
            return "map"
        # Check the same oriented body against live LiDAR. The circumscribed
        # radius is only a query bound; nearby side walls need not block travel.
        for point in points:
            nearby = ([obstacles.data[i] for i in obstacles.query_ball_point(point[:2], grid.radius)]
                      if hasattr(obstacles, "query_ball_point") else obstacles)
            c, s = cos(point[2]), sin(point[2])
            for x, y in nearby:
                dx, dy = x - point[0], y - point[1]
                longitudinal, lateral = c * dx + s * dy, -s * dx + c * dy
                if -grid.rear <= longitudinal <= grid.front and abs(lateral) <= grid.half_width:
                    return "lidar"
        return None
    if hasattr(obstacles, "query"):
        return None if (obstacles.query([point[:2] for point in points])[0] > radius).all() else "lidar"
    return "lidar" if any(hypot(point[0] - x, point[1] - y) <= radius
                          for point in points for x, y in obstacles) else None


def collision_free(grid, pose, velocity, yaw_rate, *, acceleration=.5, angular_acceleration=2., obstacles=(), radius=0.):
    return collision_source(grid, pose, velocity, yaw_rate, acceleration=acceleration,
                            angular_acceleration=angular_acceleration, obstacles=obstacles, radius=radius) is None
