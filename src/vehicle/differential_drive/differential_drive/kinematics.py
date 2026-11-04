"""ROS-free differential kinematics. Poses refer to the wheel axle midpoint."""
from dataclasses import dataclass
from math import cos, hypot, isfinite, pi, sin


def wrap(angle):
    return (angle + pi) % (2 * pi) - pi


@dataclass(frozen=True)
class Geometry:
    track_width: float = .585
    wheel_radius: float = .164
    length: float = 1.1
    width: float = .74
    rear_overhang: float = .55
    wheel_width: float = .12

    def __post_init__(self):
        if (not all(isfinite(v) and v > 0 for v in
                    (self.track_width, self.wheel_radius, self.length, self.width, self.wheel_width))
                or not 0 <= self.rear_overhang <= self.length):
            raise ValueError("Invalid differential geometry")

    @property
    def radius(self):
        # Include wheels, and an axle which may not be at the body centre.
        return hypot(max(self.rear_overhang, self.length - self.rear_overhang),
                     max(self.width, self.track_width + self.wheel_width) / 2)

    def rpm(self, velocity, yaw_rate, limit=150.):
        if not all(isfinite(v) for v in (velocity, yaw_rate, limit)) or limit <= 0:
            raise ValueError("Invalid wheel command")
        factor = 60 / (2 * pi * self.wheel_radius)
        left = (velocity - self.track_width * yaw_rate / 2) * factor
        right = (velocity + self.track_width * yaw_rate / 2) * factor
        scale = max(1., abs(left) / limit, abs(right) / limit)
        return left / scale, right / scale

    def twist(self, left_rpm, right_rpm):
        factor = 2 * pi * self.wheel_radius / 60
        return (left_rpm + right_rpm) * factor / 2, (right_rpm - left_rpm) * factor / self.track_width


def integrate(pose, distance, heading_change):
    """Exact constant-curvature integration, including a pure rotation."""
    x, y, yaw = pose
    half = heading_change / 2
    chord = distance * (sin(half) / half if abs(half) > 1e-9 else 1.)
    return x + chord * cos(yaw + half), y + chord * sin(yaw + half), wrap(yaw + heading_change)


class WheelOdometry:
    """Pair alternating, cached centimetre positions; never derive pose from RPM.

    Firmware provides no sample index/timestamps. Integrating every two replies
    avoids interpreting each single-wheel update as a separate physical turn.
    The pair still has up to one serial-period skew; this is dead reckoning.
    """
    def __init__(self, geometry=Geometry(), *, swap_wheels=True,
                 left_feedback_sign=-1., right_feedback_sign=1., max_wheel_speed=5., timeout=.5):
        self.geometry = geometry
        if left_feedback_sign not in (-1., 1.) or right_feedback_sign not in (-1., 1.):
            raise ValueError("Wheel feedback signs must be +1 or -1")
        self.swap = swap_wheels
        self.signs = left_feedback_sign, right_feedback_sign
        self.max_speed, self.timeout = max_wheel_speed, timeout
        self.pose = (0., 0., 0.)
        self.velocity = self.yaw_rate = 0.
        self.previous = None
        self.pending = 0
        self.last_receive = None
        self.ready = False

    def invalidate(self):
        self.previous, self.last_receive = None, None
        self.pending, self.ready = 0, False
        self.velocity = self.yaw_rate = 0.

    def reset(self, pose):
        if not all(isfinite(v) for v in pose):
            raise ValueError("Initial pose must be finite")
        self.pose = tuple(pose)
        self.invalidate()

    def update(self, first_cm, second_cm, now, position_ok=True):
        if not position_ok or not all(isfinite(v) for v in (first_cm, second_cm, now)):
            self.invalidate()
            return False
        if self.last_receive is not None and not 0 < now - self.last_receive <= self.timeout:
            self.invalidate()
        self.last_receive = now
        values = (second_cm, first_cm) if self.swap else (first_cm, second_cm)
        wheels = tuple(v * sign * .01 for v, sign in zip(values, self.signs))
        self.pending += 1
        if self.pending < 2:
            return False
        self.pending = 0
        if self.previous is None:
            self.previous = (*wheels, now)
            return False
        left, right, at = self.previous
        dt = now - at
        dl, dr = wheels[0] - left, wheels[1] - right
        self.previous = (*wheels, now)
        # Encoder resets/implausible jumps lose readiness and establish a new
        # baseline. Preserve the world pose instead of teleporting the robot.
        if dt <= 0 or max(abs(dl), abs(dr)) > self.max_speed * dt + .02:
            self.invalidate()
            return False
        distance, angle = (dl + dr) / 2, (dr - dl) / self.geometry.track_width
        self.pose = integrate(self.pose, distance, angle)
        self.velocity, self.yaw_rate = distance / dt, angle / dt
        self.ready = True
        return True


class Simulation:
    def __init__(self, geometry=Geometry(), *, max_speed=.5, max_yaw_rate=pi / 2,
                 acceleration=.5, angular_acceleration=2., max_rpm=150., timeout=.3):
        self.geometry = geometry
        self.max_speed, self.max_yaw_rate = max_speed, max_yaw_rate
        self.acceleration, self.angular_acceleration = acceleration, angular_acceleration
        self.max_rpm, self.timeout = max_rpm, timeout
        self.reset((0., 0., 0.))

    def reset(self, pose):
        self.pose = tuple(pose)
        self.velocity = self.yaw_rate = 0.
        self.target = (0., 0.)
        self.age = self.timeout + 1

    def command(self, velocity, yaw_rate):
        if not all(isfinite(v) for v in (velocity, yaw_rate)):
            velocity = yaw_rate = 0.
        velocity = max(-self.max_speed, min(self.max_speed, velocity))
        yaw_rate = max(-self.max_yaw_rate, min(self.max_yaw_rate, yaw_rate))
        self.target = self.geometry.twist(*self.geometry.rpm(velocity, yaw_rate, self.max_rpm))
        self.age = 0.

    def step(self, dt):
        self.age += dt
        target = self.target if self.age <= self.timeout else (0., 0.)
        approach = lambda v, t, a: v + max(-a * dt, min(a * dt, t - v))
        v = approach(self.velocity, target[0], self.acceleration)
        w = approach(self.yaw_rate, target[1], self.angular_acceleration)
        self.pose = integrate(self.pose, (self.velocity + v) * dt / 2, (self.yaw_rate + w) * dt / 2)
        self.velocity, self.yaw_rate = v, w
