"""Visualization data for modulo: drives the vehicle model, the goal preview and the reference path.

  /localization/kinematic_state, steering, trailer state -> /joint_states
  /planning/mission_planning/goal                       -> TF map -> goal/base_link
  /planning/planner/trajectory, /planning/hybrid_astar/path -> /viz/truck_reference
  missing or stale hitch angle                          -> /viz/vehicle (red trailer box)

robot_state_publisher turns the joint states into TF for agilex_description's
model: Ackermann front-wheel steering, wheels rolling with the odometry speed,
and the trailer on the hitch angle. A second, static copy of the model under
the goal/ frame prefix previews the goal; with a trailer, the goal is the
trailer rear axle, so the preview puts a straight truck-trailer behind it.

Everything is published per odometry sample with that sample's timestamp, so
the model never runs ahead of or behind the vehicle pose. The trailer box
turns red when the hitch angle is missing or stale, which is also when the
truck-trailer MPC safe-stops.
"""

from __future__ import annotations

import math

import rclpy
from rclpy.node import Node

STEER_JOINTS = ("front_left_steer", "front_right_steer")
WHEEL_JOINTS = ("rear_left_wheel_spin", "rear_right_wheel_spin",
                "front_left_wheel_spin", "front_right_wheel_spin")


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _quaternion(yaw: float):
    from geometry_msgs.msg import Quaternion

    return Quaternion(z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0))


def ackermann_angles(steering: float, wheelbase: float, track: float) -> tuple[float, float]:
    """Left and right tire angles for a bicycle-model steering angle (+left)."""
    t = math.tan(steering)
    return (math.atan2(wheelbase * t, wheelbase - track / 2.0 * t),
            math.atan2(wheelbase * t, wheelbase + track / 2.0 * t))


def wheel_speeds(speed: float, steering: float, wheelbase: float, track: float) -> tuple[float, ...]:
    """Ground speed of each wheel, in WHEEL_JOINTS order, from the rear-axle speed."""
    curvature = math.tan(steering) / wheelbase
    rear = (speed * (1.0 - track / 2.0 * curvature), speed * (1.0 + track / 2.0 * curvature))
    left, right = ackermann_angles(steering, wheelbase, track)
    # Each front wheel is as far from the turn centre as its rear wheel, over cos(angle).
    return (*rear, rear[0] / math.cos(left), rear[1] / math.cos(right))


class VizNode(Node):
    def __init__(self) -> None:
        super().__init__("agilex_viz")
        defaults = {
            "trailer": True,
            "kinematics": "ackermann",
            "trailer_state_timeout_s": 1.0,
            # Hunter model (agilex_description), base_link at the rear-axle centre.
            "wheelbase": 0.65,
            "track_width": 0.585,
            "wheel_radius": 0.164,
            # Trailer: hitch behind the rear axle, then the body measured from the hitch.
            "hitch_offset": 0.28,
            "trailer_front_overhang": 0.395,
            "trailer_wheelbase": 2.75,
            "trailer_rear_overhang": 0.51,
            "trailer_width": 0.62,
            "goal_frame_prefix": "goal/",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.p = {name: self.get_parameter(name).value for name in defaults}

        from agilex_msgs.msg import SteeringReport, Trajectory, TrailerState
        from geometry_msgs.msg import PoseStamped, TransformStamped
        from nav_msgs.msg import Odometry, Path
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import JointState
        from tf2_ros import TransformBroadcaster
        from visualization_msgs.msg import Marker, MarkerArray

        self._Marker, self._MarkerArray, self._Path = Marker, MarkerArray, Path
        self._JointState, self._Transform = JointState, TransformStamped
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Odometry, "/localization/kinematic_state", self._on_odometry, 1)
        self.create_subscription(SteeringReport, "/vehicle/status/steering_status", self._on_steering, 1)
        self.create_subscription(TrailerState, "/vehicle/trailer_state", self._on_trailer, 1)
        self.create_subscription(PoseStamped, "/planning/mission_planning/goal", self._on_goal, 1)
        self.create_subscription(Trajectory, "/planning/planner/trajectory", self._on_trajectory, latched)
        self._joint_pub = self.create_publisher(JointState, "/joint_states", 1)
        self._marker_pub = self.create_publisher(MarkerArray, "/viz/vehicle", 1)
        self._path_pub = self.create_publisher(Path, "/viz/truck_reference", latched)
        self.create_subscription(Path, "/planning/hybrid_astar/path", self._path_pub.publish, latched)
        self.create_subscription(Path, "/planning/differential/path", self._path_pub.publish, latched)
        self._tf = TransformBroadcaster(self)
        self._steering = 0.0
        self._hitch: float | None = None
        self._hitch_s: float | None = None
        self._goal = None
        self._last_stamp_s: float | None = None
        self._spin = [0.0] * len(WHEEL_JOINTS)

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1.0e-9

    def _on_steering(self, msg) -> None:
        if math.isfinite(msg.steering_tire_angle):
            self._steering = float(msg.steering_tire_angle)

    def _on_trailer(self, msg) -> None:
        self._hitch = float(msg.hitch_angle)
        self._hitch_s = self._now_s()

    def _on_goal(self, msg) -> None:
        """Place the preview's base_link; a trailer goal is the trailer rear axle."""
        p = self.p
        x, y, yaw = msg.pose.position.x, msg.pose.position.y, _yaw(msg.pose.orientation)
        if bool(p["trailer"]):
            ahead = float(p["trailer_wheelbase"]) + float(p["hitch_offset"])
            x, y = x + ahead * math.cos(yaw), y + ahead * math.sin(yaw)
        self._goal = (msg.header.frame_id or "map", x, y, yaw)

    def _on_trajectory(self, msg) -> None:
        from geometry_msgs.msg import PoseStamped

        path = self._Path()
        path.header = msg.header
        for point in msg.points:
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose = point.pose
            path.poses.append(pose)
        self._path_pub.publish(path)

    def _on_odometry(self, msg) -> None:
        p = self.p
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1.0e-9
        dt = 0.0 if self._last_stamp_s is None else min(max(stamp_s - self._last_stamp_s, 0.0), 0.5)
        self._last_stamp_s = stamp_s
        wheelbase, track = float(p["wheelbase"]), float(p["track_width"])
        speeds = wheel_speeds(float(msg.twist.twist.linear.x), self._steering, wheelbase, track)
        if p["kinematics"] == "differential":
            speed, yaw_rate = float(msg.twist.twist.linear.x), float(msg.twist.twist.angular.z)
            speeds = (speed - track * yaw_rate / 2, speed + track * yaw_rate / 2, 0., 0.)
        self._spin = [math.remainder(angle + speed * dt / float(p["wheel_radius"]), math.tau)
                      for angle, speed in zip(self._spin, speeds)]

        joints = self._JointState()
        joints.header.stamp = msg.header.stamp
        joints.name = [*STEER_JOINTS, *WHEEL_JOINTS]
        joints.position = [*ackermann_angles(self._steering, wheelbase, track), *self._spin]
        fresh = True
        if bool(p["trailer"]):
            fresh = self._hitch_s is not None and self._now_s() - self._hitch_s <= float(
                p["trailer_state_timeout_s"])
            joints.name.append("hitch")
            joints.position.append(self._hitch if fresh else 0.0)
        self._joint_pub.publish(joints)
        if bool(p["trailer"]):
            self._marker_pub.publish(self._trailer_warning(msg.header.stamp, show=not fresh))
        if self._goal is not None:
            frame, x, y, yaw = self._goal
            transform = self._Transform()
            transform.header.stamp = msg.header.stamp
            transform.header.frame_id = frame
            transform.child_frame_id = str(p["goal_frame_prefix"]) + "base_link"
            transform.transform.translation.x, transform.transform.translation.y = x, y
            transform.transform.rotation = _quaternion(yaw)
            self._tf.sendTransform(transform)

    def _trailer_warning(self, stamp, show: bool):
        p = self.p
        m = self._Marker()
        m.header.frame_id, m.header.stamp = "trailer", stamp
        m.ns, m.id = "trailer_state", 0
        if not show:
            m.action = self._Marker.DELETE
            return self._MarkerArray(markers=[m])
        front, wheelbase, rear = (float(p[name]) for name in (
            "trailer_front_overhang", "trailer_wheelbase", "trailer_rear_overhang"))
        length = front + wheelbase + rear
        m.type, m.action = self._Marker.CUBE, self._Marker.ADD
        m.pose.position.x, m.pose.position.z = front - length / 2.0, 0.45
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = length, float(p["trailer_width"]) + 0.04, 0.25
        m.color.r, m.color.g, m.color.b, m.color.a = 0.9, 0.1, 0.1, 0.55
        return self._MarkerArray(markers=[m])


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VizNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
