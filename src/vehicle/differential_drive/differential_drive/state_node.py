"""Measured wheel dead reckoning or a differential simulator, with the same pose API."""
import json
from math import atan2, cos, isfinite, sin
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, String
from tf2_ros import TransformBroadcaster
from agilex_msgs.msg import VelocityReport

from .kinematics import Geometry, Simulation, WheelOdometry


def pose_of(msg):
    p, q = msg.position, msg.orientation
    if (not all(isfinite(v) for v in (p.x, p.y, q.x, q.y, q.z, q.w))
            or abs(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w - 1) > .01):
        raise ValueError("Invalid planar pose/quaternion")
    return p.x, p.y, atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class StateNode(Node):
    def __init__(self):
        super().__init__("differential_state")
        defaults = {**Geometry().__dict__, "simulation": False, "velocity_only": False, "max_speed": .5,
                    "max_yaw_rate": 1.5707963267948966, "acceleration": .5,
                    "angular_acceleration": 2., "max_rpm": 150., "swap_wheels": True,
                    "odom_frame": "map", "odom_topic": "/localization/kinematic_state",
                    "left_feedback_sign": -1., "right_feedback_sign": 1.}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        p = {key: self.get_parameter(key).value for key in defaults}
        geometry = Geometry(**{key: p[key] for key in Geometry.__dataclass_fields__})
        self.simulation = p["simulation"]
        self.velocity_only = p["velocity_only"] and not self.simulation
        self.odom_frame = p["odom_frame"]
        self.model = (Simulation(geometry, **{key: p[key] for key in
                      ("max_speed", "max_yaw_rate", "acceleration", "angular_acceleration", "max_rpm")})
                      if self.simulation else WheelOdometry(geometry,
                          **{key: p[key] for key in ("swap_wheels", "left_feedback_sign", "right_feedback_sign")},
                          max_wheel_speed=p["max_rpm"] * 2 * 3.141592653589793 * geometry.wheel_radius / 60 * 1.5))
        self.publisher = (None if self.velocity_only else
                          self.create_publisher(Odometry, p["odom_topic"], 10))
        self.velocity_pub = self.create_publisher(VelocityReport, "/vehicle/status/velocity_status", 10)
        self.tf = None if self.velocity_only else TransformBroadcaster(self)
        self.last = time.monotonic()
        if not self.velocity_only and self.odom_frame == "map":
            self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.initial_pose, 1)
        if self.simulation:
            self._apply_on_accept = not hasattr(self, "add_post_set_parameters_callback")
            self.add_on_set_parameters_callback(self._validate_max_speed)
            if not self._apply_on_accept:
                self.add_post_set_parameters_callback(self._apply_max_speed)
            self.create_subscription(TwistStamped, "/control/differential/cmd_vel", self.command, 1)
        else:
            self.create_subscription(String, "/vehicle/status_json", self.feedback, 10)
            self.create_subscription(Bool, "/vehicle/status/base_ready", self.base_ready, 1)
            self.get_logger().info("Measured wheel velocity feeds sensor localization." if self.velocity_only else
                                   "Wheel dead reckoning uses profile geometry; set Initial pose to align with the map.")
        self.create_timer(.02, self.tick)

    def _validate_max_speed(self, parameters):
        from rcl_interfaces.msg import SetParametersResult
        from rclpy.parameter import Parameter
        for parameter in parameters:
            if parameter.name == "max_speed" and (
                    parameter.type_ != Parameter.Type.DOUBLE
                    or not isfinite(parameter.value) or parameter.value <= 0):
                return SetParametersResult(successful=False, reason="Max speed must be finite and positive")
        if self._apply_on_accept:
            self._apply_max_speed(parameters)
        return SetParametersResult(successful=True)

    def _apply_max_speed(self, parameters):
        for parameter in parameters:
            if parameter.name == "max_speed":
                self.model.max_speed = parameter.value

    def command(self, msg):
        self.model.command(msg.twist.linear.x, msg.twist.angular.z)

    def base_ready(self, msg):
        if not msg.data:
            self.model.invalidate()

    def initial_pose(self, msg):
        try:
            if msg.header.frame_id != "map":
                raise ValueError("Initial pose must be in map")
            self.model.reset(pose_of(msg.pose.pose))
        except ValueError as error:
            self.get_logger().warning(str(error))

    def feedback(self, msg):
        try:
            data = json.loads(msg.data)
            updated = self.model.update(float(data["LEFT_Feedback"]), float(data["RIGHT_Feedback"]),
                                        time.monotonic(), position_ok=data.get("position_ok") is True or data.get("position_ok") == 1)
            if updated:
                # Publish only measured pairs: a timer must not make cached or
                # invalid encoder feedback appear fresh to the localizer.
                report = VelocityReport()
                report.header.stamp = self.get_clock().now().to_msg()
                report.header.frame_id = "base_link"
                report.longitudinal_velocity = self.model.velocity
                report.heading_rate = self.model.yaw_rate
                self.velocity_pub.publish(report)
        except (ValueError, TypeError, KeyError):
            self.model.invalidate()

    def tick(self):
        if self.velocity_only:
            return
        now = time.monotonic()
        dt, self.last = min(max(now - self.last, 0.), .1), now
        if self.simulation:
            self.model.step(dt)
        elif (not self.model.ready or self.model.last_receive is None
              or now - self.model.last_receive > .5):
            return
        stamp = self.get_clock().now().to_msg()
        x, y, yaw = self.model.pose
        msg = Odometry()
        msg.header.stamp, msg.header.frame_id, msg.child_frame_id = stamp, self.odom_frame, "base_link"
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = sin(yaw / 2), cos(yaw / 2)
        msg.twist.twist.linear.x, msg.twist.twist.angular.z = self.model.velocity, self.model.yaw_rate
        for index in (0, 7, 35):
            msg.pose.covariance[index] = .0001 if self.simulation else .05
            msg.twist.covariance[index] = .0001 if self.simulation else .1
        self.publisher.publish(msg)
        transform = TransformStamped()
        transform.header, transform.child_frame_id = msg.header, msg.child_frame_id
        transform.transform.translation.x, transform.transform.translation.y = x, y
        transform.transform.rotation = msg.pose.pose.orientation
        self.tf.sendTransform(transform)


def main(args=None):
    rclpy.init(args=args)
    node = StateNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
