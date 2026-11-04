"""Simulated Hunter (+ trailer) speaking the same topics as the real robot.

In ``sim:=true`` this node stands in for the vehicle node, the lidar, the IMU,
localization and the hitch-angle estimator. The planner and controllers can't
tell the difference: they get the same odometry, status reports and trailer
state, and their ``/control/command/control_cmd`` drives the model.

  in   /control/command/control_cmd     agilex_msgs/Control
       /initialpose                     geometry_msgs/PoseWithCovarianceStamped
  out  /localization/kinematic_state    nav_msgs/Odometry (ground truth) + TF map -> base_link
       /vehicle/status/velocity_status  agilex_msgs/VelocityReport
       /vehicle/status/steering_status  agilex_msgs/SteeringReport
       /vehicle/status/control_mode     agilex_msgs/ControlModeReport
       /vehicle/trailer_state           agilex_msgs/TrailerState (trailer only)

Odometry and hitch feedback are perfect (no noise or estimator/filter delay).
Steering actuator delay, lag and rate limits are modelled (see ``model.py``).
Real feedback latency can therefore expose oscillations absent in this sim.
"""

from __future__ import annotations

from math import atan2, cos, sin

import rclpy
from rclpy.node import Node

from .model import ModelParams, TruckTrailerModel


class SimNode(Node):
    def __init__(self) -> None:
        super().__init__("agilex_sim")

        defaults = ModelParams()
        self.declare_parameter("trailer_enabled", defaults.trailer_enabled)
        self.declare_parameter("wheel_base", defaults.wheel_base)
        self.declare_parameter("hitch_offset", defaults.hitch_offset)
        self.declare_parameter("trailer_wheelbase", defaults.trailer_wheelbase)
        self.declare_parameter("max_hitch_angle", defaults.max_hitch_angle)
        self.declare_parameter("steer_delay_s", defaults.steer_delay_s)
        self.declare_parameter("steer_time_constant_s", defaults.steer_time_constant_s)
        self.declare_parameter("steer_rate_limit", defaults.steer_rate_limit)
        self.declare_parameter("max_steer", defaults.max_steer)
        self.declare_parameter("speed_time_constant_s", defaults.speed_time_constant_s)
        self.declare_parameter("max_speed", defaults.max_speed)
        self.declare_parameter("max_reverse_speed", self.get_parameter("max_speed").value)
        self.declare_parameter("command_timeout_s", defaults.command_timeout_s)
        self.declare_parameter("integration_rate_hz", 100.0)
        self.declare_parameter("publish_rate_hz", 50.0)
        self.declare_parameter("initial_pose", [0.0, 0.0, 0.0])
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_link")

        params = ModelParams(
            **{name: self.get_parameter(name).value for name in ModelParams.__dataclass_fields__}
        )
        self.trailer_enabled = bool(params.trailer_enabled)
        rate_hz = float(self.get_parameter("integration_rate_hz").value)
        self.model = TruckTrailerModel(params, step_s=1.0 / rate_hz)
        # Humble has no post-set callback; there the delay is applied when a change
        # is accepted, which is equivalent (it reads the new value from the request).
        self._apply_on_accept = not hasattr(self, "add_post_set_parameters_callback")
        self.add_on_set_parameters_callback(self._validate_steering_delay)
        if not self._apply_on_accept:
            self.add_post_set_parameters_callback(self._apply_steering_delay)
        x0, y0, yaw0 = (float(v) for v in self.get_parameter("initial_pose").value)
        self.model.reset(x0, y0, yaw0)
        self.map_frame = str(self.get_parameter("map_frame").value)
        self.base_frame = str(self.get_parameter("base_frame").value)

        self._setup_interfaces()

        self._last_tick_s = self._now_s()
        self._publish_period_s = 1.0 / float(self.get_parameter("publish_rate_hz").value)
        self._next_publish_s = self._last_tick_s
        self._jackknife_reported = False
        self.create_timer(1.0 / rate_hz, self._on_tick)

        self.get_logger().info(
            f"agilex_sim up: trailer={'on' if self.trailer_enabled else 'off'}, "
            f"wheel_base {params.wheel_base:.2f} m, start ({x0:.2f}, {y0:.2f}, {yaw0:.2f} rad), "
            f"steering delay {params.steer_delay_s:.3f} s"
        )

    def _validate_steering_delay(self, parameters):
        from math import isfinite
        from rcl_interfaces.msg import SetParametersResult
        from rclpy.parameter import Parameter

        for parameter in parameters:
            if parameter.name == "steer_delay_s" and (
                parameter.type_ != Parameter.Type.DOUBLE
                or not isfinite(parameter.value) or parameter.value < 0
            ):
                return SetParametersResult(successful=False,
                    reason="steer_delay_s must be a finite, nonnegative number of seconds")
            if parameter.name in ("max_speed", "max_reverse_speed") and (
                parameter.type_ != Parameter.Type.DOUBLE
                or not isfinite(parameter.value) or parameter.value <= 0
            ):
                return SetParametersResult(successful=False,
                    reason="Speed limits must be finite, positive numbers of metres/second")
        if self._apply_on_accept:
            self._apply_steering_delay(parameters)
        return SetParametersResult(successful=True)

    def _apply_steering_delay(self, parameters):
        for parameter in parameters:
            if parameter.name == "steer_delay_s":
                # Queue entries contain command arrival times; changing the delay
                # preserves command order and applies to commands still pending.
                self.model.params.steer_delay_s = parameter.value
            elif parameter.name in ("max_speed", "max_reverse_speed"):
                setattr(self.model.params, parameter.name, parameter.value)

    def _setup_interfaces(self) -> None:
        from agilex_msgs.msg import Control
        from agilex_msgs.msg import (
            ControlModeReport,
            SteeringReport,
            TrailerState,
            VelocityReport,
        )
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry
        from tf2_ros import TransformBroadcaster

        self._msg = {
            "ControlModeReport": ControlModeReport,
            "SteeringReport": SteeringReport,
            "TrailerState": TrailerState,
            "VelocityReport": VelocityReport,
            "Odometry": Odometry,
        }
        self._odom_pub = self.create_publisher(Odometry, "/localization/kinematic_state", 10)
        self._velocity_pub = self.create_publisher(VelocityReport, "/vehicle/status/velocity_status", 10)
        self._steering_pub = self.create_publisher(SteeringReport, "/vehicle/status/steering_status", 10)
        self._mode_pub = self.create_publisher(ControlModeReport, "/vehicle/status/control_mode", 10)
        self._trailer_pub = (
            self.create_publisher(TrailerState, "/vehicle/trailer_state", 10)
            if self.trailer_enabled
            else None
        )
        self._tf = TransformBroadcaster(self)

        self.create_subscription(Control, "/control/command/control_cmd", self._on_command, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self._on_initial_pose, 10)

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_command(self, msg) -> None:
        # Arrival time, not msg.stamp: the real chassis also acts on arrival, and
        # the watchdog in the vehicle node is keyed to arrival too.
        self._advance_to_now()
        self.model.command(float(msg.longitudinal.velocity), float(msg.lateral.steering_tire_angle))

    def _on_initial_pose(self, msg) -> None:
        q = msg.pose.pose.orientation
        yaw = atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        self.model.reset(x, y, yaw)
        self._jackknife_reported = False
        self.get_logger().info(f"reset to ({x:.2f}, {y:.2f}, {yaw:.2f} rad), trailer straight")

    def _advance_to_now(self) -> None:
        now_s = self._now_s()
        elapsed = now_s - self._last_tick_s
        self._last_tick_s = now_s
        # A stalled process must not teleport the robot; cap the catch-up.
        if elapsed > 0.0:
            self.model.advance(min(elapsed, 0.2))

    def _on_tick(self) -> None:
        # A SIGINT/SIGTERM shuts the context down under us; a publish after that
        # raises. Skip the tick instead of dying with a traceback on Ctrl-C.
        if not self.context.ok():
            return
        self._advance_to_now()
        if self.model.jackknifed and not self._jackknife_reported:
            self.get_logger().warning(
                f"trailer jackknifed: hitch angle hit the {self.model.params.max_hitch_angle:.2f} rad "
                "limit. Publish /initialpose to reset."
            )
            self._jackknife_reported = True
        if self._last_tick_s >= self._next_publish_s:
            self._next_publish_s = max(self._next_publish_s + self._publish_period_s, self._last_tick_s)
            self._publish()

    def _publish(self) -> None:
        from geometry_msgs.msg import TransformStamped

        s = self.model.state
        stamp = self.get_clock().now().to_msg()
        qz, qw = sin(0.5 * s.yaw), cos(0.5 * s.yaw)

        odom = self._msg["Odometry"]()
        odom.header.stamp = stamp
        odom.header.frame_id = self.map_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = s.x
        odom.pose.pose.position.y = s.y
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = s.velocity
        odom.twist.twist.angular.z = s.yaw_rate
        for i in (0, 7, 14, 21, 28, 35):
            odom.pose.covariance[i] = 1e-4
            odom.twist.covariance[i] = 1e-4
        self._odom_pub.publish(odom)

        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.map_frame
        tf.child_frame_id = self.base_frame
        tf.transform.translation.x = s.x
        tf.transform.translation.y = s.y
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        self._tf.sendTransform(tf)

        velocity = self._msg["VelocityReport"]()
        velocity.header.stamp = stamp
        velocity.header.frame_id = self.base_frame
        velocity.longitudinal_velocity = s.velocity
        velocity.heading_rate = s.yaw_rate
        self._velocity_pub.publish(velocity)

        steering = self._msg["SteeringReport"]()
        steering.stamp = stamp
        steering.steering_tire_angle = s.steer
        self._steering_pub.publish(steering)

        mode = self._msg["ControlModeReport"]()
        mode.stamp = stamp
        mode.mode = mode.AUTONOMOUS
        self._mode_pub.publish(mode)

        if self._trailer_pub is not None:
            trailer = self._msg["TrailerState"]()
            trailer.stamp = stamp
            trailer.hitch_angle = s.gamma
            trailer.hitch_rate = s.hitch_rate
            self._trailer_pub.publish(trailer)


def main(args=None) -> None:
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = SimNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
