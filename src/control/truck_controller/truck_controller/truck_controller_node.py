"""Truck-only controller slot: ROS plumbing done, control law left to implement.

This is the controller that runs with ``trailer:=false``. (With the trailer,
the four-state MPC runs instead: it tracks the trailer and safe-stops without a
hitch angle, so it can't drive the truck alone.)

  inputs  (subscribed and cached; read them in :meth:`compute`)
    /planning/planner/trajectory     autoware_planning_msgs/Trajectory  truck reference (latched)
    /localization/kinematic_state    nav_msgs/Odometry                  truck rear-axle pose+twist
    /vehicle/status/steering_status  autoware_vehicle_msgs/SteeringReport  measured tire angle

  output
    /control/command/control_cmd     autoware_control_msgs/Control       every control_period_s

To add your controller, implement :meth:`compute`. Return
``(velocity_mps, steering_rad)``: signed speed (negative = reverse, no gear)
and front tire angle (positive = left). Return ``None`` when there is nothing
to track; the node then publishes the configured safe stop. The skeleton
returns ``None``, so a half-finished controller cannot drive the robot.

The reference is the planner's truck trajectory: rear-axle poses with a signed
``longitudinal_velocity_mps`` per point. :meth:`reference_array` gives it as a
numpy array, and :meth:`current_pose` gives the truck pose as (x, y, yaw).
The planner latches the trajectory with TRANSIENT_LOCAL durability and only
republishes on change, so a committed reference never goes stale; the
odometry and steering inputs must be fresh (``input_timeout_s``).

Limits: the vehicle node clamps speed to ±0.5 m/s and the tire angle to about
±25 degrees, so commanding beyond them only saturates.
"""

from __future__ import annotations

from math import atan2

import numpy as np
import rclpy
from rclpy.node import Node


def yaw_from_quaternion(q) -> float:
    return atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class TruckControllerNode(Node):
    def __init__(self) -> None:
        super().__init__("truck_controller")

        defaults = {
            "reference_trajectory_topic": "/planning/planner/trajectory",
            "current_odometry_topic": "/localization/kinematic_state",
            "current_steering_topic": "/vehicle/status/steering_status",
            "output_control_cmd_topic": "/control/command/control_cmd",
            "control_period_s": 0.05,
            "input_timeout_s": 0.5,
            "safe_command_velocity_mps": 0.0,
            "safe_command_acceleration_mps2": -1.5,
            "wheel_base": 0.70,
            "max_steer_rad": 0.4363323129985824,
            "max_speed_mps": 0.5,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = lambda name: self.get_parameter(name).value  # noqa: E731

        self.wheel_base = float(p("wheel_base"))
        self.max_steer_rad = float(p("max_steer_rad"))
        self.max_speed_mps = float(p("max_speed_mps"))
        self.input_timeout_s = float(p("input_timeout_s"))
        self.safe_velocity = float(p("safe_command_velocity_mps"))
        self.safe_acceleration = float(p("safe_command_acceleration_mps2"))

        # Latest inputs. None until the first message arrives.
        self.trajectory = None
        self.odometry = None
        self.steering = None
        self._odometry_s: float | None = None
        self._steering_s: float | None = None
        self._last_reason: str | None = None

        from autoware_control_msgs.msg import Control
        from autoware_planning_msgs.msg import Trajectory
        from autoware_vehicle_msgs.msg import SteeringReport
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile

        self._control_type = Control
        # Must match the planner's latched publisher, or it never connects.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            Trajectory, str(p("reference_trajectory_topic")), self._on_trajectory, latched
        )
        self.create_subscription(Odometry, str(p("current_odometry_topic")), self._on_odometry, 1)
        self.create_subscription(
            SteeringReport, str(p("current_steering_topic")), self._on_steering, 1
        )
        self._control_pub = self.create_publisher(Control, str(p("output_control_cmd_topic")), 1)
        self.create_timer(float(p("control_period_s")), self._on_timer)
        self.get_logger().info("truck_controller up (compute() not implemented: safe stop)")

    # ------------------------------------------------------------ your code

    def compute(self) -> tuple[float, float] | None:
        """Return (velocity_mps, steering_rad), or None for a safe stop.

        Called every control period once odometry and steering are fresh and a
        trajectory has been received. Available:
            self.trajectory        autoware_planning_msgs/Trajectory
            self.odometry          nav_msgs/Odometry
            self.steering          autoware_vehicle_msgs/SteeringReport
            self.reference_array() (N, 4) array of [x, y, yaw, v]
            self.current_pose()    (x, y, yaw)
            self.wheel_base, self.max_steer_rad, self.max_speed_mps
        """
        return None

    # -------------------------------------------------------------- helpers

    def reference_array(self) -> np.ndarray:
        """The truck reference as an (N, 4) array of [x, y, yaw, v]."""
        points = self.trajectory.points if self.trajectory is not None else []
        return np.array(
            [
                (
                    pt.pose.position.x,
                    pt.pose.position.y,
                    yaw_from_quaternion(pt.pose.orientation),
                    pt.longitudinal_velocity_mps,
                )
                for pt in points
            ],
            dtype=float,
        ).reshape(-1, 4)

    def current_pose(self) -> tuple[float, float, float]:
        pose = self.odometry.pose.pose
        return pose.position.x, pose.position.y, yaw_from_quaternion(pose.orientation)

    # ------------------------------------------------------------- plumbing

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1.0e-9

    def _on_trajectory(self, msg) -> None:
        self.trajectory = msg

    def _on_odometry(self, msg) -> None:
        self.odometry = msg
        self._odometry_s = self._now_s()

    def _on_steering(self, msg) -> None:
        self.steering = msg
        self._steering_s = self._now_s()

    def _missing_input(self) -> str | None:
        now = self._now_s()
        if self.trajectory is None or not self.trajectory.points:
            return "missing reference"
        for name, stamp in (("odometry", self._odometry_s), ("steering", self._steering_s)):
            if stamp is None or now - stamp > self.input_timeout_s:
                return f"missing or stale {name}"
        return None

    def _on_timer(self) -> None:
        reason = self._missing_input()
        command = None
        if reason is None:
            try:
                command = self.compute()
            except Exception as error:  # a controller bug must not leave the last command running
                reason = f"compute() raised {type(error).__name__}: {error}"
                command = None
            if command is None and reason is None:
                reason = "compute() returned None"
        if reason != self._last_reason:
            if reason is not None:
                self.get_logger().warning(f"safe stop: {reason}")
            else:
                self.get_logger().info("tracking")
            self._last_reason = reason
        self._publish(command)

    def _publish(self, command: tuple[float, float] | None) -> None:
        msg = self._control_type()
        stamp = self.get_clock().now().to_msg()
        msg.stamp = msg.lateral.stamp = msg.longitudinal.stamp = stamp
        if command is None:
            measured = float(self.steering.steering_tire_angle) if self.steering is not None else 0.0
            msg.longitudinal.velocity = self.safe_velocity
            msg.longitudinal.acceleration = self.safe_acceleration
            msg.longitudinal.is_defined_acceleration = True
            msg.lateral.steering_tire_angle = measured
        else:
            velocity, steering = command
            msg.longitudinal.velocity = float(np.clip(velocity, -self.max_speed_mps, self.max_speed_mps))
            msg.lateral.steering_tire_angle = float(
                np.clip(steering, -self.max_steer_rad, self.max_steer_rad)
            )
        self._control_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TruckControllerNode()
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
