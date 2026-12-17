"""Truck-only MPC adapter using the former placeholder's ROS interfaces.

Consumes a latched rear-axle trajectory, odometry and measured tire angle.
Publishes signed velocity and front tire angle to the common vehicle/simulator
command topic. Acceleration stays internal to the optimizer. Inputs must be
finite, fresh and expressed in the same map frame.
"""

from __future__ import annotations

from math import atan2

import numpy as np
import rclpy
from rclpy.node import Node

from .controller import MPCConfig
from .follower import PathFollower
from .pedestrian_decision import PedestrianDecisionInput


def yaw_from_quaternion(q) -> float:
    return atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class TruckMpcNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("truck_mpc", **kwargs)

        defaults = {
            "reference_format": "agilex",
            "presteer_tolerance_rad": 0.02,
            "reference_trajectory_topic": "/planning/planner/trajectory",
            "current_odometry_topic": "/localization/kinematic_state",
            "current_steering_topic": "/vehicle/status/steering_status",
            "output_control_cmd_topic": "/control/command/control_cmd",
            "predicted_path_topic": "/control/predicted_path",
            "control_period_s": 0.05,
            "input_timeout_s": 0.5,
            "wheel_base": 0.65,
            "max_steer_rad": 0.3665191429188092,
            "max_speed_mps": 0.5,
            # Preserve the supplied core's two-second horizon at the stack's 20 Hz.
            "horizon": 40,
            "min_acceleration_mps2": -0.5,
            "max_acceleration_mps2": 0.5,
            "max_steer_rate_rad_s": 1.18,
            "stop_distance_m": 0.05,
            "stopped_speed_mps": 0.03,
            "localization_jump_m": 1.0,
            "localization_jump_rad": 0.7,
            "speed_time_constant_s": 0.1,
            "pedestrian_safety_enabled": False,
            "pedestrian_decision_topic": "/safety/pedestrian/decision",
            "pedestrian_decision_timeout_s": 0.3,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = lambda name: self.get_parameter(name).value  # noqa: E731

        self.reference_format = str(p("reference_format"))
        if self.reference_format not in ("agilex", "hybrid_astar"):
            raise ValueError("reference_format must be agilex or hybrid_astar")
        self.wheel_base = float(p("wheel_base"))
        self.max_steer_rad = float(p("max_steer_rad"))
        self.max_speed_mps = float(p("max_speed_mps"))
        self.input_timeout_s = float(p("input_timeout_s"))
        self.control_period_s = float(p("control_period_s"))
        self.jump_m = float(p("localization_jump_m"))
        self.jump_rad = float(p("localization_jump_rad"))
        self.pedestrian_safety_enabled = bool(p("pedestrian_safety_enabled"))
        self._pedestrian_decision = PedestrianDecisionInput(float(p("pedestrian_decision_timeout_s")))
        self.follower = PathFollower(MPCConfig(
            wheelbase=self.wheel_base, dt=self.control_period_s, horizon=int(p("horizon")),
            min_speed=-self.max_speed_mps, max_speed=self.max_speed_mps,
            min_acceleration=float(p("min_acceleration_mps2")),
            max_acceleration=float(p("max_acceleration_mps2")),
            max_steering=self.max_steer_rad, max_steering_rate=float(p("max_steer_rate_rad_s")),
        ), stop_distance=float(p("stop_distance_m")), stopped_speed=float(p("stopped_speed_mps")),
           speed_time_constant=float(p("speed_time_constant_s")),
           presteer_tolerance=float(p("presteer_tolerance_rad")))
        self._measured_acceleration = 0.0
        self._reference_error = None
        self._localization_jumped = False

        # Latest inputs. None until the first message arrives.
        self.trajectory = None
        self.odometry = None
        self.steering = None
        self._odometry_s: float | None = None
        self._steering_s: float | None = None
        self._last_reason: str | None = None

        from agilex_msgs.msg import Control
        if self.reference_format == "hybrid_astar":
            from truck_hybrid_astar.msg import Trajectory
        else:
            from agilex_msgs.msg import Trajectory
        from agilex_msgs.msg import SteeringReport
        from nav_msgs.msg import Odometry, Path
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
        if self.pedestrian_safety_enabled:
            from std_msgs.msg import String
            self.create_subscription(String, str(p("pedestrian_decision_topic")),
                                     self._on_pedestrian_decision, 1)
        self._control_pub = self.create_publisher(Control, str(p("output_control_cmd_topic")), 1)
        self._path_type = Path
        self._prediction_pub = self.create_publisher(Path, str(p("predicted_path_topic")), 1)
        self.create_timer(float(p("control_period_s")), self._on_timer)
        self.get_logger().info("truck_mpc up: signed velocity + tire steering output")

    def compute(self) -> tuple[float, float] | None:
        if self._localization_jumped:
            self.follower.reset()
            self._localization_jumped = False
            return None
        state = (*self.current_pose(), float(self.odometry.twist.twist.linear.x))
        decision = self._pedestrian_decision.current() if self.pedestrian_safety_enabled else None
        return self.follower.step(state, float(self.steering.steering_tire_angle),
                                  self._measured_acceleration, now_s=self._now_s(),
                                  speed_limit_mps=None if decision is None else decision.speed_limit_mps,
                                  stop_requested=False if decision is None else decision.stop_requested)

    # -------------------------------------------------------------- helpers

    def reference_array(self) -> np.ndarray:
        """Return [x,y,yaw,v], plus [steering,direction] for native plans."""
        points = self.trajectory.points if self.trajectory is not None else []
        if self.reference_format == "hybrid_astar":
            return np.array([(pt.x, pt.y, pt.yaw, pt.velocity, pt.steering, pt.direction)
                             for pt in points], dtype=float).reshape(-1, 6)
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
        try:
            self.follower.set_path(self.reference_array())
            self._reference_error = None
        except ValueError as error:
            self._reference_error = str(error)

    def _on_odometry(self, msg) -> None:
        now = self._now_s()
        self._measured_acceleration = 0.0
        if self.odometry is not None and self._odometry_s is not None:
            dt = now - self._odometry_s
            before = np.asarray(self.current_pose())
            pose = msg.pose.pose
            after = np.array([pose.position.x, pose.position.y, yaw_from_quaternion(pose.orientation)])
            angle = atan2(np.sin(after[2] - before[2]), np.cos(after[2] - before[2]))
            if (np.linalg.norm(after[:2] - before[:2]) > self.jump_m or abs(angle) > self.jump_rad):
                self._localization_jumped = True
            if 0.0 < dt <= self.input_timeout_s:
                self._measured_acceleration = (msg.twist.twist.linear.x -
                                              self.odometry.twist.twist.linear.x) / dt
        self.odometry = msg
        self._odometry_s = now

    def _on_steering(self, msg) -> None:
        self.steering = msg
        self._steering_s = self._now_s()

    def _on_pedestrian_decision(self, msg) -> None:
        self._pedestrian_decision.receive(msg.data)

    def _missing_input(self) -> str | None:
        now = self._now_s()
        if self.trajectory is None or not self.trajectory.points:
            return "missing reference"
        if self._reference_error is not None:
            return f"invalid reference: {self._reference_error}"
        for name, stamp in (("odometry", self._odometry_s), ("steering", self._steering_s)):
            if stamp is None or not 0.0 <= now - stamp <= self.input_timeout_s:
                return f"missing or stale {name}"
        if (not self.trajectory.header.frame_id or
                self.trajectory.header.frame_id != self.odometry.header.frame_id):
            return "reference and odometry must share a nonempty frame"
        return None

    def _on_timer(self) -> None:
        reason = self._missing_input()
        command = None
        if reason is None:
            try:
                command = self.compute()
                reason = self.follower.overspeed.stop_reason
            except Exception as error:  # a controller bug must not leave the last command running
                reason = f"compute() raised {type(error).__name__}: {error}"
                command = None
            if command is None and reason is None:
                reason = "compute() returned None"
        if command is not None and not np.isfinite(command).all():
            reason, command = "non-finite command", None
        if command is None:
            if self.pedestrian_safety_enabled:
                self.follower.controller.reset()
                self.follower.prediction = None
            else:
                self.follower.reset()
        if reason != self._last_reason:
            if reason is not None:
                self.get_logger().warning(f"safe stop: {reason}")
            else:
                self.get_logger().info("tracking")
            self._last_reason = reason
        self._publish(command)
        self._publish_prediction(self.follower.prediction if command is not None else None)

    def _publish_prediction(self, states) -> None:
        """The MPC horizon as a Path for RViz; empty while not tracking."""
        from geometry_msgs.msg import PoseStamped

        path = self._path_type()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = self.odometry.header.frame_id if self.odometry is not None else "map"
        for x, y, yaw, _ in states if states is not None else ():
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            pose.pose.orientation.z, pose.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
            path.poses.append(pose)
        self._prediction_pub.publish(path)

    def _publish(self, command: tuple[float, float] | None) -> None:
        msg = self._control_type()
        stamp = self.get_clock().now().to_msg()
        msg.stamp = msg.lateral.stamp = msg.longitudinal.stamp = stamp
        if command is None:
            measured = float(self.steering.steering_tire_angle) if self.steering is not None else 0.0
            msg.longitudinal.velocity = 0.0
            msg.lateral.steering_tire_angle = float(np.clip(
                measured if np.isfinite(measured) else 0.0, -self.max_steer_rad, self.max_steer_rad))
        else:
            velocity, steering = command
            if self.pedestrian_safety_enabled:
                decision = self._pedestrian_decision.current()
                velocity = float(np.clip(velocity, -decision.speed_limit_mps, decision.speed_limit_mps))
                if decision.stop_requested or decision.speed_limit_mps == 0:
                    velocity = 0.0
                    steering = float(self.steering.steering_tire_angle) if self.steering is not None else 0.0
                    steering = steering if np.isfinite(steering) else 0.0
            msg.longitudinal.velocity = float(np.clip(velocity, -self.max_speed_mps, self.max_speed_mps))
            msg.lateral.steering_tire_angle = float(
                np.clip(steering, -self.max_steer_rad, self.max_steer_rad)
            )
        self._control_pub.publish(msg)
        # A pedestrian decision can change between the solve and publication.
        self.follower.previous_speed = msg.longitudinal.velocity


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TruckMpcNode()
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
