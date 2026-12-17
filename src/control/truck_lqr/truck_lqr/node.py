"""ROS transport and input guards, shared with truck_trailer_lqr."""

from math import atan2

import numpy as np
import rclpy
from rclpy.node import Node

from .core import Limits, TruckLQR, wrap
from .execution import PathFollower
from .reference import truck_rows
from agilex_safety.pedestrian import install_guard, limit_command


def yaw_from_quaternion(q):
    values = np.array([q.x, q.y, q.z, q.w], dtype=float)
    if not np.isfinite(values).all() or abs(np.linalg.norm(values) - 1.0) > 0.01:
        raise ValueError("orientation must be a finite unit quaternion")
    return atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class BaseLqrNode(Node):
    def __init__(self, name, backend_factory, extra_defaults=None, **kwargs):
        super().__init__(name, **kwargs)
        defaults = {
            "reference_format": "agilex",
            "reference_trajectory_topic": "/planning/planner/trajectory",
            "current_odometry_topic": "/localization/kinematic_state",
            "current_steering_topic": "/vehicle/status/steering_status",
            "output_control_cmd_topic": "/control/command/control_cmd",
            "predicted_path_topic": "/control/predicted_path",
            "control_period_s": 0.05,
            "input_timeout_s": 0.5,
            "wheel_base": 0.65,
            "max_steer_rad": float(np.deg2rad(21)),
            "max_speed_mps": 0.5,
            "max_acceleration_mps2": 0.5,
            "max_steer_rate_rad_s": 1.18,
            "gain_floor_mps": 0.05,
            "stop_distance_m": 0.05,
            "stopped_speed_mps": 0.03,
            "presteer_tolerance_rad": 0.02,
            "localization_jump_m": 1.0,
            "localization_jump_rad": 0.7,
        }
        defaults.update(extra_defaults or {})
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.reference_format = str(self.p("reference_format"))
        if self.reference_format not in ("agilex", "hybrid_astar"):
            raise ValueError("reference_format must be agilex or hybrid_astar")
        self.control_period_s = float(self.p("control_period_s"))
        self.input_timeout_s = float(self.p("input_timeout_s"))
        self.max_steer_rad = float(self.p("max_steer_rad"))
        self.max_speed_mps = float(self.p("max_speed_mps"))
        self.jump_m = float(self.p("localization_jump_m"))
        self.jump_rad = float(self.p("localization_jump_rad"))
        if (
            not np.isfinite([self.input_timeout_s, self.jump_m, self.jump_rad]).all()
            or min(self.input_timeout_s, self.jump_m, self.jump_rad) <= 0
        ):
            raise ValueError(
                "input timeout and jump thresholds must be finite and positive"
            )
        self.follower = PathFollower(
            backend_factory(self),
            stop_distance=float(self.p("stop_distance_m")),
            stopped_speed=float(self.p("stopped_speed_mps")),
            presteer_tolerance=float(self.p("presteer_tolerance_rad")),
        )
        self.trajectory = self.odometry = self.steering = None
        self._odometry_s = self._steering_s = None
        self._reference_error = self._last_reason = None
        self._localization_jumped = False
        self.pedestrian_safety_enabled, self._pedestrian_decision = install_guard(self)
        from agilex_msgs.msg import Control, SteeringReport
        from nav_msgs.msg import Odometry, Path
        from rclpy.qos import DurabilityPolicy, QoSProfile

        if self.reference_format == "hybrid_astar":
            from truck_hybrid_astar.msg import Trajectory
        else:
            from agilex_msgs.msg import Trajectory
        self._control_type, self._path_type = Control, Path
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            Trajectory,
            str(self.p("reference_trajectory_topic")),
            self._on_trajectory,
            latched,
        )
        self.create_subscription(
            Odometry, str(self.p("current_odometry_topic")), self._on_odometry, 1
        )
        self.create_subscription(
            SteeringReport, str(self.p("current_steering_topic")), self._on_steering, 1
        )
        self._control_pub = self.create_publisher(
            Control, str(self.p("output_control_cmd_topic")), 1
        )
        self._prediction_pub = self.create_publisher(
            Path, str(self.p("predicted_path_topic")), 1
        )
        self.create_extra_interfaces()
        self.create_timer(self.control_period_s, self._on_timer)
        self.get_logger().info(
            f"{name}: two-input LQR, signed velocity and tire steering"
        )

    def p(self, name):
        return self.get_parameter(name).value

    def limits(self):
        return Limits(
            wheelbase=float(self.p("wheel_base")),
            dt=self.control_period_s,
            max_speed=self.max_speed_mps,
            max_steering=self.max_steer_rad,
            max_steering_rate=float(self.p("max_steer_rate_rad_s")),
            max_acceleration=float(self.p("max_acceleration_mps2")),
            gain_floor=min(float(self.p("gain_floor_mps")), self.max_speed_mps),
        )

    def create_extra_interfaces(self):
        pass

    def extra_missing_input(self, now):
        return None

    def _now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def reference_array(self):
        points = self.trajectory.points
        if self.reference_format == "hybrid_astar":
            data = [
                (p.x, p.y, p.yaw, p.velocity, p.steering, p.direction) for p in points
            ]
            data = np.asarray(data, dtype=float).reshape(-1, 6)
        else:
            data = [
                (
                    p.pose.position.x,
                    p.pose.position.y,
                    yaw_from_quaternion(p.pose.orientation),
                    p.longitudinal_velocity_mps,
                )
                for p in points
            ]
            data = np.asarray(data, dtype=float).reshape(-1, 4)
        return truck_rows(data, self.follower.config)

    def _on_trajectory(self, msg):
        self.trajectory = msg
        try:
            self.follower.set_path(self.reference_array())
            self._reference_error = None
        except (ValueError, TypeError) as error:
            self.follower.path, self.follower.segments = None, []
            self.follower.reset()
            self._reference_error = str(error)

    def current_pose(self):
        pose = self.odometry.pose.pose
        return np.array(
            [pose.position.x, pose.position.y, yaw_from_quaternion(pose.orientation)]
        )

    def current_state(self):
        x, y, yaw = self.current_pose()
        return np.array([x, y, yaw, yaw, self.odometry.twist.twist.linear.x])

    def _on_odometry(self, msg):
        try:
            pose = msg.pose.pose
            after = np.array(
                [
                    pose.position.x,
                    pose.position.y,
                    yaw_from_quaternion(pose.orientation),
                ]
            )
            if self.odometry is not None:
                before = self.current_pose()
                if (
                    np.linalg.norm(after[:2] - before[:2]) > self.jump_m
                    or abs(wrap(after[2] - before[2])) > self.jump_rad
                ):
                    self._localization_jumped = True
        except (ValueError, TypeError):
            self._localization_jumped = True
        self.odometry, self._odometry_s = msg, self._now_s()

    def _on_steering(self, msg):
        self.steering, self._steering_s = msg, self._now_s()

    def _missing_input(self):
        now = self._now_s()
        if self.trajectory is None or not self.trajectory.points:
            return "missing reference"
        if self._reference_error is not None:
            return f"invalid reference: {self._reference_error}"
        for name, stamp in (
            ("odometry", self._odometry_s),
            ("steering", self._steering_s),
        ):
            if stamp is None or not 0 <= now - stamp <= self.input_timeout_s:
                return f"missing or stale {name}"
        if (
            not self.trajectory.header.frame_id
            or self.trajectory.header.frame_id != self.odometry.header.frame_id
            or self.odometry.child_frame_id != "base_link"
        ):
            return "reference and rear-axle odometry frames disagree"
        return self.extra_missing_input(now)

    def compute(self):
        if self._localization_jumped:
            # A teleport invalidates path progress; require a fresh mission.
            self.follower.path, self.follower.segments = None, []
            self.follower.reset()
            self._reference_error = "localization jump: publish a new reference"
            self._localization_jumped = False
            return None
        return self.follower.step(
            self.current_state(), float(self.steering.steering_tire_angle), now_s=self._now_s(),
            **self.pedestrian_limits()
        )

    def pedestrian_limits(self):
        if not self.pedestrian_safety_enabled:
            return {}
        decision = self._pedestrian_decision.current()
        return dict(speed_limit_mps=decision.speed_limit_mps, stop_requested=decision.stop_requested)

    def _on_timer(self):
        reason, command = self._missing_input(), None
        if reason is None:
            try:
                command = self.compute()
                if command is None or not np.isfinite(command).all():
                    command, reason = None, "invalid controller command"
                elif self.follower.status == "endpoint_deviation":
                    reason = "stopped at endpoint outside position tolerance; new reference/replan required"
                elif self.follower.status == "overspeed_stop":
                    reason = self.follower.overspeed.stop_reason
            except Exception as error:  # noqa: BLE001 -- stop on any controller failure
                reason = f"{type(error).__name__}: {error}"
        if command is None:
            if self.pedestrian_safety_enabled:
                self.follower.prediction = None
                reset_solver = getattr(self.follower.backend, 'reset', None)
                if reset_solver is not None:
                    reset_solver()
            else:
                self.follower.reset()
        if reason != self._last_reason:
            if reason:
                self.get_logger().warning(f"safe stop: {reason}")
            else:
                self.get_logger().info("tracking")
            self._last_reason = reason
        self._publish(command)
        # LQR has no optimized predicted path. Clear any previous controller's path.
        path = self._path_type()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = (
            self.odometry.header.frame_id if self.odometry is not None else "map"
        )
        self._prediction_pub.publish(path)

    def _publish(self, command):
        msg = self._control_type()
        msg.stamp = msg.lateral.stamp = msg.longitudinal.stamp = (
            self.get_clock().now().to_msg()
        )
        measured = (
            float(self.steering.steering_tire_angle)
            if self.steering is not None
            else 0.0
        )
        if not np.isfinite(measured):
            measured = 0.0
        speed, steer = command if command is not None else (0.0, measured)
        if self.pedestrian_safety_enabled:
            speed, steer = limit_command((speed, steer), measured, self._pedestrian_decision.current())
        msg.longitudinal.velocity = float(
            np.clip(speed, -self.max_speed_mps, self.max_speed_mps)
        )
        msg.lateral.steering_tire_angle = float(
            np.clip(steer, -self.max_steer_rad, self.max_steer_rad)
        )
        # Thesis history is the command actually published after every guard
        # and clamp, also with pedestrian supervision disabled or on failure.
        if hasattr(self.follower, 'previous'):
            self.follower.previous = np.array([
                msg.lateral.steering_tire_angle, msg.longitudinal.velocity
            ])
        self._control_pub.publish(msg)


class TruckLqrNode(BaseLqrNode):
    def __init__(self, **kwargs):
        super().__init__("truck_lqr", lambda node: TruckLQR(node.limits()), **kwargs)


def main(args=None):
    rclpy.init(args=args)
    node = TruckLqrNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish(None)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
