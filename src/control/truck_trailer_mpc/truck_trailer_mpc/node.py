"""ROS 2 node that adapts AgileX messages to the truck-trailer MPC."""

from __future__ import annotations

from dataclasses import dataclass
from math import copysign
from typing import Any

import numpy as np
from agilex_safety.speed_profile import OverspeedGuard, approach_speed

if not hasattr(np, "float"):
    np.float = float

from .path_conversion import (
    TrajectoryPoint2D,
    build_path_reference,
    nearest_velocity_reference,
    planned_hitch_angles,
    remaining_distance_to_path_end,
)
from .core.geometry import measurement_from_state
from .core.models import predict_states
from .state_conversion import PlanarPose, explicit_state_from_full_poses, explicit_state_from_hitch_angle


def _installed_controller_config_path():
    """Path to the installed controller default.yaml, or the in-tree copy."""
    from pathlib import Path

    from ament_index_python.packages import get_package_share_directory

    share = Path(get_package_share_directory("truck_trailer_mpc"))
    installed = share / "controller_config" / "default.yaml"
    if installed.is_file():
        return installed
    # Running straight from a source checkout (not installed): fall back to the
    # vendored library's own configs directory.
    in_tree = Path(__file__).resolve().parents[1] / "config" / "core" / "default.yaml"
    if in_tree.is_file():
        return in_tree
    raise FileNotFoundError(
        f"Controller config not found at {installed} or {in_tree}. "
        "Rebuild the package, or set the controller_config_path parameter."
    )


@dataclass
class CachedMessage:
    message: Any | None = None
    stamp_s: float | None = None

    def fresh(self, now_s: float, timeout_s: float) -> bool:
        return self.message is not None and self.stamp_s is not None and now_s - self.stamp_s <= timeout_s

    def received(self) -> bool:
        """Return whether an input has ever been received, regardless of age."""
        return self.message is not None


@dataclass(frozen=True)
class TrackingDiagnostic:
    """Observable facts from one successful MPC cycle.

    This is deliberately separate from the controller core: it does not affect
    the MPC model, weights, or command calculation.
    """

    tracking_error_m: float
    planned_speed_mps: float
    commanded_speed_mps: float
    current_steering_rad: float
    commanded_steering_rad: float
    steering_rate_step_rad: float
    steering_saturated: bool
    steering_rate_limited: bool
    speed_direction_mismatch: bool


def make_tracking_diagnostic(
    *,
    tracking_error_m: float,
    planned_speed_mps: float,
    commanded_speed_mps: float,
    current_steering_rad: float,
    commanded_steering_rad: float,
    steering_limit_rad: float,
    steering_rate_limit_step_rad: float,
    saturation_margin_rad: float,
    previous_steering_command_rad: float | None = None,
) -> TrackingDiagnostic:
    """Classify saturation and speed-direction issues without changing control."""
    steering_rate_step_rad = commanded_steering_rad - (
        current_steering_rad if previous_steering_command_rad is None else previous_steering_command_rad
    )
    margin = max(float(saturation_margin_rad), 0.0)
    steering_saturated = abs(commanded_steering_rad) >= max(abs(steering_limit_rad) - margin, 0.0)
    steering_rate_limited = abs(steering_rate_step_rad) >= max(
        abs(steering_rate_limit_step_rad) - margin, 0.0
    )
    speed_direction_mismatch = (
        abs(planned_speed_mps) > 1.0e-3
        and abs(commanded_speed_mps) > 1.0e-3
        and planned_speed_mps * commanded_speed_mps < 0.0
    )
    return TrackingDiagnostic(
        tracking_error_m=float(tracking_error_m),
        planned_speed_mps=float(planned_speed_mps),
        commanded_speed_mps=float(commanded_speed_mps),
        current_steering_rad=float(current_steering_rad),
        commanded_steering_rad=float(commanded_steering_rad),
        steering_rate_step_rad=float(steering_rate_step_rad),
        steering_saturated=steering_saturated,
        steering_rate_limited=steering_rate_limited,
        speed_direction_mismatch=speed_direction_mismatch,
    )


def signed_model_velocity(
    measured_velocity_mps: float,
    planned_velocity_mps: float,
    minimum_magnitude_mps: float,
) -> float:
    """Use measured speed magnitude with the active plan's motion direction.

    A kinematic steering model has no control authority at exactly zero speed.
    At a forward/reverse segment start, retain a small signed modeling speed so
    the MPC can select the correct weights and pre-position steering.
    """
    measured = float(measured_velocity_mps)
    planned = float(planned_velocity_mps)
    if abs(planned) <= 1.0e-3:
        return measured
    magnitude = max(abs(measured), max(float(minimum_magnitude_mps), 0.0))
    return copysign(magnitude, planned)


class TruckTrailerMpcNode:
    """Thin ROS adapter around `truck_trailer_mpc.core.TruckTrailerMpcController`."""

    def __init__(self):
        import rclpy
        from rclpy.node import Node

        class _Node(Node):
            pass

        self._node = _Node("truck_trailer_mpc")
        self._declare_parameters()
        from agilex_safety.pedestrian import install_guard
        self.pedestrian_safety_enabled, self._pedestrian_decision = install_guard(self._node)
        self._load_controller()
        # Committed reference pair: only ever updated together, and only from a
        # truck/trailer combination that passed the pairing checks.
        self._latest_trajectory = CachedMessage()
        self._latest_trailer_path = CachedMessage()
        # Most recent arrival on each reference topic, awaiting a matching partner.
        self._pending_trajectory: Any | None = None
        self._pending_trailer_path: Any | None = None
        self._last_pair_reject_log_s: float | None = None
        self._latest_odometry = CachedMessage()
        self._latest_trailer_state = CachedMessage()
        self._latest_steering = CachedMessage()
        self._previous_v1_command: float | None = None
        self._previous_steering_command: float | None = None
        self._search_start_idx = 0
        # Identity of the reference in use, and whether the vehicle is holding
        # stopped at its end (released when the reference changes).
        self._reference_key: tuple | None = None
        self._holding_path_end = False
        self._last_tracking_log_s: float | None = None
        self._last_safe_log_s: float | None = None
        self._last_safe_reason: str | None = None

        self._create_ros_interfaces()
        period = float(self._node.get_parameter("control_period_s").value)
        self._timer = self._node.create_timer(period, self._on_timer)
        self._rclpy = rclpy

    def spin(self) -> None:
        self._rclpy.spin(self._node)

    def destroy(self) -> None:
        self._node.destroy_node()

    def _declare_parameters(self) -> None:
        defaults = {
            "controller_config_path": "",
            "max_speed_mps": 0.5,
            "stopped_speed_mps": 0.03,
            "control_period_s": 0.05,
            "input_timeout_s": 0.5,
            "reference_trajectory_topic": "/planning/planner/trajectory",
            "reference_trailer_path_topic": "/planning/planner/trailer_path",
            "current_odometry_topic": "/localization/kinematic_state",
            "trailer_state_topic": "/vehicle/trailer_state",
            "current_steering_topic": "/vehicle/status/steering_status",
            "output_control_cmd_topic": "/control/command/control_cmd",
            "diagnostic_data_topic": "/control/truck_trailer_mpc/diagnostic_data",
            "predicted_path_topic": "/control/predicted_path",
            "trajectory_tracking_point": "trailer_rear_axle",
            "allow_hitch_angle_reconstruction": True,
            "publish_safe_command_on_stale_input": True,
            "safe_command_velocity_mps": 0.0,
            "safe_command_acceleration_mps2": -1.5,
            "safe_command_steering_rad": 0.0,
            # Once the trailer is within path_end_stop_distance_m of the end of
            # the reference (along the path; a lateral offset does not count),
            # command zero speed until a different reference arrives. The
            # planner decides what happens next (next segment, goal check,
            # replan).
            "stop_at_path_end": True,
            "path_end_stop_distance_m": 0.03,
            # Logging-only diagnostics. These values do not change the MPC.
            "diagnostic_log_period_s": 1.0,
            "diagnostic_warn_tracking_error_m": 0.5,
            "diagnostic_saturation_margin_rad": 0.01,
        }
        for name, value in defaults.items():
            self._node.declare_parameter(name, value)

    def _load_controller(self) -> None:
        from truck_trailer_mpc.core import TruckTrailerMpcController, load_controller_config

        config_path = str(self._node.get_parameter("controller_config_path").value)
        # With no override, load the package's default.yaml. Previously an empty
        # parameter bypassed YAML loading and silently used dataclass defaults
        # (notably R=15 instead of the configured value).
        #
        # Resolve it through the ament index rather than letting the library fall
        # back to its own source-relative path: once installed, truck_trailer_mpc.core
        # lives in site-packages and that relative path does not exist, so the
        # node died at startup with FileNotFoundError.
        if not config_path:
            config_path = str(_installed_controller_config_path())
        config = load_controller_config(config_path)
        from dataclasses import replace
        from math import isfinite
        speed = float(self._node.get_parameter("max_speed_mps").value)
        if not isfinite(speed) or speed <= 0:
            raise ValueError("max_speed_mps must be finite and positive")
        config = replace(config, V1_min_mps=max(config.V1_min_mps, -speed),
                         V1_max_mps=min(config.V1_max_mps, speed))
        self.overspeed = OverspeedGuard(
            speed, float(self._node.get_parameter("stopped_speed_mps").value), config.Ts
        )
        self._controller = TruckTrailerMpcController(config)

    def _create_ros_interfaces(self) -> None:
        from agilex_msgs.msg import Control
        from agilex_msgs.msg import Trajectory
        from agilex_msgs.msg import SteeringReport, TrailerState
        from nav_msgs.msg import Odometry, Path
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import Float64MultiArray

        self._control_msg_type = Control
        qos_depth = 1
        # The freespace planner latches both reference messages. A transient-local
        # subscription lets the controller receive a plan published before it starts.
        reference_qos = QoSProfile(
            depth=qos_depth,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._node.create_subscription(
            Trajectory,
            str(self._node.get_parameter("reference_trajectory_topic").value),
            self._on_reference_trajectory,
            reference_qos,
        )
        self._node.create_subscription(
            Path,
            str(self._node.get_parameter("reference_trailer_path_topic").value),
            self._on_reference_trailer_path,
            reference_qos,
        )
        self._node.create_subscription(
            Odometry,
            str(self._node.get_parameter("current_odometry_topic").value),
            lambda msg: self._cache(self._latest_odometry, msg),
            qos_depth,
        )
        self._node.create_subscription(
            TrailerState,
            str(self._node.get_parameter("trailer_state_topic").value),
            lambda msg: self._cache(self._latest_trailer_state, msg),
            qos_depth,
        )
        self._node.create_subscription(
            SteeringReport,
            str(self._node.get_parameter("current_steering_topic").value),
            lambda msg: self._cache(self._latest_steering, msg),
            qos_depth,
        )
        self._control_pub = self._node.create_publisher(
            Control,
            str(self._node.get_parameter("output_control_cmd_topic").value),
            qos_depth,
        )
        self._path_msg_type = Path
        self._prediction_pub = self._node.create_publisher(
            Path,
            str(self._node.get_parameter("predicted_path_topic").value),
            qos_depth,
        )
        self._diagnostic_msg_type = Float64MultiArray
        self._diagnostic_pub = self._node.create_publisher(
            Float64MultiArray,
            str(self._node.get_parameter("diagnostic_data_topic").value),
            qos_depth,
        )

    def _on_reference_trajectory(self, msg: Any) -> None:
        self._pending_trajectory = msg
        self._try_commit_reference_pair()

    def _on_reference_trailer_path(self, msg: Any) -> None:
        self._pending_trailer_path = msg
        self._try_commit_reference_pair()

    def _try_commit_reference_pair(self) -> None:
        """Adopt the pending truck/trailer messages only as a consistent pair.

        The two references arrive as separate messages, so between a publisher's
        two sends this node can hold the new truck reference alongside the
        previous trailer reference. Committing latest-of-each would then fail the
        pairing checks mid-cycle and emit a safe-stop command, which on a
        continuously replanning planner would recur indefinitely. Holding the
        last consistent pair until a complete new one arrives keeps the
        controller tracking across plan updates.
        """
        truck = self._pending_trajectory
        trailer = self._pending_trailer_path
        if truck is None or trailer is None:
            return
        if (
            truck.header.frame_id != trailer.header.frame_id
            or truck.header.stamp != trailer.header.stamp
            or len(truck.points) != len(trailer.poses)
        ):
            # Half-updated pair during a plan switch is normal and resolves on the
            # partner message; a persistent mismatch is a wiring fault, so surface
            # it at a rate that stays readable.
            self._log_pair_reject(truck, trailer)
            return
        now_s = self._now_s()
        self._latest_trajectory.message = truck
        self._latest_trajectory.stamp_s = now_s
        self._latest_trailer_path.message = trailer
        self._latest_trailer_path.stamp_s = now_s

    def _log_pair_reject(self, truck: Any, trailer: Any) -> None:
        now_s = self._now_s()
        if (
            self._last_pair_reject_log_s is not None
            and now_s - self._last_pair_reject_log_s < 2.0
        ):
            return
        self._last_pair_reject_log_s = now_s
        self._node.get_logger().warning(
            "Ignoring inconsistent reference pair: "
            f"frames '{truck.header.frame_id}'/'{trailer.header.frame_id}', "
            f"stamps {truck.header.stamp.sec}.{truck.header.stamp.nanosec:09d}/"
            f"{trailer.header.stamp.sec}.{trailer.header.stamp.nanosec:09d}, "
            f"points {len(truck.points)}/{len(trailer.poses)}. "
            "Retaining the last consistent pair."
        )

    def _cache(self, cache: CachedMessage, msg: Any) -> None:
        cache.message = msg
        cache.stamp_s = self._now_s()

    def _now_s(self) -> float:
        return self._node.get_clock().now().nanoseconds * 1.0e-9

    def _on_timer(self) -> None:
        now_s = self._now_s()
        decision = self._pedestrian_decision.current() if self.pedestrian_safety_enabled else None
        if decision is not None and (decision.stop_requested or decision.speed_limit_mps == 0):
            steering = self._latest_steering.message
            measured = float(steering.steering_tire_angle) if steering is not None else 0.0
            self._publish_control(measured if np.isfinite(measured) else 0.0, 0.0)
            self._publish_prediction(None)
            return  # preserve path identity, progress, endpoint and gear state
        timeout_s = float(self._node.get_parameter("input_timeout_s").value)
        if not self._latest_trajectory.received() or not self._latest_trailer_path.received():
            missing_reference = []
            if not self._latest_trajectory.received():
                missing_reference.append("truck trajectory")
            if not self._latest_trailer_path.received():
                missing_reference.append("trailer reference path")
            self._publish_safe_command(f"missing reference: {', '.join(missing_reference)}")
            return
        live_required = {
            "odometry": self._latest_odometry,
            "trailer state": self._latest_trailer_state,
            "steering": self._latest_steering,
        }
        stale_inputs = [
            name for name, cache in live_required.items() if not cache.fresh(now_s, timeout_s)
        ]
        if stale_inputs:
            self._publish_safe_command(
                f"stale or missing live input: {', '.join(stale_inputs)}"
            )
            return
        try:
            if (
                str(self._node.get_parameter("trajectory_tracking_point").value)
                != "trailer_rear_axle"
            ):
                raise ValueError(
                    "Truck-trailer MPC requires trajectory_tracking_point=trailer_rear_axle."
                )
            current_steering = float(self._latest_steering.message.steering_tire_angle)
            measured_v1 = float(self._latest_odometry.message.twist.twist.linear.x)
            ceiling = self.overspeed.ceiling(measured_v1, self._previous_v1_command, now_s)
            if self.overspeed.holding:
                self._log_safe_command(self.overspeed.stop_reason)
                self._publish_control(current_steering if np.isfinite(current_steering) else 0.0, 0.0)
                self._publish_prediction(None)
                return
            truck_trajectory_points = self._trajectory_points_from_msg(self._latest_trajectory.message)
            trailer_trajectory_points = self._trailer_trajectory_points_from_messages(
                self._latest_trajectory.message,
                self._latest_trailer_path.message,
            )
            path_reference = build_path_reference(
                trailer_trajectory_points,
                "trailer_rear_axle",
                # The planner's hitch angle, used by gamma_reference_mode "planned".
                gamma=planned_hitch_angles(truck_trajectory_points, trailer_trajectory_points),
            )
            plant_state = self._explicit_state_from_messages().as_array()
            self._track_reference_identity(path_reference)
            active_idx = self._nearest_reference_index(plant_state, path_reference)
            if self._at_path_end(path_reference, plant_state, active_idx):
                self._previous_v1_command = 0.0
                self._publish_control(current_steering, 0.0)
                self._publish_prediction(None)
                return
            V1_reference = nearest_velocity_reference(truck_trajectory_points, active_idx)
            previous_v1 = measured_v1 if self._previous_v1_command is None else self._previous_v1_command
            previous_delta = (current_steering if decision is not None or self._previous_steering_command is None
                              else self._previous_steering_command)
            # Keep the first input reachable from the last command. A stricter
            # pedestrian limit takes effect immediately, even during braking.
            reachable = abs(previous_v1) - self._controller.config.V1_rate_max
            limit = min(self._approach_limit(path_reference, plant_state, active_idx, previous_v1),
                        max(ceiling, reachable))
            if decision is not None:
                limit = min(limit, decision.speed_limit_mps)
                previous_v1 = float(np.clip(previous_v1, -decision.speed_limit_mps, decision.speed_limit_mps))
            output = self._controller.step(
                plant_state,
                np.array([previous_delta, previous_v1], dtype=float),
                V1_reference,
                path_reference,
                self._search_start_idx,
                measured_V1=measured_v1,
                measured_delta=current_steering,
                speed_limit_mps=limit,
            )
        except Exception as exc:  # ROS boundary: publish safe command and surface the error.
            self._node.get_logger().error(f"Truck-trailer MPC step failed: {exc}")
            self._publish_safe_command("controller failure")
            return

        try:
            self._search_start_idx = output.search_start_idx
            self._previous_v1_command = float(output.command.V1)
            self._log_tracking_diagnostic(
                now_s,
                truck_trajectory_points,
                current_steering,
                output,
            )
            self._publish_diagnostic_data(plant_state, output)
            self._publish_control(output.command.delta, output.command.V1)
            self._publish_prediction(predict_states(plant_state, output.debug["u_plan"], self._controller.config))
        except Exception as exc:
            # Diagnostics and ROS-message adaptation must never terminate the
            # control process after a successful MPC solve.
            self._node.get_logger().error(
                f"Truck-trailer MPC output handling failed: {exc}"
            )
            self._publish_safe_command("controller output failure")

    def _publish_diagnostic_data(self, plant_state, output) -> None:
        """Publish the exact state/reference pair used by this MPC cycle.

        Float64MultiArray layout is documented in the package README and kept
        deliberately flat so plotting does not affect the controller API.
        """
        ref = output.debug["ref"]
        msg = self._diagnostic_msg_type()
        msg.data = [
            float(plant_state[0]), float(ref.X_ref0),
            float(plant_state[1]), float(ref.Y_ref0),
            float(plant_state[2]), float(ref.theta_ref0),
            float(plant_state[3]), float(ref.gamma_ref),
            float(ref.errors), float(output.debug["active_path_idx"]),
            float(ref.theta_h), float(output.debug["solver_objective"]),
            float(output.debug["solver_iterations"]),
            float(output.debug["V1_reference"]), float(output.command.delta),
            float(ref.i0),
            float(ref.s_rem),
            float(output.debug.get("V1_measured", float("nan"))),
            float(output.command.V1),
        ]
        self._diagnostic_pub.publish(msg)

    def _track_reference_identity(self, path_reference) -> None:
        """Reset per-reference state when the reference in use changes."""
        key = (
            path_reference.length,
            round(float(path_reference.x[0]), 3),
            round(float(path_reference.y[0]), 3),
            round(float(path_reference.x[-1]), 3),
            round(float(path_reference.y[-1]), 3),
        )
        if key == self._reference_key:
            return
        self._reference_key = key
        # The search index belonged to the previous reference.
        self._search_start_idx = 0
        self._holding_path_end = False

    def _approach_limit(self, path, state, index, previous_speed):
        """Give the joint optimizer a reachable speed ceiling before the stop gate."""
        config = self._controller.config
        maximum = max(abs(config.V1_min_mps), config.V1_max_mps)
        if not self._node.get_parameter("stop_at_path_end").value:
            return maximum
        remaining = remaining_distance_to_path_end(path, state[0], state[1], index)
        if remaining is None:
            remaining = path.s[-1] - path.s[index]
        distance = float(self._node.get_parameter("path_end_stop_distance_m").value)
        braking = config.max_V1_rate_mps2
        target = approach_speed(remaining, distance, braking, config.Ts)
        return min(maximum, max(target, abs(previous_speed) - braking * config.Ts))

    def _at_path_end(self, path_reference, plant_state, active_idx: int) -> bool:
        """Whether to hold stopped at the end of the current reference (latched)."""
        if not bool(self._node.get_parameter("stop_at_path_end").value):
            self._holding_path_end = False
            return False
        if self._holding_path_end:
            return True
        remaining = remaining_distance_to_path_end(
            path_reference, float(plant_state[0]), float(plant_state[1]), active_idx
        )
        if remaining is None or remaining > float(
            self._node.get_parameter("path_end_stop_distance_m").value
        ):
            return False
        self._holding_path_end = True
        self._node.get_logger().info(
            f"Trailer reached the end of the reference ({remaining:+.3f} m along the path): "
            "holding stopped until a new reference arrives."
        )
        return True

    def _nearest_reference_index(self, plant_state, path_reference) -> int:
        """Return the nearest searchable path index for the planned speed target."""
        start_idx = int(np.clip(self._search_start_idx, 0, path_reference.length - 1))
        distances = np.hypot(
            path_reference.x[start_idx:] - float(plant_state[0]),
            path_reference.y[start_idx:] - float(plant_state[1]),
        )
        return start_idx + int(np.argmin(distances))

    def _publish_control(self, steering_rad: float, velocity_mps: float) -> None:
        """Publish both decisions from the joint MPC."""
        if self.pedestrian_safety_enabled:
            from agilex_safety.pedestrian import limit_command
            steering = self._latest_steering.message
            measured = float(steering.steering_tire_angle) if steering is not None else 0.0
            velocity_mps, steering_rad = limit_command(
                (velocity_mps, steering_rad), measured, self._pedestrian_decision.current())
        msg = self._control_msg_type()
        stamp = self._node.get_clock().now().to_msg()
        msg.stamp = stamp
        msg.control_time = stamp
        msg.lateral.stamp = stamp
        msg.lateral.control_time = stamp
        msg.longitudinal.stamp = stamp
        msg.longitudinal.control_time = stamp
        msg.lateral.steering_tire_angle = float(steering_rad)
        msg.longitudinal.velocity = float(velocity_mps)
        msg.longitudinal.acceleration = 0.0
        msg.longitudinal.jerk = 0.0
        msg.longitudinal.is_defined_acceleration = False
        msg.longitudinal.is_defined_jerk = False
        self._control_pub.publish(msg)
        self._previous_steering_command = float(steering_rad)
        self._previous_v1_command = float(velocity_mps)

    def _log_tracking_diagnostic(
        self,
        now_s: float,
        truck_trajectory_points: list[TrajectoryPoint2D],
        current_steering_rad: float,
        output,
    ) -> None:
        """Emit enough information to diagnose tracking without log flooding."""
        period_s = max(float(self._node.get_parameter("diagnostic_log_period_s").value), 0.0)
        if (
            self._last_tracking_log_s is not None
            and now_s - self._last_tracking_log_s < period_s
        ):
            return
        self._last_tracking_log_s = now_s

        debug = output.debug
        ref = debug["ref"]
        active_path_idx = int(debug["active_path_idx"])
        planned_speed_mps = nearest_velocity_reference(truck_trajectory_points, active_path_idx)
        diagnostic = make_tracking_diagnostic(
            tracking_error_m=float(ref.errors),
            planned_speed_mps=planned_speed_mps,
            commanded_speed_mps=float(output.command.V1),
            current_steering_rad=current_steering_rad,
            commanded_steering_rad=float(output.command.delta),
            previous_steering_command_rad=debug.get("delta_previous_command", current_steering_rad),
            steering_limit_rad=float(self._controller.config.umax),
            steering_rate_limit_step_rad=float(self._controller.config.delta_umax),
            saturation_margin_rad=float(
                self._node.get_parameter("diagnostic_saturation_margin_rad").value
            ),
        )
        warnings = []
        if diagnostic.tracking_error_m > float(
            self._node.get_parameter("diagnostic_warn_tracking_error_m").value
        ):
            warnings.append("large_tracking_error")
        if diagnostic.steering_saturated:
            warnings.append("steering_saturated")
        if diagnostic.steering_rate_limited:
            warnings.append("steering_rate_limited")
        if diagnostic.speed_direction_mismatch:
            warnings.append("speed_direction_mismatch")
        message = (
            "Truck-trailer MPC: "
            f"ref_error={diagnostic.tracking_error_m:.3f}m "
            f"ref_idx={ref.i0}/{active_path_idx} segment={debug['active_label']:.0f} "
            f"mode={debug['weight_mode']} V_plan={diagnostic.planned_speed_mps:.3f}m/s "
            f"V_cmd={diagnostic.commanded_speed_mps:.3f}m/s "
            f"delta={diagnostic.current_steering_rad:.3f}->{diagnostic.commanded_steering_rad:.3f}rad "
            f"d_delta={diagnostic.steering_rate_step_rad:.3f}rad "
            f"solver={debug['solver_status']} iter={debug['solver_iterations']} "
            f"objective={debug['solver_objective']:.3f}"
            + (f" warnings={','.join(warnings)}" if warnings else "")
        )
        # rclpy identifies a logging call by its Python call site and rejects
        # changing that site's severity between invocations. Keep INFO and WARN
        # on distinct source lines rather than invoking a selected bound method.
        if warnings:
            self._node.get_logger().warning(message)
        else:
            self._node.get_logger().info(message)

    def _publish_prediction(self, states) -> None:
        """The MPC horizon at the truck rear axle as a Path; empty while not tracking."""
        from geometry_msgs.msg import PoseStamped

        path = self._path_msg_type()
        path.header.stamp = self._node.get_clock().now().to_msg()
        odometry = self._latest_odometry.message
        path.header.frame_id = odometry.header.frame_id if odometry is not None else "map"
        for X in states if states is not None else ():
            truck = measurement_from_state(X, 0.0, self._controller.config.geom)
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y = truck.x1, truck.y1
            pose.pose.orientation.z = float(np.sin(truck.psi1 / 2.0))
            pose.pose.orientation.w = float(np.cos(truck.psi1 / 2.0))
            path.poses.append(pose)
        self._prediction_pub.publish(path)

    def _publish_safe_command(self, reason: str) -> None:
        self._publish_prediction(None)
        if not bool(self._node.get_parameter("publish_safe_command_on_stale_input").value):
            self._log_safe_command(f"Not publishing control command: {reason}")
            return
        self._log_safe_command(f"Publishing safe command: {reason}")
        self._previous_v1_command = float(self._node.get_parameter("safe_command_velocity_mps").value)
        self._publish_fallback_safe_control()

    def _log_safe_command(self, message: str) -> None:
        """Log a changed safety reason immediately, then at a bounded rate."""
        now_s = self._now_s()
        period_s = max(float(self._node.get_parameter("diagnostic_log_period_s").value), 0.0)
        reason_changed = message != self._last_safe_reason
        if (
            reason_changed
            or self._last_safe_log_s is None
            or now_s - self._last_safe_log_s >= period_s
        ):
            self._node.get_logger().warning(message)
            self._last_safe_log_s = now_s
            self._last_safe_reason = message

    def _publish_fallback_safe_control(self) -> None:
        if self.pedestrian_safety_enabled:
            steering = self._latest_steering.message
            measured = float(steering.steering_tire_angle) if steering is not None else 0.0
            self._publish_control(measured if np.isfinite(measured) else 0.0, 0.0)
            return
        msg = self._control_msg_type()
        stamp = self._node.get_clock().now().to_msg()
        msg.stamp = stamp
        msg.lateral.stamp = stamp
        msg.longitudinal.stamp = stamp
        msg.lateral.steering_tire_angle = float(self._node.get_parameter("safe_command_steering_rad").value)
        msg.longitudinal.velocity = float(self._node.get_parameter("safe_command_velocity_mps").value)
        msg.longitudinal.acceleration = float(self._node.get_parameter("safe_command_acceleration_mps2").value)
        msg.longitudinal.is_defined_acceleration = True
        self._control_pub.publish(msg)
        self._previous_steering_command = float(msg.lateral.steering_tire_angle)

    def _explicit_state_from_messages(self):
        truck_pose = self._planar_pose_from_odometry(self._latest_odometry.message)
        trailer_state = self._latest_trailer_state.message
        trailer_pose = self._try_trailer_pose_from_state(trailer_state)
        if trailer_pose is not None:
            return explicit_state_from_full_poses(truck_pose, trailer_pose)
        if bool(self._node.get_parameter("allow_hitch_angle_reconstruction").value) and hasattr(trailer_state, "hitch_angle"):
            return explicit_state_from_hitch_angle(truck_pose, float(trailer_state.hitch_angle), self._controller.config.geom)
        raise ValueError("Trailer state does not expose full pose or hitch_angle reconstruction input.")

    def _trajectory_points_from_msg(self, trajectory_msg) -> list[TrajectoryPoint2D]:
        return [
            TrajectoryPoint2D(
                x=float(point.pose.position.x),
                y=float(point.pose.position.y),
                yaw=self._yaw_from_quaternion(point.pose.orientation),
                longitudinal_velocity_mps=float(point.longitudinal_velocity_mps),
            )
            for point in trajectory_msg.points
        ]

    def _trailer_trajectory_points_from_messages(
        self, trajectory_msg, trailer_path_msg
    ) -> list[TrajectoryPoint2D]:
        """Combine truck velocity references with synchronized trailer poses."""
        trajectory_points = self._trajectory_points_from_msg(trajectory_msg)
        trailer_poses = trailer_path_msg.poses
        if trajectory_msg.header.frame_id != trailer_path_msg.header.frame_id:
            raise ValueError("Truck trajectory and trailer path use different frames.")
        if trajectory_msg.header.stamp != trailer_path_msg.header.stamp:
            raise ValueError("Truck trajectory and trailer path timestamps do not match.")
        if len(trajectory_points) != len(trailer_poses):
            raise ValueError(
                "Truck trajectory and trailer path must have the same number of points."
            )
        return [
            TrajectoryPoint2D(
                x=float(trailer_pose.pose.position.x),
                y=float(trailer_pose.pose.position.y),
                yaw=self._yaw_from_quaternion(trailer_pose.pose.orientation),
                longitudinal_velocity_mps=truck_point.longitudinal_velocity_mps,
            )
            for truck_point, trailer_pose in zip(trajectory_points, trailer_poses)
        ]

    def _planar_pose_from_odometry(self, odom_msg) -> PlanarPose:
        return PlanarPose(
            x=float(odom_msg.pose.pose.position.x),
            y=float(odom_msg.pose.pose.position.y),
            yaw=self._yaw_from_quaternion(odom_msg.pose.pose.orientation),
        )

    def _try_trailer_pose_from_state(self, trailer_state_msg) -> PlanarPose | None:
        # AgileX trailer-state variants differ by repo. This intentionally
        # supports obvious pose-bearing shapes while keeping hitch-angle fallback.
        if hasattr(trailer_state_msg, "pose"):
            pose = trailer_state_msg.pose.pose if hasattr(trailer_state_msg.pose, "pose") else trailer_state_msg.pose
            return PlanarPose(
                x=float(pose.position.x),
                y=float(pose.position.y),
                yaw=self._yaw_from_quaternion(pose.orientation),
            )
        if hasattr(trailer_state_msg, "odoms") and trailer_state_msg.odoms:
            return self._planar_pose_from_odometry(trailer_state_msg.odoms[-1])
        return None

    def _yaw_from_quaternion(self, quaternion) -> float:
        # Planar yaw straight from the quaternion (agilex_stack: replaces the
        # tf_transformations import, which is not packaged for every ROS distro).
        from math import atan2

        x, y, z, w = (float(quaternion.x), float(quaternion.y), float(quaternion.z), float(quaternion.w))
        return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main(args=None) -> None:
    import rclpy

    rclpy.init(args=args)
    node = TruckTrailerMpcNode()
    try:
        node.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
