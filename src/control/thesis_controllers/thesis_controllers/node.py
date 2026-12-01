"""AgileX ROS transport for the repository-local numerical controllers."""

import json
import time
from dataclasses import asdict, is_dataclass

import numpy as np
from truck_trailer_lqr.node import TruckTrailerLqrNode

from .backend import ThesisBackend, require_fresh_command
from .execution import ThesisFollower


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return asdict(value)
    return str(value)


class ThesisControllerNode(TruckTrailerLqrNode):
    """Retain freshness/frame/jump guards and reject commands computed too late."""

    def __init__(self, selection, **kwargs):
        self.selection = selection
        self._compute_ms = None
        super().__init__(
            name=selection,
            extra_defaults={
                "max_steer_rate_rad_s": float(np.deg2rad(20)),
                "max_articulation_rad": float(np.deg2rad(68.75)),
                "gain_floor_mps": 0.1,
            },
            **kwargs,
        )
        self.declare_parameter("maximum_command_age_s", 0.3)
        self.maximum_command_age_s = float(self.p("maximum_command_age_s"))
        if (
            not np.isfinite(self.maximum_command_age_s)
            or not 0 < self.maximum_command_age_s <= 0.3
        ):
            raise ValueError(
                "maximum_command_age_s must be positive and <= chassis watchdog 0.3 s"
            )
        self.follower = ThesisFollower(
            self.follower.backend,
            stop_distance=float(self.p("stop_distance_m")),
            stopped_speed=float(self.p("stopped_speed_mps")),
            presteer_tolerance=float(self.p("presteer_tolerance_rad")),
        )
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String

        self._diagnostic_type = String
        self._diagnostics = self.create_publisher(
            String, "/control/thesis/diagnostic_data", 10
        )
        self._configuration = self.create_publisher(
            String,
            "/control/thesis/configuration",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        configuration = self.follower.backend.provenance()
        configuration["executor"] = {
            "kind": "agilex_paired_spatial_reference",
            "maximum_command_age_s": self.maximum_command_age_s,
            "endpoint_position_tolerance_m": self.follower.stop_distance,
            "measured_stop_speed_mps": self.follower.stopped_speed,
            "measured_stop_hold_s": self.follower.stop_hold_s,
            "real_time_delays_simulated": False,
        }
        self._configuration.publish(
            String(data=json.dumps(configuration, default=json_value))
        )
        self.get_logger().info(
            f"{selection}: local numerical core, robot geometry, command-age watchdog enabled"
        )

    def _backend(self, node):
        return ThesisBackend(
            self.selection,
            node.limits(),
            hitch_offset=float(node.p("hitch_offset_m")),
            trailer_length=float(node.p("trailer_length_m")),
            max_articulation_rad=float(node.p("max_articulation_rad")),
        )

    def compute(self):
        if self._localization_jumped:
            return super().compute()
        # Keep the timestamps of the inputs used for this calculation. A
        # callback receiving newer feedback during a future reentrant solve
        # must not make an old-state command appear fresh afterward.
        input_stamps = (
            self._odometry_s,
            self._steering_s,
            self._trailer_state_s,
        )
        measured_state = self.current_state()
        measured_steering = float(self.steering.steering_tire_angle)
        started = time.perf_counter()
        command = self.follower.step(
            measured_state,
            measured_steering,
            now_s=self._now_s(),
            **self.pedestrian_limits(),
        )
        self._compute_ms = (time.perf_counter() - started) * 1000
        now = self._now_s()
        require_fresh_command(
            self._compute_ms / 1000,
            now,
            input_stamps,
            self.maximum_command_age_s,
        )
        return command

    def _on_timer(self):
        self._compute_ms = None
        super()._on_timer()
        payload = {
            "controller": self.selection,
            "time_s": self._now_s(),
            "controller_pipeline_ms": self._compute_ms,
            "period_ms": self.control_period_s * 1000,
            "deadline_missed": self._compute_ms is not None
            and self._compute_ms > self.control_period_s * 1000,
            "status": self.follower.status,
            "stop_reason": self._last_reason,
            "debug": self.follower.last_debug,
        }
        self._diagnostics.publish(
            self._diagnostic_type(data=json.dumps(payload, default=json_value))
        )


def main(selection, args=None):
    import rclpy

    rclpy.init(args=args)
    node = None
    try:
        node = ThesisControllerNode(selection)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node._publish(None)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def lqr_main(args=None):
    main("thesis_lqr", args)


def baseline_main(args=None):
    main("thesis_baseline_mpc", args)


def new_main(args=None):
    main("thesis_new_mpc", args)
