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
        self._cycle_inputs = None
        self._cycle_error = None
        self._cycle_debug = {}
        super().__init__(
            name=selection,
            extra_defaults={
                "max_steer_rate_rad_s": float(np.deg2rad(20)),
                "gain_floor_mps": 0.1,
                "baseline_use_planned_references": False,
                "stagewise_longitudinal_weight": 0.0,
                "stagewise_fast_assembly": False,
                "stagewise_qp_formulation": "sparse",
                "stagewise_solver_backend": "osqp",
                "stagewise_reuse_solver": False,
                "stagewise_terminal_cost": "none",
                "stagewise_minimum_moving_speed_mps": 0.0,
                "stagewise_steering_reference_weight": 15.0,
                "stagewise_steering_increment_weight": 50.0,
            },
            **kwargs,
        )
        self.declare_parameter("maximum_command_age_s", 0.3)
        self.declare_parameter("presteer_timeout_s", 5.0)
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
            presteer_timeout_s=float(self.p("presteer_timeout_s")),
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
            "overspeed_stop_mps": self.follower.overspeed_stop_mps,
            "overspeed_tolerance_mps": self.follower.overspeed_tolerance_mps,
            "overspeed_timeout_s": self.follower.overspeed_timeout_s,
            "endpoint_position_tolerance_m": self.follower.stop_distance,
            "measured_stop_speed_mps": self.follower.stopped_speed,
            "measured_stop_hold_s": self.follower.stop_hold_s,
            "presteer_timeout_s": self.follower.presteer_timeout_s,
            "presteer_timeout_recovery": "controller_restart",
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
            baseline_use_planned_references=bool(node.p("baseline_use_planned_references"))
            if self.selection == "thesis_baseline_mpc" else False,
            stagewise_options={
                "longitudinal_weight": float(node.p("stagewise_longitudinal_weight")),
                "fast_assembly": bool(node.p("stagewise_fast_assembly")),
                "qp_formulation": str(node.p("stagewise_qp_formulation")),
                "solver_backend": str(node.p("stagewise_solver_backend")),
                "solver_reuse_workspace": bool(node.p("stagewise_reuse_solver")),
                "terminal_cost": None if str(node.p("stagewise_terminal_cost")) == "none"
                else str(node.p("stagewise_terminal_cost")),
            } if self.selection == "thesis_new_mpc" else None,
            minimum_moving_speed_mps=(float(node.p("stagewise_minimum_moving_speed_mps")) or None)
            if self.selection == "thesis_new_mpc" else None,
            steering_reference_weight=float(node.p("stagewise_steering_reference_weight"))
            if self.selection == "thesis_new_mpc" else None,
            steering_increment_weight=float(node.p("stagewise_steering_increment_weight"))
            if self.selection == "thesis_new_mpc" else None,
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
        self._cycle_inputs = {
            "measured_state": measured_state.copy(),
            "measured_steering": measured_steering,
            "previous_command": None if self.follower.previous is None
            else self.follower.previous.copy(),
        }
        started = time.perf_counter()
        try:
            try:
                command = self.follower.step(
                    measured_state,
                    measured_steering,
                    now_s=self._now_s(),
                    **self.pedestrian_limits(),
                )
            finally:
                self._compute_ms = (time.perf_counter() - started) * 1000
                # The shared transport may reset the follower after a failed
                # solve. Preserve this attempt before that reset clears debug.
                self._cycle_debug = dict(self.follower.last_debug)
                now = self._now_s()
                self._cycle_inputs["input_ages_s"] = dict(zip(
                    ("odometry", "steering", "hitch"),
                    (now - stamp for stamp in input_stamps),
                ))
            require_fresh_command(
                self._compute_ms / 1000,
                now,
                input_stamps,
                self.maximum_command_age_s,
            )
        except Exception as error:
            self._cycle_error = f"{type(error).__name__}: {error}"
            raise
        return command

    def _on_timer(self):
        self._compute_ms = None
        self._cycle_inputs = None
        self._cycle_error = None
        self._cycle_debug = {}
        previous_status = self.follower.status
        super()._on_timer()
        reason = self._last_reason
        if self.follower.status == "overspeed_stop" and reason is None:
            reason = "overspeed: waiting for measured stop"
            if previous_status != "overspeed_stop":
                self.get_logger().warning(
                    f"{reason} (measured {self._cycle_inputs['measured_state'][4]:.3f} m/s, "
                    f"limit {self.max_speed_mps:.3f} m/s)"
                )
        payload = {
            "controller": self.selection,
            "time_s": self._now_s(),
            "controller_pipeline_ms": self._compute_ms,
            "period_ms": self.control_period_s * 1000,
            "deadline_missed": self._compute_ms is not None
            and self._compute_ms > self.control_period_s * 1000,
            "status": self.follower.status,
            "stop_reason": reason,
            "cycle_error": self._cycle_error,
            "inputs": self._cycle_inputs,
            "debug": self._cycle_debug,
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
