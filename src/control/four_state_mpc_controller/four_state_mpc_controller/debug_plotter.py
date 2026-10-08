#!/usr/bin/env python3
"""Record and plot a complete Four-State MPC ROS experiment."""

from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .angle import wrap_to_pi


CSV_FIELDS = (
    "time_s",
    "truck_x_m", "truck_y_m", "truck_yaw_rad",
    "state_x2_m", "ref_x2_m", "state_y2_m", "ref_y2_m",
    "state_psi2_rad", "ref_psi2_rad", "state_gamma_rad", "ref_gamma_rad",
    "position_error_m", "cross_track_error_m", "along_track_error_m",
    "heading_error_rad", "hitch_error_rad", "reference_index",
    "controller_path_index", "lookahead_heading_error_rad",
    "remaining_segment_m", "solver_objective", "solver_iterations",
    "reference_velocity_mps", "measured_velocity_mps",
    "model_velocity_mps",
    "mpc_steering_rad", "final_steering_rad", "measured_steering_rad",
    "solo_steering_rad", "mpc_velocity_mps", "final_velocity_mps",
    "solo_velocity_mps", "final_acceleration_mps2", "final_jerk_mps3",
    "gated_steering_rad", "gated_velocity_mps", "gated_acceleration_mps2",
    "requested_gear", "gated_gear", "reported_gear",
    "operation_mode", "autoware_control_enabled",
)


def yaw_from_quaternion(q: Any) -> float:
    """Return planar yaw without requiring tf_transformations."""
    return math.atan2(
        2.0 * (float(q.w) * float(q.z) + float(q.x) * float(q.y)),
        1.0 - 2.0 * (float(q.y) ** 2 + float(q.z) ** 2),
    )


def build_sample(
    *, now_s: float, start_s: float, odometry: Any, trailer_state: Any,
    steering_report: Any, truck_trajectory: Any, trailer_path: Any,
    mpc_control: Any, solo_control: Any, final_control: Any,
    gated_control: Any, requested_gear: Any, gated_gear: Any,
    reported_gear: Any, operation_mode: Any, diagnostic_data: Any,
) -> dict[str, float]:
    """Convert the latest synchronized-enough ROS inputs into one diagnostic row."""
    del trailer_state, trailer_path  # State/reference values come directly from the MPC.
    diagnostic = list(diagnostic_data.data)
    if len(diagnostic) < 16:
        raise ValueError(f"diagnostic_data has {len(diagnostic)} values; expected 16")
    controller_index = int(np.clip(round(diagnostic[9]), 0, len(truck_trajectory.points) - 1))
    truck_ref = truck_trajectory.points[controller_index]
    truck_x = float(odometry.pose.pose.position.x)
    truck_y = float(odometry.pose.pose.position.y)
    truck_yaw = yaw_from_quaternion(odometry.pose.pose.orientation)
    # These are the exact plant state and instantaneous reference used by the MPC.
    state_x, ref_x = diagnostic[0], diagnostic[1]
    state_y, ref_y = diagnostic[2], diagnostic[3]
    state_yaw, ref_yaw = diagnostic[4], diagnostic[5]
    state_gamma, ref_gamma = diagnostic[6], diagnostic[7]
    dx = state_x - ref_x
    dy = state_y - ref_y
    cross_track = -math.sin(ref_yaw) * dx + math.cos(ref_yaw) * dy
    along_track = math.cos(ref_yaw) * dx + math.sin(ref_yaw) * dy

    return {
        "time_s": now_s - start_s,
        "truck_x_m": truck_x,
        "truck_y_m": truck_y,
        "truck_yaw_rad": truck_yaw,
        "state_x2_m": state_x,
        "ref_x2_m": ref_x,
        "state_y2_m": state_y,
        "ref_y2_m": ref_y,
        "state_psi2_rad": state_yaw,
        "ref_psi2_rad": ref_yaw,
        "state_gamma_rad": state_gamma,
        "ref_gamma_rad": ref_gamma,
        "position_error_m": float(diagnostic[8]),
        "cross_track_error_m": cross_track,
        "along_track_error_m": along_track,
        "heading_error_rad": wrap_to_pi(state_yaw - ref_yaw),
        "hitch_error_rad": wrap_to_pi(state_gamma - ref_gamma),
        "reference_index": float(diagnostic[15]),
        "controller_path_index": float(diagnostic[9]),
        "lookahead_heading_error_rad": float(diagnostic[10]),
        "remaining_segment_m": float(diagnostic[16]) if len(diagnostic) > 16 else float("nan"),
        "solver_objective": float(diagnostic[11]),
        "solver_iterations": float(diagnostic[12]),
        "reference_velocity_mps": float(truck_ref.longitudinal_velocity_mps),
        "measured_velocity_mps": float(odometry.twist.twist.linear.x),
        "model_velocity_mps": float(diagnostic[13]),
        "mpc_steering_rad": float(mpc_control.lateral.steering_tire_angle),
        "final_steering_rad": float(final_control.lateral.steering_tire_angle),
        "measured_steering_rad": float(steering_report.steering_tire_angle),
        "solo_steering_rad": float(solo_control.lateral.steering_tire_angle),
        "mpc_velocity_mps": float(mpc_control.longitudinal.velocity),
        "final_velocity_mps": float(final_control.longitudinal.velocity),
        "solo_velocity_mps": float(solo_control.longitudinal.velocity),
        "final_acceleration_mps2": float(final_control.longitudinal.acceleration),
        "final_jerk_mps3": float(final_control.longitudinal.jerk),
        "gated_steering_rad": float(gated_control.lateral.steering_tire_angle),
        "gated_velocity_mps": float(gated_control.longitudinal.velocity),
        "gated_acceleration_mps2": float(gated_control.longitudinal.acceleration),
        "requested_gear": float(requested_gear.command),
        "gated_gear": float(gated_gear.command),
        "reported_gear": float(reported_gear.report),
        "operation_mode": float(operation_mode.mode),
        "autoware_control_enabled": float(operation_mode.is_autoware_control_enabled),
    }


def _column(rows: list[dict[str, float]], name: str) -> np.ndarray:
    return np.asarray([row[name] for row in rows], dtype=float)


def write_csv(rows: list[dict[str, float]], destination: Path) -> None:
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(source: Path) -> list[dict[str, float]]:
    """Load a recorded run for recovery or offline replotting."""
    with source.open("r", newline="", encoding="utf-8") as stream:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(stream)
        ]


def planner_trajectory_snapshot(truck_trajectory: Any, trailer_path: Any) -> dict[str, Any]:
    """Copy one synchronized planner output into a ROS-independent structure."""
    if truck_trajectory.header.frame_id != trailer_path.header.frame_id:
        raise ValueError("Truck trajectory and trailer path frames do not match")
    if truck_trajectory.header.stamp != trailer_path.header.stamp:
        raise ValueError("Truck trajectory and trailer path timestamps do not match")
    if not truck_trajectory.points or len(truck_trajectory.points) != len(trailer_path.poses):
        raise ValueError("Truck trajectory and trailer path point counts do not match")
    return {
        "frame_id": str(truck_trajectory.header.frame_id),
        "stamp_sec": int(truck_trajectory.header.stamp.sec),
        "stamp_nanosec": int(truck_trajectory.header.stamp.nanosec),
        "truck_x_m": [float(point.pose.position.x) for point in truck_trajectory.points],
        "truck_y_m": [float(point.pose.position.y) for point in truck_trajectory.points],
        "trailer_x_m": [float(pose.pose.position.x) for pose in trailer_path.poses],
        "trailer_y_m": [float(pose.pose.position.y) for pose in trailer_path.poses],
    }


def planner_trajectory_key(snapshot: dict[str, Any]) -> tuple[Any, ...]:
    """Return a coordinate-based identity so republished plans are only drawn once."""
    coordinates = (
        snapshot["truck_x_m"], snapshot["truck_y_m"],
        snapshot["trailer_x_m"], snapshot["trailer_y_m"],
    )
    return tuple(
        round(float(value), 6)
        for series in coordinates
        for value in series
    )


def write_planner_trajectories(trajectories: list[dict[str, Any]], destination: Path) -> None:
    destination.write_text(json.dumps(trajectories, indent=2) + "\n", encoding="utf-8")


def _load_pyplot():
    """Initialize Matplotlib early so ROS shutdown is only used for rendering."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save_figure(fig: Any, directory: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(directory / name, dpi=160, bbox_inches="tight")


def render_plots(
    rows: list[dict[str, float]], truck_trajectory: Any | None,
    trailer_path: Any | None, directory: Path,
    planner_trajectories: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Render high-resolution, headless diagnostic figures."""
    plt = _load_pyplot()

    t = _column(rows, "time_s")
    produced: list[str] = []

    fig, ax = plt.subplots(figsize=(10, 8))
    planner_trajectories = planner_trajectories or []
    for trajectory_index, trajectory in enumerate(planner_trajectories):
        # The final plan is plotted prominently below. Earlier complete plans
        # remain visible so planner revisions over the run can be inspected.
        if trajectory_index == len(planner_trajectories) - 1:
            continue
        history_label = "earlier planned trajectories" if trajectory_index == 0 else None
        ax.plot(
            trajectory["truck_x_m"], trajectory["truck_y_m"],
            color="tab:orange", alpha=0.28, linewidth=1.0, label=history_label,
        )
        ax.plot(
            trajectory["trailer_x_m"], trajectory["trailer_y_m"],
            color="tab:purple", alpha=0.28, linewidth=1.0,
        )
    if truck_trajectory is not None and trailer_path is not None:
        truck_ref_x = [point.pose.position.x for point in truck_trajectory.points]
        truck_ref_y = [point.pose.position.y for point in truck_trajectory.points]
        trailer_ref_x = [pose.pose.position.x for pose in trailer_path.poses]
        trailer_ref_y = [pose.pose.position.y for pose in trailer_path.poses]
        truck_reference_label = "latest planned truck rear axle"
        trailer_reference_label = "latest planned trailer rear axle"
    elif planner_trajectories:
        latest = planner_trajectories[-1]
        truck_ref_x = latest["truck_x_m"]
        truck_ref_y = latest["truck_y_m"]
        trailer_ref_x = latest["trailer_x_m"]
        trailer_ref_y = latest["trailer_y_m"]
        truck_reference_label = "latest planned truck rear axle"
        trailer_reference_label = "latest planned trailer rear axle"
    else:
        truck_ref_x = []
        truck_ref_y = []
        trailer_ref_x = _column(rows, "ref_x2_m")
        trailer_ref_y = _column(rows, "ref_y2_m")
        truck_reference_label = None
        trailer_reference_label = "sampled MPC trailer reference"
    if truck_reference_label is not None:
        ax.plot(
            truck_ref_x, truck_ref_y, "--", color="tab:orange",
            linewidth=2.0, label=truck_reference_label,
        )
    ax.plot(
        trailer_ref_x, trailer_ref_y, "--", color="tab:purple",
        linewidth=2.0, label=trailer_reference_label,
    )
    ax.plot(_column(rows, "truck_x_m"), _column(rows, "truck_y_m"), label="actual truck")
    ax.plot(_column(rows, "state_x2_m"), _column(rows, "state_y2_m"), label="actual trailer")
    ax.scatter(trailer_ref_x[:1], trailer_ref_y[:1], marker="o", color="green", label="start")
    ax.scatter(trailer_ref_x[-1:], trailer_ref_y[-1:], marker="x", color="red", label="goal")
    ax.set(title="Planner Output and Executed Trajectories", xlabel="map x [m]", ylabel="map y [m]")
    ax.axis("equal")
    ax.grid(True)
    ax.legend()
    _save_figure(fig, directory, "01_trajectory_tracking.png")
    produced.append("01_trajectory_tracking.png")

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    state_pairs = (
        ("state_x2_m", "ref_x2_m", "Trailer X2 [m]"),
        ("state_y2_m", "ref_y2_m", "Trailer Y2 [m]"),
        ("state_psi2_rad", "ref_psi2_rad", "Trailer yaw psi2 [deg]"),
        ("state_gamma_rad", "ref_gamma_rad", "Hitch angle gamma [deg]"),
    )
    for axis, (actual_key, ref_key, label) in zip(axes, state_pairs):
        actual = _column(rows, actual_key)
        reference = _column(rows, ref_key)
        if "rad" in actual_key:
            actual = np.degrees(np.unwrap(actual))
            reference = np.degrees(np.unwrap(reference))
        axis.plot(t, actual, label="state")
        axis.plot(t, reference, "--", label="reference")
        axis.set_ylabel(label)
        axis.grid(True)
        axis.legend(loc="best")
    axes[-1].set_xlabel("time [s]")
    fig.suptitle("All Four MPC States vs Reference")
    _save_figure(fig, directory, "02_states_vs_reference.png")
    produced.append("02_states_vs_reference.png")

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(t, _column(rows, "position_error_m"), label="Euclidean")
    axes[0].plot(t, _column(rows, "cross_track_error_m"), label="cross-track")
    axes[0].plot(t, _column(rows, "along_track_error_m"), label="along-track")
    axes[0].set_ylabel("position error [m]")
    axes[1].plot(t, np.degrees(_column(rows, "heading_error_rad")), label="heading")
    axes[1].set_ylabel("heading error [deg]")
    axes[2].plot(t, np.degrees(_column(rows, "hitch_error_rad")), label="hitch")
    axes[2].set_ylabel("hitch error [deg]")
    axes[2].set_xlabel("time [s]")
    for axis in axes:
        axis.grid(True)
        axis.legend(loc="best") if axis.lines else None
    fig.suptitle("Controller Tracking Errors")
    _save_figure(fig, directory, "03_tracking_errors.png")
    produced.append("03_tracking_errors.png")

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    axes[0].plot(t, np.degrees(_column(rows, "mpc_steering_rad")), label="Four-State MPC command")
    axes[0].plot(t, np.degrees(_column(rows, "final_steering_rad")), "--", label="final mux command")
    axes[0].plot(t, np.degrees(_column(rows, "gated_steering_rad")), ":", label="post-gate command")
    axes[0].plot(t, np.degrees(_column(rows, "measured_steering_rad")), label="measured")
    axes[0].plot(t, np.degrees(_column(rows, "solo_steering_rad")), ":", label="standard MPC (inactive with trailer)")
    axes[0].set_ylabel("steering [deg]")
    axes[1].plot(t, _column(rows, "reference_velocity_mps"), "--", label="planner reference")
    axes[1].plot(t, _column(rows, "solo_velocity_mps"), label="PID command")
    axes[1].plot(t, _column(rows, "final_velocity_mps"), label="final command")
    axes[1].plot(t, _column(rows, "gated_velocity_mps"), ":", label="post-gate command")
    axes[1].plot(t, _column(rows, "measured_velocity_mps"), label="measured")
    axes[1].plot(t, _column(rows, "model_velocity_mps"), ":", label="MPC model speed")
    axes[1].set_ylabel("velocity [m/s]")
    axes[2].plot(t, _column(rows, "final_acceleration_mps2"), label="final command")
    axes[2].plot(t, _column(rows, "gated_acceleration_mps2"), ":", label="post-gate command")
    axes[2].set_ylabel("acceleration [m/s2]")
    axes[3].plot(t, _column(rows, "final_jerk_mps3"), label="final command")
    axes[3].set_ylabel("jerk [m/s3]")
    axes[3].set_xlabel("time [s]")
    for axis in axes:
        axis.grid(True)
        axis.legend(loc="best")
    fig.suptitle("Control Actions and Vehicle Response")
    _save_figure(fig, directory, "04_control_actions.png")
    produced.append("04_control_actions.png")

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    steer = np.degrees(_column(rows, "mpc_steering_rad"))
    steer_rate = np.gradient(steer, t) if len(t) > 1 else np.zeros_like(steer)
    axes[0].plot(t, _column(rows, "controller_path_index"))
    axes[0].set_ylabel("active reference index")
    axes[1].plot(t, steer_rate)
    axes[1].set_ylabel("commanded steer rate [deg/s]")
    axes[2].plot(t, _column(rows, "solver_iterations"), label="iterations")
    axes[2].set_ylabel("QP iterations")
    axes[2].set_xlabel("time [s]")
    for axis in axes:
        axis.grid(True)
    axes[2].legend()
    fig.suptitle("Controller Activity")
    _save_figure(fig, directory, "05_controller_activity.png")
    produced.append("05_controller_activity.png")

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(t, _column(rows, "final_velocity_mps"), label="controller mux")
    axes[0].plot(t, _column(rows, "gated_velocity_mps"), label="vehicle gate output")
    axes[0].plot(t, _column(rows, "measured_velocity_mps"), label="measured")
    axes[0].set_ylabel("velocity [m/s]")
    axes[1].step(t, _column(rows, "requested_gear"), where="post", label="shift-decider request")
    axes[1].step(t, _column(rows, "gated_gear"), where="post", label="vehicle gate output")
    axes[1].step(t, _column(rows, "reported_gear"), where="post", label="simulator report")
    axes[1].set_ylabel("gear enum")
    axes[1].set_yticks([0, 1, 2, 20, 22])
    axes[1].set_yticklabels(["NONE", "NEUTRAL", "DRIVE", "REVERSE", "PARK"])
    axes[2].step(t, _column(rows, "operation_mode"), where="post", label="operation mode")
    axes[2].step(
        t, _column(rows, "autoware_control_enabled"), where="post",
        label="Autoware control enabled",
    )
    axes[2].set_ylabel("mode / enabled")
    axes[2].set_xlabel("time [s]")
    for axis in axes:
        axis.grid(True)
        axis.legend(loc="best")
    fig.suptitle("Vehicle Gate and Gear Handoff")
    _save_figure(fig, directory, "06_vehicle_gate_and_gear.png")
    produced.append("06_vehicle_gate_and_gear.png")

    plt.close("all")
    return produced


def regenerate_from_csv(directory: Path) -> list[str]:
    """Recover plots from a run interrupted while Matplotlib was rendering."""
    rows = read_csv(directory / "samples.csv")
    if not rows:
        raise ValueError("samples.csv contains no data")
    trajectory_file = directory / "planner_trajectories.json"
    planner_trajectories = (
        json.loads(trajectory_file.read_text(encoding="utf-8"))
        if trajectory_file.exists() else []
    )
    plots = render_plots(
        rows, None, None, directory, planner_trajectories=planner_trajectories
    )
    (directory / "plots.json").write_text(
        json.dumps(plots, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "RUNNING").unlink(missing_ok=True)
    return plots


def summarize(rows: list[dict[str, float]]) -> dict[str, float | int]:
    position = _column(rows, "position_error_m")
    cross_track = _column(rows, "cross_track_error_m")
    heading = np.degrees(_column(rows, "heading_error_rad"))
    hitch = np.degrees(_column(rows, "hitch_error_rad"))
    return {
        "samples": len(rows),
        "duration_s": float(rows[-1]["time_s"] - rows[0]["time_s"]),
        "position_error_rms_m": float(np.sqrt(np.mean(position ** 2))),
        "position_error_max_m": float(np.max(position)),
        "cross_track_error_rms_m": float(np.sqrt(np.mean(cross_track ** 2))),
        "heading_error_rms_deg": float(np.sqrt(np.mean(heading ** 2))),
        "heading_error_max_abs_deg": float(np.max(np.abs(heading))),
        "hitch_error_rms_deg": float(np.sqrt(np.mean(hitch ** 2))),
        "hitch_error_max_abs_deg": float(np.max(np.abs(hitch))),
    }


class FourStateMpcDebugPlotter:
    """ROS node that samples live topics and writes artifacts during shutdown."""

    def __init__(self) -> None:
        import rclpy
        from autoware_control_msgs.msg import Control
        from autoware_planning_msgs.msg import Trajectory
        from autoware_vehicle_msgs.msg import GearCommand, GearReport, SteeringReport, TrailerState
        from nav_msgs.msg import Odometry, Path as NavPath
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import Float64MultiArray

        self.node = Node("four_state_mpc_debug_plotter")
        self.node.declare_parameter("output_root", "electrans_debug_runs")
        self.node.declare_parameter("sample_period_s", 0.05)
        # Defaults follow THIS stack's wiring: the `planner` package publishes the
        # reference pair and the MPC publishes straight to the vehicle interface.
        self.node.declare_parameter("reference_trajectory_topic", "/planning/planner/trajectory")
        self.node.declare_parameter("reference_trailer_path_topic", "/planning/planner/trailer_path")
        self.node.declare_parameter("current_odometry_topic", "/localization/kinematic_state")
        self.node.declare_parameter("trailer_state_topic", "/vehicle/trailer_state")
        self.node.declare_parameter("current_steering_topic", "/vehicle/status/steering_status")
        self.node.declare_parameter("mpc_control_topic", "/control/command/control_cmd")
        # The topics below belong to the trajectory_follower / vehicle_cmd_gate /
        # shift_decider chain, none of which exists in this stack. They stay
        # declared so the plot layout is unchanged and so this tool still works
        # against Electrans_project by overriding them; here they record nothing.
        self.node.declare_parameter("solo_control_topic", "/control/trajectory_follower/control_cmd_solo")
        self.node.declare_parameter("final_control_topic", "/control/trajectory_follower/control_cmd")
        self.node.declare_parameter("gated_control_topic", "/control/command/control_cmd")
        self.node.declare_parameter("requested_gear_topic", "/control/shift_decider/gear_cmd")
        self.node.declare_parameter("gated_gear_topic", "/control/command/gear_cmd")
        self.node.declare_parameter("reported_gear_topic", "/vehicle/status/gear_status")
        self.node.declare_parameter("diagnostic_data_topic", "/control/four_state_mpc/diagnostic_data")

        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        self.output_directory = Path(str(self.node.get_parameter("output_root").value)).expanduser() / timestamp
        self.output_directory.mkdir(parents=True, exist_ok=False)
        (self.output_directory / "RUNNING").write_text("Plots are written when the launch exits.\n", encoding="utf-8")
        # Matplotlib font discovery can take longer than ros2 launch's shutdown
        # grace period on its first use. Pay that cost now, before the drive.
        _load_pyplot()

        self.messages: dict[str, Any] = {}
        self.rows: list[dict[str, float]] = []
        self.planner_trajectories: list[dict[str, Any]] = []
        self._planner_trajectory_keys: set[tuple[Any, ...]] = set()
        self.start_s: float | None = None
        reference_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        subscriptions = (
            (Trajectory, "truck_trajectory", "reference_trajectory_topic", reference_qos),
            (NavPath, "trailer_path", "reference_trailer_path_topic", reference_qos),
            (Odometry, "odometry", "current_odometry_topic", 10),
            (TrailerState, "trailer_state", "trailer_state_topic", 10),
            (SteeringReport, "steering_report", "current_steering_topic", 10),
            (Control, "mpc_control", "mpc_control_topic", 10),
            (Control, "solo_control", "solo_control_topic", 10),
            (Control, "final_control", "final_control_topic", 10),
            (Control, "gated_control", "gated_control_topic", 10),
            (GearCommand, "requested_gear", "requested_gear_topic", 10),
            (GearCommand, "gated_gear", "gated_gear_topic", 10),
            (GearReport, "reported_gear", "reported_gear_topic", 10),
            (Float64MultiArray, "diagnostic_data", "diagnostic_data_topic", 10),
        )
        for msg_type, key, parameter, qos in subscriptions:
            self.node.create_subscription(
                msg_type, str(self.node.get_parameter(parameter).value),
                lambda msg, cache_key=key: self._cache_message(cache_key, msg), qos,
            )
        self.node.create_timer(float(self.node.get_parameter("sample_period_s").value), self.sample)
        self._rclpy = rclpy
        self.node.get_logger().info(f"Recording Four-State MPC diagnostics in {self.output_directory}")

    def _cache_message(self, key: str, message: Any) -> None:
        self.messages[key] = message
        if key not in {"truck_trajectory", "trailer_path"}:
            return
        if not {"truck_trajectory", "trailer_path"}.issubset(self.messages):
            return
        try:
            snapshot = planner_trajectory_snapshot(
                self.messages["truck_trajectory"], self.messages["trailer_path"]
            )
        except ValueError:
            # The two synchronized planner messages arrive in separate ROS
            # callbacks, so a temporary timestamp mismatch is expected.
            return
        identity = planner_trajectory_key(snapshot)
        if identity in self._planner_trajectory_keys:
            return
        self._planner_trajectory_keys.add(identity)
        self.planner_trajectories.append(snapshot)

    def sample(self) -> None:
        required = set((
            "truck_trajectory", "trailer_path", "odometry", "trailer_state",
            "steering_report", "mpc_control", "diagnostic_data",
        ))
        if not required.issubset(self.messages):
            return
        # agilex_stack: the solo/final/gated command, gear and operation-mode
        # topics come from Autoware's trajectory_follower / vehicle_cmd_gate /
        # ADAPI chain, which this stack does not have. Requiring them meant no
        # sample was ever recorded, so missing ones are filled with neutral
        # values: the MPC command stands in for the final/gated command.
        self._fill_absent_inputs()
        trajectory = self.messages["truck_trajectory"]
        trailer_path = self.messages["trailer_path"]
        if not trajectory.points or len(trajectory.points) != len(trailer_path.poses):
            return
        now_s = self.node.get_clock().now().nanoseconds * 1.0e-9
        if self.start_s is None:
            self.start_s = now_s
        try:
            self.rows.append(build_sample(
                now_s=now_s, start_s=self.start_s, **self.messages
            ))
        except Exception as error:  # Keep recording recoverable ROS transients.
            self.node.get_logger().warn(f"Skipping diagnostic sample: {error}", throttle_duration_sec=2.0)

    def _fill_absent_inputs(self) -> None:
        from types import SimpleNamespace

        from autoware_control_msgs.msg import Control
        from autoware_vehicle_msgs.msg import GearCommand, GearReport

        mpc = self.messages["mpc_control"]
        self.messages.setdefault("final_control", mpc)
        self.messages.setdefault("gated_control", mpc)
        self.messages.setdefault("solo_control", Control())
        self.messages.setdefault("requested_gear", GearCommand())
        self.messages.setdefault("gated_gear", GearCommand())
        self.messages.setdefault("reported_gear", GearReport())
        self.messages.setdefault(
            "operation_mode", SimpleNamespace(mode=0, is_autoware_control_enabled=False)
        )

    def spin(self) -> None:
        self._rclpy.spin(self.node)

    def finish(self) -> None:
        marker = self.output_directory / "RUNNING"
        if not self.rows:
            (self.output_directory / "NO_DATA.txt").write_text(
                "No complete samples were received. Check the configured topics.\n", encoding="utf-8"
            )
            marker.unlink(missing_ok=True)
            if self._rclpy.ok():
                self.node.get_logger().warn(
                    f"No diagnostic samples recorded; see {self.output_directory}"
                )
            return
        write_csv(self.rows, self.output_directory / "samples.csv")
        write_planner_trajectories(
            self.planner_trajectories,
            self.output_directory / "planner_trajectories.json",
        )
        summary = summarize(self.rows)
        (self.output_directory / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        try:
            plots = render_plots(
                self.rows, self.messages["truck_trajectory"], self.messages["trailer_path"],
                self.output_directory, planner_trajectories=self.planner_trajectories,
            )
            (self.output_directory / "plots.json").write_text(
                json.dumps(plots, indent=2) + "\n", encoding="utf-8"
            )
        except Exception as error:
            (self.output_directory / "PLOT_ERROR.txt").write_text(str(error) + "\n", encoding="utf-8")
            self.node.get_logger().error(f"Could not render plots: {error}")
        marker.unlink(missing_ok=True)
        if self._rclpy.ok():
            self.node.get_logger().info(
                f"Four-State MPC diagnostic artifacts written to {self.output_directory}"
            )


def main(args=None) -> None:
    import signal

    import rclpy

    rclpy.init(args=args)
    plotter = FourStateMpcDebugPlotter()
    try:
        plotter.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        # The first Ctrl-C stops ROS spinning. Ignore additional Ctrl-C signals
        # while the recoverable CSV and PNG artifacts are being finalized.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        plotter.finish()
        plotter.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
