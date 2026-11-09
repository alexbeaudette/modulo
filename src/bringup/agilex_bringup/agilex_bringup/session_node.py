"""GUI session manager: owns one simulation or robot session and its window.

    ./scripts/gui.sh [--headless] [rviz_rendering:=auto|hardware|software]   RViz with the AgileX panel
    ./launch.sh                                                          the AgileX app (no RViz)

The AgileX panel (in RViz or in the app) is the client:
    /agilex/session/command  agilex_msgs/srv/SessionCommand
    /agilex/session/status   agilex_msgs/msg/SessionStatus (latched; 4 Hz and on change)

The manager also runs the motion watchdog. While engaged it requires fresh pose
and steering feedback, plus the hitch angle with a trailer and LiDAR/IMU on the
robot; when any goes stale, or a session process exits, it commands zero speed
and stops the planner and controller. Brief robot LiDAR/hitch interruptions
hold autonomous commands at zero for up to a second before tearing down motion.
Closing RViz or Ctrl+C stops the session.

With no session running it also checks the robot's sensors (scripts/test_hardware.sh),
records them (as ./launch_terminals.sh mapping, with scripts/record_bag.sh) and makes a map from
a recording (scripts/map.sh create). While engaged it reports each goal and the planner's
status in its message, so either panel shows that planning has started.
"""
from .vehicle_profiles import load_profile
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import rclpy
from rclpy.node import Node

from .session import CONTROLLERS, DEFAULT_MAP, PLANNERS, MapMaker, Session, \
    SessionConfig, RuntimeSensorCheck, controller_options, map_names, mapping_bags, planner_options, terminate

STATUS_PERIOD_S = 0.25
STALE_AFTER_S = 0.5
ENGAGE_GRACE_S = 2.0
CAN_START_TIMEOUT_S = 10.0
FEEDBACK_RECOVERY_S = 1.0  # stopped while a brief LiDAR/hitch interruption recovers
FILES_PERIOD_S = 5.0   # rescan maps/ and rosbags/
GRAPH_SETTLE_S = 5.0   # stopped nodes can stay in the ROS graph this long
PLANNER_STATUS = ("/planner/status", "/planning/hybrid_astar/status", "/planning/differential/status")
# Nodes of a session this manager did not start (another GUI or ./launch_terminals.sh).
FOREIGN_NODES = {"hunter_can", "agilex_sim", "planner", "localization", "truck_mpc",
                 "truck_trailer_mpc", "truck_lqr", "truck_trailer_lqr", "agilex_viz",
                 "vehicle_serial", "vehicle_control", "gamepad", "vehicle_lidar", "vehicle_imu",
                 "differential_state", "differential_controller"}


class SessionManager(Node):
    def __init__(self, root, session=None):
        super().__init__("agilex_session")
        from agilex_msgs.msg import Control, SessionStatus, SteeringReport, TrailerState, VelocityReport, WheelRpm
        from agilex_msgs.srv import SessionCommand
        from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TwistStamped
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import Imu, Joy, PointCloud2
        from std_msgs.msg import Bool, String
        from std_srvs.srv import Trigger
        from rcl_interfaces.srv import SetParametersAtomically

        self.root = Path(root)
        self.session = session or Session(root)
        self.maps = map_names(self.root)
        self.bags = mapping_bags(self.root)
        self._files_s = time.monotonic()
        self.config = SessionConfig(map_name=DEFAULT_MAP if DEFAULT_MAP in self.maps or not self.maps
                                    else self.maps[0])
        self.busy = self.stopping = False
        self.message = "Select a saved vehicle profile, then Start."
        self.seen = {}
        self._diagnostics = {}
        self._differential_plan_status = ""
        self._differential_control_status = ""
        self._manual_feedback_waiting = False
        self._last_lidar_timing = None
        self._motion_feedback = None
        self._worker = None
        self._saver = None  # flushes a finished recording without blocking other commands
        self.check = None   # the running or last sensor check, until a session starts
        self.task = None    # the running or last sensor check or map creation
        self._tasker = None
        self._last_status = None
        self._last_status_s = -math.inf
        self._saved_goal = None
        self._goal_pending = False
        self._last_replayed_goal = None
        self._sim_delay_pending = False
        self._feedback_pause_since = None
        self._sim_parameters = self.create_client(SetParametersAtomically,
                                                  "/agilex_sim/set_parameters_atomically")
        self._differential_parameters = self.create_client(SetParametersAtomically,
                                                          "/differential_state/set_parameters_atomically")
        self.Status, self.Command, self.Control = SessionStatus, SessionCommand, Control

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(SessionStatus, "/agilex/session/status", latched)
        self.control_pub = self.create_publisher(Control, "/control/command/control_cmd", 1)
        self._WheelRpm, self._TwistStamped = WheelRpm, TwistStamped
        self.rpm_stop_pub = self.create_publisher(WheelRpm, "/vehicle/rpm_command", 1)
        self.twist_stop_pub = self.create_publisher(TwistStamped, "/control/differential/cmd_vel", 1)
        self._Bool = Bool
        self.inhibit_pub = self.create_publisher(Bool, "/vehicle/auto_inhibit", latched)
        self.inhibit_pub.publish(Bool(data=True))
        self.manual_inhibit_pub = self.create_publisher(Bool, "/vehicle/manual_inhibit", latched)
        self.manual_inhibit_pub.publish(Bool(data=True))
        self.lidar_timing_pub = self.create_publisher(String, "/sensing/lidar/timing", 10)
        self.create_service(SessionCommand, "/agilex/session/command", self._on_command)
        self.create_service(Trigger, "/agilex/session/clear_goal", self._clear_goal)
        self.goal_pub = self.create_publisher(PoseStamped, "/planning/mission_planning/goal", 1)
        self.create_subscription(Odometry, "/localization/kinematic_state", self._odometry, 1)
        self.create_subscription(SteeringReport, "/vehicle/status/steering_status",
                                 lambda msg: self._seen("Steering", math.isfinite(msg.steering_tire_angle)), 1)
        self.create_subscription(TrailerState, "/vehicle/trailer_state",
                                 lambda msg: self._seen("Hitch angle", math.isfinite(msg.hitch_angle)), 1)
        self.create_subscription(Imu, "/sensing/imu/imu_data",
                                 lambda msg: self._seen("IMU", math.isfinite(msg.angular_velocity.z)),
                                 qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/rslidar_points",
                                 self._lidar,
                                 1)
        self.create_subscription(VelocityReport, "/vehicle/status/velocity_status",
                                 lambda msg: self._seen("CAN", math.isfinite(msg.longitudinal_velocity)),
                                 qos_profile_sensor_data)
        self.create_subscription(Bool, "/vehicle/status/base_ready",
                                 lambda msg: self._seen("Base", msg.data), 1)
        self.create_subscription(String, "/vehicle/status/base_diagnostic",
                                 lambda msg: self._diagnostics.update(Base=(time.monotonic(), msg.data)), 1)
        self.create_subscription(Joy, "/joy",
                                 lambda msg: self._seen("Gamepad", bool(msg.axes) and bool(msg.buttons)),
                                 qos_profile_sensor_data)
        self.create_subscription(PoseStamped, "/planning/mission_planning/goal", self._goal, 1)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self._initial_pose, 1)
        for topic in PLANNER_STATUS:
            self.create_subscription(String, topic, self._planner_status, latched)
        self.create_subscription(String, "/control/differential/status", self._controller_status, latched)
        self.create_timer(0.05, self._tick)

    # ------------------------------------------------------------ feedback

    def _lidar(self, msg):
        """Record scan timing without adding raw clouds to experiment bags."""
        from std_msgs.msg import String

        received = time.monotonic()
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        previous = self._last_lidar_timing
        arrival_gap = None if previous is None else received - previous[0]
        stamp_gap = None if previous is None else (stamp_ns - previous[1]) * 1e-9
        age = None if stamp_ns <= 0 else (self.get_clock().now().nanoseconds - stamp_ns) * 1e-9
        points = msg.width * msg.height
        self._last_lidar_timing = (received, stamp_ns)
        self._seen("LiDAR", points > 0)
        timing = dict(stamp_ns=stamp_ns, arrival_gap_s=arrival_gap, stamp_gap_s=stamp_gap,
                      age_s=age, points=points)
        self.lidar_timing_pub.publish(String(data=json.dumps(timing, allow_nan=False)))
        if arrival_gap is not None and (arrival_gap > 0.3 or stamp_gap > 0.3 or stamp_gap <= 0):
            self.get_logger().warning(
                f"LiDAR timing interruption: receive gap {arrival_gap:.3f} s, "
                f"scan stamp gap {stamp_gap:.3f} s, age {age}, points {points}")

    def _seen(self, name, valid):
        if valid:
            self.seen[name] = time.monotonic()
        else:
            self.seen.pop(name, None)

    def _odometry(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        velocity, yaw_rate = msg.twist.twist.linear.x, msg.twist.twist.angular.z
        values = (p.x, p.y, q.z, q.w, velocity, yaw_rate)
        valid = msg.header.frame_id == "map" and all(map(math.isfinite, values))
        self._seen("Pose", valid)
        self._motion_feedback = (time.monotonic(), velocity, yaw_rate) if valid else None

    def _observing(self):
        return bool(self.session.processes) and not self.session.sensor_recording and not self.busy

    def _goal(self, msg):
        if msg == self._last_replayed_goal:
            # Our replay can be delivered after a Clear map request. It must
            # never recreate a goal that the operator has just cleared.
            self._last_replayed_goal = None
            return
        self._saved_goal = deepcopy(msg)
        self._goal_pending = not self.session.motion or self.busy
        if not self._observing():
            return
        where = f"({msg.pose.position.x:.1f}, {msg.pose.position.y:.1f})"
        self.message = f"Goal {where} received: planning…" if self.session.motion else \
            f"Goal {where} saved. Engage to plan from the current pose."

    def _clear_goal(self, request, response):
        self._saved_goal = None
        self._goal_pending = False
        response.success, response.message = True, "Saved goal cleared."
        return response

    def _engage(self):
        self._differential_plan_status = self._differential_control_status = ""
        # Restarting the passive CAN driver invalidates its old feedback. Wait
        # for the replacement's publishers before starting anything that can
        # produce motion, rather than racing DDS discovery against the watchdog.
        if self.session.config.mode == "robot":
            self.session.run(wait_for_feedback=self._wait_for_can_feedback)
        else:
            self.session.run()
        self._goal_pending = self._saved_goal is not None

    def _wait_for_can_feedback(self):
        started = time.monotonic()
        names = self.runtime(self.session.config).engage_feedback
        while True:
            self.stop_command()
            failures = self.session.failures()
            if failures:
                raise RuntimeError("Component exited while engaging: " + ", ".join(failures))
            missing = [name for name in names
                       if self.seen.get(name, -math.inf) <= started or not self.fresh(name)]
            missing += [name for name in self._missing() if name not in missing]
            if not missing:
                return
            if time.monotonic() - started >= CAN_START_TIMEOUT_S:
                raise RuntimeError("Engage failed: waiting for fresh feedback (" + ", ".join(missing) + ")")
            self.message = "Engaging: waiting for fresh feedback (" + ", ".join(missing) + ")"
            time.sleep(0.05)

    def _resume_goal(self):
        if not (self._goal_pending and self._saved_goal is not None
                and self.session.motion and not self.busy and self.ready()):
            return
        # Launch returning does not mean DDS has discovered the new planner.
        endpoints = self.get_subscriptions_info_by_topic('/planning/mission_planning/goal')
        if not any(info.node_name in ('planner', 'truck_hybrid_astar') for info in endpoints):
            return
        goal = deepcopy(self._saved_goal)
        goal.header.stamp = self.get_clock().now().to_msg()
        self._goal_pending = False
        self._last_replayed_goal = deepcopy(goal)
        self.goal_pub.publish(goal)
        self.message = 'Saved goal sent: replanning from the current pose…'

    def _initial_pose(self, msg):
        if self._observing():
            runtime = self.session.runtime_for(self.session.config)
            matching = any(node.component == "lidar" for node in runtime.nodes)
            self.message = ("Initial pose set." if self.session.config.mode != "robot" else
                            "Initial pose set: localization is matching the LiDAR to the map…" if matching else
                            "Initial pose set for dead reckoning.")

    def _planner_status(self, msg):
        if (self._observing() and self.session.motion and msg.data
                and self._feedback_pause_since is None):
            self.message = "Planner: " + msg.data
            if self.session.config.kinematics == "differential":
                self._differential_plan_status = msg.data
                self._show_differential_status()

    def _controller_status(self, msg):
        if (self._observing() and self.session.motion and msg.data
                and self._feedback_pause_since is None
                and self.session.config.kinematics == "differential"):
            self._differential_control_status = msg.data
            self._show_differential_status()

    def _show_differential_status(self):
        self.message = "\n".join(f"{label}: {text}" for label, text in (
            ("Planner", self._differential_plan_status),
            ("Controller", self._differential_control_status)) if text)

    def fresh(self, name):
        return time.monotonic() - self.seen.get(name, -math.inf) < STALE_AFTER_S

    def required_feedback(self, config):
        return list(self.runtime(config).feedback)

    def feedback_detail(self, name):
        received, detail = self._diagnostics.get(name, (-math.inf, ""))
        return f"{name}: {detail}" if detail and 0 <= time.monotonic() - received < STALE_AFTER_S else None

    def runtime(self, config):
        if self.session.processes and config is self.session.config:
            return self.session.runtime_for(config)
        return config.runtime

    def ready(self):
        config = self.session.config if self.session.processes else self.config
        runtime = self.runtime(config)
        return not runtime.problem and bool(runtime.feedback) and all(self.fresh(name) for name in runtime.feedback)

    def stop_command(self):
        msg = self.Control()
        msg.stamp = msg.lateral.stamp = msg.longitudinal.stamp = self.get_clock().now().to_msg()
        self.control_pub.publish(msg)
        self.rpm_stop_pub.publish(self._WheelRpm())
        twist = self._TwistStamped()
        twist.header.stamp, twist.header.frame_id = self.get_clock().now().to_msg(), "base_link"
        self.twist_stop_pub.publish(twist)

    # ------------------------------------------------------------ commands

    def _on_command(self, request, response):
        try:
            response.message = self.execute(request) or ""
            response.accepted = True
        except Exception as error:
            response.accepted, response.message = False, str(error)
            self.message = str(error)
        self.publish_status(force=True)
        return response

    def execute(self, request):
        C = self.Command.Request
        active = bool(self.session.processes)
        if self.busy:
            raise RuntimeError("Busy; wait for the current step to finish")
        if self._task_running():
            checking = isinstance(self.task, RuntimeSensorCheck)
            if request.command != C.STOP:
                raise RuntimeError(("Checking the sensors" if checking else "Making a map") +
                                   "; wait for the result or press Stop")
            threading.Thread(target=self.task.stop).start()  # its processes take a few seconds to stop
            return "Stopping…"
        if request.command == C.CONFIGURE:
            if active:
                raise RuntimeError("Stop the session before changing the setup")
            profile_path = getattr(request, "vehicle_profile", "")
            if profile_path:
                load_profile(profile_path)
                profile_path = str(Path(profile_path).resolve())
            previous_profile = self.config.vehicle_profile
            self.config = self.config.updated(
                mode=request.mode, trailer=request.trailer, map_name=request.map, planner=request.planner,
                controller=request.controller, can_interface=request.can_interface, imu_port=request.imu_port,
                steer_delay_s=request.steer_delay_s, vehicle_profile=profile_path,
                max_speed_mps=getattr(request, "max_speed_mps", 0.) or None,
                operation=getattr(request, "operation", ""))
            if self.config.vehicle_profile != previous_profile:
                self._saved_goal, self._last_replayed_goal = None, None
                self._goal_pending = False
            self._refresh_files()
            self.message = self.config.runtime.problem or ("Ready to start." if self.config.operation in ("manual", "mapping") or self.config.map_name in self.maps else
                f"Map {self.config.map_name} not found under maps/.")
            return self.message
        if request.command == C.SET_SIM_STEERING_DELAY:
            if self.config.mode != "simulation":
                raise RuntimeError("Steering delay is a simulation setting")
            updated = self.config.updated(steer_delay_s=request.steer_delay_s)
            if not active:
                self.config = updated
                self.message = f"Simulation steering delay: {updated.steer_delay_s:.2f} s"
                return self.message
            if self._sim_delay_pending:
                raise RuntimeError("Wait for the steering delay update to finish")
            if not self._sim_parameters.service_is_ready():
                raise RuntimeError("Simulator is not ready to change steering delay")
            from rcl_interfaces.srv import SetParametersAtomically
            from rclpy.parameter import Parameter
            parameters = SetParametersAtomically.Request(parameters=[
                Parameter("steer_delay_s", value=float(updated.steer_delay_s)).to_parameter_msg()])
            session_config = self.session.config
            self._sim_delay_pending = True

            def done(future):
                self._sim_delay_pending = False
                if self.session.config is not session_config or not self.session.processes:
                    return
                try:
                    result = future.result().result
                    if not result.successful:
                        raise RuntimeError(result.reason)
                    self.config = updated
                    self.session.config = updated
                    self.message = f"Simulation steering delay: {updated.steer_delay_s:.2f} s"
                except Exception as error:
                    self.message = f"Steering delay update failed: {error}"
                self.publish_status(force=True)

            self._sim_parameters.call_async(parameters).add_done_callback(done)
            return "Updating simulation steering delay…"
        if request.command == C.SET_MAX_SPEED:
            if not self.config.vehicle_profile or self.config.operation != "autonomy":
                raise RuntimeError("Select an autonomous vehicle session to set max speed")
            updated = self.config.updated(max_speed_mps=request.max_speed_mps)
            if not active:
                self.config = updated
                self.message = f"Max speed: {updated.max_speed_mps:.2f} m/s"
                return self.message
            if self.session.sensor_recording or self._sim_delay_pending:
                raise RuntimeError("Finish the current recording or settings update first")
            if self.session.config.mode == "simulation":
                client = (self._differential_parameters if self.session.config.kinematics == "differential"
                          else self._sim_parameters)
                if not client.service_is_ready():
                    raise RuntimeError("Simulator is not ready to change max speed")
            resume = self.session.motion

            def update_speed():
                if resume:
                    self.session.stop_motion()
                    self._wait_for_standstill()
                if self.session.config.mode == "simulation":
                    self._set_sim_speed(client, updated.max_speed_mps)
                self.session.set_max_speed(updated.max_speed_mps)
                self.config = self.session.config
                if resume:
                    self._engage()

            return self._work(update_speed, f"Max speed: {updated.max_speed_mps:.2f} m/s."
                              + (" Replanning saved goal…" if resume and self._saved_goal is not None else ""))
        if request.command == C.START:
            self._check_idle()
            self.seen.clear()
            self._motion_feedback = None
            self._diagnostics.clear()
            self._manual_feedback_waiting = False
            self.check = None
            config = self.config
            return self._work(lambda: self._wait_for_others() or self.session.start(config),
                              "Manual driving: release both bumpers, then hold the manual enable bumper."
                              if config.operation == "manual" else
                              "2D mapping: release both bumpers, hold the manual enable bumper to drive. Save SLAM map before Stop."
                              if config.operation == "mapping" else "Observing: set the initial pose, then Engage.")
        if request.command == C.SAVE_SLAM_MAP:
            if not active or self.session.config.operation != "mapping":
                raise RuntimeError("Start a 2D mapping session first")
            from .session import artifact_name
            name = artifact_name(request.map)
            if not name:
                raise RuntimeError("Enter a new map name")
            client = self.create_client(self.Command, "/agilex/slam/save")

            def save_slam():
                try:
                    if not client.wait_for_service(timeout_sec=3.):
                        raise RuntimeError("SLAM map saver is not ready; check the slam component log")
                    future = client.call_async(self.Command.Request(map=name))
                    finished = threading.Event()
                    future.add_done_callback(lambda _: finished.set())
                    if not finished.wait(15.):
                        raise RuntimeError("SLAM map save timed out; check maps/generated before retrying")
                    result = future.result()
                    if not result.accepted:
                        raise RuntimeError(result.message)
                    self._refresh_files()
                    self.config = self.config.updated(map_name=f"generated/{name}")
                finally:
                    self.destroy_client(client)
            return self._work(save_slam, f"Saved maps/generated/{name}. Review the map before autonomous driving.")
        if request.command in (C.RECORD_SENSORS, C.MAKE_MAP):
            problem = self.config.runtime.mapping_problem
            if problem:
                raise RuntimeError(problem)
        if request.command == C.CHECK_SENSORS:
            self._check_idle(robot=True)
            runtime = self.config.runtime
            runtime.require_supported()
            self.seen.clear()
            self._diagnostics.clear()
            self.check = RuntimeSensorCheck(self.root, self.config, self.fresh, detail=self.feedback_detail)
            return self._start_task(self.check, "Checking " + ", ".join(label for _, label in runtime.sensors) + "…",
                                    before=self._wait_for_others)
        if request.command == C.MAKE_MAP:
            self._check_idle()
            self._refresh_files()
            if request.bag not in self.bags:
                raise RuntimeError(f"No recording {request.bag!r} with LiDAR under rosbags/")
            maker = MapMaker(self.root, request.bag, self.config.trailer, name=request.map)
            if (self.root / "maps" / maker.map_name).exists():
                raise RuntimeError(f"{maker.map_name} already exists; choose it under Map")

            def done():
                self._refresh_files()
                if maker.created:
                    self.config = self.config.updated(map_name=maker.map_name)
            return self._start_task(maker, f"Making the map from {request.bag}; this takes a few minutes…", done)
        if request.command == C.RECORD_SENSORS:
            self._check_idle(robot=True)
            self.seen.clear()
            self.check = None
            config = self.config
            name = request.bag
            return self._work(lambda: self._wait_for_others() or self.session.record_sensors(config, name),
                              "Starting the sensors; recording begins once all three send data."
                              + (" Drive with the manual enable bumper after releasing both bumpers."
                                 if config.kinematics == "differential" else ""))
        if request.command == C.ENGAGE:
            if not active or self.session.motion or self.session.sensor_recording:
                raise RuntimeError("Start a session first")
            if self.session.config.operation in ("manual", "mapping"):
                raise RuntimeError("This is a manual session. Use the gamepad enable bumper to drive.")
            if not self.ready():
                raise RuntimeError("Waiting for feedback: " + ", ".join(self._missing()))
            return self._work(self._engage, "Engaged: replanning saved goal…" if self._saved_goal is not None
                              else "Engaged: send a goal.")
        if request.command == C.DISENGAGE:
            if not self.session.motion:
                raise RuntimeError("Not engaged")
            return self._work(self.session.stop_motion, "Motion stopped; still observing.", stopping=True)
        if request.command == C.STOP:
            if not active:
                raise RuntimeError("No session is running")
            if self.session.sensor_recording:
                return self._stop_sensor_recording()
            return self._work(self.session.stop, "Stopped.", stopping=True)
        if request.command == C.RECORD:
            if self._saving():
                raise RuntimeError("Still saving the last recording")
            self.session.start_recording(request.bag)
            self.message = f"Recording to {self._short(self.session.recording_path)}"
            return self.message
        if request.command == C.STOP_RECORDING:
            if self.session.recorder is None or self._saving():
                raise RuntimeError("Not recording")
            if self.session.sensor_recording:
                return self._stop_sensor_recording()
            path = self._short(self.session.recording_path)

            def save():
                self.session.stop_recording()
                self.message = f"Saved {path}"
            self._saver = threading.Thread(target=save)
            self._saver.start()
            self.message = f"Saving {path}…"
            return self.message
        raise RuntimeError(f"Unknown command {request.command}")

    def _check_idle(self, robot=False):
        if self.session.processes:
            raise RuntimeError("Stop the session first")
        if robot and self.config.mode != "robot":
            raise RuntimeError("Choose Robot first")

    def _wait_for_others(self):
        """Raise if another session runs. Nodes this manager just stopped can linger in the graph a while."""
        deadline = time.monotonic() + GRAPH_SETTLE_S
        while conflicts := FOREIGN_NODES & set(self.get_node_names()):
            if time.monotonic() > deadline:
                raise RuntimeError("Stop the other session first: " + ", ".join(sorted(conflicts)))
            time.sleep(0.5)

    def _wait_for_standstill(self):
        started = time.monotonic()
        deadline = started + 10.
        while True:
            self.stop_command()
            now = time.monotonic()
            feedback = self._motion_feedback
            if (feedback is not None and feedback[0] >= started and 0 <= now - feedback[0] < STALE_AFTER_S
                    and abs(feedback[1]) <= .025 and abs(feedback[2]) <= .05):
                return
            if now > deadline:
                raise RuntimeError("Max speed update stopped: waiting for fresh stationary odometry. Engage again when ready.")
            self.message = "Updating max speed: waiting for the robot to stop…"
            time.sleep(.05)

    def _set_sim_speed(self, client, speed):
        from rcl_interfaces.srv import SetParametersAtomically
        from rclpy.parameter import Parameter
        parameters = {"max_speed": float(speed)}
        if self.session.config.kinematics == "ackermann":
            parameters["max_reverse_speed"] = float(min(self.session.reverse_speed_limit, speed))
        request = SetParametersAtomically.Request(parameters=[
            Parameter(name, value=value).to_parameter_msg() for name, value in parameters.items()])
        future = client.call_async(request)
        finished = threading.Event()
        future.add_done_callback(lambda _: finished.set())
        if not finished.wait(5.):
            raise RuntimeError("Max speed update timed out; motion remains stopped")
        result = future.result().result
        if not result.successful:
            raise RuntimeError("Max speed update rejected: " + result.reason)

    def _stop_sensor_recording(self):
        """Flush the bag, then stop the sensors."""
        path = self.session.recording_path

        def stop():
            self.session.stop()
            self._refresh_files()
            if not (path / "metadata.yaml").exists():
                raise RuntimeError(f"Stopped; no bag was saved ({self.session.recording_problem()})")
        return self._work(stop, f"Saved {self._short(path)}. Press Make map to make a map from it.",
                          stopping=True)

    def _saving(self):
        return self._saver is not None and self._saver.is_alive()

    def _task_running(self):
        return self._tasker is not None and self._tasker.is_alive()

    def _start_task(self, task, message, done=lambda: None, before=lambda: None):
        """Run a sensor check or map creation in the background; its summary becomes the message."""
        self.task = task
        self.session.log_dir = task.log_dir

        def run():
            try:
                before()
                self.message = task.run()
            except Exception as error:
                self.message = str(error)
                if task is self.check:
                    self.check = None  # no results to show
            done()
        self._tasker = threading.Thread(target=run)
        self._tasker.start()
        self.message = message
        return message

    def _refresh_files(self):
        self.maps, self.bags = map_names(self.root), mapping_bags(self.root)
        self._files_s = time.monotonic()

    def _short(self, path):
        path = Path(path)
        return str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)

    def _missing(self):
        return [name for name in self.required_feedback(self.session.config) if not self.fresh(name)]

    def _work(self, action, success, stopping=False):
        self.busy, self.stopping = True, stopping
        if stopping:
            self.inhibit_pub.publish(self._Bool(data=True))
            self.manual_inhibit_pub.publish(self._Bool(data=True))
        self.message = "Stopping…" if stopping else "Starting…"

        def run():
            try:
                action()
                self.message = success
            except Exception as error:
                self.message = str(error)
            finally:
                self.busy = self.stopping = False
        self._worker = threading.Thread(target=run)
        self._worker.start()
        return self.message

    # ------------------------------------------------------------ watchdog and status

    def _tick(self):
        session = self.session
        active = bool(session.processes)
        failures = session.failures() if active and not self.busy else []
        manual_allowed = (active and session.config.mode == "robot" and session.config.operation in ("manual", "mapping")
                          and not self.busy and not failures and self.ready())
        self.manual_inhibit_pub.publish(self._Bool(data=not manual_allowed))
        if active and session.config.mode == "robot":
            # Enforce the stop at command arbitration: publishing zeros alone
            # races with the controller's own commands during a sensor pause.
            inhibit = self.busy or not session.motion or not self.ready() or bool(failures)
            self.inhibit_pub.publish(self._Bool(data=inhibit))
        else:
            self.inhibit_pub.publish(self._Bool(data=True))
        if not session.motion or self.busy:
            self._feedback_pause_since = None
        if self.stopping or failures:
            self.stop_command()
        if failures:
            self.message = "Component exited: " + ", ".join(failures) + ". Stop the session and inspect the logs."
            if session.motion:
                self._work(session.stop, self.message, stopping=True)
        elif (active and session.motion and not self.busy and not self.ready()
                and time.monotonic() - session.motion_since > ENGAGE_GRACE_S):
            self.stop_command()
            missing = self._missing()
            recoverable = session.config.mode == "robot" and set(missing) <= {"LiDAR", "Hitch angle"}
            now = time.monotonic()
            if self._feedback_pause_since is None:
                self._feedback_pause_since = now
                self.get_logger().warning("Feedback interruption: " + ", ".join(missing))
            if recoverable and now - self._feedback_pause_since < FEEDBACK_RECOVERY_S:
                self.message = "Motion paused: waiting for feedback (" + ", ".join(missing) + ")"
            else:
                stale = "Motion stopped: stale feedback (" + ", ".join(missing) + ")"
                self.get_logger().warning(stale)
                self._work(session.stop_motion, stale, stopping=True)
        elif self._feedback_pause_since is not None and self.ready():
            self._feedback_pause_since = None
            self.message = "Feedback recovered; continuing the current plan."
        if session.recorder is not None and not self.busy and not self._saving():
            if session.recorder.poll() is not None:
                if session.sensor_recording:
                    # Nothing left to record for: stop the sensors too.
                    self._work(session.stop, f"Recording stopped: {session.recording_problem()}", stopping=True)
                else:
                    session.recorder = None
                    self.message = f"Recording stopped unexpectedly; see {session.log_dir / 'record.log'}"
            elif session.poll_recording():
                self.message = (f"Recording to {self._short(session.recording_path)}. "
                                + ("Release both bumpers, hold the manual enable bumper to drive, then press Stop."
                                   if session.config.kinematics == "differential" else
                                   "Drive with the RC remote, then press Stop."))
        if isinstance(self.task, MapMaker) and self._task_running() and self.task.progress:
            self.message = f"Making the map from {self.task.bag.name}: {self.task.progress}"
        if time.monotonic() - self._files_s > FILES_PERIOD_S and not self.busy:
            self._refresh_files()
        if active and session.config.operation in ("manual", "mapping") and not self.busy and not failures:
            missing = self._missing()
            if missing:
                self.message = " ".join(self.feedback_detail(name) or f"Waiting for {name}." for name in missing)
            elif self._manual_feedback_waiting:
                self.message = "Manual driving: release both bumpers, then hold the manual enable bumper."
            self._manual_feedback_waiting = bool(missing)
        self._resume_goal()
        self.publish_status()

    def state(self):
        S = self.Status
        if self.busy:
            return S.STOPPING if self.stopping else S.STARTING
        if self._task_running():
            return S.CHECKING if isinstance(self.task, RuntimeSensorCheck) else S.MAPPING
        if self.session.processes:
            if self.session.sensor_recording:
                return S.RECORDING
            return S.ENGAGED if self.session.motion else S.OBSERVING
        return S.IDLE

    def sensor_states(self):
        """Live while the robot's sensors run, otherwise the last check."""
        S = self.Status
        codes = {"": S.SENSOR_UNKNOWN, "waiting": S.SENSOR_WAITING, "ok": S.SENSOR_OK, "failed": S.SENSOR_FAILED}
        config = self.session.config if self.session.processes else self.config
        names = [label for _, label in self.runtime(config).sensors]
        if self.session.processes and self.session.config.mode == "robot":
            return [S.SENSOR_OK if self.fresh(name) else S.SENSOR_FAILED if name in self.seen else S.SENSOR_WAITING
                    for name in names]
        results = self.check.results if self.check is not None else {}
        return [codes[results.get(name, "")] for name in names]

    def publish_status(self, force=False):
        config = self.session.config if self.session.processes else self.config
        msg = self.Status()
        msg.state, msg.message = self.state(), self.message
        msg.mode, msg.trailer, msg.map = config.mode, config.trailer, config.map_name
        msg.planner, msg.controller = config.planner, config.controller
        msg.can_interface, msg.imu_port = config.can_interface, config.imu_port
        msg.steer_delay_s = config.steer_delay_s
        msg.max_speed_mps = config.max_speed_mps
        msg.vehicle_profile = config.vehicle_profile
        runtime = self.runtime(config)
        msg.operation = config.operation
        msg.operations = list(runtime.operations)
        msg.runtime_problem = runtime.problem
        msg.mapping_problem = runtime.mapping_problem
        msg.maps = self.maps
        msg.planners = planner_options(config.mode, config.trailer, config.kinematics) if config.operation == "autonomy" else []
        msg.planner_labels = [PLANNERS[name][0] for name in msg.planners]
        msg.controllers = controller_options(config.trailer, config.kinematics) if config.operation == "autonomy" else []
        msg.controller_labels = [CONTROLLERS[name][0] for name in msg.controllers]
        msg.feedback = self.required_feedback(config)
        msg.feedback_fresh = [self.fresh(name) for name in msg.feedback]
        msg.ready = not runtime.problem and bool(msg.feedback) and all(msg.feedback_fresh)
        msg.recording = self.session.recording
        msg.recording_path = str(self.session.recording_path or "")
        msg.log_dir = str(self.session.log_dir or "")
        msg.sensors = [label for _, label in runtime.sensors]
        msg.sensor_states = self.sensor_states()
        msg.bags = self.bags
        now = time.monotonic()
        if force or msg != self._last_status or now - self._last_status_s >= STATUS_PERIOD_S:
            self._last_status, self._last_status_s = msg, now
            stamped = deepcopy(msg)
            stamped.stamp = self.get_clock().now().to_msg()
            self.status_pub.publish(stamped)

    def shutdown(self):
        """Finish any step in progress, then stop everything this manager started."""
        self.inhibit_pub.publish(self._Bool(data=True))
        self.manual_inhibit_pub.publish(self._Bool(data=True))
        if self._task_running():
            self.task.stop()
        for thread in (self._worker, self._saver, self._tasker):
            if thread is not None:
                thread.join()
        if self.session.processes or self.session.recorder:
            self.message = "Stopping…"
            self.busy = self.stopping = True
            self.stop_command()
            self.session.stop()
            self.stop_command()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root = os.environ.get("AGILEX_STACK_ROOT")
    if not root:
        raise SystemExit("Start with ./scripts/gui.sh from the workspace")
    headless, app = "--headless" in argv, "--app" in argv
    rviz_arguments = [argument for argument in argv if ":=" in argument]
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions

    # Our own handler: the session must stop while ROS can still publish.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    done = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: done.set())
    manager = SessionManager(root)
    startup_profile = next((argument.split(":=", 1)[1] for argument in rviz_arguments
                            if argument.startswith("vehicle_profile:=")), "")
    if startup_profile:
        manager.config = manager.config.updated(vehicle_profile=startup_profile)
    executor = SingleThreadedExecutor()
    executor.add_node(manager)
    window = None
    if not headless:
        log = (Path(root) / "log").resolve()
        log.mkdir(exist_ok=True)
        command = [sys.executable, "-m", "agilex_app"] if app else \
            ["ros2", "launch", "agilex_bringup", "agilex.launch.py", "component:=rviz", *rviz_arguments]
        with (log / ("gui_app.log" if app else "gui_rviz.log")).open("w") as output:
            window = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"AgileX {'app' if app else 'GUI'} running. Close its window or press Ctrl+C here to stop the session.",
          flush=True)
    try:
        while not done.is_set() and (window is None or window.poll() is None):
            executor.spin_once(timeout_sec=0.1)
    finally:
        manager.shutdown()
        if window is not None:
            terminate(window)
        manager.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
