"""GUI session manager: owns one simulation or robot session and its window.

    ./scripts/gui.sh [--headless] [rviz_rendering:=auto|hardware|software]   RViz with the AgileX panel
    ./scripts/app.sh                                                          the AgileX app (no RViz)

The AgileX panel (in RViz or in the app) is the client:
    /agilex/session/command  agilex_msgs/srv/SessionCommand
    /agilex/session/status   agilex_msgs/msg/SessionStatus (latched; 4 Hz and on change)

The manager also runs the motion watchdog. While engaged it requires fresh pose
and steering feedback, plus the hitch angle with a trailer and LiDAR/IMU on the
robot; when any goes stale, or a session process exits, it commands zero speed
and stops the planner and controller. Closing RViz or Ctrl+C stops the session.
"""
from copy import deepcopy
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

from .session import CONTROLLERS, DEFAULT_MAP, PLANNERS, Session, SessionConfig, controller_options, \
    map_names, planner_options, terminate

STATUS_PERIOD_S = 0.25
STALE_AFTER_S = 0.5
ENGAGE_GRACE_S = 2.0
# Nodes of a session this manager did not start (another GUI or ./launch.sh).
FOREIGN_NODES = {"hunter_can", "agilex_sim", "planner", "localization", "truck_mpc",
                 "truck_trailer_mpc", "agilex_viz"}


class SessionManager(Node):
    def __init__(self, root, session=None):
        super().__init__("agilex_session")
        from agilex_msgs.msg import Control, SessionStatus, SteeringReport, TrailerState
        from agilex_msgs.srv import SessionCommand
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import Imu, PointCloud2

        self.root = Path(root)
        self.session = session or Session(root)
        self.maps = map_names(self.root)
        self.config = SessionConfig(map_name=DEFAULT_MAP if DEFAULT_MAP in self.maps or not self.maps
                                    else self.maps[0])
        self.busy = self.stopping = False
        self.message = "Choose a setup, then Start."
        self.seen = {}
        self._worker = None
        self._saver = None  # flushes a finished recording without blocking other commands
        self._last_status = None
        self._last_status_s = -math.inf
        self.Status, self.Command, self.Control = SessionStatus, SessionCommand, Control

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(SessionStatus, "/agilex/session/status", latched)
        self.control_pub = self.create_publisher(Control, "/control/command/control_cmd", 1)
        self.create_service(SessionCommand, "/agilex/session/command", self._on_command)
        self.create_subscription(Odometry, "/localization/kinematic_state", self._odometry, 1)
        self.create_subscription(SteeringReport, "/vehicle/status/steering_status",
                                 lambda msg: self._seen("Steering", math.isfinite(msg.steering_tire_angle)), 1)
        self.create_subscription(TrailerState, "/vehicle/trailer_state",
                                 lambda msg: self._seen("Hitch angle", math.isfinite(msg.hitch_angle)), 1)
        self.create_subscription(Imu, "/sensing/imu/imu_data",
                                 lambda msg: self._seen("IMU", math.isfinite(msg.angular_velocity.z)),
                                 qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/rslidar_points",
                                 lambda msg: self._seen("LiDAR", msg.width * msg.height > 0),
                                 qos_profile_sensor_data)
        self.create_timer(0.05, self._tick)

    # ------------------------------------------------------------ feedback

    def _seen(self, name, valid):
        if valid:
            self.seen[name] = time.monotonic()
        else:
            self.seen.pop(name, None)

    def _odometry(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        values = (p.x, p.y, q.z, q.w, msg.twist.twist.linear.x)
        self._seen("Pose", msg.header.frame_id == "map" and all(map(math.isfinite, values)))

    def fresh(self, name):
        return time.monotonic() - self.seen.get(name, -math.inf) < STALE_AFTER_S

    def required_feedback(self, config):
        names = ["Pose", "Steering"]
        if config.trailer:
            names.append("Hitch angle")
        if config.mode == "robot":
            names += ["LiDAR", "IMU"]
        return names

    def ready(self):
        config = self.session.config if self.session.processes else self.config
        return all(self.fresh(name) for name in self.required_feedback(config))

    def stop_command(self):
        msg = self.Control()
        msg.stamp = msg.lateral.stamp = msg.longitudinal.stamp = self.get_clock().now().to_msg()
        self.control_pub.publish(msg)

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
        if request.command == C.CONFIGURE:
            if active:
                raise RuntimeError("Stop the session before changing the setup")
            self.config = self.config.updated(
                mode=request.mode, trailer=request.trailer, map_name=request.map, planner=request.planner,
                controller=request.controller, can_interface=request.can_interface, imu_port=request.imu_port)
            self.message = "Ready to start." if self.config.map_name in self.maps else \
                f"Map {self.config.map_name} not found under maps/."
            return self.message
        if request.command == C.START:
            if active:
                raise RuntimeError("A session is already running")
            conflicts = FOREIGN_NODES & set(self.get_node_names())
            if conflicts:
                raise RuntimeError("Stop the other session first: " + ", ".join(sorted(conflicts)))
            self.seen.clear()
            config = self.config
            return self._work(lambda: self.session.start(config), "Observing: set the initial pose, then Engage.")
        if request.command == C.ENGAGE:
            if not active or self.session.motion:
                raise RuntimeError("Start a session first")
            if not self.ready():
                raise RuntimeError("Waiting for feedback: " + ", ".join(self._missing()))
            return self._work(self.session.run, "Engaged: send a goal.")
        if request.command == C.DISENGAGE:
            if not self.session.motion:
                raise RuntimeError("Not engaged")
            return self._work(self.session.stop_motion, "Motion stopped; still observing.", stopping=True)
        if request.command == C.STOP:
            if not active:
                raise RuntimeError("No session is running")
            return self._work(self.session.stop, "Stopped.", stopping=True)
        if request.command == C.RECORD:
            if self._saving():
                raise RuntimeError("Still saving the last recording")
            self.session.start_recording()
            self.message = f"Recording to {self._short(self.session.recording_path)}"
            return self.message
        if request.command == C.STOP_RECORDING:
            if self.session.recorder is None or self._saving():
                raise RuntimeError("Not recording")
            path = self._short(self.session.recording_path)

            def save():
                self.session.stop_recording()
                self.message = f"Saved {path}"
            self._saver = threading.Thread(target=save)
            self._saver.start()
            self.message = f"Saving {path}…"
            return self.message
        raise RuntimeError(f"Unknown command {request.command}")

    def _saving(self):
        return self._saver is not None and self._saver.is_alive()

    def _short(self, path):
        path = Path(path)
        return str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)

    def _missing(self):
        return [name for name in self.required_feedback(self.session.config) if not self.fresh(name)]

    def _work(self, action, success, stopping=False):
        self.busy, self.stopping = True, stopping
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
        if self.stopping or failures:
            self.stop_command()
        if failures:
            self.message = "Component exited: " + ", ".join(failures) + ". Stop the session and inspect the logs."
            if session.motion:
                self._work(session.stop, self.message, stopping=True)
        elif (active and session.motion and not self.busy and not self.ready()
                and time.monotonic() - session.motion_since > ENGAGE_GRACE_S):
            self.stop_command()
            stale = "Motion stopped: stale feedback (" + ", ".join(self._missing()) + ")"
            self._work(session.stop_motion, stale, stopping=True)
        if (session.recorder is not None and session.recorder.poll() is not None
                and not self.busy and not self._saving()):
            session.recorder = None
            self.message = f"Recording stopped unexpectedly; see {session.log_dir / 'record.log'}"
        self.publish_status()

    def state(self):
        S = self.Status
        if self.busy:
            return S.STOPPING if self.stopping else S.STARTING
        if self.session.processes:
            return S.ENGAGED if self.session.motion else S.OBSERVING
        return S.IDLE

    def publish_status(self, force=False):
        config = self.session.config if self.session.processes else self.config
        msg = self.Status()
        msg.state, msg.message = self.state(), self.message
        msg.mode, msg.trailer, msg.map = config.mode, config.trailer, config.map_name
        msg.planner, msg.controller = config.planner, config.controller
        msg.can_interface, msg.imu_port = config.can_interface, config.imu_port
        msg.maps = self.maps
        msg.planners = planner_options(config.mode, config.trailer)
        msg.planner_labels = [PLANNERS[name][0] for name in msg.planners]
        msg.controllers = controller_options(config.trailer)
        msg.controller_labels = [CONTROLLERS[name][0] for name in msg.controllers]
        msg.feedback = self.required_feedback(config)
        msg.feedback_fresh = [self.fresh(name) for name in msg.feedback]
        msg.ready = all(msg.feedback_fresh)
        msg.recording = self.session.recorder is not None
        msg.recording_path = str(self.session.recording_path or "")
        msg.log_dir = str(self.session.log_dir or "")
        now = time.monotonic()
        if force or msg != self._last_status or now - self._last_status_s >= STATUS_PERIOD_S:
            self._last_status, self._last_status_s = msg, now
            stamped = deepcopy(msg)
            stamped.stamp = self.get_clock().now().to_msg()
            self.status_pub.publish(stamped)

    def shutdown(self):
        """Finish any step in progress, then stop everything this manager started."""
        for thread in (self._worker, self._saver):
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
