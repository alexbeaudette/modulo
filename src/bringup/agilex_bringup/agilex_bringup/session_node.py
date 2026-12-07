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
from pathlib import Path
import math
import os
import signal
import subprocess
import sys
import threading
import time

from rclpy.node import Node
import rclpy

from .session import DEFAULT_MAP, Session, SessionConfig, map_names, mapping_bags, terminate
from .supervisor_commands import SessionCommands
from .supervisor_feedback import SessionFeedback
from .supervisor_jobs import SessionJobs
from .supervisor_state import PLANNER_STATUS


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

        self.commands = SessionCommands(self)
        self.feedback = SessionFeedback(self)
        self.jobs = SessionJobs(self)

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

    def _lidar(self, msg):
        return self.feedback.lidar(msg)

    def _seen(self, name, valid):
        return self.feedback.seen(name, valid)

    def _odometry(self, msg):
        return self.feedback.odometry(msg)

    def _observing(self):
        return self.feedback.observing()

    def _goal(self, msg):
        return self.feedback.goal(msg)

    def _clear_goal(self, request, response):
        return self.feedback.clear_goal(request, response)

    def _engage(self):
        return self.feedback.engage()

    def _wait_for_can_feedback(self):
        return self.feedback.wait_for_can_feedback()

    def _resume_goal(self):
        return self.feedback.resume_goal()

    def _initial_pose(self, msg):
        return self.feedback.initial_pose(msg)

    def _planner_status(self, msg):
        return self.feedback.planner_status(msg)

    def _controller_status(self, msg):
        return self.feedback.controller_status(msg)

    def _show_differential_status(self):
        return self.feedback.show_differential_status()

    def fresh(self, name):
        return self.feedback.fresh(name)

    def required_feedback(self, config):
        return self.feedback.required_feedback(config)

    def feedback_detail(self, name):
        return self.feedback.feedback_detail(name)

    def runtime(self, config):
        return self.feedback.runtime(config)

    def ready(self):
        return self.feedback.ready()

    def stop_command(self):
        return self.feedback.stop_command()

    def _on_command(self, request, response):
        return self.commands.on_command(request, response)

    def execute(self, request):
        return self.commands.execute(request)

    def _check_idle(self, robot=False):
        return self.jobs.check_idle(robot)

    def _wait_for_others(self):
        return self.jobs.wait_for_others()

    def _wait_for_standstill(self):
        return self.feedback.wait_for_standstill()

    def _set_sim_speed(self, client, speed):
        return self.commands.set_sim_speed(client, speed)

    def _stop_sensor_recording(self):
        return self.jobs.stop_sensor_recording()

    def _saving(self):
        return self.jobs.saving()

    def _task_running(self):
        return self.jobs.task_running()

    def _start_task(self, task, message, done=lambda: None, before=lambda: None):
        return self.jobs.start_task(task, message, done, before)

    def _refresh_files(self):
        return self.jobs.refresh_files()

    def _short(self, path):
        return self.jobs.short(path)

    def _missing(self):
        return self.feedback.missing()

    def _work(self, action, success, stopping=False):
        return self.jobs.work(action, success, stopping)

    def _tick(self):
        return self.feedback.tick()

    def state(self):
        return self.feedback.state()

    def sensor_states(self):
        return self.feedback.sensor_states()

    def publish_status(self, force=False):
        return self.feedback.publish_status(force)

    def shutdown(self):
        return self.jobs.shutdown()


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
