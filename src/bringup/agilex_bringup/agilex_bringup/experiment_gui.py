"""Desktop session controls shared by simulation and physical experiments."""
import math
import os
from pathlib import Path
import sys
import signal
import threading
import time

from PySide6 import QtCore, QtGui, QtWidgets
import rclpy
from rclpy.node import Node

from .session import Session, SessionConfig


class Monitor(Node):
    def __init__(self):
        super().__init__("agilex_experiment_gui")
        from agilex_msgs.msg import Control
        from agilex_msgs.msg import SteeringReport, TrailerState
        from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Imu, PointCloud2

        self.seen = {}
        self.pose = None
        self.speed = 0.0
        self.Control, self.Pose, self.Initial = Control, PoseStamped, PoseWithCovarianceStamped
        self.control = self.create_publisher(Control, "/control/command/control_cmd", 1)
        self.goal = self.create_publisher(PoseStamped, "/planning/mission_planning/goal", 1)
        self.initial = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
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

    def _seen(self, name, valid):
        if valid:
            self.seen[name] = time.monotonic()
        else:
            self.seen.pop(name, None)

    def _odometry(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        self.pose = (p.x, p.y, yaw)
        self.speed = msg.twist.twist.linear.x
        self._seen("Pose", msg.header.frame_id == "map" and all(map(math.isfinite, (*self.pose, self.speed))))

    def fresh(self, name):
        return time.monotonic() - self.seen.get(name, -math.inf) < 0.5

    def ready(self, config):
        required = ["Pose", "Steering"]
        if config.trailer:
            required.append("Hitch angle")
        if config.mode == "robot":
            required += ["LiDAR", "IMU"]
        return all(self.fresh(name) for name in required)

    def publish_pose(self, values, initial=False):
        msg = self.Initial() if initial else self.Pose()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        pose = msg.pose.pose if initial else msg.pose
        pose.position.x, pose.position.y = values[:2]
        yaw = math.radians(values[2])
        pose.orientation.z, pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        if initial:
            msg.pose.covariance[0] = msg.pose.covariance[7] = 0.25
            msg.pose.covariance[35] = math.radians(15)**2
        (self.initial if initial else self.goal).publish(msg)

    def stop_command(self):
        msg = self.Control()
        msg.stamp = msg.lateral.stamp = msg.longitudinal.stamp = self.get_clock().now().to_msg()
        self.control.publish(msg)


class Signals(QtCore.QObject):
    done = QtCore.Signal(str)


class Window(QtWidgets.QMainWindow):
    def __init__(self, root, monitor, session=None):
        super().__init__()
        self.root, self.monitor = Path(root), monitor
        self.session = session or Session(root)
        self.busy = False
        self.stopping = False
        self.pending_close = False
        self.signals = Signals()
        self.signals.done.connect(self._done)
        self.setWindowTitle("AgileX — Simulation & Experiments")
        self.resize(660, 680)
        widget = QtWidgets.QWidget()
        self.setCentralWidget(widget)
        layout = QtWidgets.QVBoxLayout(widget)
        title = QtWidgets.QLabel("AgileX session")
        title.setStyleSheet("font-size: 22px; font-weight: bold")
        layout.addWidget(title)

        self.settings = QtWidgets.QGroupBox("Setup — stop the session to change")
        form = QtWidgets.QFormLayout(self.settings)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["Simulation", "Robot"])
        self.trailer = QtWidgets.QCheckBox("With trailer")
        self.trailer.setChecked(True)
        self.planner = QtWidgets.QComboBox()
        self.controller = QtWidgets.QLabel()
        self.map_name = QtWidgets.QComboBox()
        self.map_name.setEditable(True)
        maps = self.root / "maps"
        self.map_name.addItems(sorted(str(p.parent.relative_to(maps)) for p in maps.rglob("pointcloud_map.pcd")))
        self.map_name.setCurrentText("tractor_trailer_rl_lab_parking_map")
        self.can = QtWidgets.QLineEdit("can0")
        self.imu = QtWidgets.QLineEdit("/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0")
        self.rviz = QtWidgets.QCheckBox("Open RViz map window")
        self.rviz.setChecked(True)
        for label, field in (("Environment", self.mode), ("Vehicle", self.trailer),
                             ("Planner", self.planner), ("Controller", self.controller),
                             ("Map", self.map_name), ("CAN interface", self.can),
                             ("IMU port", self.imu), ("Map view", self.rviz)):
            form.addRow(label, field)
        layout.addWidget(self.settings)
        self.mode.currentIndexChanged.connect(self._selection)
        self.trailer.toggled.connect(self._selection)
        self._selection()

        actions = QtWidgets.QHBoxLayout()
        self.start = QtWidgets.QPushButton("Start observation")
        self.run_button = QtWidgets.QPushButton("Run planner + controller")
        self.stop_motion = QtWidgets.QPushButton("Stop motion")
        self.stop_all = QtWidgets.QPushButton("Stop session")
        self.stop_motion.setStyleSheet("QPushButton:enabled {background-color: #eab86b; color: black}")
        for button in (self.start, self.run_button, self.stop_motion, self.stop_all):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.start.clicked.connect(self._start)
        self.run_button.clicked.connect(lambda: self._work(self.session.run))
        self.stop_motion.clicked.connect(lambda: self._work(self.session.stop_motion, stopping=True))
        self.stop_all.clicked.connect(lambda: self._work(self.session.stop, stopping=True))

        self.hint = QtWidgets.QLabel()
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.initial_fields, self.initial_button = self._pose_row(layout, "Initial pose", (0, 0, 0))
        self.goal_fields, self.goal_button = self._pose_row(layout, "Goal", (3.5, 7, 90))
        self.initial_button.clicked.connect(lambda: monitor.publish_pose(self._values(self.initial_fields), True))
        self.goal_button.clicked.connect(lambda: monitor.publish_pose(self._values(self.goal_fields)))
        self.readings = QtWidgets.QLabel("Waiting for session")
        layout.addWidget(self.readings)
        self.status = QtWidgets.QLabel("Stopped")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.logs = QtWidgets.QPushButton("Open session logs")
        self.logs.clicked.connect(self._logs)
        layout.addWidget(self.logs)
        layout.addStretch()
        note = QtWidgets.QLabel("Stop motion is a software stop. Use the physical e-stop on the robot.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(50)
        self._tick()

    def _pose_row(self, layout, title, values):
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel(title))
        fields = []
        for name, value in zip(("x (m)", "y (m)", "yaw (°)"), values):
            row.addWidget(QtWidgets.QLabel(name))
            field = QtWidgets.QDoubleSpinBox()
            field.setRange(-100000, 100000)
            field.setDecimals(2)
            field.setValue(value)
            fields.append(field)
            row.addWidget(field)
        button = QtWidgets.QPushButton("Send")
        row.addWidget(button)
        layout.addLayout(row)
        return fields, button

    @staticmethod
    def _values(fields):
        return [field.value() for field in fields]

    def _selection(self, *_):
        trailer, simulation = self.trailer.isChecked(), self.mode.currentIndex() == 0
        self.controller.setText("truck_trailer_mpc" if trailer else "truck_mpc")
        self.planner.clear()
        if trailer:
            self.planner.addItem("Trailer parking planner (V5)", "v5_planner")
        else:
            self.planner.addItem("Truck parking planner (Hybrid A*)", "hybrid_astar_truck_planner")
        self.planner.addItem("Empty planner slot — holds still", "planner")
        if simulation:
            self.planner.addItem("Straight-line smoke test — drives immediately", "straight_line_planner")
        self.can.setEnabled(not simulation)
        self.imu.setEnabled(not simulation)

    def _config(self):
        return SessionConfig("simulation" if self.mode.currentIndex() == 0 else "robot",
                             self.trailer.isChecked(), self.map_name.currentText(), self.planner.currentData(),
                             self.can.text(), self.imu.text(), self.rviz.isChecked())

    def _start(self):
        try:
            config = self._config()
            conflicts = {"hunter_can", "agilex_sim", "planner", "localization", "truck_mpc",
                         "truck_trailer_mpc", "agilex_viz"} & set(self.monitor.get_node_names())
            if conflicts:
                raise RuntimeError("Stop the existing session first: " + ", ".join(sorted(conflicts)))
        except Exception as error:
            self.status.setText(str(error))
            return
        self.monitor.seen.clear()
        self.monitor.pose = None
        self._work(lambda: self.session.start(config))

    def _work(self, action, stopping=False):
        if self.busy:
            return
        self.busy, self.stopping = True, stopping
        self.status.setText("Stopping…" if stopping else "Starting…")
        self._tick()
        def work():
            error = ""
            try:
                action()
            except Exception as exception:
                error = str(exception)
            self.signals.done.emit(error)
        threading.Thread(target=work, daemon=False).start()

    def _done(self, error):
        self.busy = self.stopping = False
        self.status.setText(error or ("Motion enabled" if self.session.motion else
                                     "Observation — motion disabled" if self.session.processes else "Stopped"))
        if self.pending_close:
            if self.session.processes:
                self._work(self.session.stop, stopping=True)
            else:
                self.close()

    def _tick(self):
        rclpy.spin_once(self.monitor, timeout_sec=0)
        active = bool(self.session.processes)
        failures = self.session.failures() if active and not self.busy else []
        self.settings.setEnabled(not active and not self.busy)
        self.start.setEnabled(not active and not self.busy)
        self.stop_all.setEnabled(active and not self.busy)
        self.stop_motion.setEnabled(active and self.session.motion and not self.busy)
        ready = active and self.monitor.ready(self.session.config)
        self.run_button.setEnabled(bool(ready and not self.session.motion and not self.busy and not failures))
        self.initial_button.setEnabled(active and not self.session.motion and not self.busy)
        self.goal_button.setEnabled(active and self.session.motion and not self.busy and not failures)
        self.logs.setEnabled(self.session.log_dir is not None)
        if self.stopping or failures:
            self.monitor.stop_command()
        if failures:
            self.status.setText("Component exited: " + ", ".join(failures) + ". Stop the session and inspect logs.")
            if self.session.motion:
                self._work(self.session.stop, stopping=True)
        if (active and self.session.motion and not ready and not self.busy and
                time.monotonic() - self.session.motion_since > 2.0):
            self.monitor.stop_command()
            self._work(self.session.stop_motion, stopping=True)
            self.status.setText("Stopping motion: required feedback is stale or invalid")
        trailer = self.session.config.trailer if active else self.trailer.isChecked()
        self.hint.setText("Set the initial pose here or in RViz. Run, then send a goal. " +
                         ("Goal is the trailer rear axle." if trailer else
                          "Goal is the truck rear axle. Hybrid A* plans forward and reverse parking."))
        names = ["Pose", "Steering"]
        if trailer:
            names.append("Hitch angle")
        robot = self.session.config.mode == "robot" if active else self.mode.currentIndex() == 1
        if robot:
            names += ["LiDAR", "IMU"]
        rows = [f"{name}: {'receiving' if self.monitor.fresh(name) else 'waiting/stale'}" for name in names]
        if self.monitor.pose:
            x, y, yaw = self.monitor.pose
            rows.append(f"x={x:.2f} m   y={y:.2f} m   yaw={math.degrees(yaw):.1f}°   v={self.monitor.speed:.2f} m/s")
        self.readings.setText("\n".join(rows))

    def _logs(self):
        if self.session.log_dir:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.session.log_dir)))

    def closeEvent(self, event):
        if self.session.processes or self.busy:
            self.pending_close = True
            event.ignore()
            if not self.busy:
                self._work(self.session.stop, stopping=True)
        else:
            event.accept()


def main(args=None):
    root = os.environ.get("AGILEX_STACK_ROOT")
    if not root:
        raise RuntimeError("Start with ./scripts/gui.sh from the workspace")
    app = QtWidgets.QApplication(sys.argv[:1])
    rclpy.init(args=args)
    monitor = Monitor()
    session = Session(root)
    window = Window(root, monitor, session)
    signal.signal(signal.SIGINT, lambda *_: window.close())
    window.show()
    try:
        app.exec()
    finally:
        session.stop()
        monitor.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
