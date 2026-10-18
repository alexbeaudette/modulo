"""The AgileX app without a display: model outlines, map layers, view geometry, tools and panel."""
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/gui/agilex_app"))
pytest.importorskip("scipy")
qt = pytest.importorskip("agilex_app.qt")
from agilex_app.map_view import MapView, lanelet_ways, raster  # noqa: E402
from agilex_app.model import VehicleModel, origin_matrix  # noqa: E402
from agilex_app.ros import Latest  # noqa: E402

QtCore, QtWidgets = qt.QtCore, qt.QtWidgets


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def urdf():
    xacro = pytest.importorskip("xacro")
    pytest.importorskip("ament_index_python").packages.get_package_share_directory("agilex_description")
    path = ROOT / "src/vehicle/agilex_description/urdf/agilex.urdf.xacro"
    return xacro.process_file(str(path), mappings={"trailer": "true"}).toxml()


def kinematics(urdf, positions=None):
    """Link transforms in base_link for the given joint positions (the job TF does in the app)."""
    import xml.etree.ElementTree as ET

    positions = positions or {}
    root, transforms = ET.fromstring(urdf), {"base_link": np.eye(4)}
    while len(transforms) < len(root.findall("link")):
        for joint in root.findall("joint"):
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent in transforms and child not in transforms:
                motion = np.eye(4)
                angle = positions.get(joint.get("name"), 0.0)
                if angle:
                    axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
                    assert abs(axis[2]) == 1.0  # the steering and hitch joints turn about z
                    c, s = math.cos(angle * axis[2]), math.sin(angle * axis[2])
                    motion[:2, :2] = [[c, -s], [s, c]]
                transforms[child] = transforms[parent] @ origin_matrix(joint.find("origin")) @ motion
    return transforms


class FakeBridge:
    """What the window reads from RosBridge, without ROS."""

    def __init__(self):
        self.status, self.odometry, self.steering, self.hitch = Latest(), Latest(), Latest(), Latest()
        self.control_mode, self.command, self.lidar = Latest(), Latest(), Latest()
        self.paths = {name: Latest() for name in ("planned", "trailer", "prediction")}
        self.planner_status, self.markers, self.descriptions = {}, {}, {"vehicle": None, "goal": None}
        self.map_cloud, self.map_version, self.goal_sent, self.reply = None, 0, False, None
        self.sent, self.poses = [], []

    def connected(self):
        return self.status.fresh(2.0)

    def transform(self, target, source):
        return None

    def send(self, command, **fields):
        self.sent.append((command, fields))

    def publish_pose(self, goal, x, y, yaw):
        self.poses.append((goal, x, y, yaw))


def test_model_outlines_match_the_stack_geometry_and_steer(urdf):
    model = VehicleModel(urdf)
    outlines = {link: outline for link, outline, _ in model.outlines(kinematics(urdf))}
    chassis = outlines["chassis"]
    assert chassis[:, 0].min() == pytest.approx(-0.17, abs=0.02) and chassis[:, 0].max() == pytest.approx(0.87, abs=0.02)
    assert outlines["front_left_wheel"][:, 0].mean() == pytest.approx(0.70, abs=0.01)  # the stack's wheelbase
    deck = outlines["trailer"]
    assert deck[:, 0].min() == pytest.approx(-0.20 - 2.75 - 0.51) and deck[:, 0].max() == pytest.approx(-0.20 + 0.39)
    steered = {link: outline for link, outline, _ in
               model.outlines(kinematics(urdf, {"front_left_steer": 0.4, "hitch": 0.3}))}
    wheel = steered["front_left_wheel"]
    assert np.ptp(wheel[:, 1]) > np.ptp(outlines["front_left_wheel"][:, 1]) + 0.05  # turned in the view
    assert steered["trailer"][:, 1].max() > deck[:, 1].max() + 0.5  # positive hitch: the trailer swings left


def test_lanelet_ways_and_map_raster():
    ways = lanelet_ways(ROOT / "maps/tractor_trailer_rl_lab_parking_map/lanelet2_map.osm")
    assert sorted(kind for _, kind in ways) == ["area", "obstacle"]
    assert all(points.shape[1] == 2 and len(points) > 3 for points, _ in ways)
    points = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 1.5], [2.0, 1.0, 0.2]], dtype=np.float32)
    image, (x, y, w, h) = raster(points)
    assert x < 0.0 < 2.0 < x + w and y < 0.0 < 1.0 < y + h
    lit = image[image[..., 3] > 0]
    assert len(lit) == 2  # two occupied cells; the higher point of a cell sets its brightness
    assert sorted(lit[:, 0]) == [84, 200]


def test_view_maps_pixels_to_metres_and_the_goal_tool_sends_a_pose(app):
    bridge = FakeBridge()
    view = MapView(bridge)
    view.resize(800, 600)
    view.center, view.scale = np.array([1.0, 2.0]), 50.0
    assert view.to_world(QtCore.QPointF(400, 300)) == pytest.approx([1.0, 2.0])
    assert view.to_world(QtCore.QPointF(450, 250)) == pytest.approx([2.0, 3.0])  # +x right, +y up
    chosen = []
    view.poseChosen.connect(lambda tool, x, y, yaw: chosen.append((tool, x, y, yaw)))
    view.set_tool("goal")
    qtest = pytest.importorskip(qt.QtWidgets.__name__.replace("QtWidgets", "QtTest")).QTest
    qtest.mousePress(view, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(450, 250))
    qtest.mouseMove(view, QtCore.QPoint(450, 150))
    qtest.mouseRelease(view, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(450, 150))
    assert chosen == [("goal", pytest.approx(2.0), pytest.approx(3.0), pytest.approx(math.pi / 2))]
    assert view.tool == ""  # one pose per click, like RViz's tools


def test_panel_without_a_session_manager_shows_the_dashboard_only(app):
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    bridge.odometry.set((0.0, 0.0, 0.0, -0.3))
    view = MapView(bridge)
    panel = Panel(bridge, view)
    panel.show()
    panel.refresh()
    assert panel.state_chip.text() == "Offline"
    assert not panel.setup.isVisible() and not panel.actions.isVisible()
    assert panel.speed.text() == "0.30" and panel.direction.text() == "Reverse"
    assert "./launch.sh" in panel.message.text() + panel.message.toolTip()
    panel.bridge.status.set(SimpleNamespace(
        state=0, ready=False, message="Ready to start.", mode="simulation", trailer=False,
        map="lab", planner="truck_hybrid_astar", controller="truck_mpc", can_interface="can0",
        imu_port="/dev/ttyUSB0", maps=["lab"], planners=["truck_hybrid_astar", "planner"],
        planner_labels=["Truck parking (Hybrid A*)", "Hold still"], controllers=["truck_mpc"],
        controller_labels=["Truck MPC"], feedback=["Pose", "Steering"], feedback_fresh=[False, False],
        recording=False, log_dir=""))
    panel.refresh()
    assert panel.setup.isVisible() and panel.primary.text() == "Start"
    assert panel.planner_box.currentData() == "truck_hybrid_astar" and not panel.hitch_row.isVisible()
    panel.primary.click()
    assert bridge.sent[-1][0] == "START"


def test_sensors_card_checks_and_records_the_robot_sensors(app, monkeypatch):
    from agilex_app.panel import Panel

    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *args, **kwargs: ("", True))
    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    panel.show()
    status = SimpleNamespace(
        state=0, ready=False, message="", mode="robot", trailer=False, map="lab", planner="truck_hybrid_astar",
        controller="truck_mpc", can_interface="can0", imu_port="/dev/ttyUSB0", maps=["lab"],
        planners=["truck_hybrid_astar"], planner_labels=["Truck parking (Hybrid A*)"], controllers=["truck_mpc"],
        controller_labels=["Truck MPC"], feedback=["Pose", "Steering", "LiDAR", "IMU"],
        feedback_fresh=[False] * 4, recording=False, log_dir="", sensors=["LiDAR", "IMU", "CAN"],
        sensor_states=[2, 3, 0], bags=[])
    bridge.status.set(status)
    panel.refresh()
    assert panel.sensors_card.isVisible()
    assert (panel.check_sensors.text(), panel.record_sensors.text()) == ("Check sensors", "●  Record rosbag")
    assert not panel.make_map.isEnabled() and panel.bag_box.currentText() == "No recordings yet"
    assert [(chip.text(), chip.property("tone")) for chip in panel.sensor_chips] == \
        [("LiDAR", "good"), ("IMU", "bad"), ("CAN", "")]
    panel.check_sensors.click()
    assert bridge.sent[-1][0] == "CHECK_SENSORS"
    bridge.status.set(SimpleNamespace(**{**vars(status), "state": 5}))
    panel.refresh()
    assert panel.state_chip.text() == "Checking…" and panel.check_sensors.text() == "Checking…"
    assert not panel.check_sensors.isEnabled() and not panel.record_sensors.isEnabled() and panel.stop.isEnabled()
    bridge.status.set(SimpleNamespace(**{**vars(status), "state": 0}))
    panel.refresh()
    panel.record_sensors.click()
    assert bridge.sent[-1][0] == "RECORD_SENSORS"
    bridge.status.set(SimpleNamespace(**{**vars(status), "state": 6, "recording": True}))
    panel.refresh()
    assert panel.record_sensors.text().startswith("■  Stop  00:0") and not panel.primary.isEnabled()
    panel.record_sensors.click()
    assert bridge.sent[-1][0] == "STOP"
    bridge.status.set(SimpleNamespace(**{**vars(status), "bags": ["mapping_2", "mapping_1"]}))
    panel.refresh()
    assert panel.bag_box.currentData() == "mapping_2" and panel.make_map.isEnabled()
    bridge.status.set(SimpleNamespace(**{**vars(status), "bags": ["mapping_20261017_184211", "lab_run"]}))
    panel.refresh()
    assert [panel.bag_box.itemText(i) for i in range(2)] == ["Oct 17  18:42:11", "lab_run"]
    bridge.status.set(SimpleNamespace(**{**vars(status), "bags": ["mapping_2", "mapping_1"]}))
    panel.refresh()
    panel.make_map.click()
    assert bridge.sent[-1] == ("MAKE_MAP", {"bag": "mapping_2", "map": ""})
    bridge.status.set(SimpleNamespace(**{**vars(status), "state": 7, "bags": ["mapping_2", "mapping_1"]}))
    panel.refresh()
    assert panel.make_map.text() == "Making…" and not panel.make_map.isEnabled() and panel.stop.isEnabled()
    bridge.status.set(SimpleNamespace(**{**vars(status), "mode": "simulation"}))
    panel.refresh()
    assert not panel.sensors_card.isVisible()


def test_recording_and_map_name_dialogs(app, monkeypatch):
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    replies = iter([("  lab_drive_2  ", True), ("parking_north", True),
                    ("tracking_run", True), ("cancelled", False)])
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *args, **kwargs: next(replies))
    panel.record_sensors.setEnabled(True)
    panel.record_sensors.click()
    assert bridge.sent[-1] == ("RECORD_SENSORS", {"bag": "lab_drive_2"})
    panel.bag_box.addItem("lab_drive_2", "lab_drive_2")
    panel.make_map.setEnabled(True)
    panel.make_map.click()
    assert bridge.sent[-1] == ("MAKE_MAP", {"bag": "lab_drive_2", "map": "parking_north"})
    panel.record.setEnabled(True)
    panel.record.click()
    assert bridge.sent[-1] == ("RECORD", {"bag": "tracking_run"})
    count = len(bridge.sent)
    panel.record.click()
    assert len(bridge.sent) == count and not panel.record.isChecked()
    # Stopping an active recording never asks for a name.
    panel.was_recording = True
    panel.record.click()
    assert bridge.sent[-1] == ("STOP_RECORDING", {})
    panel.state = 6
    panel.record_sensors.click()
    assert bridge.sent[-1] == ("STOP", {})
    panel.close()


def test_recording_shows_the_live_scan_around_the_vehicle(app):
    bridge = FakeBridge()
    asked = []
    bridge.transform = lambda target, source: asked.append((target, source)) or np.eye(4)
    bridge.lidar.set(("lidar", np.array([[5.0, 0.0, 0.0]], dtype=np.float32)))
    view = MapView(bridge)
    view.resize(600, 400)
    view.set_frame("base_link")
    assert view.scale == pytest.approx(600 / 30.0) and not view.follow
    view.grab()
    assert ("base_link", "lidar") in asked
    view.set_frame("map")
    asked.clear()
    view.grab()
    assert ("map", "lidar") in asked


def test_terminals_button_follows_the_session_logs(app, monkeypatch):
    from agilex_app import panel as panel_module

    bridge = FakeBridge()
    panel = panel_module.Panel(bridge, MapView(bridge))
    panel.has_terminator = True
    panel.show()
    status = SimpleNamespace(
        state=2, ready=False, message="", mode="simulation", trailer=False, map="lab", planner="truck_hybrid_astar",
        controller="truck_mpc", can_interface="can0", imu_port="/dev/ttyUSB0", maps=["lab"],
        planners=["truck_hybrid_astar"], planner_labels=["Truck parking (Hybrid A*)"], controllers=["truck_mpc"],
        controller_labels=["Truck MPC"], feedback=["Pose", "Steering"], feedback_fresh=[True, True],
        recording=False, log_dir="/stack/log/gui_1", sensors=["LiDAR", "IMU", "CAN"], sensor_states=[0, 0, 0],
        bags=[])
    bridge.status.set(status)
    panel.refresh()
    started = []
    monkeypatch.setattr(panel_module.subprocess, "Popen", lambda command, **kwargs: started.append(command))
    monkeypatch.setenv("AGILEX_STACK_ROOT", "/stack")
    assert panel.terminals.isEnabled() and panel.state_chip.text() == "Observing"
    panel.terminals.click()
    assert started == [["/stack/scripts/watch_logs.sh", "/stack/log/gui_1", "planning", "control"]]
    bridge.status.set(SimpleNamespace(**{**vars(status), "log_dir": ""}))
    panel.refresh()
    assert not panel.terminals.isEnabled()
