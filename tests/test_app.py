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
from agilex_app.map_view import MapView, lanelet_ways, raster, display_points, load_display_mask, load_recording_start  # noqa: E402
from agilex_app.model import VehicleModel, origin_matrix  # noqa: E402
from agilex_app.ros import Latest, RosBridge  # noqa: E402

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

    clear_map = RosBridge.clear_map
    _clear_overlays = RosBridge._clear_overlays
    set_collision_stop = RosBridge.set_collision_stop

    def __init__(self):
        self.status, self.odometry, self.steering, self.hitch = Latest(), Latest(), Latest(), Latest()
        self.control_mode, self.command, self.lidar = Latest(), Latest(), Latest()
        self.paths = {name: Latest() for name in ("planned", "trailer", "prediction")}
        self.planner_status, self.markers, self.descriptions = {}, {}, {"vehicle": None, "goal": None}
        self.controller_status = {}
        self.map_cloud, self.map_version, self.goal_sent, self.reply = None, 0, False, None
        self.sent, self.poses = [], []
        self.obstacles, self.collision_stop = Latest(), {"map": True, "lidar": True}
        self.published = []                    # (topic source, Bool data)
        self.Bool = lambda data: data
        self._collision_pubs = {source: SimpleNamespace(publish=lambda data, source=source:
                                                        self.published.append((source, data)))
                                for source in self.collision_stop}

    def connected(self):
        return self.status.fresh(2.0)

    def transform(self, target, source):
        return None

    def send(self, command, **fields):
        self.sent.append((command, fields))

    def publish_pose(self, goal, x, y, yaw):
        self.poses.append((goal, x, y, yaw))


def test_clear_map_removes_old_overlays_and_keeps_live_vehicle_and_map(app, monkeypatch):
    from agilex_app.panel import Panel
    bridge = FakeBridge()
    bridge.clear_map = lambda: RosBridge.clear_map(bridge)
    cleared = []
    bridge._clear_goal_client = SimpleNamespace(service_is_ready=lambda: True,
                                               call_async=cleared.append)
    bridge.goal, bridge.goal_sent = (1., 2., 0.), True
    bridge.paths['planned'].set(np.array([[0., 0.], [1., 2.]]))
    bridge.markers = {('/planner/markers', 'pose', 0): object(),
                      ('/viz/vehicle', 'live', 0): object()}
    bridge.map_cloud = ('map', np.array([[0., 0., 0.]]))
    bridge.odometry.set((1., 2., 0., 0.))
    view = MapView(bridge)
    view.show_goal = True
    view.set_tool('goal')
    panel = Panel(bridge, view)
    panel.goal.clear_map.click()
    assert bridge.goal is None and not bridge.goal_sent
    assert len(cleared) == 1
    assert not view.show_goal and view.tool == ''
    assert all(path.value is None for path in bridge.paths.values())
    assert list(bridge.markers) == [('/viz/vehicle', 'live', 0)]
    assert bridge.map_cloud is not None and bridge.odometry.fresh(1.)
    assert not bridge.sent and not bridge.poses
    # Periodic controller/planner output must not bring old poses back.
    bridge.paths['planned'].set(np.array([[0., 0.], [1., 2.]]))
    drawn = []
    monkeypatch.setattr(view, '_path', lambda *args: drawn.append('path'))
    monkeypatch.setattr(view, '_markers', lambda painter, topics: drawn.extend(topics))
    view.grab()
    assert 'path' not in drawn and '/planner/markers' not in drawn
    # A new goal starts a clean display and restores future overlays.
    pose = SimpleNamespace(position=SimpleNamespace(x=3., y=4.),
                           orientation=SimpleNamespace(x=0., y=0., z=0., w=1.))
    RosBridge._goal(bridge, SimpleNamespace(pose=pose))
    assert bridge.goal_sent and bridge.pose_overlays_visible
    assert bridge.paths['planned'].value is None
    assert len(cleared) == 1  # a new goal must not clear the manager's saved goal
    panel.close()
    view.close()


def test_model_outlines_match_the_stack_geometry_and_steer(urdf):
    model = VehicleModel(urdf)
    outlines = {link: outline for link, outline, _ in model.outlines(kinematics(urdf))}
    chassis = outlines["chassis"]
    assert chassis[:, 0].min() == pytest.approx(-0.16, abs=0.02) and chassis[:, 0].max() == pytest.approx(0.81, abs=0.02)
    assert outlines["front_left_wheel"][:, 0].mean() == pytest.approx(0.65, abs=0.01)  # the stack's wheelbase
    deck = outlines["trailer"]
    assert deck[:, 0].min() == pytest.approx(-0.28 - 2.75 - 0.51) and deck[:, 0].max() == pytest.approx(-0.28 + 0.395)
    steered = {link: outline for link, outline, _ in
               model.outlines(kinematics(urdf, {"front_left_steer": 0.4, "hitch": 0.3}))}
    wheel = steered["front_left_wheel"]
    assert np.ptp(wheel[:, 1]) > np.ptp(outlines["front_left_wheel"][:, 1]) + 0.05  # turned in the view
    assert steered["trailer"][:, 1].max() > deck[:, 1].max() + 0.5  # positive hitch: the trailer swings left


def test_lanelet_ways_and_map_raster(tmp_path):
    # A floor polygon with one obstacle inside, as scripts/map.sh exports them.
    nodes = "".join(f'<node id="{i}" lat="0" lon="0"><tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/></node>'
                    for i, (x, y) in enumerate([(0, 0), (6, 0), (6, 4), (0, 4), (2, 1), (3, 1), (3, 2), (2, 2)]))
    def way(way_id, refs, tags):
        return (f'<way id="{way_id}">' + "".join(f'<nd ref="{ref}"/>' for ref in (*refs, refs[0]))
                + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags) + "</way>")
    osm = tmp_path / "lanelet2_map.osm"
    osm.write_text(f'<osm version="0.6">{nodes}{way(10, (0, 1, 2, 3), (("type", "parking_lot"), ("area", "yes")))}'
                   f'{way(11, (4, 5, 6, 7), (("type", "obstacle"), ("area", "yes")))}</osm>')
    ways = lanelet_ways(osm)
    assert sorted(kind for _, kind in ways) == ["area", "obstacle"]
    assert sorted(kind for _, kind in lanelet_ways(ROOT / "maps/lab_T_map_oct_21/lanelet2_map.osm")) == ["area"]
    assert all(points.shape[1] == 2 and len(points) > 3 for points, _ in ways)
    points = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 1.5], [2.0, 1.0, 0.2]], dtype=np.float32)
    image, (x, y, w, h) = raster(points)
    assert x < 0.0 < 2.0 < x + w and y < 0.0 < 1.0 < y + h
    lit = image[image[..., 3] > 0]
    assert len(lit) == 2  # two occupied cells; the higher point of a cell sets its brightness
    from agilex_app import theme
    assert sorted(lit[:, 0]) == [theme.rgb(theme.BORDER)[0], theme.rgb(theme.REAL)[0]]


def test_recording_start_uses_saved_pose_and_clears_when_switching_maps(tmp_path, app):
    recorded = tmp_path / "recorded"
    recorded.mkdir()
    # A nonzero origin and heading must survive without a live robot pose.
    (recorded / "map_metadata.yaml").write_text(
        "recording_start: {frame: map, x: 2, y: -3, yaw: 1.5707963267948966}\n")
    np.testing.assert_allclose(load_recording_start(recorded), [2, -3, math.pi / 2])
    bridge = FakeBridge()
    view = MapView(bridge)
    view.refresh(str(recorded))
    np.testing.assert_allclose(view._recording_start, [2, -3, math.pi / 2])
    view.grab()  # Marker can render without localization, paths or debug overlays.
    view.refresh(str(tmp_path / "unknown"))
    assert view._recording_start is None
    view.close()


def test_recording_start_reads_existing_trajectory_without_assuming_grid_origin(tmp_path):
    (tmp_path / "occupancy.yaml").write_text("origin: [-100, -50, 0]\n")
    assert load_recording_start(tmp_path) is None
    (tmp_path / "trajectory.csv").write_text("x,y,T00,T10\n1.25,-2,0,1\n9,9,1,0\n")
    np.testing.assert_allclose(load_recording_start(tmp_path), [1.25, -2, math.pi / 2])
    (tmp_path / "trajectory.csv").write_text("x,y,T00,T10\nnan,0,1,0\n")
    assert load_recording_start(tmp_path) is None


def test_live_map_overlay_distinguishes_clear_and_blocked_cells(app):
    bridge = FakeBridge()
    bridge.map_updates = Latest()
    pose = SimpleNamespace(position=SimpleNamespace(x=0., y=0.),
                           orientation=SimpleNamespace(w=1., z=0.))
    bridge.map_updates.set(SimpleNamespace(header=SimpleNamespace(frame_id="map"),
        info=SimpleNamespace(width=2, height=2, resolution=.05, origin=pose), data=[-1, 0, 100, -1]))
    view = MapView(bridge)
    view.grab()
    assert view._live_update_image.pixelColor(0, 0).alpha() == 0
    free = view._live_update_image.pixelColor(1, 0)
    blocked = view._live_update_image.pixelColor(0, 1)
    assert free.green() > free.red() and blocked.red() > blocked.green()
    view.close()


def test_display_mask_crops_cloud_without_mutating_localization_data(tmp_path, app, monkeypatch):
    points = np.array([[-0.1, 0, 1], [0.1, 0.1, 1], [1.1, 1.1, 1], [9, 9, 1]])
    original = points.copy()
    mask = np.array([[True, False], [False, False]])
    path = tmp_path / "map"
    path.mkdir()
    np.savez_compressed(path / "display_mask.npz", mask=mask, origin=[0., 0.], resolution=1.)
    loaded = load_display_mask(path / "display_mask.npz")
    np.testing.assert_array_equal(display_points(points, loaded), points[1:2])
    np.testing.assert_array_equal(points, original)
    assert load_display_mask(path / "missing.npz") is None
    bridge = FakeBridge()
    bridge.map_cloud = ("map", points)
    view = MapView(bridge)
    view.refresh(str(path))
    assert view._map_rect[2] < 1
    # Selecting an older map must clear the previous map's crop.
    view.refresh(str(tmp_path / "older"))
    assert view._map_rect[2] > 9
    view.close()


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
    assert panel.session.state_chip.text() == "Offline"
    assert not panel.session.setup.isVisible() and not panel.session.actions.isVisible()
    assert panel.vehicle.speed.text() == "0.30" and panel.vehicle.direction.text() == "Reverse"
    assert "./launch.sh" in panel.session.message.text() + panel.session.message.toolTip()
    panel.bridge.status.set(SimpleNamespace(
        state=0, ready=False, message="Ready to start.", mode="simulation", trailer=False,
        map="lab", planner="truck_hybrid_astar", controller="truck_mpc", can_interface="can0",
        imu_port="/dev/ttyUSB0", maps=["lab"], planners=["truck_hybrid_astar", "planner"],
        planner_labels=["Truck parking (Hybrid A*)", "Hold still"], controllers=["truck_mpc"],
        controller_labels=["Truck MPC"], feedback=["Pose", "Steering"], feedback_fresh=[False, False],
        recording=False, log_dir=""))
    panel.refresh()
    assert panel.session.setup.isVisible() and panel.session.primary.text() == "Start"
    assert panel.session.planner_box.currentData() == "truck_hybrid_astar" and not panel.vehicle.hitch_row.isVisible()
    panel.session.primary.click()
    assert bridge.sent[-1][0] == "START"


@pytest.mark.parametrize("source", ["status", "reply"])
def test_panel_displays_complete_selectable_launch_error(app, source):
    from agilex_app import theme
    from agilex_app.panel import Panel

    error = ("Launch preflight failed: /home/alexbeaudette/Documents/agilex_stack/"
             "maps/generated/diff_drive_test_2 uses Airy projection legacy_airy_horizontal; "
             "this robot uses sdk_horizontal_0.01deg.\n"
             "Select the map rebuilt with the corrected Airy calibration. <details>")
    bridge = FakeBridge()
    bridge.status.set(SimpleNamespace(
        state=0, ready=False, message=error if source == "status" else "Ready.",
        mode="simulation", trailer=False, map="lab", planner="truck_hybrid_astar",
        controller="truck_mpc", can_interface="can0", imu_port="/dev/ttyUSB0",
        maps=["lab"], planners=["truck_hybrid_astar"], planner_labels=["Hybrid A*"],
        controllers=["truck_mpc"], controller_labels=["Truck MPC"],
        feedback=[], feedback_fresh=[], recording=False, log_dir=""))
    if source == "reply":
        bridge.reply = (False, error)
    view = MapView(bridge)
    panel = Panel(bridge, view)
    panel.setStyleSheet(theme.STYLESHEET)
    panel.resize(330, 600)
    panel.show()
    panel.refresh()
    app.processEvents()
    try:
        assert panel.session.message.text() == error
        assert panel.session.message.textFormat() == QtCore.Qt.PlainText
        assert panel.session.message.textInteractionFlags() & QtCore.Qt.TextSelectableByMouse
        # The entire wrapped label fits inside the scrollable panel, including
        # long paths and the final recovery instruction, at either panel width.
        for width in (330, 380):
            panel.resize(width, 600)
            app.processEvents()
            assert panel.session.message.height() >= panel.session.message.heightForWidth(panel.session.message.width())
            assert panel.session.message.height() > 2 * panel.session.message.fontMetrics().lineSpacing()
            assert panel.widget().width() <= panel.viewport().width()
    finally:
        panel.close()
        view.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_differential_planner_failure_survives_controller_updates_and_shows_permission(app, enabled):
    from agilex_app.panel import Panel
    bridge = FakeBridge()
    status = SimpleNamespace(
        state=3, ready=True, message="", mode="robot", trailer=False, map="lab",
        planner="differential_planner", controller="differential_controller", can_interface="", imu_port="",
        maps=["lab"], planners=["differential_planner"], planner_labels=["Differential A*"],
        controllers=["differential_controller"], controller_labels=["Pure Pursuit"],
        feedback=[], feedback_fresh=[], recording=False, log_dir="", sensors=[], sensor_states=[], bags=[])
    bridge.status.set(status)
    error = "Planning stopped: Goal lacks footprint clearance; choose a goal farther from walls and unknown space"
    bridge.planner_status[status.planner] = error
    bridge.controller_status[status.controller] = "Idle · segment 0/0"
    bridge.control_mode.set(1 if enabled else 5)
    view = MapView(bridge)
    panel = Panel(bridge, view)
    panel.show()
    try:
        panel.refresh()
        assert panel.vehicle.planner_status.text() == error
        assert panel.vehicle.planner_status.wordWrap()
        assert panel.vehicle.controller_row.isVisible()
        bridge.controller_status[status.controller] = "Track · segment 1/22"
        panel.refresh()
        assert panel.vehicle.planner_status.text() == error
        if enabled:
            assert panel.vehicle.controller_status.text() == "Track · segment 1/22"
        else:
            assert "hold ROS enable" in panel.vehicle.controller_status.text()
            assert "Track" not in panel.vehicle.controller_status.text()
    finally:
        panel.close()
        view.close()


def test_collision_stop_switches_publish_the_setting(app):
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    panel.show()
    switches = {label: row.findChild(QtWidgets.QAbstractButton) for row in panel.findChildren(QtWidgets.QWidget)
                for label in ("Map stop", "LiDAR stop")
                if row.findChild(QtWidgets.QLabel) is not None and row.findChild(QtWidgets.QLabel).text() == label}
    assert all(switch.isChecked() for switch in switches.values()) and len(switches) == 2
    switches["LiDAR stop"].click()
    assert bridge.collision_stop == {"map": True, "lidar": False} and bridge.published[-1] == ("lidar", False)
    switches["Map stop"].click()
    switches["Map stop"].click()
    assert bridge.published[-2:] == [("map", False), ("map", True)]


def test_hitch_card_records_previews_zeros_and_rejects_stale_or_engaged_data(app, monkeypatch):
    from agilex_app.panel import Panel
    from agilex_app.panel_state import IDLE, RECORDING, ENGAGED
    bridge = FakeBridge()
    bridge.hitch_calibration, bridge.hitch_points = Latest(), Latest()
    calls = []
    bridge.calibrate_hitch = lambda settings=None: calls.append(settings)
    view = MapView(bridge)
    panel = Panel(bridge, view)
    panel.show()
    panel.connected, panel.state = True, IDLE
    status = SimpleNamespace(mode='robot', trailer=True)
    panel.calibration.refresh(status)
    assert panel.calibration.isVisible()
    assert not panel.calibration.hitch_zero.isEnabled()
    monkeypatch.setattr(QtWidgets.QInputDialog, 'getText', lambda *a, **kw: ('hitch_test', True))
    panel.calibration.hitch_start.click()
    assert bridge.sent[-1] == ('RECORD_SENSORS', {'bag': 'hitch_test'})
    assert panel.calibration.hitch_preview.isChecked()
    panel.state = RECORDING
    data = dict(ready=True, stationary=True, points=150, angle_deg=0.2, raw_deg=2., std_deg=0.1,
                roi_x_min=-1.2, roi_x_max=-0.35, roi_y_half=0.65, roi_z_min=-0.1, roi_z_max=0.7,
                hitch_angle_sign=-1.)
    bridge.hitch_calibration.set(data)
    panel.calibration.refresh(status)
    assert view.hitch_calibration and panel.calibration.hitch_zero.isEnabled()
    assert 'ready to zero' in panel.calibration.hitch_readout.text()
    panel.calibration.hitch_zero.click()
    assert calls == [None]
    panel.calibration.hitch_apply.click()
    assert calls[-1]['hitch_angle_sign'] == -1.
    assert calls[-1]['roi_x_min'] == -1.2
    bridge.hitch_calibration.at = -math.inf
    panel.calibration.refresh(status)
    assert not panel.calibration.hitch_zero.isEnabled()
    bridge.hitch_calibration.set(data)
    panel.state = ENGAGED
    panel.calibration.refresh(status)
    assert not panel.calibration.hitch_zero.isEnabled() and not panel.calibration.hitch_apply.isEnabled()
    assert not view.hitch_calibration
    status.trailer = False
    panel.calibration.refresh(status)
    assert not panel.calibration.isVisible()
    panel.close()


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
    assert panel.mapping.isVisible()
    assert (panel.mapping.check_sensors.text(), panel.mapping.record_sensors.text()) == ("Check sensors", "●  Record rosbag")
    assert not panel.mapping.make_map.isEnabled() and panel.mapping.bag_box.currentText() == "No recordings yet"
    assert [(chip.text(), chip.property("tone")) for chip in panel.mapping.sensor_chips] == \
        [("LiDAR", "good"), ("IMU", "bad"), ("CAN", "")]
    panel.mapping.check_sensors.click()
    assert bridge.sent[-1][0] == "CHECK_SENSORS"
    bridge.status.set(SimpleNamespace(**{**vars(status), "state": 5}))
    panel.refresh()
    assert panel.session.state_chip.text() == "Checking…" and panel.mapping.check_sensors.text() == "Checking…"
    assert not panel.mapping.check_sensors.isEnabled() and not panel.mapping.record_sensors.isEnabled() and panel.session.stop.isEnabled()
    bridge.status.set(SimpleNamespace(**{**vars(status), "state": 0}))
    panel.refresh()
    panel.mapping.record_sensors.click()
    assert bridge.sent[-1][0] == "RECORD_SENSORS"
    bridge.status.set(SimpleNamespace(**{**vars(status), "state": 6, "recording": True}))
    panel.refresh()
    assert panel.mapping.record_sensors.text().startswith("■  Stop  00:0") and not panel.session.primary.isEnabled()
    panel.mapping.record_sensors.click()
    assert bridge.sent[-1][0] == "STOP"
    bridge.status.set(SimpleNamespace(**{**vars(status), "bags": ["mapping_2", "mapping_1"]}))
    panel.refresh()
    assert panel.mapping.bag_box.currentData() == "mapping_2" and panel.mapping.make_map.isEnabled()
    bridge.status.set(SimpleNamespace(**{**vars(status), "bags": ["mapping_20261017_184211", "lab_run"]}))
    panel.refresh()
    assert [panel.mapping.bag_box.itemText(i) for i in range(2)] == ["Oct 17  18:42:11", "lab_run"]
    bridge.status.set(SimpleNamespace(**{**vars(status), "bags": ["mapping_2", "mapping_1"]}))
    panel.refresh()
    panel.mapping.make_map.click()
    assert bridge.sent[-1] == ("MAKE_MAP", {"bag": "mapping_2", "map": ""})
    bridge.status.set(SimpleNamespace(**{**vars(status), "state": 7, "bags": ["mapping_2", "mapping_1"]}))
    panel.refresh()
    assert panel.mapping.make_map.text() == "Making…" and not panel.mapping.make_map.isEnabled() and panel.session.stop.isEnabled()
    bridge.status.set(SimpleNamespace(**{**vars(status), "mode": "simulation"}))
    panel.refresh()
    assert not panel.mapping.isVisible()


def test_recording_and_map_name_dialogs(app, monkeypatch):
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    replies = iter([("  lab_drive_2  ", True), ("parking_north", True),
                    ("tracking_run", True), ("cancelled", False)])
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *args, **kwargs: next(replies))
    panel.mapping.record_sensors.setEnabled(True)
    panel.mapping.record_sensors.click()
    assert bridge.sent[-1] == ("RECORD_SENSORS", {"bag": "lab_drive_2"})
    panel.mapping.bag_box.addItem("lab_drive_2", "lab_drive_2")
    panel.mapping.make_map.setEnabled(True)
    panel.mapping.make_map.click()
    assert bridge.sent[-1] == ("MAKE_MAP", {"bag": "lab_drive_2", "map": "parking_north"})
    panel.profiles.record.setEnabled(True)
    panel.profiles.record.click()
    assert bridge.sent[-1] == ("RECORD", {"bag": "tracking_run"})
    count = len(bridge.sent)
    panel.profiles.record.click()
    assert len(bridge.sent) == count and not panel.profiles.record.isChecked()
    # Stopping an active recording never asks for a name.
    panel.was_recording = True
    panel.profiles.record.click()
    assert bridge.sent[-1] == ("STOP_RECORDING", {})
    panel.state = 6
    panel.mapping.record_sensors.click()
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
    from agilex_app import profile_bar as profile_module

    bridge = FakeBridge()
    panel = panel_module.Panel(bridge, MapView(bridge))
    panel.profiles.has_terminator = True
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
    monkeypatch.setattr(profile_module.subprocess, "Popen", lambda command, **kwargs: started.append(command))
    monkeypatch.setenv("AGILEX_STACK_ROOT", "/stack")
    assert panel.profiles.terminals.isEnabled() and panel.session.state_chip.text() == "Observing"
    panel.profiles.terminals.click()
    assert started == [["/stack/scripts/watch_logs.sh", "/stack/log/gui_1", "planning", "control"]]
    bridge.status.set(SimpleNamespace(**{**vars(status), "log_dir": ""}))
    panel.refresh()
    assert not panel.profiles.terminals.isEnabled()


@pytest.mark.parametrize("vehicle,planner,controller", [
    ("agilex_hunter_2", "truck_hybrid_astar", "truck_mpc"),
    ("diff_drive_robot", "differential_planner", "differential_controller"),
])
@pytest.mark.parametrize("mode", ["robot", "simulation"])
def test_app_max_speed_is_editable_before_and_during_both_vehicle_sessions(app, vehicle, planner, controller, mode):
    from agilex_app.panel import Panel
    from agilex_msgs.msg import SessionStatus
    bridge = FakeBridge()
    view = MapView(bridge)
    panel = Panel(bridge, view)
    panel.show()
    status = SessionStatus(mode=mode, operation="autonomy", state=SessionStatus.IDLE,
        vehicle_profile=str(ROOT / f"config/vehicles/{vehicle}.json"), max_speed_mps=.8,
        map="lab", planner=planner, controller=controller, maps=["lab"],
        planners=[planner], planner_labels=["Planner"], controllers=[controller], controller_labels=["Controller"])
    try:
        for state in (SessionStatus.IDLE, SessionStatus.OBSERVING, SessionStatus.ENGAGED):
            status.state = state
            bridge.status.set(status)
            panel.refresh()
            assert panel.session.max_speed_row.isVisible() and panel.session.max_speed.isEnabled()
            assert panel.session.max_speed.value() == .8
            panel.session.max_speed.setValue(.35)
            panel.session.max_speed.editingFinished.emit()
            assert bridge.sent[-1] == ("SET_MAX_SPEED", {"max_speed_mps": .35})
            assert panel.session._setup_fields()["max_speed_mps"] == .35
        status.state = SessionStatus.STARTING
        bridge.status.set(status)
        panel.refresh()
        assert not panel.session.max_speed.isEnabled()
        status.operation = "manual"
        panel.refresh()
        assert not panel.session.max_speed_row.isVisible()
    finally:
        panel.close()
        view.close()


def test_app_sim_steering_delay_is_editable_before_and_during_simulation(app):
    from agilex_app.panel import Panel
    from agilex_msgs.msg import SessionStatus

    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    panel.show()
    status = SessionStatus(mode='simulation', state=SessionStatus.IDLE,
        map='lab', planner='v5_planner', controller='truck_trailer_mpc', trailer=True,
        maps=['lab'], planners=['v5_planner'], planner_labels=['Trailer parking'],
        controllers=['truck_trailer_mpc'], controller_labels=['Truck-trailer MPC'], steer_delay_s=0.12)
    bridge.status.set(status)
    panel.refresh()
    assert panel.session.sim_delay_row.isVisible() and panel.session.sim_delay.isEnabled()
    assert panel.session.sim_delay.value() == 0.12
    panel.session.sim_delay.setValue(0.2)
    panel.session.sim_delay.editingFinished.emit()
    assert bridge.sent[-1] == ('SET_SIM_STEERING_DELAY', {'steer_delay_s': 0.2})
    assert panel.session._setup_fields()['steer_delay_s'] == 0.2
    status.state = SessionStatus.ENGAGED
    status.steer_delay_s = 0.2
    bridge.status.set(status)
    panel.refresh()
    assert not panel.session.setup.isEnabled() and panel.session.sim_delay.isEnabled()
    panel.session.sim_delay.setValue(0.3)
    panel.session.sim_delay.editingFinished.emit()
    assert bridge.sent[-1] == ('SET_SIM_STEERING_DELAY', {'steer_delay_s': 0.3})
    status.mode = 'robot'
    panel.refresh()
    assert not panel.session.sim_delay_row.isVisible()
    panel.close()


def test_simulation_hides_robot_controls_and_sends_autonomy_after_manual(app):
    from agilex_app.panel import Panel
    from agilex_msgs.msg import SessionStatus
    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    panel.show()
    status = SessionStatus(mode="robot", operation="manual", operations=["manual", "autonomy", "mapping"],
        vehicle_profile=str(ROOT / "config/vehicles/diff_drive_robot.json"), controller="differential_controller")
    bridge.status.set(status)
    panel.refresh()
    assert panel.session.operation_row.isVisible() and panel.hardware_note.isVisible()
    assert panel.mapping.isVisible() and panel.view_controls.layer_buttons["LiDAR"].isVisible()
    # The click still sees the old operation list until the supervisor replies.
    panel.session.simulation.click()
    assert bridge.sent[-1][1]["mode"] == "simulation"
    assert bridge.sent[-1][1]["operation"] == "autonomy"
    status.mode, status.operation, status.operations = "simulation", "autonomy", ["autonomy"]
    status.planner, status.controller = "v5_planner", "truck_trailer_mpc"
    status.vehicle_profile = str(ROOT / "config/vehicles/agilex_hunter_2.json")
    bridge.status.set(status)
    bridge.control_mode.set(1)
    panel.refresh()
    assert not panel.session.operation_row.isVisible() and not panel.hardware_note.isVisible()
    assert not panel.mapping.isVisible() and not panel.view_controls.layer_buttons["LiDAR"].isVisible()
    assert not panel.vehicle.mode.isVisible() and not panel.vehicle.collision_sources["lidar"].isVisible()
    assert panel.vehicle.collision_sources["map"].isVisible()
    assert panel.session.sim_delay_row.isVisible() and panel.goal.isVisible()
    status.mode = "robot"
    bridge.status.set(status)
    panel.refresh()
    assert panel.session.operation_row.isVisible() and panel.vehicle.collision_sources["lidar"].isVisible()
    assert not panel.session.sim_delay_row.isVisible()
    status.planner = "truck_hybrid_astar"
    panel.refresh()
    assert not any(row.isVisible() for row in panel.vehicle.collision_sources.values())
    panel.close()


def test_vehicle_selector_sends_profile_and_keeps_active_session_configuration(app, tmp_path, monkeypatch):
    from agilex_app.panel import Panel
    from agilex_app.panel_state import IDLE, ENGAGED
    from agilex_bringup.vehicle_profiles import save_profile, new_profile
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    path = save_profile(new_profile())
    bridge = FakeBridge()
    view = MapView(bridge)
    panel = Panel(bridge, view)
    panel.connected, panel.state = True, IDLE
    panel.profiles._select_profile(panel.profiles.vehicle_selector.findData(path))
    command, fields = bridge.sent[-1]
    assert command == 'CONFIGURE'
    assert fields['vehicle_profile'] == path and not fields['trailer']
    assert fields['planner'] == ''  # supervisor resolves the selected profile's compatible planner
    assert fields['mode'] == 'simulation'  # selecting a profile preserves the user's mode
    assert panel.profiles._vehicle_path == ''  # selection waits for the manager's status
    panel.state = ENGAGED
    panel.profiles._select_profile(panel.profiles.vehicle_selector.findData(path))
    assert len(bridge.sent) == 1
    assert not bridge.reply[0] and 'Stop' in bridge.reply[1]


def test_profile_restart_notice_keeps_active_profile_and_clears_after_restart(app, tmp_path, monkeypatch):
    from agilex_app.panel import Panel
    from agilex_bringup.vehicle_profiles import load_profile, new_profile, save_profile
    from agilex_msgs.msg import SessionStatus

    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    path = save_profile(new_profile())
    log = tmp_path / "active"
    log.mkdir()
    snapshot = log / "vehicle_profile.json"
    snapshot.write_text(Path(path).read_text())
    status = SessionStatus(state=2, mode="simulation", operation="autonomy", vehicle_profile=path,
        controller="truck_mpc", planner="truck_hybrid_astar", ready=True, log_dir=str(log))
    bridge = FakeBridge()
    bridge.status.set(status)
    panel = Panel(bridge, MapView(bridge))
    panel.show()
    panel.refresh()
    assert not panel.profiles.restart_hint.isVisible()
    profile = load_profile(path)
    profile["kinematics"] = "four_wheel_steering"
    save_profile(profile, path)
    status.profile_changed = True
    status.profile_change_message = "Profile updated · Stop and Start to apply"
    panel.profiles._profile_refresh_at = 0.
    panel.refresh()
    assert panel.profiles.restart_hint.isVisible()
    assert "Stop and Start" in panel.profiles.restart_hint.text()
    assert "Ackermann" in panel.profiles.profile_hint.text()
    assert panel.session.primary.text() == "Engage" and panel.session.primary.isEnabled()
    assert not bridge.sent
    status.profile_changed = False
    status.profile_change_message = ""
    panel.refresh()
    assert not panel.profiles.restart_hint.isVisible()
    panel.close()


def test_manual_session_displays_built_vehicle_without_world_pose_or_map(app):
    from agilex_msgs.msg import SessionStatus
    from agilex_app.window import Window
    from agilex_bringup.vehicle_profiles import load_profile, robot_description

    bridge = FakeBridge()
    path = ROOT / "config/vehicles/diff_drive_robot.json"
    urdf = robot_description(load_profile(path), static=True)
    bridge.descriptions["vehicle"] = urdf
    transforms = kinematics(urdf)
    requested = []

    def transform(target, source):
        requested.append(target)
        return transforms.get(source) if target == "base_link" else None

    bridge.transform = transform
    bridge.status.set(SessionStatus(state=2, mode="robot", operation="manual", operations=["manual"],
                                   vehicle_profile=str(path), map="no_map_needed", ready=True,
                                   sensors=["Base", "Gamepad"], sensor_states=[2, 2]))
    bridge.base_diagnostic = Latest()
    diagnostic = "USB connected; ESP32 feedback current. Firmware reports motor_ok=false, position_ok=false."
    bridge.base_diagnostic.set(diagnostic)
    window = Window(bridge)
    window.show()
    window._refresh_panel()
    # A previously selected world map must not pan the base-frame vehicle out of view.
    window.view._ways = [(np.array([[100., 100.], [101., 101.]]), "line")]
    window._refresh_map()
    app.processEvents()
    assert window.view.frame == "base_link"
    assert np.linalg.norm(window.view.center) < 1.
    assert "vehicle" in window.view._models
    assert not window.panel.goal.isVisible()
    assert not window.panel.vehicle.steering_row.isVisible()
    assert window.panel.session.primary.text() == "Manual ready"
    assert window.panel.vehicle.base_diagnostic_row.isVisible()
    assert window.panel.vehicle.base_diagnostic.text() == diagnostic
    bridge.base_diagnostic.at = 0.
    window._refresh_panel()
    assert window.panel.vehicle.base_diagnostic.text() == "—"
    requested.clear()
    window.view.grab()
    assert requested and set(requested) == {"base_link"}
    window.close()


def test_slam_mapping_shows_save_and_disables_goals(app, monkeypatch):
    from agilex_msgs.msg import SessionStatus
    from agilex_app.window import Window
    bridge = FakeBridge()
    path = ROOT / 'config/vehicles/diff_drive_robot.json'
    status = SessionStatus(state=1, mode='robot', operation='mapping', operations=['manual', 'autonomy', 'mapping'],
                           vehicle_profile=str(path), map='old_map', controller='differential_controller', ready=True)
    bridge.status.set(status)
    window = Window(bridge)
    window.show()
    window.view._display_mask = object()
    window.view._ways = [(np.array([[100., 100.], [101., 101.]]), 'line')]
    window._refresh_panel()
    assert window.view._display_mask is None and not window.view._ways
    status.state = 2
    window._refresh_panel()
    window._refresh_map()
    app.processEvents()
    assert window.view.frame == 'map'
    assert not window.panel.goal.isVisible()
    assert not window.panel.goal.goal_tool.isEnabled()
    assert not window.panel.session.primary.isEnabled()
    assert window.panel.mapping.save_slam.isVisible() and window.panel.mapping.save_slam.isEnabled()
    monkeypatch.setattr(window.panel, '_new_name', lambda *_: 'new_room')
    window.panel.mapping.save_slam.click()
    assert bridge.sent[-1] == ('SAVE_SLAM_MAP', {'map': 'new_room'})
    window.close()


def test_modulo_text_and_status_colors_meet_contrast_requirements(app):
    from agilex_app import theme

    def luminance(name):
        channels = [value / 255 for value in theme.rgb(name)]
        linear = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4
                  for value in channels]
        return sum(weight * value for weight, value in zip((.2126, .7152, .0722), linear))

    def contrast(foreground, background):
        low, high = sorted((luminance(foreground), luminance(background)))
        return (high + .05) / (low + .05)

    for background in (theme.WINDOW, theme.SURFACE, theme.INPUT):
        for foreground in (theme.TEXT, theme.MUTED, theme.LINK, theme.SIM, theme.GOOD, theme.WARN, theme.BAD):
            assert contrast(foreground, background) >= 4.5
    assert contrast(theme.ON_ACCENT, theme.ACCENT) >= 4.5
    assert contrast(theme.ON_ACCENT, theme.TOKENS["color-accent-hover"]) >= 4.5
    assert contrast(theme.TOKENS["color-on-brand-panel"], theme.TOKENS["color-brand-panel"]) >= 4.5
    # Check the text over the composited chip backgrounds as well as plain surfaces.
    for foreground, tint, opacity in ((theme.TEXT, theme.ACCENT, 71 / 255),
                                      (theme.SIM, theme.ACCENT, 71 / 255),
                                      *((role, role, 28 / 255) for role in (theme.GOOD, theme.WARN, theme.BAD))):
        for background in (theme.WINDOW, theme.SURFACE, theme.INPUT):
            composite = [round(a * opacity + b * (1 - opacity))
                         for a, b in zip(theme.rgb(tint), theme.rgb(background))]
            color = qt.QtGui.QColor(*composite).name()
            assert contrast(foreground, color) >= 4.5
    for size in (16, 32, 48, 256, 512):
        assert not theme.icon().pixmap(size, size).isNull()


@pytest.mark.parametrize("mode", ["simulation", "robot"])
@pytest.mark.parametrize("role,alpha", [("vehicle", 1.0), ("goal", .35)])
def test_vehicle_and_goal_keep_original_model_material_colors(app, mode, role, alpha):
    bridge = FakeBridge()
    bridge.status.set(SimpleNamespace(mode=mode))
    bridge.transform = lambda *args: np.eye(4)
    view = MapView(bridge)
    # A material unlike the brand palette makes accidental recoloring observable.
    source = (.15, .65, .25, .8)
    urdf = '<robot name="test"><link name="body"><visual><geometry><box size="2 2 1"/>' \
           '</geometry><material><color rgba="' + ' '.join(map(str, source)) + '"/>' \
           '</material></visual></link></robot>'
    view._models[role] = (urdf, VehicleModel(urdf))
    image = qt.QtGui.QImage(120, 120, qt.QtGui.QImage.Format_ARGB32)
    image.fill(QtCore.Qt.transparent)
    painter = qt.QtGui.QPainter(image)
    painter.translate(60, 60)
    painter.scale(40, 40)
    try:
        assert view._model(painter, role, "goal/" if role == "goal" else "", alpha)
    finally:
        painter.end()
    actual = image.pixelColor(60, 60).getRgbF()
    assert actual[:3] == pytest.approx(source[:3], abs=.01)
    assert actual[3] == pytest.approx(source[3] * alpha, abs=.01)
    view.close()
