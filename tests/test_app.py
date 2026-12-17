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
from agilex_app.map_view import MapView, lanelet_ways, raster, display_points, load_display_mask  # noqa: E402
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
    ignore_current_obstacle = RosBridge.ignore_current_obstacle
    _collision_override_status = RosBridge._collision_override_status

    def __init__(self):
        self.status, self.odometry, self.steering, self.hitch = Latest(), Latest(), Latest(), Latest()
        self.control_mode, self.command, self.lidar = Latest(), Latest(), Latest()
        self.paths = {name: Latest() for name in ("planned", "trailer", "prediction")}
        self.planner_status, self.markers, self.descriptions = {}, {}, {"vehicle": None, "goal": None}
        self.map_cloud, self.map_version, self.goal_sent, self.reply = None, 0, False, None
        self.sent, self.poses = [], []
        self.obstacles, self.collision_stop = Latest(), {"map": True, "lidar": True}
        self.collision_override = Latest()
        self.published = []                    # (topic source, Bool data)
        self.Bool = lambda data: data
        self._collision_pubs = {source: SimpleNamespace(publish=lambda data, source=source:
                                                        self.published.append((source, data)))
                                for source in self.collision_stop}
        self._override_pub = SimpleNamespace(publish=lambda data: self.published.append(("override", data)))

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
    panel.clear_map.click()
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
    assert deck[:, 0].min() == pytest.approx(-0.28 - 2.82 - 0.46) and deck[:, 0].max() == pytest.approx(-0.28 + 0.395)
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


def test_named_obstacles_follow_selected_map_and_map_layer(tmp_path, app, monkeypatch):
    (tmp_path / "lanelet2_map.osm").write_text("""
        <osm>
          <node id="1"><tag k="local_x" v="0"/><tag k="local_y" v="0"/></node>
          <node id="2"><tag k="local_x" v="1"/><tag k="local_y" v="0"/></node>
          <node id="3"><tag k="local_x" v="0"/><tag k="local_y" v="1"/></node>
          <way id="4"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="1"/>
            <tag k="type" v="obstacle"/><tag k="name" v="Left bin"/></way>
          <way id="5"><nd ref="2"/><nd ref="3"/><tag k="name" v="Line"/></way>
        </osm>""")
    view = MapView(FakeBridge())
    view.refresh(str(tmp_path))
    drawn = []
    monkeypatch.setattr(view, "_obstacle_label",
                        lambda painter, outline, name, bottom, diameter: drawn.append((name, diameter)))
    view.grab()
    assert drawn == [("Left bin", None)]
    drawn.clear()
    view.layers["Map"] = False
    view.grab()
    assert not drawn
    view.layers["Map"] = True
    view.refresh(str(tmp_path / "other"))
    view.grab()
    assert not drawn
    view.close()


@pytest.mark.parametrize("diameter, expected", [("0.66", .66), ("bad", None), ("1.50", None)])
def test_round_obstacle_display_keeps_planner_polygon(tmp_path, app, diameter, expected):
    (tmp_path / "lanelet2_map.osm").write_text(f"""
        <osm>
          <node id="1"><tag k="local_x" v="-0.57"/><tag k="local_y" v="0"/></node>
          <node id="2"><tag k="local_x" v="0"/><tag k="local_y" v="0.57"/></node>
          <node id="3"><tag k="local_x" v="0.57"/><tag k="local_y" v="0"/></node>
          <node id="4"><tag k="local_x" v="0"/><tag k="local_y" v="-0.57"/></node>
          <way id="5"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
            <tag k="type" v="obstacle"/><tag k="name" v="Bin"/>
            <tag k="physical_diameter_m" v="{diameter}"/></way>
        </osm>""")
    view = MapView(FakeBridge())
    view.refresh(str(tmp_path))
    (outline, name, size), = view._obstacle_labels
    assert name == "Bin" and size == expected
    assert view._ways[0][0] is outline
    assert np.ptp(outline, axis=0) == pytest.approx([1.14, 1.14])
    assert not view.grab().isNull()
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


def test_sidebar_fits_viewport_with_exact_pose_and_larger_fonts(app):
    from agilex_app import theme
    from agilex_app.panel import Panel
    from agilex_msgs.msg import SessionStatus

    bridge = FakeBridge()
    status = SessionStatus(mode="robot", trailer=True, planner="cpp_v5_planner",
                           maps=["lab_T_map_dec_15_tests"], sensors=["LiDAR", "IMU", "CAN"],
                           sensor_states=[0, 0, 0], feedback=["Pose", "Steering", "Hitch angle"],
                           feedback_fresh=[False, False, False])
    bridge.status.set(status)
    view = MapView(bridge)
    panel = Panel(bridge, view)
    splitter = QtWidgets.QSplitter()
    splitter.setStyleSheet(theme.STYLESHEET)
    splitter.addWidget(panel)
    splitter.addWidget(view)
    splitter.setStretchFactor(1, 1)
    splitter.resize(1200, 720)
    splitter.show()
    try:
        for mode, size, exact in (("robot", 11, False), ("robot", 15, True), ("simulation", 11, True)):
            status.mode = mode
            bridge.status.set(status)
            panel.setFont(qt.QtGui.QFont("Sans", size))
            panel.exact_toggle.setChecked(exact)
            panel.refresh()
            splitter.setSizes([330, 870])
            for _ in range(5):
                app.processEvents()
            assert panel.verticalScrollBar().maximum() > 0
            assert panel.horizontalScrollBar().maximum() == 0
            assert panel.widget().width() == panel.viewport().width()
            assert panel.widget().x() == 0
            assert panel.widget().minimumSizeHint().width() <= panel.viewport().width()
    finally:
        panel.close()
        splitter.close()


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


@pytest.mark.parametrize('mode', ['simulation', 'robot'])
def test_cpp_v5_is_selectable_in_the_trailer_planner_dropdown(app, mode):
    from agilex_app.panel import Panel
    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    panel.show()
    bridge.status.set(SimpleNamespace(
        state=0, ready=False, message='Ready to start.', mode=mode, trailer=True,
        map='lab', planner='v5_planner', controller='truck_trailer_mpc', can_interface='can0',
        imu_port='/dev/ttyUSB0', maps=['lab'], planners=['v5_planner', 'cpp_v5_planner', 'planner'],
        planner_labels=['Trailer parking (V5)', 'Trailer parking (C++ V5)', 'Hold still'],
        controllers=['truck_trailer_mpc'], controller_labels=['Truck-trailer MPC'],
        feedback=['Pose', 'Steering', 'Hitch'], feedback_fresh=[False, False, False],
        recording=False, log_dir='', sensors=[], sensor_states=[], bags=[]))
    panel.refresh()
    index = panel.planner_box.findData('cpp_v5_planner')
    assert index >= 0
    assert panel.planner_box.itemText(index) == 'Trailer parking (C++ V5)'
    panel.planner_box.setCurrentIndex(index)
    panel.planner_box.activated.emit(index)
    assert panel.planner_box.currentData() == 'cpp_v5_planner'
    assert bridge.sent[-1][0] == 'CONFIGURE'
    assert bridge.sent[-1][1]['planner'] == 'cpp_v5_planner'
    panel.close()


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


def test_unsupported_planner_does_not_show_collision_stops_as_active(app):
    from agilex_app.panel import Panel
    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    panel.connected = True
    panel._show_collision_stops(SimpleNamespace(planner="truck_hybrid_astar"))
    assert all(not switch.isEnabled() and not switch.isChecked()
               for switch in panel.collision_switches.values())
    for switch in panel.collision_switches.values():
        switch.click()
    assert not bridge.published
    assert "not implemented" in panel.collision_notice.text()
    for planner in ("v5_planner", "cpp_v5_planner"):
        panel._show_collision_stops(SimpleNamespace(planner=planner))
        assert all(switch.isEnabled() and switch.isChecked() for switch in panel.collision_switches.values())
    assert bridge.collision_stop == {"map": True, "lidar": True}
    panel.close()


def test_local_obstacle_override_uses_live_planner_feedback(app):
    import json
    from agilex_app.panel import Panel
    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    panel.connected = True
    status = SimpleNamespace(planner="cpp_v5_planner")
    # Recovery must be beside the stop message, above every lower sidebar card.
    assert panel.ignore_obstacle.parentWidget() is panel.message.parentWidget()
    assert panel.override_notice.parentWidget() is panel.message.parentWidget()
    panel._show_collision_stops(status)
    assert not panel.ignore_obstacle.isEnabled()
    bridge.collision_override.set(dict(available=False, active=False, source="map", seconds=0,
                                      metres=0, blocked_reason="pedestrian_hold"))
    panel._show_collision_stops(status)
    assert not panel.ignore_obstacle.isEnabled()
    assert "cannot release a pedestrian stop" in panel.override_notice.text()
    data = dict(available=True, active=False, source="lidar", seconds=0, metres=0)
    bridge._collision_override_status(SimpleNamespace(data=json.dumps(data)))
    panel._show_collision_stops(status)
    assert panel.ignore_obstacle.isEnabled()
    panel.ignore_obstacle.click()
    assert bridge.published == [("override", True)]
    assert bridge.collision_stop == {"map": True, "lidar": True}
    data.update(available=False, active=True, seconds=25, metres=.8)
    bridge._collision_override_status(SimpleNamespace(data=json.dumps(data)))
    panel._show_collision_stops(status)
    assert not panel.ignore_obstacle.isEnabled()
    assert not panel.restore_collision.isHidden()
    assert "25 s / 0.80 m" in panel.override_notice.text()
    panel.restore_collision.click()
    assert bridge.published[-1] == ("override", False)
    bridge.collision_override.at -= 1
    panel._show_collision_stops(status)
    assert not panel.ignore_obstacle.isEnabled() and panel.restore_collision.isHidden()
    bridge.collision_override.set(data | dict(active=False, available=True))
    panel._show_collision_stops(SimpleNamespace(planner="v5_planner"))
    assert not panel.ignore_obstacle.isEnabled()
    before = bridge.collision_override.value
    for raw in ('null', '[]', '{"active":"yes"}', '{"active":false,"available":true,"source":"map","seconds":NaN,"metres":1}'):
        bridge._collision_override_status(SimpleNamespace(data=raw))
        assert bridge.collision_override.value == before
    panel.close()


def test_lab_presence_card_works_without_a_robot_and_sends_no_commands(app):
    from agilex_app.human_presence import Presence
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    panel._presence_settings = SimpleNamespace(setValue=lambda *args: None)
    latest = [Presence()]
    closed = []
    panel.presence_client = SimpleNamespace(
        connected=False, status=lambda: latest[0], close=lambda: closed.append(True))
    panel.show()
    panel.refresh()
    assert panel.presence_status.text() == "Data unavailable"
    for value, label in [(True, "Person detected"), (False, "No person detected")]:
        latest[0] = Presence(value, float("inf"), "roi", "Node 3 · configured crossing")
        panel.refresh()
        assert panel.presence_status.text() == label
    latest[0] = Presence(False, 0., "roi", "old empty batch")
    panel.refresh()
    assert panel.presence_status.text() == "Data unavailable"
    assert not bridge.sent and not bridge.poses and not bridge.published
    panel.close()
    assert closed == [True]


def test_lab_presence_connect_disconnect_and_bad_address(app):
    from agilex_app.human_presence import Presence, endpoint_url
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    saved = []
    panel._presence_settings = SimpleNamespace(setValue=lambda *args: saved.append(args))
    # A malformed URL must stay offline without starting a request thread.
    panel.lab_address.setText("file:///tmp/status")
    panel.presence_connect.click()
    assert not panel.presence_client.connected
    assert panel._presence_error and not saved
    client = SimpleNamespace(connected=False, status=lambda: Presence())

    def connect(address):
        endpoint = endpoint_url(address)
        client.connected = True
        return endpoint

    client.connect = connect
    client.close = lambda: setattr(client, "connected", False)
    panel.presence_client = client
    panel.lab_address.setText("192.168.50.84")
    panel.presence_connect.click()
    assert panel.presence_connect.text() == "Disconnect" and panel.lab_address.isEnabled()
    assert saved[-1] == ("lab_presence_url", "http://192.168.50.84:8765/human-presence")
    panel.lab_address.setText("192.168.50.85")
    assert panel.presence_connect.text() == "Reconnect"
    panel.presence_connect.click()
    assert client.connected and panel.presence_connect.text() == "Disconnect"
    assert saved[-1] == ("lab_presence_url", "http://192.168.50.85:8765/human-presence")
    panel.presence_connect.click()
    assert panel.presence_connect.text() == "Connect" and panel.lab_address.isEnabled()
    assert panel.presence_status.text() == "Data unavailable"
    panel.close()


def test_people_are_drawn_only_with_fresh_matching_map_registration(app, tmp_path, monkeypatch):
    from agilex_app.human_presence import Presence
    from agilex_app.pedestrian_alignment import Alignment
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    view = MapView(bridge)
    view.resize(800, 600)
    view.refresh("lab")
    status = Presence(True, float("inf"), "full_scene", "Node 3", "ground_aligned_3", ((1., 2.),))
    view.presence = status
    assert not len(view.pedestrian_points())
    alignment = Alignment("lab", "ground_aligned_3", 10., -3., math.pi / 2, 0., 0.)
    path = tmp_path / "alignment.json"
    import json
    path.write_text(json.dumps(alignment.as_dict()))
    panel = Panel(bridge, view)
    panel._presence_settings = SimpleNamespace(setValue=lambda *args: None)
    panel.presence_client = SimpleNamespace(status=lambda: status, close=lambda: None)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a: (str(path), "JSON"))
    panel.load_presence_alignment.click()
    assert "loaded" in panel.presence_alignment.text()
    np.testing.assert_allclose(view.pedestrian_points(), [[8., -2.]])
    view.center = np.array([8., -2.])
    image_with_person = view.grab().toImage()
    view.set_layer("People", False)
    assert image_with_person != view.grab().toImage()  # silhouette and tag were painted
    assert not len(view.pedestrian_points())
    view.set_layer("People", True)
    assert not len(view.pedestrian_points(float("inf")))  # timeout hides the old marker
    view.frame = "base_link"
    assert not len(view.pedestrian_points())
    view.frame = "map"
    view.refresh("other_map")
    assert not len(view.pedestrian_points())
    view.refresh("lab")
    view.presence = Presence(True, float("inf"), "full_scene", "Node 3", "mec_1", ((1., 2.),))
    assert not len(view.pedestrian_points())
    view.presence = Presence(False, float("inf"), "full_scene", "Node 3", "ground_aligned_3", ())
    assert not len(view.pedestrian_points())
    panel.close()


def test_alignment_is_restored_per_map_and_missing_files_are_reported(app, tmp_path, monkeypatch):
    import json
    from agilex_app.human_presence import Presence
    from agilex_app.pedestrian_alignment import Alignment
    from agilex_app.panel import Panel
    saved = {}
    settings = SimpleNamespace(value=lambda key, default="": saved.get(key, default),
                               setValue=lambda key, value: saved.__setitem__(key, value))
    bridge = FakeBridge()
    view = MapView(bridge)
    view.refresh("lab")
    path = tmp_path / "alignment.json"
    path.write_text(json.dumps(Alignment("lab", "ground_aligned_3", 10., -3., math.pi/2, 0., 0.).as_dict()))
    panel = Panel(bridge, view)
    panel._presence_settings = settings
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a: (str(path), "JSON"))
    panel.load_presence_alignment.click()
    assert saved[panel._presence_alignment_key("lab")] == str(path)
    panel.close()
    # A new window must restore the correct file even after another map was used.
    view = MapView(bridge)
    view.refresh("lab")
    panel = Panel(bridge, view)
    panel._presence_settings = settings
    status = Presence(True, float("inf"), "full_scene", "Node 3", "ground_aligned_3", ((1., 2.),))
    panel.presence_client = SimpleNamespace(status=lambda: status, close=lambda: None)
    panel._show_presence()
    np.testing.assert_allclose(view.pedestrian_points(), [[8., -2.]])
    view.refresh("different_map")
    panel._show_presence()
    assert view.pedestrian_alignment is None and not len(view.pedestrian_points())
    view.refresh("lab")
    panel._show_presence()
    np.testing.assert_allclose(view.pedestrian_points(), [[8., -2.]])
    path.unlink()
    view.refresh("different_map")
    panel._show_presence()
    view.refresh("lab")
    panel._show_presence()
    assert view.pedestrian_alignment is None
    assert "Saved alignment unavailable" in panel.presence_alignment.text()
    assert not bridge.sent and not bridge.published
    panel.close()


def test_alignment_for_a_different_map_cannot_be_loaded(app, tmp_path, monkeypatch):
    import json
    from agilex_app.pedestrian_alignment import Alignment
    from agilex_app.panel import Panel
    bridge = FakeBridge()
    view = MapView(bridge)
    view.refresh("new_map")
    panel = Panel(bridge, view)
    saved, warnings = [], []
    panel._presence_settings = SimpleNamespace(setValue=lambda *args: saved.append(args))
    path = tmp_path / "wrong_map.json"
    path.write_text(json.dumps(Alignment("old_map", "ground_aligned_3", 1., 2., 0., 0., 0.).as_dict()))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a: (str(path), "JSON"))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: warnings.append(a[-1]))
    panel.load_presence_alignment.click()
    assert view.pedestrian_alignment is None and not saved
    assert len(warnings) == 1 and "old_map" in warnings[0] and "new_map" in warnings[0]
    panel.close()


def test_hitch_card_records_previews_zeros_and_rejects_stale_or_engaged_data(app, monkeypatch):
    from agilex_app.panel import Panel, IDLE, RECORDING, ENGAGED
    bridge = FakeBridge()
    bridge.hitch_calibration, bridge.hitch_points = Latest(), Latest()
    calls = []
    bridge.calibrate_hitch = lambda settings=None: calls.append(settings)
    view = MapView(bridge)
    panel = Panel(bridge, view)
    panel.show()
    panel.connected, panel.state = True, IDLE
    status = SimpleNamespace(mode='robot', trailer=True)
    panel._show_hitch_calibration(status)
    assert panel.hitch_calibration_card.isVisible()
    assert panel.hitch_zero.text() == 'Set 0° (straight)'
    sidebar = panel.widget().layout()
    assert sidebar.indexOf(panel.hitch_calibration_card) == sidebar.count() - 3
    assert not panel.hitch_zero.isEnabled()
    monkeypatch.setattr(QtWidgets.QInputDialog, 'getText', lambda *a, **kw: ('hitch_test', True))
    panel.hitch_start.click()
    assert bridge.sent[-1] == ('RECORD_SENSORS', {'bag': 'hitch_test'})
    assert panel.hitch_preview.isChecked()
    panel.state = RECORDING
    data = dict(ready=True, stationary=True, points=150, angle_deg=0.2, raw_deg=2., std_deg=0.1,
                roi_x_min=-1.2, roi_x_max=-0.35, roi_y_half=0.65, roi_z_min=-0.1, roi_z_max=0.7,
                hitch_angle_sign=-1.)
    bridge.hitch_calibration.set(data)
    panel._show_hitch_calibration(status)
    assert view.hitch_calibration and panel.hitch_zero.isEnabled()
    assert 'ready to zero' in panel.hitch_readout.text()
    panel.hitch_zero.click()
    assert calls == [None]
    panel.hitch_apply.click()
    assert calls[-1]['hitch_angle_sign'] == -1.
    assert calls[-1]['roi_x_min'] == -1.2
    for extra, reason in ((dict(filtered_deg=None), 'Estimate rejected'),
                          (dict(filtered_deg=2., std_deg=3.), 'Angle unstable'),
                          (dict(filtered_deg=2., samples=6), '6/25')):
        bridge.hitch_calibration.set(dict(data, ready=False, **extra))
        panel._show_hitch_calibration(status)
        assert panel.hitch_zero.isVisible() and not panel.hitch_zero.isEnabled()
        assert reason in panel.hitch_readout.text() and reason in panel.hitch_zero.toolTip()
    panel.state = IDLE
    panel._show_hitch_calibration(status)
    assert panel.hitch_zero.isVisible() and not panel.hitch_zero.isEnabled()
    assert 'recording alone does not save zero' in panel.hitch_readout.text()
    panel.state = RECORDING
    bridge.hitch_calibration.at = -math.inf
    panel._show_hitch_calibration(status)
    assert not panel.hitch_zero.isEnabled()
    bridge.hitch_calibration.set(data)
    panel.state = ENGAGED
    panel._show_hitch_calibration(status)
    assert not panel.hitch_zero.isEnabled() and not panel.hitch_apply.isEnabled()
    assert not view.hitch_calibration
    status.trailer = False
    panel._show_hitch_calibration(status)
    assert not panel.hitch_calibration_card.isVisible()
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


def test_robot_engage_with_protection_off_requires_only_ready_feedback(app):
    from agilex_app.panel import Panel
    from agilex_msgs.msg import SessionStatus

    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    status = SessionStatus(mode='robot', state=SessionStatus.OBSERVING,
        map='lab', planner='v5_planner', controller='truck_trailer_mpc', trailer=True,
        maps=['lab'], planners=['v5_planner'], planner_labels=['Trailer parking'],
        controllers=['truck_trailer_mpc'], controller_labels=['Truck-trailer MPC'])
    panel.connected, panel.state = True, status.state
    panel._show_session(status)
    assert panel.primary.text() == 'Engage' and not panel.primary.isEnabled()
    status.ready = True
    panel._show_session(status)
    assert panel.primary.isEnabled() and not panel.primary.toolTip()
    panel.primary.click()
    assert bridge.sent[-1] == ('ENGAGE', {})
    panel.close()


@pytest.mark.parametrize('result', ['success', 'failed', 'map_changed', 'missing_candidate'])
def test_generate_alignment_runs_in_background_and_preserves_current_until_loaded(app, tmp_path, monkeypatch, result):
    import json
    import shlex
    import time
    from agilex_app.panel import Panel
    from agilex_app.pedestrian_alignment import load_alignment

    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    monkeypatch.delenv('AGILEX_MAPS', raising=False)
    map_name = 'generated/map with spaces'
    map_dir = tmp_path / 'maps' / map_name
    map_dir.mkdir(parents=True)
    data = dict(schema='agilex.pedestrian_alignment.v1', target_frame='map', map_name=map_name,
                source_frame='ground_aligned_3', x=0., y=0., yaw=0., rmse_m=.01, max_error_m=.02)
    current = map_dir / 'pedestrian_alignment.json'
    current.write_text(json.dumps(data))
    original = current.read_bytes()
    data['x'] = 1.5
    script = tmp_path / 'scripts/align_pedestrians.sh'
    script.parent.mkdir()
    body = 'mkdir -p "$4"\nprintf "Matching cloud surfaces…\\n"\n'
    if result == 'failed':
        body += 'echo "Candidate checks failed; no app alignment file written."\nexit 2\n'
    elif result != 'missing_candidate':
        body += f'printf %s {shlex.quote(json.dumps(data))} > "$4/node3_alignment_candidate.json"\n'
    script.write_text(body)
    bridge = FakeBridge()
    view = MapView(bridge)
    view._lanelet_name = map_name
    panel = Panel(bridge, view)
    panel._presence_settings = QtCore.QSettings(str(tmp_path / 'app.ini'), QtCore.QSettings.IniFormat)
    panel._restore_presence_alignment()
    panel.generate_presence_alignment.click()
    process = panel._alignment_process
    assert process is not None and not panel.generate_presence_alignment.isEnabled()
    assert process.arguments()[1:] == ['--map', map_name, '--output', str(panel._alignment_output)]
    panel._generate_presence_alignment()
    assert panel._alignment_process is process  # A second click cannot start another job.
    if result == 'map_changed':
        view._lanelet_name = 'other'
    responsive = []
    QtCore.QTimer.singleShot(0, lambda: responsive.append(True))
    deadline = time.monotonic() + 5
    while panel._alignment_process is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert panel._alignment_process is None and responsive
    assert panel.generate_presence_alignment.isEnabled()
    assert current.read_bytes() == original
    assert view.pedestrian_alignment.x == 0.
    if result == 'success':
        assert not panel.load_generated_alignment.isHidden()
        panel.load_generated_alignment.click()
        assert view.pedestrian_alignment.x == 1.5
        assert load_alignment(current).x == 1.5
    elif result == 'map_changed':
        assert map_name in panel.alignment_generation_status.text()
        warnings = []
        monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *args: warnings.append(args[-1]))
        panel.load_generated_alignment.click()
        assert warnings and current.read_bytes() == original
    else:
        assert panel.load_generated_alignment.isHidden()
        assert ('checks failed' if result == 'failed' else 'could not be read') in panel.alignment_generation_status.text()
    assert not bridge.sent and not bridge.poses
    panel.close()
    view.close()


def test_generate_alignment_without_selected_map_does_not_start_process(app):
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    view = MapView(bridge)
    panel = Panel(bridge, view)
    panel.generate_presence_alignment.click()
    assert panel._alignment_process is None
    assert panel.alignment_generation_status.text() == 'Select a map first.'
    panel.close()
    view.close()


def test_generate_alignment_handles_start_failure_and_map_still_loading(app, tmp_path, monkeypatch):
    import time
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    bridge.status.set(SimpleNamespace(map='new-map'))
    view = MapView(bridge)
    view._lanelet_name = 'old-map'
    panel = Panel(bridge, view)
    panel.generate_presence_alignment.click()
    assert panel._alignment_process is None
    assert 'finish loading' in panel.alignment_generation_status.text()
    view._lanelet_name = 'new-map'
    monkeypatch.setenv('PATH', str(tmp_path))  # No bash executable available.
    panel.generate_presence_alignment.click()
    deadline = time.monotonic() + 5
    while panel._alignment_process is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert panel._alignment_process is None and panel.generate_presence_alignment.isEnabled()
    assert 'Could not generate alignment' in panel.alignment_generation_status.text()
    panel.close()
    view.close()


@pytest.mark.parametrize('confirm', [False, True])
def test_verify_alignment_records_only_operator_confirmation_and_preserves_candidate(app, tmp_path, monkeypatch, confirm):
    import hashlib
    import json
    from agilex_app.panel import Panel

    monkeypatch.setenv('AGILEX_MAPS', str(tmp_path / 'maps'))
    map_dir = tmp_path / 'maps/lab'
    map_dir.mkdir(parents=True)
    map_file = map_dir / 'lanelet2_map.osm'
    map_file.write_text('<osm/>')
    data = dict(schema='agilex.pedestrian_alignment.v1', target_frame='map', map_name='lab',
                source_frame='ground_aligned_3', x=1., y=2., yaw=.1, rmse_m=.03, max_error_m=.08,
                physical_validation='not_performed', method='cloud_fit', source_cloud_sha256='original-cloud')
    candidate = tmp_path / 'candidate.json'
    candidate.write_text(json.dumps(data))
    original = candidate.read_bytes()
    bridge = FakeBridge()
    view = MapView(bridge)
    view._lanelet_name = 'lab'
    panel = Panel(bridge, view)
    panel._presence_settings = QtCore.QSettings(str(tmp_path / 'app.ini'), QtCore.QSettings.IniFormat)
    panel._presence_settings.setValue(panel._presence_alignment_key('lab'), str(candidate))
    panel._show_presence()
    assert panel.verify_presence_alignment.isEnabled()
    saved = map_dir / 'pedestrian_alignment.json'
    checked = []

    def answer():
        dialog = app.activeModalWidget()
        try:
            assert isinstance(dialog, QtWidgets.QMessageBox)
            assert dialog.defaultButton() == dialog.button(QtWidgets.QMessageBox.Cancel)
            assert 'actual positions' in dialog.text() and 'Map: lab' in dialog.text()
            assert saved.read_bytes() == original
            checked.append(True)
        finally:
            dialog.button(QtWidgets.QMessageBox.Yes if confirm else QtWidgets.QMessageBox.Cancel).click()

    QtCore.QTimer.singleShot(0, answer)
    panel.verify_presence_alignment.click()
    assert checked == [True]
    assert candidate.read_bytes() == original
    if confirm:
        result = json.loads(saved.read_text())
        record = result.pop('physical_validation_record')
        assert result == dict(data, physical_validation='verified')
        assert record['basis'] == 'operator_confirmation'
        assert record['map_sha256'] == hashlib.sha256(map_file.read_bytes()).hexdigest()
        assert record['recorded_at'] and record['independently_measured_error_bound_m'] is None
        assert view.pedestrian_alignment.physical_validation == 'verified'
        assert 'verified' in panel.presence_alignment.text()
        assert not panel.verify_presence_alignment.isEnabled()
    else:
        assert saved.read_bytes() == original
        assert view.pedestrian_alignment.physical_validation == 'not_performed'
    assert not bridge.sent and not bridge.poses
    panel.close()
    view.close()


def test_verify_alignment_requires_stopped_session(app, tmp_path, monkeypatch):
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    bridge.status.set(SimpleNamespace(state=3, map='lab'))
    panel = Panel(bridge, MapView(bridge))
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *args: warnings.append(args[-1]))
    panel._verify_presence_alignment()
    assert warnings == ['Stop the session before verifying the alignment']
    assert not bridge.sent
    panel.close()
    panel.view.close()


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
    assert panel.sim_delay_row.isVisible() and panel.sim_delay.isEnabled()
    assert panel.sim_delay.value() == 0.12
    panel.sim_delay.setValue(0.2)
    panel.sim_delay.editingFinished.emit()
    assert bridge.sent[-1] == ('SET_SIM_STEERING_DELAY', {'steer_delay_s': 0.2})
    assert panel._setup_fields()['steer_delay_s'] == 0.2
    status.state = SessionStatus.ENGAGED
    status.steer_delay_s = 0.2
    bridge.status.set(status)
    panel.refresh()
    assert not panel.setup.isEnabled() and panel.sim_delay.isEnabled()
    panel.sim_delay.setValue(0.3)
    panel.sim_delay.editingFinished.emit()
    assert bridge.sent[-1] == ('SET_SIM_STEERING_DELAY', {'steer_delay_s': 0.3})
    status.mode = 'robot'
    panel.refresh()
    assert not panel.sim_delay_row.isVisible()
    panel.close()


@pytest.mark.parametrize('mode', ['simulation', 'robot'])
def test_app_max_speed_is_editable_before_and_during_a_session(app, mode):
    from agilex_app.panel import Panel
    from agilex_msgs.msg import SessionStatus

    bridge = FakeBridge()
    panel = Panel(bridge, MapView(bridge))
    panel.show()
    status = SessionStatus(mode=mode, state=SessionStatus.IDLE, map='lab',
        planner='cpp_v5_planner', controller='thesis_new_mpc', trailer=True,
        maps=['lab'], planners=['cpp_v5_planner'], planner_labels=['Trailer parking'],
        controllers=['thesis_new_mpc'], controller_labels=['Stagewise MPC'], max_speed_mps=.2)
    bridge.status.set(status)
    panel.refresh()
    assert panel.max_speed_row.isVisible() and panel.max_speed.isEnabled()
    assert panel.max_speed.value() == .2
    panel.max_speed.setValue(.15)
    panel.max_speed.editingFinished.emit()
    assert bridge.sent[-1] == ('SET_MAX_SPEED', {'max_speed_mps': .15})
    assert panel._setup_fields()['max_speed_mps'] == .15
    status.state, status.max_speed_mps = SessionStatus.ENGAGED, .15
    panel.refresh()
    assert not panel.setup.isEnabled() and panel.max_speed.isEnabled()
    status.state = SessionStatus.STOPPING
    panel.refresh()
    assert not panel.max_speed.isEnabled()
    panel.close()


def test_simulation_hides_hardware_controls_and_keeps_the_full_status_message(app):
    from agilex_app.panel import Panel
    from agilex_msgs.msg import SessionStatus

    bridge = FakeBridge()
    bridge.control_mode.set(1)
    panel = Panel(bridge, MapView(bridge))
    panel.show()
    message = 'Stopped: ' + 'long feedback details that can be selected and copied. ' * 12
    status = SessionStatus(mode='simulation', planner='cpp_v5_planner', message=message)
    bridge.status.set(status)
    panel.refresh()
    assert panel.message.text() == message and panel.message.wordWrap()
    assert panel.message.textInteractionFlags() & QtCore.Qt.TextSelectableByMouse
    assert panel.hardware_note.isHidden() and panel.mode.isHidden()
    assert panel.layer_buttons['LiDAR'].isHidden() and panel.collision_rows['lidar'].isHidden()
    assert not panel.collision_rows['map'].isHidden()
    status.mode = 'robot'
    panel.refresh()
    assert not panel.hardware_note.isHidden() and not panel.mode.isHidden()
    assert not panel.layer_buttons['LiDAR'].isHidden() and not panel.collision_rows['lidar'].isHidden()
    panel.close()


def test_recording_start_uses_saved_base_pose_and_falls_back_to_existing_csv(tmp_path):
    from agilex_app.map_view import load_recording_start

    assert load_recording_start(tmp_path) is None
    (tmp_path / 'trajectory.csv').write_text('x,y,T00,T10\n1,2,0,1\n')
    assert load_recording_start(tmp_path) == pytest.approx((1., 2., math.pi / 2))
    metadata = tmp_path / 'map_metadata.yaml'
    metadata.write_text('recording_start: {frame: map, x: 3, y: 4, yaw: 0.2}\n')
    assert load_recording_start(tmp_path) == (3., 4., .2)
    metadata.write_text('recording_start: {frame: odom, x: 9, y: 9, yaw: 0.0}\n')
    assert load_recording_start(tmp_path) == pytest.approx((1., 2., math.pi / 2))


def test_live_pedestrian_controls_automatically_resume_with_legacy_release_support(app):
    from agilex_app.panel import Panel

    bridge = FakeBridge()
    bridge.pedestrian_decision = Latest()
    bridge.pedestrian_reply = None
    requested = []
    bridge.pedestrian_action = lambda **kwargs: requested.append(kwargs)
    view = MapView(bridge)
    panel = Panel(bridge, view)
    assert not panel.pedestrian_release.isEnabled()
    assert "OFF" in panel.pedestrian_runtime.text()
    bridge.status.set(SimpleNamespace(state=3, map="lab", trailer=False, pedestrian_config="/selected.json"))
    bridge.pedestrian_decision.set(dict(enabled=True, state="HOLD", speed_limit_mps=0.,
        stop_requested=True, operator_release_required=True, source_fresh=True,
        reason="person_on_route", replan_state="idle"))
    panel._show_presence()
    assert "HOLD" in panel.pedestrian_runtime.text()
    assert panel.pedestrian_release.isEnabled()
    assert panel.pedestrian_release.parentWidget() is panel.pedestrian_motion
    assert not panel.pedestrian_motion.isHidden()
    panel.pedestrian_release.click()
    assert requested == [dict(reset_source=False)]
    assert not bridge.sent and not bridge.poses
    bridge.pedestrian_decision.value['reason'] = 'waiting_for_route'
    panel._show_presence()
    assert 'retrying goal' in panel.pedestrian_release.text()
    assert 'resend the goal' in panel.pedestrian_runtime_detail.text()
    bridge.pedestrian_decision.value.update(reason='confirming_clear_route', state='CLEARING',
                                            operator_release_required=False)
    panel._show_presence()
    assert panel.pedestrian_release.isHidden()
    assert not panel.pedestrian_release.isEnabled()
    assert 'Resuming automatically' in panel.pedestrian_runtime_detail.text()
    bridge.pedestrian_decision.at -= 1.
    panel._show_presence()
    assert not panel.pedestrian_release.isEnabled()
    assert "unavailable" in panel.pedestrian_runtime_detail.text()
    panel.close()
    view.close()


def test_pedestrian_collision_box_is_drawn_from_runtime_with_map_and_mode_checks(app):
    bridge = FakeBridge()
    bridge.pedestrian_decision = Latest()
    view = MapView(bridge)
    view._lanelet_name, view.trailer = 'lab', False
    box = dict(xmin=-.4, ymin=-.6, xmax=.8, ymax=.6)
    bridge.pedestrian_decision.set(dict(map_id='lab', trailer=False, retained_boxes=[box]))
    assert view.pedestrian_collision_boxes() == (box,)
    # Exercise the painter at two scales without requiring the separate HTTP
    # presence client/alignment; the bounds come from the active supervisor.
    view.resize(600, 400)
    view.show()
    app.processEvents()
    for scale in (30., 100.):
        view.scale = scale
        image = view.grab().toImage()
        edge = view.world_transform().map(QtCore.QPointF(box['xmin'], .3))
        colors = [image.pixelColor(round(edge.x())+dx, round(edge.y())) for dx in (-1, 0, 1)]
        assert any(c.red() > 150 and c.green() > 70 and c.blue() < 100 for c in colors)
    bridge.pedestrian_decision.value['map_id'] = 'other'
    assert not view.pedestrian_collision_boxes()
    bridge.pedestrian_decision.value['map_id'] = 'lab'
    view.trailer = True
    assert not view.pedestrian_collision_boxes()
    view.trailer = False
    bridge.pedestrian_decision.at -= 1.
    assert not view.pedestrian_collision_boxes()
    bridge.pedestrian_decision.set(dict(map_id='lab', trailer=False, retained_boxes=[box]))
    view.layers['People'] = False
    assert not view.pedestrian_collision_boxes()
    view.close()


def test_person_circle_is_drawn_at_real_radius_without_square_corners(app):
    bridge = FakeBridge()
    bridge.pedestrian_decision = Latest()
    view = MapView(bridge)
    view._lanelet_name, view.trailer = 'lab', False
    view._ways = [(np.array([[-5., -5.], [-5., 5.]]), 'line')]
    circle = dict(x=0., y=0., radius_m=.2)
    bridge.pedestrian_decision.set(dict(map_id='lab', trailer=False,
        retained_circles=[circle], retained_boxes=[dict(xmin=-.2, ymin=-.2, xmax=.2, ymax=.2)]))
    assert view.pedestrian_collision_circles() == (circle,)
    assert not view.pedestrian_collision_boxes()
    view.resize(600, 400)
    view.show()
    app.processEvents()
    for scale in (30., 100.):
        view.scale = scale
        image = view.grab().toImage()
        edge = view.world_transform().map(QtCore.QPointF(.2, 0.))
        colors = [image.pixelColor(round(edge.x())+dx, round(edge.y())) for dx in (-1, 0, 1)]
        assert any(c.red() > 150 and c.green() > 70 and c.blue() < 100 for c in colors)
        corner = view.world_transform().map(QtCore.QPointF(.2, -.2))
        color = image.pixelColor(round(corner.x()), round(corner.y()))
        assert color.red() < 100  # no rectangular enclosure is painted
    view.trailer = True
    assert not view.pedestrian_collision_circles()
    view.trailer = False
    bridge.pedestrian_decision.value['map_id'] = 'other'
    assert not view.pedestrian_collision_circles()
    bridge.pedestrian_decision.value['map_id'] = 'lab'
    bridge.pedestrian_decision.at -= 1.
    assert not view.pedestrian_collision_circles()
    view.close()


def test_pedestrian_toggle_uses_current_display_bindings_and_server_ack(app, tmp_path, monkeypatch):
    import json
    from agilex_app.panel import Panel
    from agilex_app.pedestrian_alignment import load_alignment

    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    monkeypatch.delenv('AGILEX_MAPS', raising=False)
    map_file = tmp_path / 'maps/lab/lanelet2_map.osm'
    map_file.parent.mkdir(parents=True)
    map_file.write_text('<osm version="0.6"/>')
    alignment = tmp_path / 'alignment.json'
    alignment.write_text(json.dumps(dict(schema='agilex.pedestrian_alignment.v1', target_frame='map',
        map_name='lab', source_frame='ground_aligned_3', x=0., y=0., yaw=0., rmse_m=.01,
        max_error_m=.02, physical_validation='verified')))
    profile = ROOT / 'src/bringup/agilex_bringup/config/pedestrian.example.json'
    bridge = FakeBridge()
    status = SimpleNamespace(state=0, mode='simulation', map='lab', trailer=False,
                             planner='truck_hybrid_astar', controller='truck_mpc', pedestrian_config='')
    bridge.status.set(status)
    view = MapView(bridge)
    view._lanelet_name = 'lab'
    panel = Panel(bridge, view)
    panel._presence_settings = QtCore.QSettings(str(tmp_path / 'app.ini'), QtCore.QSettings.IniFormat)
    panel._presence_settings.setValue(panel._presence_alignment_key('lab'), str(alignment))
    panel._presence_settings.setValue('pedestrian_profile', str(profile))
    panel._restore_presence_alignment()
    panel.lab_address.setText('current-sensor:8765')
    panel._show_presence()
    panel.pedestrian_enable.click()
    command, fields = bridge.sent[-1]
    assert command == 'SET_PEDESTRIAN_CONFIG'
    data = json.loads(Path(fields['pedestrian_config']).read_text())
    assert data['map_id'] == 'lab' and data['source_url'] == 'http://current-sensor:8765/human-presence'
    assert data['alignment_path'] == str(tmp_path / 'maps/lab/pedestrian_alignment.json')
    assert not panel.pedestrian_enable.isChecked()  # no optimistic safety indication
    status.pedestrian_config = fields['pedestrian_config']
    panel._show_presence()
    assert panel.pedestrian_enable.isChecked()
    assert 'current-sensor' in panel.pedestrian_configuration.text()
    panel.pedestrian_enable.click()
    assert bridge.sent[-1] == ('SET_PEDESTRIAN_CONFIG', dict(pedestrian_config=''))
    status.state = 3
    panel._show_presence()
    assert not panel.pedestrian_enable.isEnabled() and not panel.pedestrian_configure.isEnabled()
    assert 'fault' in panel.pedestrian_runtime.text()
    assert not panel.pedestrian_release.isEnabled()
    assert view.pedestrian_alignment == load_alignment(alignment)
    panel.close()
    view.close()


@pytest.mark.parametrize('mode,profile_name,expected', [
    ('simulation', None, 'unverified candidate'),
    ('robot', 'pedestrian.example.json', 'simulation example'),
    ('robot', None, 'unverified candidate'),
])
def test_pedestrian_configuration_dialog_reports_save_failures(app, tmp_path, monkeypatch, mode, profile_name, expected):
    import json
    from agilex_app.panel import Panel

    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    monkeypatch.delenv('AGILEX_MAPS', raising=False)
    map_file = tmp_path / 'maps/lab/lanelet2_map.osm'
    map_file.parent.mkdir(parents=True)
    map_file.write_text('<osm version="0.6"/>')
    alignment = tmp_path / 'candidate.json'
    alignment.write_text(json.dumps(dict(schema='agilex.pedestrian_alignment.v1', target_frame='map',
        map_name='lab', source_frame='ground_aligned_3', x=0., y=0., yaw=0., rmse_m=.01,
        max_error_m=.02, physical_validation='not_performed')))
    bridge = FakeBridge()
    bridge.status.set(SimpleNamespace(state=0, mode=mode, map='lab', trailer=False,
        planner='truck_hybrid_astar', controller='truck_mpc', pedestrian_config=''))
    view = MapView(bridge)
    view._lanelet_name = 'lab'
    panel = Panel(bridge, view)
    panel._presence_settings = QtCore.QSettings(str(tmp_path / 'app.ini'), QtCore.QSettings.IniFormat)
    panel._presence_settings.setValue(panel._presence_alignment_key('lab'), str(alignment))
    if profile_name:
        panel._presence_settings.setValue('pedestrian_profile',
            str(ROOT / 'src/bringup/agilex_bringup/config' / profile_name))
    panel.lab_address.setText('sensor:8765')
    results = []
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *args: warnings.append(args[-1]))

    def inspect_and_save():
        dialog = app.activeModalWidget()
        try:
            editor = dialog.findChild(QtWidgets.QPlainTextEdit)
            data = json.loads(editor.toPlainText())
            deployment = 'robot_experiment' if mode == 'robot' and not profile_name else 'simulation'
            assert data['deployment'] == deployment
            if mode == 'robot' and not profile_name:
                assert data['assumptions']['status'] == 'draft_unvalidated'
            assert 'lab' in dialog.findChildren(QtWidgets.QLabel)[0].text()
            buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
            buttons.button(QtWidgets.QDialogButtonBox.Save).click()
            assert dialog.isVisible()
            assert any(expected in label.text() for label in dialog.findChildren(QtWidgets.QLabel))
            assert len(warnings) == 1 and expected in warnings[0]
            assert not bridge.sent
            results.append(True)
        finally:
            dialog.reject()

    QtCore.QTimer.singleShot(0, inspect_and_save)
    panel._configure_pedestrian_protection()
    assert results == [True]
    panel.close()
    view.close()


def test_alignment_travels_with_map_and_restores_without_app_settings(app, tmp_path, monkeypatch):
    import json
    from agilex_app.panel import Panel
    from agilex_app.pedestrian_alignment import Alignment

    monkeypatch.setenv('AGILEX_MAPS', str(tmp_path / 'maps'))
    map_dir = tmp_path / 'maps/generated/lab'
    map_dir.mkdir(parents=True)
    (map_dir / 'lanelet2_map.osm').write_text('<osm/>')
    original = tmp_path / 'candidate.json'
    raw = json.dumps(Alignment('generated/lab', 'ground_aligned_3', 1., 2., .1, .04, .08).as_dict())
    original.write_text(raw)
    saved = {}
    settings = SimpleNamespace(value=lambda key, default='': saved.get(key, default),
                               setValue=lambda key, value: saved.__setitem__(key, value))
    bridge = FakeBridge()
    view = MapView(bridge)
    view.refresh('generated/lab')
    panel = Panel(bridge, view)
    panel._presence_settings = settings
    # Migrate the old per-map preference without changing validation metadata.
    saved[panel._presence_alignment_key('generated/lab')] = str(original)
    panel._restore_presence_alignment()
    portable = map_dir / 'pedestrian_alignment.json'
    assert portable.read_text() == raw
    assert panel._presence_alignment_path == str(portable)
    assert panel.view.pedestrian_alignment.physical_validation == 'not_performed'
    original.unlink()
    saved.clear()  # a new computer/user has no QSettings entry
    panel.close()
    view.close()
    view = MapView(bridge)
    view.refresh('generated/lab')
    panel = Panel(bridge, view)
    panel._presence_settings = settings
    panel._restore_presence_alignment()
    assert panel.view.pedestrian_alignment.map_name == 'generated/lab'
    assert panel._presence_alignment_path == str(portable)
    assert portable.read_text() == raw
    view.refresh('generated/different_map')
    panel._restore_presence_alignment()
    assert panel.view.pedestrian_alignment is None
    panel.close()
    view.close()


@pytest.mark.parametrize('trigger', ['mouse', 'enter'])
@pytest.mark.parametrize('mode', ['simulation', 'robot'])
def test_pedestrian_save_button_saves_without_file_picker(app, tmp_path, monkeypatch, trigger, mode):
    import importlib
    import json
    from agilex_app.panel import Panel

    QTest = importlib.import_module(qt.BINDING + '.QtTest').QTest
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    monkeypatch.delenv('AGILEX_MAPS', raising=False)
    map_file = tmp_path / 'maps/lab/lanelet2_map.osm'
    map_file.parent.mkdir(parents=True)
    map_file.write_text('<osm/>')
    alignment = tmp_path / 'alignment.json'
    alignment.write_text(json.dumps(dict(schema='agilex.pedestrian_alignment.v1', target_frame='map',
        map_name='lab', source_frame='ground_aligned_3', x=0., y=0., yaw=0., rmse_m=.01,
        max_error_m=.02, physical_validation='verified')))
    profile = tmp_path / 'settings.json'
    settings = json.loads((ROOT / 'src/bringup/agilex_bringup/config/pedestrian.example.json').read_text())
    settings['deployment'] = 'simulation' if mode == 'simulation' else 'robot_experiment'
    profile.write_text(json.dumps(settings))
    bridge = FakeBridge()
    bridge.status.set(SimpleNamespace(state=0, mode=mode, map='lab', trailer=False,
        planner='truck_hybrid_astar', controller='truck_mpc', pedestrian_config=''))
    view = MapView(bridge)
    view._lanelet_name = 'lab'
    panel = Panel(bridge, view)
    panel._presence_settings = QtCore.QSettings(str(tmp_path / 'app.ini'), QtCore.QSettings.IniFormat)
    panel._presence_settings.setValue(panel._presence_alignment_key('lab'), str(alignment))
    panel._presence_settings.setValue('pedestrian_profile', str(profile))
    panel.lab_address.setText('sensor:8765')
    opened, warnings, results = [], [], []
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *args:
                        (opened.append(True) or ('', '')))
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *args: warnings.append(args[-1]))

    def save():
        dialog = app.activeModalWidget()
        try:
            button = dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.Save)
            if trigger == 'mouse':
                QTest.mouseClick(button, QtCore.Qt.LeftButton)
            else:
                QTest.keyClick(dialog, QtCore.Qt.Key_Return)
            results.append(dialog.result())
        finally:
            if dialog.isVisible():
                dialog.reject()

    QtCore.QTimer.singleShot(0, save)
    panel._configure_pedestrian_protection()
    assert results == [QtWidgets.QDialog.Accepted]
    assert not opened and not warnings
    assert len(bridge.sent) == 1 and bridge.sent[0][0] == 'SET_PEDESTRIAN_CONFIG'
    saved = Path(bridge.sent[0][1]['pedestrian_config'])
    assert saved.is_file()
    assert json.loads(saved.read_text())['deployment'] == settings['deployment']
    panel.close()
    view.close()


@pytest.mark.parametrize('accept', [True, False])
def test_alignment_picker_appears_inside_app_and_loads_or_cancels(app, tmp_path, monkeypatch, accept):
    import json
    from agilex_app.panel import Panel
    from agilex_app.pedestrian_alignment import Alignment, load_alignment

    monkeypatch.setenv('AGILEX_MAPS', str(tmp_path / 'maps'))
    map_dir = tmp_path / 'maps/lab'
    map_dir.mkdir(parents=True)
    (map_dir / 'lanelet2_map.osm').write_text('<osm/>')
    current = map_dir / 'pedestrian_alignment.json'
    old = Alignment('lab', 'ground_aligned_3', 0., 0., 0., .01, .02)
    current.write_text(json.dumps(old.as_dict()))
    replacement = tmp_path / 'checked_alignment.json'
    checked = Alignment('lab', 'ground_aligned_3', .1, .2, 0., .01, .02,
                        method='global_raster_search_then_robust_planar_icp',
                        physical_validation='verified')
    replacement.write_text(json.dumps(checked.as_dict()))
    bridge = FakeBridge()
    view = MapView(bridge)
    view.refresh('lab')
    panel = Panel(bridge, view)
    panel._presence_settings = QtCore.QSettings(str(tmp_path / 'app.ini'), QtCore.QSettings.IniFormat)
    panel._restore_presence_alignment()
    panel.show()
    results = []

    def select():
        dialog = app.activeModalWidget()
        try:
            assert isinstance(dialog, QtWidgets.QFileDialog)
            assert dialog.isVisible()
            assert dialog.testOption(QtWidgets.QFileDialog.DontUseNativeDialog)
            assert dialog.parentWidget() == panel.window()
            assert Path(dialog.directory().absolutePath()) == map_dir
            results.append(True)
            if accept:
                dialog.selectFile(str(replacement))
                buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
                buttons.button(QtWidgets.QDialogButtonBox.Open).click()
            else:
                dialog.reject()
        finally:
            if dialog.isVisible():
                dialog.reject()

    QtCore.QTimer.singleShot(0, select)
    panel.load_presence_alignment.click()
    assert results == [True]
    expected = checked if accept else old
    assert load_alignment(current) == expected
    assert view.pedestrian_alignment == expected
    if accept:
        assert 'verified' in panel.presence_alignment.text()
    assert not bridge.sent and not bridge.poses
    panel.close()
    view.close()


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


def test_marked_trailer_goal_roundtrip(app, monkeypatch, tmp_path):
    from agilex_app.panel import Panel
    from agilex_app.parking_spots import estimate, store_spot
    from agilex_msgs.msg import SessionStatus

    monkeypatch.setenv("AGILEX_MAPS", str(tmp_path))
    folder = tmp_path / "test_lab"
    folder.mkdir()
    path = folder / "parking_spots.json"
    path.write_text('{"map":"test_lab","label":"Measured","frame":"map","spots":{"Left":null}}')
    bridge = FakeBridge()
    view = MapView(bridge)
    panel = Panel(bridge, view)
    status = SessionStatus(map="test_lab", maps=["test_lab"], mode="robot", trailer=True,
                           ready=True, state=SessionStatus.OBSERVING)
    bridge.status.set(status)
    view.refresh(status.map)
    panel.refresh()
    assert panel.map_box.currentText() == "Measured · test_lab"
    assert panel._setup_fields()["map"] == "test_lab"
    panel.spot_box.setCurrentIndex(1)
    panel.refresh()
    assert panel.mark_spot.isEnabled() and not panel.send_spot.isEnabled()
    geometry = dict(l1c=.28, l2=2.82, trailer_width=.62, trailer_rear_overhang=.46,
                    trailer_front_overhang=.395)
    sample = (3.12345, 0., math.pi / 2, math.pi / 2)
    spot = estimate([sample] * 20, geometry)
    assert (spot["x"], spot["y"], spot["yaw"]) == pytest.approx((.30345, -.28, 0.))
    store_spot(path, status.map, "Left", spot)
    with pytest.raises(ValueError):
        store_spot(path, status.map, "Left", spot)
    view.refresh_spots()
    panel.refresh()
    assert not panel.mark_spot.isEnabled() and not panel.send_spot.isEnabled()
    assert not view.grab().isNull()
    status.state = SessionStatus.ENGAGED
    panel.refresh()
    assert bridge.poses == [] and panel.send_spot.isEnabled()
    panel.send_spot.click()
    assert bridge.poses == [(True, spot["x"], spot["y"], spot["yaw"])]
    status.map = "other"
    panel.send_spot.click()
    assert len(bridge.poses) == 1
    view.refresh("other")
    panel.refresh()
    assert not view.spots and panel.spot_row.isHidden()
    panel.close()


def test_marking_rejects_drift_wrong_session_and_motion():
    from agilex_app.parking_spots import check_odometry, check_session, estimate, mean_pose
    from agilex_msgs.msg import SessionStatus
    from nav_msgs.msg import Odometry

    status = SessionStatus(map="test_lab", mode="robot", trailer=True,
                           ready=True, state=SessionStatus.OBSERVING)
    check_session(status, "test_lab")
    for field, value in (("map", "other"), ("mode", "simulation"), ("ready", False),
                         ("trailer", False), ("state", SessionStatus.ENGAGED)):
        old = getattr(status, field)
        setattr(status, field, value)
        with pytest.raises(ValueError):
            check_session(status, "test_lab")
        setattr(status, field, old)
    odom = Odometry()
    odom.header.frame_id, odom.child_frame_id = "map", "base_link"
    odom.pose.pose.orientation.w = 1.
    odom.pose.covariance[0] = .03**2
    assert check_odometry(odom) == (0., 0., 0.)
    odom.twist.twist.linear.x = -.1
    with pytest.raises(ValueError):
        check_odometry(odom)
    odom.twist.twist.linear.x = 0.
    odom.pose.covariance[0] = .53**2
    with pytest.raises(ValueError):
        check_odometry(odom)
    with pytest.raises(ValueError):
        estimate([(0., 0., 0., 0.), (.2, 0., 0., 0.)], {})
    with pytest.raises(ValueError):
        estimate([(0., 0., 0., math.nan)], {})
    assert abs(mean_pose(np.zeros(2), np.zeros(2), np.radians([179.9, -179.9]))[2]) == pytest.approx(math.pi)


def test_open_map_picks_up_bays_after_spot_capture(app, monkeypatch, tmp_path):
    from agilex_app.panel import Panel
    from agilex_msgs.msg import SessionStatus

    monkeypatch.setenv("AGILEX_MAPS", str(tmp_path))
    name = "lab_T_map_dec_15_tests"
    source = ROOT / "maps" / name
    folder = tmp_path / name
    folder.mkdir()
    osm = folder / "lanelet2_map.osm"
    # Existing map outlines, before the bays have entry headings.
    osm.write_text((source / osm.name).read_text().replace("entry_yaw_rad", "unused"))
    (folder / "parking_spots.json").write_bytes((source / "parking_spots.json").read_bytes())
    bridge = FakeBridge()
    view = MapView(bridge)
    panel = Panel(bridge, view)
    bridge.status.set(SessionStatus(map=name, maps=[name], mode="robot", trailer=True,
                                    planner="cpp_v5_planner", ready=True, state=SessionStatus.ENGAGED))
    view.refresh(name)
    panel.refresh()
    panel.spot_box.setCurrentIndex(panel.spot_box.findData("Left"))
    panel.refresh()
    assert panel.entry_row.isHidden() and not view.bays
    assert not view.grab().isNull()

    # Only the lanelet file changes. Keep the current spot and camera.
    view.set_follow(False)
    view.scale = 56.
    osm.write_bytes((source / osm.name).read_bytes())
    view._spots_check = 0
    view.refresh(name)
    panel.refresh()
    assert view.scale == 56. and panel.spot_box.currentData() == "Left"
    assert not panel.entry_row.isHidden() and panel.entry_row.isEnabled()
    assert view.spot_preview == ("Left", view.spots["Left"]["yaw"])
    panel.forward_in.click()
    assert math.cos(view.spot_preview[1] - view.spots["Left"]["yaw"]) == pytest.approx(-1)
    assert not view.grab().isNull() and not bridge.poses

    # Never send a stale preview during a rewrite or after the bay changes.
    osm.write_text("<osm>")
    panel.send_spot.click()
    assert "Left" in view.bays and not bridge.poses
    osm.write_text("<osm/>")
    panel.send_spot.click()
    assert not view.bays and not bridge.poses
    panel.refresh()
    assert panel.entry_row.isHidden() and view.spot_preview is None
    panel.close()
    view.close()


def test_bay_facing_choices_keep_center_without_entry_gear(app, monkeypatch, tmp_path):
    from agilex_app.panel import Panel
    from agilex_msgs.msg import SessionStatus

    monkeypatch.setenv("AGILEX_MAPS", str(tmp_path))
    folder = tmp_path / "aisle"
    folder.mkdir()
    corners = [(0, -.47), (4.71, -.47), (4.71, .47), (0, .47)]
    nodes = "".join(f'<node id="{i}"><tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/></node>'
                    for i, (x, y) in enumerate(corners))
    refs = "".join(f'<nd ref="{i}"/>' for i in (0, 1, 2, 3, 0))
    (folder / "lanelet2_map.osm").write_text(
        f'<osm>{nodes}<way id="102">{refs}<tag k="type" v="parking_space"/>'
        f'<tag k="name" v="Parked"/><tag k="facing_yaw_rad" v="{math.pi}"/></way></osm>')
    (folder / "parking_spots.json").write_text(
        '{"map":"aisle","frame":"map","spots":{"Parked":{"x":4.15,"y":0,"yaw":3.141592653589793,'
        '"front":3.215,"rear":0.46,"width":0.62}}}')
    bridge = FakeBridge()
    view = MapView(bridge)
    panel = Panel(bridge, view)
    bridge.status.set(SessionStatus(map="aisle", maps=["aisle"], mode="robot", trailer=True,
                                    planner="cpp_v5_planner", ready=True, state=SessionStatus.ENGAGED))
    view.refresh("aisle")
    panel.refresh()
    panel.spot_box.setCurrentIndex(panel.spot_box.findData("Parked"))
    panel.refresh()
    assert not panel.entry_row.isHidden() and panel.entry_row.isEnabled()
    assert (panel.forward_in.text(), panel.reverse_in.text()) == ("Face left", "Face right")
    for button, x, yaw in [(panel.forward_in, 4.15, math.pi), (panel.reverse_in, .56, 0.)]:
        button.click()
        assert view.spot_preview == ("Parked", yaw)
        panel.send_spot.click()
        assert bridge.poses[-1] == pytest.approx((True, x, 0., yaw))
    assert len(bridge.poses) == 2
    panel.close()
    view.close()


@pytest.mark.parametrize("name", ["Left", "Right", "Bottom"])
def test_parking_box_selects_one_of_two_opposite_axle_goals(app, monkeypatch, name):
    from agilex_app.panel import Panel
    from agilex_msgs.msg import SessionStatus

    monkeypatch.setenv("AGILEX_MAPS", str(ROOT / "maps"))
    map_name = "lab_T_map_dec_15_tests"
    bridge = FakeBridge()
    view = MapView(bridge)
    panel = Panel(bridge, view)
    status = SessionStatus(map=map_name, maps=[map_name], mode="robot", trailer=True,
                           planner="cpp_v5_planner", ready=True, state=SessionStatus.OBSERVING)
    bridge.status.set(status)
    view.refresh(map_name)
    panel.refresh()
    panel.spot_box.setCurrentIndex(panel.spot_box.findData(name))
    panel.refresh()
    assert not panel.entry_row.isHidden() and not panel.send_spot.isEnabled()
    assert (panel.forward_in.text(), panel.reverse_in.text()) == ("Forward in", "Reverse in")
    assert panel.reverse_in.isChecked()
    bay, spot = view.bays[name], view.spots[name]
    corners = np.array(bay.corners)
    assert np.linalg.norm(np.roll(corners, 1, axis=0)-corners, axis=1) == pytest.approx([.94, 4.71]*2)
    status.state = SessionStatus.ENGAGED
    panel.refresh()
    panel.forward_in.click()
    assert not bridge.poses
    panel.send_spot.click()
    panel.reverse_in.click()
    assert len(bridge.poses) == 1
    panel.send_spot.click()
    forward, reverse = bridge.poses
    assert forward[0] and reverse[0]
    assert reverse[1:] == pytest.approx((spot["x"], spot["y"], spot["yaw"]))
    assert math.cos(forward[3] - reverse[3]) == pytest.approx(-1)
    for _, x, y, yaw in bridge.poses:
        assert (x + 1.795*math.cos(yaw), y + 1.795*math.sin(yaw)) == pytest.approx(bay.center)
    assert not view.grab().isNull()
    panel.close()
    view.close()
