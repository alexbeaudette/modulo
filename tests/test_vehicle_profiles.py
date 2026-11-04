"""Profile persistence, geometry propagation, lifecycle guards, and builder interaction."""
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src/bringup/agilex_bringup'), str(ROOT / 'src/gui/agilex_app')]
from agilex_bringup.vehicle_profiles import (available_profiles, load_profile, new_profile,
    parameter_overrides, robot_description, save_profile, validate)
from agilex_bringup.session import Session, SessionConfig


def test_profiles_are_independent_validated_and_saved_without_overwriting(tmp_path, monkeypatch):
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    a, b = new_profile(), new_profile()
    a['name'] = 'My robot'
    a['geometry']['wheelbase'] = .8
    assert b['geometry']['wheelbase'] == .65
    first, second = save_profile(a), save_profile(a)
    assert first != second
    assert load_profile(first) == a
    assert len(available_profiles()) == 2
    before = Path(first).read_text()
    a['geometry']['wheelbase'] = 5
    with pytest.raises(ValueError, match='length'):
        save_profile(a, first)
    assert Path(first).read_text() == before


@pytest.mark.parametrize('mutation', [
    lambda p: p['limits'].update(forward_speed=float('nan')),
    lambda p: p['geometry'].update(width=-1),
    lambda p: p['limits'].update(steering_angle_deg=90),
    lambda p: p.update(version=2),
    lambda p: p['sensors'].append(dict(name='base_link', type='camera', x=0., y=0., z=1., roll=0., pitch=0., yaw=0.)),
])
def test_bad_profiles_are_rejected(mutation):
    p = new_profile()
    mutation(p)
    with pytest.raises(ValueError):
        validate(p)


def test_geometry_limits_and_sensor_rotation_reach_urdf_and_adapters():
    p = new_profile()
    p['geometry'].update(wheelbase=1.2, length=1.8, width=.9, rear_overhang=.2)
    p['limits'].update(steering_angle_deg=35, steering_rate_deg_s=60, forward_speed=.8, reverse_speed=.4)
    p['sensors'] = [dict(name='camera_1', type='camera', x=.8, y=.2, z=1., roll=0., pitch=-20., yaw=90.)]
    overrides = parameter_overrides(p)
    assert overrides['planning']['vehicle.wheelbase'] == overrides['sim']['wheel_base'] == overrides['control']['wheel_base'] == 1.2
    assert overrides['viz']['wheelbase'] == 1.2
    assert overrides['planning']['vehicle.width'] == .9
    assert overrides['control']['max_steer_rad'] == pytest.approx(math.radians(35))
    assert overrides['sim']['max_speed'] == overrides['planning']['speed.max_speed_forward'] == .8
    assert overrides['sim']['max_reverse_speed'] == overrides['planning']['speed.max_speed_reverse'] == .4
    root = ET.fromstring(robot_description(p))
    assert root.find("link[@name='chassis']/visual/geometry/box").get('size') == '1.8 0.9 0.4'
    camera = root.find("joint[@name='camera_1_joint']/origin")
    assert camera.get('xyz') == '0.8 0.2 1.0'
    assert [float(x) for x in camera.get('rpy').split()] == pytest.approx([0., math.radians(-20), math.pi/2])
    static = ET.fromstring(robot_description(p, static=True))
    assert all(j.get('type') == 'fixed' for j in static.findall('joint'))
    assert root.find("joint[@name='front_left_steer']") is not None


def test_ackermann_footprint_includes_exposed_wheels_and_hitch():
    profile = new_profile()
    profile['geometry'].update(length=1., wheelbase=.9, rear_overhang=0., width=.4,
                               track_width=.8, wheel_width=.2, wheel_radius=.25)
    for hitched, rear in ((False, .25), (True, .435)):
        profile['hitch'].update(enabled=hitched, offset=.4)
        overrides = parameter_overrides(validate(profile))
        planner = overrides['planning']
        assert planner['vehicle.width'] == 1.
        assert planner['vehicle.rear_overhang'] == pytest.approx(rear)
        assert planner['vehicle.length'] == pytest.approx(1.15 + rear)
        assert overrides['localization']['self_filter_box'] == pytest.approx([-rear, 1.15, -.5, .5])
        assert overrides['obstacles']['truck_front_overhang'] == pytest.approx(.25)


def test_unknown_motion_model_cannot_inherit_ackermann_parameters():
    with pytest.raises(ValueError, match='No motion parameter adapter'):
        parameter_overrides(new_profile('four_wheel_steering'))


@pytest.mark.parametrize('kind,mode,trailer', [('four_wheel_steering', 'simulation', False),
    ('ackermann', 'robot', False), ('ackermann', 'simulation', True)])
def test_placeholder_profiles_never_start_hunter_components(tmp_path, monkeypatch, kind, mode, trailer):
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    path = save_profile(new_profile(kind))
    session = Session(tmp_path)
    with pytest.raises(RuntimeError, match='placeholder|profile-based trailer'):
        session.start(SessionConfig().updated(vehicle_profile=path, mode=mode, trailer=trailer,
                                    planner='v5_planner' if trailer else 'truck_hybrid_astar'))
    assert not session.processes


def test_running_session_uses_snapshot_after_profile_is_edited(tmp_path, monkeypatch):
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    path = save_profile(new_profile())
    session = Session(tmp_path)
    monkeypatch.setattr(session, '_preflight', lambda *_: None)
    monkeypatch.setattr(session, '_launch', lambda *_: None)
    config = SessionConfig(vehicle_profile=path, trailer=False, planner='truck_hybrid_astar')
    assert config.observation_components == ('tf', 'sim', 'visualization')
    session.start(config)
    original = load_profile(path)
    original['geometry']['width'] = 2.
    save_profile(original, path)
    assert load_profile(session.profile_snapshot)['geometry']['width'] == .74
    assert f'vehicle_profile:={session.profile_snapshot}' in session._arguments('control')


@pytest.mark.parametrize('controller', ['truck_mpc', 'truck_lqr'])
def test_launch_passes_custom_parameters_to_nodes(tmp_path, monkeypatch, controller):
    pytest.importorskip('launch')
    from launch import LaunchContext
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    profile = new_profile()
    profile['geometry'].update(length=2., wheelbase=1.2, width=.5, track_width=.8, wheel_width=.2, rear_overhang=.3)
    profile['limits'].update(forward_speed=.8, reverse_speed=.2, acceleration=.3, steering_angle_deg=35, steering_rate_deg_s=40)
    path = save_profile(profile)
    spec = importlib.util.spec_from_file_location('vehicle_launch', ROOT / 'src/bringup/agilex_bringup/launch/agilex.launch.py')
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    monkeypatch.setattr(launch, 'Node', lambda **kw: kw)
    monkeypatch.setattr(launch, '_supervise', lambda actions: actions)
    monkeypatch.setattr(launch, '_resolve_map', lambda _: ROOT / 'maps/lab_T_map_oct_21')
    monkeypatch.setattr(launch, '_share', lambda *parts: '/'.join(parts))
    context = LaunchContext()
    context.launch_configurations.update(vehicle_profile=path, sim='true', trailer='false', component='all',
        map='lab_T_map_oct_21', planner_param_file='', planner='truck_hybrid_astar', controller=controller, rviz='false')
    nodes = launch._setup(context)
    by_name = {node['name']: node for node in nodes}
    planning = by_name['planner']['parameters'][-1]
    control = by_name[controller]['parameters'][-1]
    sim = by_name['agilex_sim']['parameters'][-1]
    assert planning['vehicle.width'] == 1.  # wheels extend beyond the body
    assert planning['vehicle.wheelbase'] == control['wheel_base'] == sim['wheel_base'] == 1.2
    assert planning['vehicle.max_steer'] == control['max_steer_rad'] == sim['max_steer'] == pytest.approx(math.radians(35))
    assert planning['speed.max_speed_forward'] == control['max_speed_mps'] == sim['max_speed'] == .8
    assert planning['speed.max_speed_reverse'] == control['max_reverse_speed_mps'] == sim['max_reverse_speed'] == .2
    assert planning['speed.max_steer_rate'] == control['max_steer_rate_rad_s'] == sim['steer_rate_limit'] == pytest.approx(math.radians(40))
    assert planning['speed.max_accel'] == planning['speed.max_decel'] == control['max_acceleration_mps2'] == .3
    if controller == 'truck_mpc':
        assert control['min_acceleration_mps2'] == -.3
    assert '<box' in by_name['robot_state_publisher']['parameters'][0]['robot_description']
    context.launch_configurations['sim'] = 'false'
    with pytest.raises(RuntimeError, match='hardware drivers'):
        launch._setup(context)


@pytest.mark.parametrize('component,name,key', [
    ('planning', 'planner', 'vehicle.wheelbase'),
    ('control', 'truck_mpc', 'wheel_base'),
    ('control', 'truck_lqr', 'wheel_base'),
    ('sim', 'agilex_sim', 'wheel_base'),
])
def test_profile_beats_node_specific_tuning(tmp_path, monkeypatch, component, name, key):
    import rclpy
    from rclpy.node import Node as ParameterNode
    from launch import LaunchContext
    from launch_ros.actions import Node
    import yaml

    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    profile = new_profile()
    profile['geometry'].update(wheelbase=1.2, length=2.)
    path = save_profile(profile)
    stale = tmp_path / 'old_robot.yaml'
    stale.write_text(yaml.safe_dump({f'/{name}': {'ros__parameters': {key: 9.0}}}))
    spec = importlib.util.spec_from_file_location('profile_precedence_launch', ROOT / 'src/bringup/agilex_bringup/launch/agilex.launch.py')
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    monkeypatch.setattr(launch, '_share', lambda *_: str(stale))
    monkeypatch.setattr(launch, '_resolve_map', lambda _: ROOT / 'maps/lab_T_map_oct_21')
    context = LaunchContext()
    context.launch_configurations.update(vehicle_profile=path, sim='true', trailer='false', component=component,
        map='lab_T_map_oct_21', planner_param_file=str(stale), planner='auto', controller=name, rviz='false')
    action = next(a for a in launch._setup(context) if isinstance(a, Node))
    action._perform_substitutions(context)
    files = [p for p, is_file in action._Node__expanded_parameter_arguments if is_file]
    args = ['--ros-args']
    for file in files:
        args.extend(['--params-file', file])
    rclpy.init(args=[])
    node = None
    try:
        # Resolve the actual launch-generated YAML through ROS without starting motion.
        node = ParameterNode(name, cli_args=args, automatically_declare_parameters_from_overrides=True)
        assert node.get_parameter(key).value == 1.2
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
        for file in files:
            if Path(file) != stale:
                Path(file).unlink(missing_ok=True)


def test_builder_creates_profile_edits_sensors_and_reopens(tmp_path, monkeypatch):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    from agilex_app.qt import QtWidgets
    from agilex_app.vehicle_builder import VehicleBuilder
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = VehicleBuilder()
    window._new()
    assert not window.profile['sensors']
    window.name.setText('Test rover')
    window.kind.setCurrentIndex(window.kind.findData('differential'))
    assert not window.fields['limits', 'steering_angle_deg'].isEnabled()
    window.sensor_type.setCurrentIndex(window.sensor_type.findData('camera'))
    window._add_sensor()
    window.sensor_fields['x'].setValue(.3)
    window.sensor_fields['yaw'].setValue(90)
    assert window.profile['sensors'][0]['x'] == .3
    assert window._save()
    window.show()
    app.processEvents()
    assert not window.grab().isNull()
    reopened = VehicleBuilder(window.path)
    assert reopened.profile['name'] == 'Test rover'
    assert reopened.profile['kinematics'] == 'differential'
    assert reopened.profile['sensors'][0]['yaw'] == 90
    assert 'placeholders' in reopened.stack.text()
    reopened._remove_sensor()
    reopened.dirty = False
    reopened.close()
    window.close()


def test_profile_switch_selects_matching_controllers_and_clear_removes_vehicle(tmp_path, monkeypatch):
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    path = save_profile(new_profile('differential'))
    custom = SessionConfig().updated(vehicle_profile=path)
    assert custom.kinematics == 'differential'
    assert custom.planner == 'differential_planner'
    assert custom.controller == 'differential_controller'
    assert not custom.trailer
    cleared = custom.updated(vehicle_profile='')
    assert cleared.kinematics == cleared.planner == cleared.controller == cleared.vehicle_profile == ''
    assert 'Select a saved vehicle profile' in cleared.runtime.problem


def test_manager_confirms_profile_selection_and_refuses_changes_while_running(tmp_path, monkeypatch):
    rclpy = pytest.importorskip('rclpy')
    from agilex_bringup.session_node import SessionManager
    from agilex_msgs.srv import SessionCommand
    from agilex_bringup.session import planner_options, controller_options
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    path = save_profile(new_profile('four_wheel_steering'))
    rclpy.init()
    node = SessionManager(tmp_path)
    try:
        request = SessionCommand.Request(command=SessionCommand.Request.CONFIGURE,
                                         mode='simulation', vehicle_profile=path, trailer=False)
        node.execute(request)
        assert node.config.vehicle_profile == path
        assert planner_options(node.config.mode, node.config.trailer, node.config.kinematics) == ['four_wheel_steering_planner']
        assert controller_options(node.config.trailer, node.config.kinematics) == ['four_wheel_steering_controller']
        node.session.processes['sim'] = object()
        request.vehicle_profile = ''
        with pytest.raises(RuntimeError, match='Stop'):
            node.execute(request)
        node.session.processes.clear()
        node.execute(request)
        assert node.config.vehicle_profile == ''
        assert node.config.planner == ''
        assert not node.ready()
    finally:
        node.session.processes.clear()
        node.destroy_node()
        rclpy.shutdown()


def _canvas_click(widget, position):
    from agilex_app.qt import QtCore, QtGui, QtWidgets
    position = QtCore.QPointF(position)
    for kind, buttons in ((QtCore.QEvent.MouseButtonPress, QtCore.Qt.LeftButton),
                          (QtCore.QEvent.MouseButtonRelease, QtCore.Qt.NoButton)):
        event = QtGui.QMouseEvent(kind, position, position, QtCore.Qt.LeftButton, buttons, QtCore.Qt.NoModifier)
        QtWidgets.QApplication.sendEvent(widget, event)


def _canvas_key(widget, key):
    from agilex_app.qt import QtCore, QtGui, QtWidgets
    QtWidgets.QApplication.sendEvent(widget, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, QtCore.Qt.NoModifier))


def test_canvas_dimension_editing_updates_inspector_and_save_and_escape_cancels(tmp_path, monkeypatch):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    from agilex_app.qt import QtCore, QtWidgets
    from agilex_app.vehicle_builder import VehicleBuilder
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = VehicleBuilder()
    window.hitch_enabled.setChecked(True)
    window.show()
    app.processEvents()
    preview = window.preview
    assert set(preview.dimension_regions) == set(window.profile['geometry']) | {'hitch_offset', 'hitch_height'}
    # Edit directly on the rendered length label, without visiting Geometry.
    point = preview.dimension_regions['length'].center().toPoint()
    _canvas_click(preview, point)
    assert preview.editing == 'length' and preview.editor.isVisible()
    preview.editor.selectAll()
    preview.editor.lineEdit().setText('1.500')
    _canvas_key(preview.editor, QtCore.Qt.Key_Return)
    assert window.profile['geometry']['length'] == 1.5
    assert window.fields['geometry', 'length'].value() == 1.5
    assert window.dirty and preview.editing is None
    app.processEvents()
    _canvas_click(preview, preview.dimension_regions['length'].center().toPoint())
    preview.editor.selectAll()
    preview.editor.lineEdit().setText('2.000')
    _canvas_key(preview.editor, QtCore.Qt.Key_Escape)
    assert window.profile['geometry']['length'] == 1.5
    # Saving must also commit a value still being typed on the canvas.
    _canvas_click(preview, preview.dimension_regions['length'].center().toPoint())
    preview.editor.selectAll()
    preview.editor.lineEdit().setText('1.700')
    assert window._save()
    assert load_profile(window.path)['geometry']['length'] == 1.7
    window.close()


def test_preview_sensor_click_selects_matching_editor_and_small_window_renders(tmp_path, monkeypatch):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    from agilex_app.qt import QtCore, QtWidgets
    from agilex_app.vehicle_builder import VehicleBuilder
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = VehicleBuilder()
    window.resize(1050, 760)
    window.show()
    app.processEvents()
    window._add_sensor()
    app.processEvents()
    window.preview.grab()
    index, rect = window.preview.sensor_regions[-1]
    _canvas_click(window.preview, rect.center().toPoint())
    assert window.tabs.currentIndex() == 3
    assert window.sensor_list.currentRow() == index
    assert not window.grab().isNull()
    for rect in window.preview.dimension_regions.values():
        assert window.preview.rect().contains(rect.toAlignedRect())
    window.dirty = False
    window.close()


def test_hunter_hitch_is_saved_and_reaches_visuals_and_collision_envelope(tmp_path, monkeypatch):
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    hunter = load_profile(ROOT / 'config/vehicles/agilex_hunter_2.json')
    hunter['hitch']['enabled'] = True
    assert hunter['hitch']['enabled'] and hunter['hitch']['offset'] == .28
    path = save_profile(hunter)
    restored = load_profile(path)
    assert restored['hitch'] == hunter['hitch']
    root = ET.fromstring(robot_description(restored))
    origin = root.find("joint[@name='hitch_coupling_joint']/origin")
    assert [float(x) for x in origin.get('xyz').split()] == pytest.approx([-.28, 0, .408])
    params = parameter_overrides(restored)['planning']
    assert params['vehicle.rear_overhang'] == pytest.approx(.315)
    assert params['vehicle.length'] == pytest.approx(1.265)
    # Existing profiles remain loadable without the new optional section.
    old = new_profile()
    del old['hitch']
    Path(path).write_text(json.dumps(old))
    assert not load_profile(path)['hitch']['enabled']


def test_hitch_canvas_edit_and_toggle(tmp_path, monkeypatch):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    from agilex_app.qt import QtCore, QtWidgets
    from agilex_app.vehicle_builder import VehicleBuilder
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = VehicleBuilder()
    window.hitch_enabled.setChecked(True)
    window.show()
    app.processEvents()
    preview = window.preview
    _canvas_click(preview, preview.dimension_regions['hitch_offset'].center().toPoint())
    preview.editor.lineEdit().setText('0.350')
    _canvas_key(preview.editor, QtCore.Qt.Key_Return)
    assert window.profile['hitch']['offset'] == .35
    assert window.fields['hitch', 'offset'].value() == .35
    assert window._save()
    assert load_profile(window.path)['hitch']['offset'] == .35
    window.hitch_enabled.setChecked(False)
    app.processEvents()
    window.preview.grab()
    assert 'hitch_offset' not in preview.dimension_regions
    assert not window.fields['hitch', 'offset'].isEnabled()
    assert ET.fromstring(robot_description(window.profile)).find("link[@name='hitch_coupling']") is None
    window.dirty = False
    window.close()


@pytest.mark.parametrize('count', [1, 2, 3, 6])
def test_differential_axles_drive_urdf_wheel_count_and_hide_single_axle_dimensions(count):
    from agilex_bringup.vehicle_profiles import axle_positions
    p = new_profile('differential')
    p['running_gear']['axle_count'] = count
    p['geometry'].update(length=5., wheelbase=3.)
    validate(p)
    root = ET.fromstring(robot_description(p))
    wheels = [link for link in root.findall('link') if link.get('name').endswith('_wheel')]
    assert len(wheels) == 2 * count
    assert len(axle_positions(p)) == count
    assert not any('_steer' in joint.get('name') for joint in root.findall('joint'))


def test_diff_controls_count_drawing_and_connections_round_trip(tmp_path, monkeypatch):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    monkeypatch.setenv('AGILEX_STACK_ROOT', str(tmp_path))
    from agilex_app.qt import QtWidgets
    from agilex_app.vehicle_builder import VehicleBuilder
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = VehicleBuilder()
    window._new()
    window.kind.setCurrentIndex(window.kind.findData('differential'))
    window.tabs.setCurrentIndex(1)
    window.show()
    app.processEvents()
    assert window.axles.value() == 1
    assert not window.fields['geometry', 'wheelbase'].isVisible()
    assert 'wheelbase' not in window.preview.dimension_regions
    assert not window.fields['limits', 'steering_angle_deg'].isEnabled()
    validate(window.profile)
    window.axles.setValue(3)
    app.processEvents()
    assert window.fields['geometry', 'wheelbase'].isVisible()
    assert 'wheelbase' in window.preview.dimension_regions
    validate(window.profile)
    # A serial vehicle has a device and baud rate, independent of CAN.
    io = window.hardware
    io.transport.setCurrentIndex(io.transport.findData('serial'))
    io.endpoint.setText('/dev/ttyACM0')
    io.driver_package.setText('rover_base')
    io.driver_executable.setText('base_node')
    io.baud_rate.setValue(230400)
    io.changed.emit()
    window.sensor_type.setCurrentIndex(window.sensor_type.findData('camera'))
    window._add_sensor()
    sensor_io = window.sensor_connection
    sensor_io.endpoint.setText('/dev/video2')
    sensor_io.driver_package.setText('camera_driver')
    sensor_io.driver_executable.setText('camera_node')
    sensor_io.changed.emit()
    assert window._save()
    restored = load_profile(window.path)
    assert restored['running_gear']['axle_count'] == 3
    assert restored['hardware']['transport'] == 'serial'
    assert restored['hardware']['endpoint'] == '/dev/ttyACM0'
    assert restored['hardware']['baud_rate'] == 230400
    assert restored['sensors'][0]['connection']['endpoint'] == '/dev/video2'
    assert restored['sensors'][0]['connection']['driver_package'] == 'camera_driver'
    reopened = VehicleBuilder(window.path)
    assert reopened.axles.value() == 3
    assert reopened.hardware.endpoint.text() == '/dev/ttyACM0'
    assert reopened.sensor_connection.endpoint.text() == '/dev/video2'
    reopened.close()
    window.close()


@pytest.mark.parametrize('transport,field,value', [('serial', 'baud_rate', 0), ('udp', 'port', 65536), ('can', 'endpoint', 5)])
def test_invalid_connections_are_rejected(transport, field, value):
    from agilex_bringup.vehicle_profiles import connection_defaults
    p = new_profile()
    p['hardware'] = connection_defaults(transport)
    p['hardware'][field] = value
    with pytest.raises(ValueError, match='Connection'):
        validate(p)
