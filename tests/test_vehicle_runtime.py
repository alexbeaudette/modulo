"""Vehicle composition and operation-specific lifecycle regressions."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/bringup/agilex_bringup"))
from agilex_bringup.session import Session, SessionConfig
from agilex_bringup.vehicle_profiles import load_profile, save_profile, sensor_connection, validate
from agilex_bringup.vehicle_runtime import resolve_runtime


@pytest.fixture
def differential():
    profile = load_profile(ROOT / "config/vehicles/diff_drive_robot.json")
    profile["sensors"] = []  # exercise the supported base-only configuration
    return profile


def test_manual_plan_needs_base_and_gamepad_without_map_or_steering(differential):
    plan = resolve_runtime(differential, mode="robot", operation="manual")
    plan.require_supported()
    assert plan.feedback == ("Base", "Gamepad")
    assert plan.components == ("base", "joy", "visualization")
    assert not plan.restart_on_engage
    assert not {node.package for node in plan.nodes} & {"agilex_vehicle", "agilex_sim"}
    assert plan.operations == ("manual", "autonomy", "mapping")


def test_sensors_compose_with_base_and_use_configured_frames(differential):
    for kind, name in (("airy", "roof_lidar"), ("imu", "mounted_imu")):
        differential["sensors"].append(dict(name=name, type=kind, connection=sensor_connection(kind),
                                             x=.2, y=.1, z=.5, roll=0., pitch=0., yaw=90.))
    plan = resolve_runtime(differential, mode="robot", operation="manual")
    plan.require_supported()
    by_component = {node.component: node for node in plan.nodes}
    assert by_component["lidar"].parameters["frame_id"] == "roof_lidar"
    assert by_component["lidar"].parameters["difop_port"] == 7788
    assert by_component["imu"].package == "agilex_vehicle"  # reused WT905 driver
    assert by_component["imu"].parameters["frame_id"] == "mounted_imu"
    assert plan.feedback == ("Base", "Gamepad")  # sensor absence cannot gate manual input
    assert plan.components == ("base", "joy", "visualization")
    autonomy = resolve_runtime(differential, mode="robot", operation="autonomy")
    assert {"imu", "lidar", "localization"} <= set(autonomy.components)
    assert {"IMU", "LiDAR", "Pose"} <= set(autonomy.feedback)


def test_manual_profile_launches_left_stick_drive_and_preserves_custom_mapping(differential):
    for parameters in ({}, {"steering_axis": 0}, {"steering_axis": 3}):
        differential["hardware"]["parameters"] = parameters
        plan = resolve_runtime(differential, mode="robot", operation="manual")
        control = next(node for node in plan.nodes if node.name == "vehicle_control")
        assert control.parameters["throttle_axis"] == 1
        assert control.parameters["invert_throttle_axis"] is True
        assert control.parameters["steering_axis"] == parameters.get("steering_axis", 0)


def test_differential_autonomy_and_simulation_have_pose_feedback(differential):
    plan = resolve_runtime(differential, mode="robot", operation="autonomy")
    plan.require_supported()
    assert plan.feedback == ("Base", "Gamepad", "Pose")
    assert next(node for node in plan.nodes if node.component == "localization").package == "differential_drive"
    simulation = resolve_runtime(differential, mode="simulation")
    simulation.require_supported()
    assert simulation.feedback == ("Pose",)
    assert simulation.components == ("sim", "visualization")
    assert resolve_runtime(differential, mode="robot", operation="manual").mapping_problem


@pytest.mark.parametrize("operation", ["manual", "mapping"])
def test_switching_from_robot_to_simulation_selects_autonomy(differential, tmp_path, monkeypatch, operation):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    config = SessionConfig(vehicle_profile=save_profile(differential), mode="robot", operation=operation)
    simulation = config.updated(mode="simulation", operation=operation)
    assert simulation.operation == "autonomy"
    simulation.runtime.require_supported()


@pytest.mark.parametrize("settings", [{"max_rpm": 251.}, {"max_rpm": float("nan")},
                                      {"throttle_axis": True}, {"unknown": 1},
                                      {"gamepad_enable_button": 5}])
def test_driver_settings_are_typed_and_bounded(differential, settings):
    differential["hardware"]["parameters"] = settings
    with pytest.raises(ValueError):
        validate(differential)


@pytest.mark.parametrize("with_sensors", [False, True])
def test_manual_launch_and_session_use_same_plan_and_no_map(differential, tmp_path, monkeypatch, with_sensors):
    pytest.importorskip("launch")
    from launch import LaunchContext
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    if with_sensors:
        differential["sensors"] = load_profile(ROOT / "config/vehicles/diff_drive_robot.json")["sensors"]
    path = save_profile(differential)
    config = SessionConfig().updated(vehicle_profile=path, mode="robot", map_name="missing")
    assert config.operation == "manual"
    spec = importlib.util.spec_from_file_location("manual_launch", ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "Node", lambda **values: values)
    monkeypatch.setattr(module, "_supervise", lambda actions: actions)
    monkeypatch.setattr(module, "_resolve_map", lambda _: pytest.fail("Manual startup resolved a map"))
    context = LaunchContext()
    context.launch_configurations.update(dict(argument.split(":=", 1) for argument in config.arguments("all")))
    nodes = module._setup(context)
    assert {node["name"] for node in nodes} == {
        "vehicle_serial", "vehicle_control", "gamepad", "robot_state_publisher",
        *(["differential_state"] if with_sensors else [])}
    assert 'type="fixed"' in nodes[-1]["parameters"][0]["robot_description"]
    if with_sensors:
        context.launch_configurations["component"] = "imu"
        assert [node["name"] for node in module._setup(context)] == ["vehicle_imu"]


@pytest.mark.parametrize("with_sensors", [False, True])
def test_manual_start_checks_serial_only_and_snapshots_runtime(differential, tmp_path, monkeypatch, with_sensors):
    import agilex_bringup.session as session_module
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    if with_sensors:
        differential["sensors"] = load_profile(ROOT / "config/vehicles/diff_drive_robot.json")["sensors"]
    path = save_profile(differential)
    config = SessionConfig().updated(vehicle_profile=path, mode="robot")
    monkeypatch.setattr(session_module, "bring_up_can", lambda *_: pytest.fail("Manual startup touched CAN"))
    checked = []
    monkeypatch.setattr(session_module.os, "access", lambda path, _: checked.append(path) or path == "/dev/ttyACM0")
    session = Session(tmp_path)
    monkeypatch.setattr(session, "_preflight", lambda *_: None)
    launched = []
    monkeypatch.setattr(session, "_launch", launched.append)
    session.start(config)
    assert checked == ["/dev/ttyACM0"]
    assert launched == ["base", "joy", "visualization"]
    differential["hardware"]["parameters"]["max_rpm"] = 20.
    save_profile(differential, path)
    assert session.runtime_for(config).nodes[0].parameters["max_rpm"] == 150.
    assert load_profile(session.profile_snapshot)["hardware"]["parameters"]["max_rpm"] == 150.
    saved = json.loads((session.log_dir / "runtime.json").read_text())
    assert saved["feedback"] == ["Base", "Gamepad"]


def test_manual_mapping_and_sensor_check_still_require_configured_imu(tmp_path, monkeypatch):
    import agilex_bringup.session as session_module
    from agilex_bringup.session import RuntimeSensorCheck
    config = SessionConfig(mode="robot", vehicle_profile=str(ROOT / "config/vehicles/diff_drive_robot.json"))
    monkeypatch.setattr(session_module.os, "access", lambda path, _: path == "/dev/ttyACM0")
    with pytest.raises(RuntimeError, match="Device missing or inaccessible:.*usb-1a86"):
        Session(tmp_path).record_sensors(config)
    check = RuntimeSensorCheck(tmp_path, config, lambda _: False, timeout=0.)
    with pytest.raises(RuntimeError, match="Device missing or inaccessible:.*usb-1a86"):
        check.run()


def test_builder_can_select_registered_base_and_roundtrip_settings(tmp_path, monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(ROOT / "src/gui/agilex_app"))
    from agilex_app.qt import QtWidgets
    from agilex_app.vehicle_builder import VehicleBuilder
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    builder = VehicleBuilder()
    builder.dirty = False
    builder._new()
    builder.name.setText("Second differential robot")
    builder.kind.setCurrentIndex(builder.kind.findData("differential"))
    editor = builder.hardware
    editor.adapter.setCurrentIndex(editor.adapter.findData("esp32_serial"))
    editor.endpoint.setText("/dev/serial/by-id/second-robot")
    editor.parameter_fields["max_rpm"].setValue(75.)
    editor._change()
    assert builder._save()
    saved = load_profile(builder.path)
    assert saved["hardware"]["endpoint"] == "/dev/serial/by-id/second-robot"
    assert saved["hardware"]["parameters"]["max_rpm"] == 75.
    resolve_runtime(saved, mode="robot", operation="manual").require_supported()
    builder.close()
