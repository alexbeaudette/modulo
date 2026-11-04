"""The saved Hunter uses profile settings throughout selection, launch and runs."""
import importlib.util
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/bringup/agilex_bringup"))
from agilex_bringup.session import Session, SessionConfig
from agilex_bringup.vehicle_profiles import available_profiles, load_profile, save_profile
from agilex_bringup.vehicle_runtime import resolve_runtime

PROFILE = ROOT / "config/vehicles/agilex_hunter_2.json"


def test_hunter_is_a_saved_selectable_vehicle_with_ackermann_controllers():
    assert ("AgileX Hunter 2.0", str(PROFILE)) in available_profiles()
    config = SessionConfig().updated(vehicle_profile=str(ROOT / "config/vehicles/diff_drive_robot.json"))
    config = config.updated(vehicle_profile=str(PROFILE), mode="robot")
    assert config.kinematics == "ackermann"
    assert config.operation == "autonomy"
    assert config.planner == "truck_hybrid_astar"
    assert config.controller == "truck_mpc"
    config.runtime.require_supported()
    assert config.runtime.restart_on_engage == ("can",)
    assert config.runtime.engage_feedback == ("CAN", "Steering")
    assert set(config.runtime.feedback) == {"Pose", "Steering", "LiDAR", "IMU"}
    assert config.runtime.check_backend == "runtime"
    assert "vehicle_serial" not in {node.package for node in config.runtime.nodes}


def test_hunter_session_checks_and_snapshots_its_own_connections(tmp_path, monkeypatch):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    profile = load_profile(PROFILE)
    profile["hardware"]["endpoint"] = "can7"
    profile["sensors"][1]["connection"]["endpoint"] = "/dev/hunter_imu"
    path = save_profile(profile)
    config = SessionConfig(vehicle_profile=path, mode="robot", trailer=False, planner="truck_hybrid_astar",
                           can_interface="can9", imu_port="/dev/wrong_imu")
    session = Session(tmp_path)
    checked_can, checked_serial = [], []
    monkeypatch.setattr("agilex_bringup.session.bring_up_can", checked_can.append)
    monkeypatch.setattr("agilex_bringup.session.os.access", lambda path, mode: checked_serial.append(path) or True)
    monkeypatch.setattr(session, "_preflight", lambda *_: None)
    monkeypatch.setattr(session, "_launch", lambda *_: None)
    session.start(config)
    assert checked_can == ["can7"]
    assert checked_serial == ["/dev/hunter_imu"]
    profile["hardware"]["endpoint"] = "can8"
    save_profile(profile, path)
    assert load_profile(session.profile_snapshot)["hardware"]["endpoint"] == "can7"
    assert f"vehicle_profile:={session.profile_snapshot}" in session._arguments("can")


@pytest.mark.parametrize("sim", [False, True])
def test_hunter_launch_uses_profile_connections_limits_and_sensor_transforms(tmp_path, monkeypatch, sim):
    from launch import LaunchContext
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    profile = load_profile(PROFILE)
    profile["hardware"]["endpoint"] = "can7"
    profile["limits"]["forward_speed"] = .2
    profile["sensors"][0]["z"] = .6
    profile["sensors"][1]["connection"].update(endpoint="/dev/hunter_imu", baud_rate=9600)
    path = save_profile(profile)
    spec = importlib.util.spec_from_file_location("hunter_profile_launch", ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    monkeypatch.setattr(launch, "Node", lambda **kwargs: kwargs)
    monkeypatch.setattr(launch, "_supervise", lambda actions: actions)
    monkeypatch.setattr(launch, "_share", lambda *parts: "/".join(parts))
    monkeypatch.setattr(launch, "_resolve_map", lambda _: ROOT / "maps/lab_T_map_oct_21")
    context = LaunchContext()
    context.launch_configurations.update(vehicle_profile=path, sim=str(sim).lower(), trailer="false",
        component="all", map="lab_T_map_oct_21", planner="truck_hybrid_astar", controller="truck_mpc",
        planner_param_file="", rviz="false", joy="false", receive_only="true", localization="scan_matching")
    nodes = [node for node in launch._setup(context) if isinstance(node, dict)]
    by_name = {node["name"]: node for node in nodes}
    assert sum(node["name"] == "robot_state_publisher" for node in nodes) == 1
    model = ET.fromstring(by_name["robot_state_publisher"]["parameters"][0]["robot_description"])
    assert model.find("joint[@name='lidar_joint']/origin").get("xyz") == "0.82 0.0 0.6"
    assert by_name["truck_mpc"]["parameters"][-1]["max_speed_mps"] == .2
    assert by_name["planner"]["parameters"][-1]["speed.max_speed_forward"] == .2
    if sim:
        assert by_name["agilex_sim"]["parameters"][-1]["max_speed"] == .2
        assert "hunter_can" not in by_name
    else:
        can = by_name["hunter_can"]["parameters"][-1]
        assert can["can_interface"] == "can7" and can["receive_only"] is True
        assert can["max_speed_mps"] == .2
        imu = by_name["vehicle_imu"]["parameters"][-1]
        assert imu["port"] == "/dev/hunter_imu" and imu["baud"] == 9600
        assert "config_path" in by_name["vehicle_lidar"]["parameters"][-1]


def test_hunter_missing_sensors_and_unsupported_helios_settings_are_explained():
    profile = load_profile(PROFILE)
    profile["sensors"][0]["connection"]["port"] = 1234
    assert "6699/7788" in resolve_runtime(profile, mode="robot").problem
    profile["sensors"] = []
    assert "requires configured LiDAR and IMU" in resolve_runtime(profile, mode="robot").problem


def test_hunter_profile_roundtrips_through_vehicle_builder(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    sys.path.insert(0, str(ROOT / "src/gui/agilex_app"))
    from agilex_app.qt import QtWidgets
    from agilex_app.vehicle_builder import VehicleBuilder
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    path = save_profile(load_profile(PROFILE))
    builder = VehicleBuilder(path)
    assert builder.hardware.adapter.currentData() == "hunter_can"
    builder.hardware.endpoint.setText("can7")
    builder.hardware._change()
    assert builder._save()
    builder.close()
    reopened = VehicleBuilder(path)
    assert reopened.hardware.endpoint.text() == "can7"
    assert "Hunter CAN" in reopened.stack.text()
    runtime = resolve_runtime(reopened.profile, mode="robot")
    runtime.require_supported()
    assert runtime.nodes[0].parameters["can_interface"] == "can7"
    reopened.close()
