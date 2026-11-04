"""No selected vehicle is implicit: the app and launcher use saved profiles only."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/bringup/agilex_bringup"))
from agilex_bringup.session import Session, SessionConfig
from agilex_bringup.vehicle_profiles import available_profiles, load_profile, new_profile, save_profile, parameter_overrides
from agilex_bringup.vehicle_runtime import resolve_runtime


def test_empty_selection_and_empty_catalog_do_not_create_a_vehicle(tmp_path, monkeypatch):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    assert available_profiles() == []
    with pytest.raises(ValueError, match="Select a saved vehicle"):
        load_profile("")
    config = SessionConfig()
    assert config.kinematics == config.planner == config.controller == ""
    assert config.runtime.components == ()
    session = Session(tmp_path)
    monkeypatch.setattr(session, "_preflight", lambda *_: pytest.fail("An unselected vehicle reached launch"))
    with pytest.raises(RuntimeError, match="Select a saved vehicle"):
        session.start(config)
    assert not session.processes
    assert not new_profile()["sensors"]
    assert new_profile()["hardware"]["transport"] == "none"
    assert not new_profile()["hitch"]["enabled"]


def test_arbitrary_profile_identity_does_not_change_capabilities(tmp_path, monkeypatch):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    for source in ("agilex_hunter_2.json", "diff_drive_robot.json"):
        profile = load_profile(ROOT / "config/vehicles" / source)
        expected = resolve_runtime(profile, mode="robot", operation="autonomy")
        profile["name"] = "Completely different robot"
        profile["description"] = ""
        path = save_profile(profile)
        assert resolve_runtime(load_profile(path), mode="robot", operation="autonomy") == expected
        selected = SessionConfig().updated(vehicle_profile=path)
        assert selected.vehicle_profile == path
        assert not selected.updated(vehicle_profile="").runtime.components


def test_generic_ackermann_geometry_reaches_every_motion_and_filter_adapter():
    profile = new_profile()
    profile["geometry"].update(length=2., wheelbase=1.2, rear_overhang=.3, width=.8)
    overrides = parameter_overrides(profile)
    assert overrides["sim"]["wheel_base"] == overrides["control"]["wheel_base"] == 1.2
    assert overrides["planning"]["vehicle.length"] == pytest.approx(2.)
    assert overrides["localization"]["self_filter_box"] == [-.3, 1.7, -.4, .4]
    assert not overrides["localization"]["trailer_filter_enabled"]
    assert overrides["obstacles"]["truck_front_overhang"] == pytest.approx(.5)


def test_profile_motion_defaults_are_not_overridden_by_session_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    profile = new_profile()
    profile["limits"]["steering_delay"] = .37
    path = save_profile(profile)
    assert SessionConfig(vehicle_profile=path).steer_delay_s == .37
    assert SessionConfig().updated(vehicle_profile=path).steer_delay_s == .37


def test_manager_starts_without_vehicle_or_stale_goal(tmp_path):
    import rclpy
    from agilex_bringup.session_node import SessionManager
    rclpy.init()
    node = SessionManager(tmp_path)
    try:
        node.publish_status(force=True)
        assert node.config.vehicle_profile == ""
        assert not node.ready()
        assert not node._last_status.ready
        assert node._last_status.planners == node._last_status.controllers == node._last_status.feedback == []
        assert "saved vehicle profile" in node._last_status.runtime_problem
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_ackermann_and_differential_profiles_share_sensor_adapters():
    from agilex_bringup.vehicle_profiles import sensor_connection
    from agilex_bringup.vehicle_runtime import sensor_nodes
    profile = load_profile(ROOT / "config/vehicles/agilex_hunter_2.json")
    sensor = profile["sensors"][0]
    sensor["type"], sensor["name"] = "airy", "roof_sensor"
    sensor["connection"] = sensor_connection("airy")
    plan = resolve_runtime(profile, mode="robot")
    plan.require_supported()
    assert next(n for n in plan.nodes if n.component == "lidar").parameters["frame_id"] == "roof_sensor"
    expected = sensor_nodes(profile)
    profile["kinematics"] = "differential"
    assert sensor_nodes(profile) == expected


@pytest.mark.parametrize("component", ["all", "tf", "sim", "can", "control"])
def test_launch_requires_profile_before_resolving_packages_or_devices(component, monkeypatch):
    from launch import LaunchContext
    spec = importlib.util.spec_from_file_location("profile_only_launch", ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context = LaunchContext()
    context.launch_configurations.update(component=component, sim="true", trailer="false")
    monkeypatch.setattr(module, "_share", lambda *_: pytest.fail("Resolved a package before selecting a vehicle"))
    with pytest.raises(RuntimeError, match="saved vehicle profile"):
        module._setup(context)


def test_terminal_launcher_requires_profile_and_uses_differential_components():
    script = str(ROOT / "launch_terminals.sh")
    result = subprocess.run([script, "sim", "--dry-run"], capture_output=True, text=True)
    assert result.returncode and "saved vehicle profile" in result.stderr
    output = subprocess.check_output([script, "sim", "--dry-run",
        f"vehicle_profile:={ROOT / 'config/vehicles/diff_drive_robot.json'}"], text=True)
    assert [line.split(":", 1)[0] for line in output.splitlines()] == ["sim", "visualization", "control", "planning"]
    assert "can_interface" not in output and "imu_port" not in output
