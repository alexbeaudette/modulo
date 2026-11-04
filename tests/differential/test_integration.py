"""Profile propagation and launch contracts, independent of physical hardware."""
import importlib.util
from pathlib import Path

import pytest

from agilex_bringup.session import SessionConfig
from agilex_bringup.vehicle_profiles import load_profile, parameter_overrides, save_profile

ROOT = Path(__file__).resolve().parents[2]


def test_builder_edits_reach_planner_controller_odometry_and_simulation(tmp_path, monkeypatch):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    profile = load_profile(ROOT / "config/vehicles/diff_drive_robot.json")
    profile["geometry"].update(track_width=.7, wheel_radius=.12, length=.9, rear_overhang=.3)
    profile["limits"].update(forward_speed=.25, yaw_rate_deg_s=60., acceleration=.3)
    path = save_profile(profile)
    config = SessionConfig().updated(vehicle_profile=path, mode="robot")
    assert config.operation == "manual"
    config = config.updated(mode="simulation")
    assert config.operation == "autonomy"
    assert config.planner == "differential_planner"
    assert config.controller == "differential_controller"
    overrides = parameter_overrides(profile)
    for group in ("planning", "control", "state"):
        assert overrides[group]["track_width"] == .7
        assert overrides[group]["wheel_radius"] == .12
        assert overrides[group]["rear_overhang"] == .3
    assert overrides["state"]["max_speed"] == overrides["control"]["max_speed"] == .25
    assert config.runtime.nodes[0].parameters["track_width"] == .7
    assert config.runtime.feedback == ("Pose",)


def test_menu_contains_only_saved_profiles():
    from agilex_bringup.vehicle_profiles import available_profiles
    entries = available_profiles()
    assert all(path and Path(path).is_file() for _, path in entries)
    assert len([label for label, _ in entries if "Hunter" in label]) == 1
    assert any(label == "AgileX Hunter 2.0" and path.endswith("agilex_hunter_2.json") for label, path in entries)


def test_robot_command_mapping_reverses_translation_and_preserves_observed_turn_direction():
    from agilex_bringup.vehicle_runtime import resolve_runtime, driver_settings
    from differential_drive.kinematics import Geometry
    from vehicle_serial.control import physical_to_wire

    profile = load_profile(ROOT / "config/vehicles/diff_drive_robot.json")
    runtime = resolve_runtime(profile, mode="robot", operation="autonomy")
    selector = next(node for node in runtime.nodes if node.name == "vehicle_control")
    mapping = {key: selector.parameters[key] for key in ("swap_wheels", "left_command_sign", "right_command_sign")}
    state = parameter_overrides(profile)["state"]
    assert state["swap_wheels"] is True
    assert state["left_feedback_sign"] == state["right_feedback_sign"] == -1.
    geometry = Geometry(**{key: state[key] for key in Geometry.__dataclass_fields__})
    # User observed backward translation; session IMU showed the requested
    # positive rotation. Fix translation while retaining that rotation sense.
    forward = physical_to_wire(*geometry.rpm(.2, 0.), **mapping)
    assert forward[0] < 0 and forward[1] < 0
    spin = geometry.rpm(0., .5)
    assert physical_to_wire(*spin, **mapping) == pytest.approx(physical_to_wire(*spin))
    # Previously saved custom mappings keep their behaviour until overridden.
    assert driver_settings(dict(adapter="esp32_serial", parameters={"swap_wheels": False}))["swap_command_wheels"] is False


@pytest.mark.parametrize("simulation", [True, False])
def test_launch_selects_differential_nodes_without_ackermann_components(tmp_path, monkeypatch, simulation):
    pytest.importorskip("launch")
    from launch import LaunchContext
    profile_path = str(ROOT / "config/vehicles/diff_drive_robot.json")
    config = SessionConfig().updated(vehicle_profile=profile_path, mode="simulation" if simulation else "robot",
                                     operation="autonomy")
    spec = importlib.util.spec_from_file_location("differential_launch", ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "Node", lambda **values: values)
    monkeypatch.setattr(module, "_supervise", lambda actions: actions)
    monkeypatch.setattr(module, "_share", lambda *parts: "/".join(parts))
    (tmp_path / "pointcloud_map.pcd").touch()
    (tmp_path / "lanelet2_map.osm").touch()
    (tmp_path / "map_metadata.yaml").write_text("localization_mode: 2d\nlidar_projection_version: sdk_horizontal_0.01deg\n")
    monkeypatch.setattr(module, "_resolve_map", lambda _: tmp_path)
    context = LaunchContext()
    context.launch_configurations.update(dict(argument.split(":=", 1) for argument in config.arguments("all")))
    nodes = module._setup(context)
    names = {node["name"] for node in nodes}
    assert {"differential_state", "planner", "differential_controller", "agilex_viz"} <= names
    assert not names & {"agilex_sim", "hunter_can", "truck_mpc"}
    control = next(node for node in nodes if node["name"] == "differential_controller")
    assert control["parameters"][-1]["require_session"] is not simulation
    if not simulation:
        assert {"vehicle_serial", "vehicle_control", "gamepad", "vehicle_lidar", "vehicle_imu", "localization"} <= names
        assert control["parameters"][-1]["require_lidar"]
    else:
        assert not names & {"vehicle_serial", "vehicle_control", "gamepad", "vehicle_lidar", "vehicle_imu", "localization"}
