"""Sensor autonomy and mapping contracts; no physical devices are opened."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agilex_bringup.session import RuntimeSensorCheck, Session, SessionConfig
from agilex_bringup.vehicle_profiles import load_profile, mapping_parameters, save_profile, sensor_connection
from agilex_bringup.vehicle_runtime import resolve_runtime

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def rig():
    profile = load_profile(ROOT / "config/vehicles/diff_drive_robot.json")
    profile["sensors"] = [dict(name=name, type=kind, connection=sensor_connection(kind),
                                x=.12, y=-.03, z=.7, roll=0., pitch=0., yaw=90.)
                          for kind, name in (("airy", "roof_lidar"), ("imu", "imu_link"))]
    return profile


def test_sensor_autonomy_has_one_pose_owner_and_requires_both_sensors(rig):
    plan = resolve_runtime(rig, mode="robot")
    plan.require_supported()
    assert plan.feedback == ("Base", "Gamepad", "Pose", "LiDAR", "IMU")
    assert not plan.mapping_problem
    state = next(node for node in plan.nodes if node.name == "differential_state")
    localizer = next(node for node in plan.nodes if node.name == "localization")
    assert state.parameters["velocity_only"]
    assert localizer.parameters["require_velocity"] and localizer.parameters["require_imu"]
    assert localizer.parameters["scan_matching_enabled"] and localizer.parameters["planar_mode"]
    manual = resolve_runtime(rig, mode="robot", operation="manual")
    assert manual.feedback == ("Base", "Gamepad")
    assert not any(node.name == "localization" for node in manual.nodes)
    assert next(node for node in manual.nodes if node.name == "differential_state").parameters["velocity_only"]
    simulation = resolve_runtime(rig, mode="simulation")
    assert not any(node.component in ("lidar", "imu", "localization") for node in simulation.nodes)


def test_measured_obstacle_calibration_reaches_differential_launch(monkeypatch):
    from launch import LaunchContext
    from agilex_bringup.vehicle_profiles import parameter_overrides
    path = ROOT / "config/vehicles/diff_drive_robot.json"
    profile = load_profile(path)
    overrides = parameter_overrides(profile)["obstacles"]
    assert overrides["ground_plane"] == pytest.approx([0., 0., 1., -.00875])
    assert len(overrides["self_return_boxes"]) == 12
    assert overrides["self_return_boxes"][:6] == pytest.approx([.395, .435, -.32, -.235, .075, .215])
    assert overrides["self_return_boxes"][6:] == pytest.approx([.395, .435, .235, .32, .075, .215])
    spec = importlib.util.spec_from_file_location("measured_obstacle_launch", ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "Node", lambda **values: values)
    monkeypatch.setattr(module, "_supervise", lambda actions: actions)
    monkeypatch.setattr(module, "_share", lambda *parts: "/".join(parts))
    config = SessionConfig().updated(vehicle_profile=str(path), mode="robot", operation="autonomy")
    context = LaunchContext()
    context.launch_configurations.update(dict(arg.split(":=", 1) for arg in config.arguments("lidar")))
    nodes = module._setup(context)
    parameters = next(node for node in nodes if node["name"] == "lidar_obstacles")["parameters"][-1]
    assert parameters["ground_plane"] == pytest.approx(overrides["ground_plane"])
    assert parameters["self_return_boxes"] == pytest.approx(overrides["self_return_boxes"])


def test_corrected_airy_profile_rejects_maps_using_legacy_projection(tmp_path):
    spec = importlib.util.spec_from_file_location("projection_launch", ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    profile = load_profile(ROOT / "config/vehicles/diff_drive_robot.json")
    with pytest.raises(RuntimeError, match="Select the map rebuilt"):
        module._check_lidar_projection(tmp_path, profile)
    (tmp_path / "map_metadata.yaml").write_text("lidar_projection_version: sdk_horizontal_0.01deg\n")
    module._check_lidar_projection(tmp_path, profile)


def test_imu_only_uses_dead_reckoning_and_cannot_map(rig):
    rig["sensors"] = rig["sensors"][1:]
    plan = resolve_runtime(rig, mode="robot")
    localizer = next(node for node in plan.nodes if node.name == "localization")
    assert not localizer.parameters["scan_matching_enabled"]
    assert "LiDAR" not in plan.feedback and "IMU" in plan.feedback
    assert plan.mapping_problem


def test_sensor_launch_requires_cloud_and_overrides_truck_geometry(rig, tmp_path, monkeypatch):
    from launch import LaunchContext
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    path = save_profile(rig)
    config = SessionConfig().updated(vehicle_profile=path, mode="robot", operation="autonomy")
    spec = importlib.util.spec_from_file_location("sensor_launch", ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "Node", lambda **values: values)
    monkeypatch.setattr(module, "_supervise", lambda actions: actions)
    monkeypatch.setattr(module, "_share", lambda *parts: "/".join(parts))
    monkeypatch.setattr(module, "_resolve_map", lambda _: tmp_path)
    context = LaunchContext()
    context.launch_configurations.update(dict(arg.split(":=", 1) for arg in config.arguments("localization")))
    with pytest.raises(RuntimeError, match="record and create a map"):
        module._setup(context)
    (tmp_path / "pointcloud_map.pcd").touch()
    (tmp_path / "map_metadata.yaml").write_text(
        "localization_mode: 2d\nparking:\n  wall_band_m: [0.275, 1.525]\n")
    nodes = module._setup(context)
    assert {node["name"] for node in nodes} == {"differential_state", "localization"}
    parameters = next(node for node in nodes if node["name"] == "localization")["parameters"][-1]
    assert parameters["self_filter_box"] == pytest.approx([-.24, .38, -.195, .195])
    assert parameters["map_pcd_path"] == str(tmp_path / "pointcloud_map.pcd")
    assert parameters["planar_mode"] and not parameters["trailer_filter_enabled"]
    assert parameters["scan_min_z_m"] == pytest.approx(.275)
    assert parameters["scan_max_z_m"] == pytest.approx(1.525)


def test_recording_from_autonomy_starts_manual_without_map(rig, tmp_path, monkeypatch):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    config = SessionConfig().updated(vehicle_profile=save_profile(rig), mode="robot", operation="autonomy")
    session = Session(tmp_path)
    started = []
    monkeypatch.setattr(session, "start", lambda config, components: started.append((config, components)))
    monkeypatch.setattr(session, "start_recording", lambda name: None)
    session.record_sensors(config)
    active, components = started[0]
    assert active.operation == "manual"
    assert {"base", "joy", "lidar", "imu", "visualization"} == set(components)
    assert not set(components) & {"localization", "planning", "control"}
    assert session.sensor_recording


def test_sensor_check_from_autonomy_needs_no_map(rig, tmp_path, monkeypatch):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    config = SessionConfig().updated(vehicle_profile=save_profile(rig), mode="robot", operation="autonomy")
    check = RuntimeSensorCheck(tmp_path, config, fresh=lambda _: True)
    started = []
    monkeypatch.setattr(check.session, "start", lambda config, **kwargs: started.append((config, kwargs)))
    assert check.run().startswith("Sending data")
    active, options = started[0]
    assert active.operation == "manual"
    assert "localization" not in options["components"]


def test_mapper_uses_recorded_calibration_not_default_hunter_mount(rig, tmp_path):
    spec = importlib.util.spec_from_file_location("sensor_mapper", ROOT / "scripts/offline_map.py")
    mapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mapper)
    (tmp_path / "vehicle_profile.json").write_text(json.dumps(rig))
    result = mapper.mapping_config(ROOT / "scripts/mapping.yaml", tmp_path)
    assert result["lidar_xyz_m"] == [.12, -.03, .7]
    assert result["imu_rpy_rad"] == pytest.approx([0., 0., np.pi / 2])
    assert result["truck_box_m"] == pytest.approx([-.24, .38, -.195, .195, 0., .28])
    assert result["fusion"]["require_wheel_yaw_for_bias"]
    assert result["fusion"]["flat_ground"]  # existing tuning retained
    rig["sensors"] = []
    with pytest.raises(ValueError, match="LiDAR and IMU"):
        mapping_parameters(rig)


def test_only_measured_encoder_pairs_publish_velocity():
    from agilex_msgs.msg import VelocityReport
    from differential_drive.kinematics import WheelOdometry
    from differential_drive.state_node import StateNode
    from builtin_interfaces.msg import Time
    reports = []
    source = SimpleNamespace(model=WheelOdometry(), velocity_pub=SimpleNamespace(publish=reports.append),
                             get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: Time())))
    import unittest.mock
    with unittest.mock.patch("differential_drive.state_node.time.monotonic", side_effect=[.1, .2, .3, .4, .5]):
        for left, right, valid in ((0., 0., True), (0., 0., True), (2., 0., True), (2., -2., True), (2., -2., False)):
            StateNode.feedback(source, SimpleNamespace(data=json.dumps(dict(
                LEFT_Feedback=left, RIGHT_Feedback=right, position_ok=valid))))
    assert len(reports) == 1 and isinstance(reports[0], VelocityReport)
    assert reports[0].longitudinal_velocity == pytest.approx(.1)
    assert reports[0].heading_rate == pytest.approx(0.)
    assert not source.model.ready


def test_explicit_mapping_correction_preserves_recorded_profile(rig, tmp_path):
    spec = importlib.util.spec_from_file_location("corrected_mapper", ROOT / "scripts/offline_map.py")
    mapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mapper)
    rig["hardware"]["parameters"]["right_feedback_sign"] = 1.
    recorded = tmp_path / "vehicle_profile.json"
    recorded.write_text(json.dumps(rig))
    original = recorded.read_bytes()
    rig["hardware"]["parameters"]["right_feedback_sign"] = -1.
    rig["sensors"][0].update(roll=-105., pitch=24., yaw=-96.)
    corrected = tmp_path / "corrected.json"
    corrected.write_text(json.dumps(rig))
    defaults = mapper.mapping_config(ROOT / "scripts/mapping.yaml", tmp_path)
    assert "wheel_velocity_remap" not in defaults
    result = mapper.mapping_config(ROOT / "scripts/mapping.yaml", tmp_path, corrected)
    assert result["lidar_rpy_rad"] == pytest.approx(np.deg2rad([-105., 24., -96.]))
    assert result["wheel_velocity_remap"]["recorded"]["right_feedback_sign"] == 1.
    assert result["wheel_velocity_remap"]["corrected"]["right_feedback_sign"] == -1.
    assert recorded.read_bytes() == original


def test_explicit_airy_projection_correction_uses_old_bag_snapshot(rig, tmp_path):
    spec = importlib.util.spec_from_file_location("airy_mapper", ROOT / "scripts/offline_map.py")
    mapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mapper)
    recorded = tmp_path / "vehicle_profile.json"
    recorded.write_text(json.dumps(rig))
    rig["sensors"][0]["lidar_projection_version"] = "sdk_horizontal_0.01deg"
    current = tmp_path / "current.json"
    current.write_text(json.dumps(rig))
    config = mapper.mapping_config(ROOT / "scripts/mapping.yaml", tmp_path, current)
    assert config["lidar_projection_version"] == "sdk_horizontal_0.01deg"
    assert Path(config["lidar_reprojection_calibration_file"]).is_file()
    assert "lidar_reprojection_calibration_file" not in mapper.mapping_config(ROOT / "scripts/mapping.yaml", tmp_path)


def test_localizer_rotates_imu_and_never_learns_pivot_as_bias():
    from agilex_localization.localization_node import LocalizationNode, _Stamped
    from sensor_msgs.msg import Imu
    from threading import Lock
    params = dict(gyro_bias_estimation=True)
    source = SimpleNamespace(_lock=Lock(), _param=params.__getitem__, _now_s=lambda: 3.,
                             _imu_rotation_for=lambda frame: np.diag([1., -1., -1.]),
                             _kinematic_yaw_rate=.5, _still_since_s=0., _gyro_bias=0.)
    imu = Imu()
    imu.angular_velocity.z = -.5
    LocalizationNode._on_imu(source, imu)
    assert source._imu_yaw_rate.value == .5
    LocalizationNode._update_gyro_bias(source, 0., 3.)
    assert source._gyro_bias == 0. and source._still_since_s is None
    source._kinematic_yaw_rate = 0.
    source._still_since_s = 0.
    source._imu_yaw_rate = _Stamped(.006, 3.)
    LocalizationNode._update_gyro_bias(source, 0., 3.)
    assert source._gyro_bias > 0.
    imu.angular_velocity.z = float("nan")
    LocalizationNode._on_imu(source, imu)
    assert source._imu_yaw_rate.value == .006


@pytest.mark.parametrize("stale", ["wheel", "imu", "match", "none"])
def test_localization_readiness_requires_fresh_measurements(stale):
    from agilex_localization.localization_node import LocalizationNode, _Stamped
    parameters = dict(require_velocity=True, require_imu=True, velocity_timeout_s=.5,
                      imu_timeout_s=.3, scan_match_timeout_s=2.)
    source = SimpleNamespace(_param=parameters.__getitem__, scan_matching_enabled=True,
        _speed=_Stamped(.1, 0. if stale == "wheel" else 3.),
        _imu_yaw_rate=_Stamped(.1, 0. if stale == "imu" else 3.),
        _last_accept_s=0. if stale == "match" else 3.)
    assert LocalizationNode._inputs_fresh(source, 3.1) is (stale == "none")
