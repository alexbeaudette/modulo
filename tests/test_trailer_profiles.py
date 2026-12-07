"""Profile-based trailer sessions retain simulation and reference contracts."""
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/bringup/agilex_bringup"), str(ROOT / "src/gui/agilex_app"),
               str(ROOT / "src/control/truck_trailer_mpc")]
from agilex_bringup.session import Session, SessionConfig
from agilex_bringup.vehicle_profiles import (TRAILER_TEMPLATE, load_profile, new_profile,
    parameter_overrides, robot_description, save_profile, validate)
from agilex_bringup.vehicle_runtime import resolve_runtime


@pytest.fixture
def rig():
    profile = new_profile()
    profile["name"] = "Workshop tractor with a custom trailer"
    profile["geometry"].update(wheelbase=1.2, length=2., rear_overhang=.3, width=.9)
    profile["hitch"].update(enabled=True, offset=.5)
    profile["trailer"] = {**TRAILER_TEMPLATE, "wheelbase": 3.4, "rear_overhang": .6,
                          "width": 1., "track_width": 1., "wheel_width": .2, "max_hitch_angle_deg": 72.}
    profile["limits"].update(forward_speed=.7, reverse_speed=.23, steering_angle_deg=32., acceleration=.3)
    return validate(profile)


def test_custom_rig_shares_geometry_limits_and_hitch_sign(rig):
    values = parameter_overrides(rig, trailer=True)
    from truck_trailer_mpc.core import load_controller_config
    from truck_trailer_mpc.vehicle_parameters import apply_vehicle_parameters
    tuning = load_controller_config()
    config = apply_vehicle_parameters(tuning, values["control"])
    assert config.geom.L1 == values["sim"]["wheel_base"] == values["paired_planning"]["l1"] == 1.2
    assert config.geom.L1c == values["sim"]["hitch_offset"] == values["viz"]["hitch_offset"] == .5
    assert config.geom.L2 == values["sim"]["trailer_wheelbase"] == values["paired_planning"]["l2"] == 3.4
    assert config.V1_min_mps == -.23 and config.V1_max_mps == .7
    assert config.umax == values["sim"]["max_steer"] == pytest.approx(math.radians(32))
    assert config.gamma_max_rad == values["sim"]["max_hitch_angle"] == pytest.approx(math.radians(72))
    assert config.N == tuning.N and config.Llook == tuning.Llook
    assert config.Q_fwd is tuning.Q_fwd and config.R is tuning.R
    assert values["paired_planning"]["trailer_width"] == values["obstacles"]["trailer_width"] == 1.2
    assert values["localization"]["trailer_filter_enabled"]
    assert values["localization"]["trailer_wheelbase_m"] == values["hitch"]["trailer_wheel_base"] == 3.4
    for static in (False, True):
        model = ET.fromstring(robot_description(rig, static=static, trailer=True))
        hitch = model.find("joint[@name='hitch']")
        assert hitch.get("type") == ("fixed" if static else "revolute")
        assert hitch.find("axis").get("xyz") == "0 0 -1"
        assert hitch.find("origin").get("xyz") == "-0.5 0 0"
        wheel = model.find("joint[@name='trailer_left_wheel_joint']/origin")
        assert float(wheel.get("xyz").split()[0]) == -3.4
    assert ET.fromstring(robot_description(rig)).find("joint[@name='hitch']") is None
    assert not parameter_overrides(rig)["localization"]["trailer_filter_enabled"]


@pytest.mark.parametrize("key,value", [("wheelbase", 0), ("width", -1), ("rear_overhang", float("nan")),
                                      ("track_width", True), ("max_hitch_angle_deg", 90)])
def test_malformed_trailers_are_rejected(rig, key, value):
    rig["trailer"][key] = value
    with pytest.raises(ValueError, match="Trailer"):
        validate(rig)


def test_trailer_runtime_requires_explicit_geometry_and_hitch(rig):
    plan = resolve_runtime(rig, trailer=True)
    plan.require_supported()
    assert plan.components == ("tf", "sim", "visualization")
    assert plan.feedback == ("Pose", "Steering", "Hitch angle")
    assert not plan.connections  # no hardware is required for this simulation
    rig["hitch"]["enabled"] = False
    assert "rear hitch" in resolve_runtime(rig, trailer=True).problem
    rig["trailer"] = None
    assert "Configure a trailer" in resolve_runtime(rig, trailer=True).problem
    resolve_runtime(rig, trailer=False).require_supported()


def test_hunter_hitch_estimator_checks_mounting_and_mapping_uses_saved_trailer():
    from agilex_bringup.vehicle_profiles import mapping_parameters
    profile = load_profile(ROOT / "config/vehicles/agilex_hunter_2.json")
    resolve_runtime(profile, mode="robot", trailer=True).require_supported()
    profile["trailer"]["wheelbase"] = 5.
    radius = mapping_parameters(profile)["trailer_exclusion_radius_m"]
    assert radius > profile["hitch"]["offset"] + 5. + profile["trailer"]["rear_overhang"]
    profile["sensors"][0]["yaw"] = 90.
    assert "forward-facing" in resolve_runtime(profile, mode="robot", trailer=True).problem
    resolve_runtime(profile, mode="simulation", trailer=True).require_supported()


def test_observation_and_engage_use_the_same_frozen_trailer(rig, tmp_path, monkeypatch):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    path = save_profile(rig)
    config = SessionConfig(vehicle_profile=path, trailer=True)
    session = Session(tmp_path)
    launched = []
    monkeypatch.setattr(session, "_preflight", lambda *_args, **_kw: None)
    def launch(component, **_kw):
        launched.append(component)
        session.processes[component] = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(session, "_launch", launch)
    session.start(config)
    assert launched == ["tf", "sim", "visualization"]
    rig["trailer"]["wheelbase"] = 5.
    save_profile(rig, path)
    session.run()
    assert launched[-2:] == ["control", "planning"]
    assert load_profile(session.profile_snapshot)["trailer"]["wheelbase"] == 3.4
    assert f"vehicle_profile:={session.profile_snapshot}" in session._arguments("control")
    assert "Hitch angle" in session.runtime_for(config).feedback


@pytest.mark.parametrize("controller", ["truck_trailer_mpc", "truck_trailer_lqr"])
def test_launch_restores_trailer_nodes_with_custom_profile(rig, tmp_path, monkeypatch, controller):
    from launch import LaunchContext
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    spec = importlib.util.spec_from_file_location("trailer_launch", ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    monkeypatch.setattr(launch, "Node", lambda **kw: kw)
    monkeypatch.setattr(launch, "_supervise", lambda actions: actions)
    monkeypatch.setattr(launch, "_share", lambda *parts: "/".join(parts))
    monkeypatch.setattr(launch, "_resolve_map", lambda _: ROOT / "maps/lab_T_map_oct_21")
    context = LaunchContext()
    context.launch_configurations.update(dict(argument.split(":=", 1) for argument in
        SessionConfig(vehicle_profile=save_profile(rig), trailer=True, controller=controller).arguments("all")))
    context.launch_configurations["planner_param_file"] = ""
    nodes = {node["name"]: node for node in launch._setup(context)}
    assert set(nodes) == {"planner", controller, "agilex_sim", "robot_state_publisher", "goal_state_publisher",
                          "map_cloud_publisher", "agilex_viz"}
    assert nodes["planner"]["package"] == "planner" and nodes["planner"]["executable"] == "v5_planner"
    assert nodes["planner"]["parameters"][-1]["l2"] == 3.4
    assert nodes[controller]["parameters"][-1]["trailer_length_m"] == 3.4
    assert nodes["agilex_sim"]["parameters"][-1]["trailer_enabled"]
    assert nodes["agilex_viz"]["parameters"][-1]["trailer_wheelbase"] == 3.4
    goal = ET.fromstring(nodes["goal_state_publisher"]["parameters"][0]["robot_description"])
    assert all(joint.get("type") == "fixed" for joint in goal.findall("joint"))
    assert goal.find("joint[@name='hitch']") is not None


@pytest.mark.parametrize("speed,expected", [(.9, .7), (-.9, -.23)])
@pytest.mark.parametrize("attached", [False, True])
def test_straight_line_launch_preserves_direction_and_profile_limits(rig, tmp_path, monkeypatch, speed, expected, attached):
    from launch import LaunchContext
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    spec = importlib.util.spec_from_file_location("smoke_launch", ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    monkeypatch.setattr(launch, "Node", lambda **kw: kw)
    monkeypatch.setattr(launch, "_supervise", lambda actions: actions)
    monkeypatch.setattr(launch, "_resolve_map", lambda _: tmp_path)
    parameters = tmp_path / "smoke.yaml"
    parameters.write_text(f"/planner:\n  ros__parameters:\n    velocity_mps: {speed}\n")
    context = LaunchContext()
    context.launch_configurations.update(vehicle_profile=save_profile(rig), component="planning", sim="true",
        trailer=str(attached).lower(), planner="straight_line_planner", map="test", planner_param_file=str(parameters))
    values = launch._setup(context)[0]["parameters"][-1]
    assert values["velocity_mps"] == expected
    assert values["l2"] == (3.4 if attached else 0.)


def test_builder_adds_previews_saves_and_reopens_trailer(tmp_path, monkeypatch):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from agilex_app.qt import QtWidgets
    from agilex_app.vehicle_builder import VehicleBuilder
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    builder = VehicleBuilder()
    builder.trailer_enabled.setChecked(True)
    builder.trailer_fields["wheelbase"].setValue(3.4)
    builder.tabs.setCurrentWidget(builder.trailer_page)
    assert builder.profile["hitch"]["enabled"]
    assert builder.preview_stack.currentWidget() is builder.trailer_preview
    assert not builder.trailer_preview.error
    assert "trailer_deck" in {part[0] for part in builder.trailer_preview.visuals}
    assert builder._save()
    reopened = VehicleBuilder(builder.path)
    assert reopened.trailer_enabled.isChecked()
    assert reopened.trailer_fields["wheelbase"].value() == 3.4
    resolve_runtime(load_profile(builder.path), trailer=True).require_supported()
    builder.close()
    reopened.close()
