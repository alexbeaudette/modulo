"""Workflow regressions: no hardware or graphical display required."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mapper = load(ROOT / "scripts/offline_map.py", "mapper")
LAUNCHER = ROOT / "launch_terminals.sh"
VEHICLE = str(ROOT / "config/vehicles/agilex_hunter_2.json")


@pytest.mark.parametrize("metadata,expected", [
    (None, {}),
    ("localization_mode: 3d\nparking:\n  wall_band_m: [.25, 1.5]\n", {}),
    ("localization_mode: 2d\n", dict(planar_mode=True, scan_min_z_m=0., scan_max_z_m=2.)),
    ("localization_mode: 2d\nparking:\n  wall_band_m: [.275, 1.525]\n",
     dict(planar_mode=True, scan_min_z_m=.275, scan_max_z_m=1.525)),
])
def test_localization_uses_map_wall_heights(tmp_path, metadata, expected):
    launch = load(ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py", "wall_band_launch")
    if metadata is not None:
        (tmp_path / "map_metadata.yaml").write_text(metadata)
    assert launch._map_localization_parameters(tmp_path) == expected
    # Loading one generated map must not change defaults for another map.
    assert launch.LOCALIZATION_PROFILES["2d"]["scan_min_z_m"] == 0.


@pytest.mark.parametrize("band", ["[1.5, .25]", "[.25, .25]", "[.nan, 1.5]", "[.25, .inf]", "[.25]", "bad"])
def test_localization_rejects_invalid_map_wall_heights(tmp_path, band):
    launch = load(ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py", "bad_wall_band_launch")
    (tmp_path / "map_metadata.yaml").write_text(f"localization_mode: 2d\nparking:\n  wall_band_m: {band}\n")
    with pytest.raises(RuntimeError, match="wall_band_m"):
        launch._map_localization_parameters(tmp_path)


def test_mapping_header_timing_survives_recorder_stall():
    origin = 1_792_611_950_000_000_000
    # Recorder stalls for 0.7 s, then drains scans acquired every 0.1 s.
    received = [origin, origin + 737_000_000, origin + 737_200_000]
    stamps = []
    for index, receive in enumerate(received):
        stamp = origin + index * 100_000_000
        sec, nanosec = divmod(stamp, 1_000_000_000)
        message = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec)))
        stamps.append(mapper.message_stamp(message, receive, "header"))
        assert mapper.message_stamp(message, receive, "receive") == receive
    np.testing.assert_array_equal(np.diff(stamps), [100_000_000, 100_000_000])


@pytest.mark.parametrize("stamp", [0, 1_000_000_000, 20_000_000_000])
def test_mapping_rejects_headers_on_different_clock(stamp):
    sec, nanosec = divmod(stamp, 1_000_000_000)
    message = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec)))
    with pytest.raises(ValueError, match="recorder clock"):
        mapper.message_stamp(message, 10_000_000_000, "header")


def test_sensor_launch_is_passive_profile_driven_and_has_no_planner():
    output = subprocess.check_output([str(LAUNCHER), "sensors", "--dry-run", f"vehicle_profile:={VEHICLE}"], text=True)
    assert [line.split(":", 1)[0] for line in output.splitlines()] == ["tf", "can", "lidar", "imu"]
    assert "receive_only:=true" in output and "vehicle_profile:=" in output


def test_sim_avoids_hardware_and_preserves_space_in_map_argument():
    output = subprocess.check_output([str(LAUNCHER), "sim", "--dry-run", f"vehicle_profile:={VEHICLE}", "map:=/tmp/a map"], text=True)
    assert [line.split(":", 1)[0] for line in output.splitlines()] == ["tf", "sim", "visualization", "control", "planning"]
    assert "map:=/tmp/a\\ map" in output


def test_launcher_rejects_profile_override():
    result = subprocess.run([str(LAUNCHER), "mapping", "--dry-run", "receive_only:=false"], capture_output=True)
    assert result.returncode == 2


def test_voxels_keep_negative_coordinates_separate():
    cloud = mapper.VoxelCloud(0.1)
    cloud.add(np.array([[-0.01, 0, 0], [0.01, 0, 0], [0.03, 0, 0], [0.11, 0, 0]]))
    assert len(cloud.points()) == 3
    with pytest.raises(ValueError):
        mapper.VoxelCloud(0)


def test_pcd_is_readable_by_existing_localization(tmp_path):
    pcd = load(ROOT / "src/localization/agilex_localization/agilex_localization/pcd_io.py", "pcd")
    expected = np.array([[-1.5, 0, 0.305], [4, 2, 3]], dtype=np.float32)
    path = tmp_path / "cloud.pcd"
    mapper.write_pcd(path, expected)
    np.testing.assert_allclose(pcd.load_pcd_xyz(path), expected)


def test_cloud_filter_uses_recorded_mounting_and_drops_robot():
    config = dict(lidar_xyz_m=[1, 0, 0.5], lidar_rpy_rad=[0, 0, 0],
                  min_range_m=0, max_range_m=10, truck_box_m=[0, 2, -1, 1, 0, 1],
                  trailer_exclusion_radius_m=3.8)
    points = mapper.filter_cloud(np.array([[0, 0, 0], [2, 0, 0], [np.nan, 0, 0]]), config)
    np.testing.assert_allclose(points, [[3, 0, 0.5]])


@pytest.mark.parametrize("elapsed,remaining", [(0.0, 80.0), (4.0, 76.0), (76.0, 4.0), (80.0, 0.0)])
def test_operator_filter_removes_nearby_start_stop_returns(elapsed, remaining):
    points = np.array([[0.6, -0.35, 0.8], [0.0, 1.4, 1.0], [2.0, 0.0, 0.8]])
    config = dict(operator_exclusion_radius_m=1.5, operator_window_s=5.0)
    np.testing.assert_array_equal(mapper.filter_operator_returns(points, config, elapsed, remaining), points[2:])


def test_operator_filter_preserves_midrun_obstacles_and_can_be_disabled():
    points = np.array([[0.6, -0.35, 0.8], [2.0, 0.0, 0.8]])
    config = dict(operator_exclusion_radius_m=1.5, operator_window_s=5.0)
    np.testing.assert_array_equal(mapper.filter_operator_returns(points, config, 20.0, 60.0), points)
    for disabled in ({}, dict(config, operator_window_s=0), dict(config, operator_exclusion_radius_m=0)):
        np.testing.assert_array_equal(mapper.filter_operator_returns(points, disabled, 0.0, 80.0), points)
    with pytest.raises(ValueError, match="Operator exclusion"):
        mapper.filter_operator_returns(points, dict(config, operator_window_s=-1), 0.0, 80.0)


@pytest.mark.parametrize("component", ["tf", "can", "imu", "lidar", "control", "sim", "joy"])
def test_independent_components_do_not_need_a_map(component, monkeypatch, tmp_path):
    from launch import LaunchContext
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))
    launch = load(ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py", "test_launch")
    monkeypatch.setattr(launch, "_resolve_map", lambda _: pytest.fail("unrelated map was accessed"))
    monkeypatch.setattr(launch, "_share", lambda package, *parts: str(tmp_path / package / Path(*parts)))
    context = LaunchContext()
    context.launch_configurations.update(dict(component=component, sim="true" if component == "sim" else "false",
                                              trailer="false", vehicle_profile=VEHICLE, controller="auto", rviz="false", joy="true", receive_only="true",
                                              can_interface="can0", imu_port="/dev/null"))
    assert launch._setup(context)


@pytest.mark.parametrize("delay", ["", "0.0", "0.2"])
def test_sim_steering_delay_launch_override(delay, monkeypatch, tmp_path):
    from launch import LaunchContext

    launch = load(ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py", "test_delay_launch")
    monkeypatch.setattr(launch, "_share", lambda *parts: str(tmp_path / "sim.param.yaml"))
    monkeypatch.setattr(launch, "_supervise", lambda actions: actions)
    monkeypatch.setattr(launch, "Node", lambda **kwargs: kwargs)
    context = LaunchContext()
    context.launch_configurations.update(dict(component="sim", sim="true", trailer="false", vehicle_profile=VEHICLE,
                                             rviz="false", steer_delay_s=delay))
    actions = launch._setup(context)
    assert len(actions) == 1
    overrides = actions[0]["parameters"][-1]
    if delay:
        assert overrides["steer_delay_s"] == float(delay)
    else:
        assert overrides["steer_delay_s"] == .09  # selected profile supplies its delay


@pytest.mark.parametrize("trailer,controller", [
    (False, "truck_mpc"), (True, "truck_trailer_mpc"),
    (False, "truck_lqr"), (True, "truck_trailer_lqr")])
def test_controller_selection_starts_exactly_one_compatible_controller(trailer, controller, monkeypatch, tmp_path):
    from launch import LaunchContext
    from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
    from launch_ros.actions import Node

    launch = load(ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py", "controller_launch")
    monkeypatch.setattr(launch, "_share", lambda package, *parts: str(tmp_path / package / Path(*parts)))
    context = LaunchContext()
    context.launch_configurations.update(component="control", sim="false", trailer=str(trailer).lower(),
                                         controller="auto", vehicle_profile=VEHICLE)
    if trailer:
        with pytest.raises(RuntimeError, match="profile-based trailer"):
            launch._setup(context)
        return
    for selected in ("auto", controller):
        context.launch_configurations["controller"] = selected
        nodes = [action for action in launch._setup(context) if isinstance(action, Node)]
        assert len(nodes) == 1
        expected = ("truck_trailer_mpc" if trailer else "truck_mpc") if selected == "auto" else controller
        assert perform_substitutions(context, normalize_to_list_of_substitutions(nodes[0].node_package)) == expected
        assert perform_substitutions(context, normalize_to_list_of_substitutions(nodes[0].node_executable)) == expected
    for incompatible in (("truck_mpc", "truck_lqr") if trailer else ("truck_trailer_mpc", "truck_trailer_lqr")):
        context.launch_configurations["controller"] = incompatible
        with pytest.raises(RuntimeError, match="incompatible"):
            launch._setup(context)


@pytest.mark.parametrize("controller", ["truck_mpc", "truck_lqr"])
@pytest.mark.parametrize("planner,reference_format,topic", [
    ("truck_hybrid_astar", "hybrid_astar", "/planning/hybrid_astar/trajectory"),
    ("straight_line_planner", "agilex", "/planning/planner/trajectory"),
    ("planner", "agilex", "/planning/planner/trajectory")])
def test_truck_controller_receives_selected_planner_format(controller, planner, reference_format, topic,
                                                          monkeypatch, tmp_path):
    from launch import LaunchContext

    launch = load(ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py", "reference_launch")
    monkeypatch.setattr(launch, "_share", lambda package, *parts: str(tmp_path / package / Path(*parts)))
    monkeypatch.setattr(launch, "_supervise", lambda actions: actions)
    monkeypatch.setattr(launch, "Node", lambda **kwargs: kwargs)
    context = LaunchContext()
    context.launch_configurations.update(component="control", sim="true", trailer="false",
                                         controller=controller, planner=planner, vehicle_profile=VEHICLE)
    if planner != "truck_hybrid_astar":
        with pytest.raises(RuntimeError, match=r"Hybrid A\*"):
            launch._setup(context)
        return
    actions = launch._setup(context)
    assert len(actions) == 1
    assert actions[0]["parameters"][0].endswith(f"config/{controller}.param.yaml".replace("/", os.sep))
    assert actions[0]["parameters"][-2] == {
        "reference_format": reference_format, "reference_trajectory_topic": topic}


def test_terminal_shutdown_reaps_its_command(tmp_path):
    # Terminating the terminal wrapper must stop its ROS process group too.
    started = tmp_path / "started"
    command = [sys.executable, "-c", f"from pathlib import Path; import time; Path({str(started)!r}).touch(); time.sleep(60)"]
    proc = subprocess.Popen([str(ROOT / "scripts/terminal.sh"), str(tmp_path), "driver", *command],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    try:
        import time
        deadline = time.monotonic() + 5
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert started.exists()
        child = int((tmp_path / "driver.pid").read_text())
        proc.terminate()
        proc.wait(timeout=5)
        with pytest.raises(ProcessLookupError):
            os.kill(child, 0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_launcher_flushes_recorder_before_stopping_sensors(tmp_path):
    import shutil
    import time
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(LAUNCHER, tmp_path / "launch_terminals.sh")
    shutil.copy(ROOT / "scripts/terminal.sh", scripts / "terminal.sh")
    shutil.copy(ROOT / "scripts/terminal_layout.py", scripts / "terminal_layout.py")
    (scripts / "common.sh").write_text(
        f'STACK_ROOT={str(tmp_path)!r}\nexport ROS_DOMAIN_ID=25 ROS_LOG_DIR="$STACK_ROOT/log"\n'
        'source_stack() { mkdir -p "$ROS_LOG_DIR"; }\ncheck_can() { :; }\ncheck_imu() { :; }\n')
    (scripts / "check_launch.py").write_text("# mock package validation\n")
    (scripts / "profile_components.py").write_text("print('tf\\ncan\\nlidar\\nimu')\n")
    worker = ("#!/usr/bin/env bash\n"
              "trap 'echo \"${1:-record} stopped\" >> \"$STACK_TEST_AUDIT\"; exit 0' TERM\n"
              "echo \"${1:-record} started\" >> \"$STACK_TEST_AUDIT\"\n"
              "while true; do sleep 0.1; done\n")
    for name in ("run_component.sh", "record_bag.sh"):
        path = scripts / name
        path.write_text(worker)
        path.chmod(0o755)
    executable = tmp_path / "terminator"
    executable.write_text('''#!/usr/bin/env python3
import json, signal, subprocess, sys
from pathlib import Path
config = json.loads(Path(sys.argv[sys.argv.index('--config-json') + 1]).read_text())
children = []
def start(value):
    if isinstance(value, dict):
        if 'command' in value:
            children.append(subprocess.Popen(['bash', '-c', value['command']]))
        for nested in value.values():
            start(nested)
    elif isinstance(value, list):
        for nested in value:
            start(nested)
def stop(*args):
    for child in children:
        child.terminate()
    for child in children:
        child.wait()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
start(config)
for child in children:
    child.wait()
''')
    executable.chmod(0o755)
    audit = tmp_path / "audit"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", STACK_TEST_AUDIT=str(audit))
    proc = subprocess.Popen([str(tmp_path / "launch_terminals.sh"), "mapping", f"vehicle_profile:={VEHICLE}"], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if audit.exists() and audit.read_text().count("started") == 5:
                break
            time.sleep(0.02)
        assert audit.exists() and audit.read_text().count("started") == 5
        proc.terminate()
        proc.wait(timeout=8)
        stopped = [line for line in audit.read_text().splitlines() if "stopped" in line]
        assert stopped[0] == "record stopped"
        assert len(stopped) == 5
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.parametrize("count,columns", [(4, 2), (5, 2), (9, 3)])
def test_terminal_grid_keeps_all_components_in_one_window(tmp_path, count, columns):
    import json
    import shlex

    module = load(ROOT / "scripts/terminal_layout.py", "terminal_layout")
    names = [f"component_{i}" for i in range(count)]
    session = tmp_path / "session with spaces"
    config = module.layout(session, names)
    assert config["layout"]["vertical"] is True
    rows = config["layout"]["AgileX"]
    assert len(rows) == (count + columns - 1) // columns
    panes = [pane for row in rows for pane in row["children"]]
    assert [pane["title"] for pane in panes] == names
    for name, pane in zip(names, panes):
        assert shlex.split(pane["command"]) == ["bash", str(session / f"{name}.command.sh")]
    assert json.loads(json.dumps(config)) == config


def test_rviz_backend_preserves_overrides_and_handles_wayland(monkeypatch):
    launch = load(ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py", "rviz_launch")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    one_to_one = {"QT_ENABLE_HIGHDPI_SCALING": "0", "QT_AUTO_SCREEN_SCALE_FACTOR": "0", "QT_SCALE_FACTOR": "1"}
    assert launch._rviz_environment() == {**one_to_one, "QT_QPA_PLATFORM": "xcb"}
    monkeypatch.setenv("QT_QPA_PLATFORM", "wayland")
    assert launch._rviz_environment() == one_to_one
    monkeypatch.delenv("QT_QPA_PLATFORM")
    monkeypatch.delenv("DISPLAY")
    assert launch._rviz_environment() == one_to_one


def test_one_command_record_waits_for_flush_then_creates_map(tmp_path):
    import shutil
    import signal
    import time
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(ROOT / "scripts/map.sh", scripts / "map.sh")
    (scripts / "common.sh").write_text(f'STACK_ROOT={str(tmp_path)!r}\nsource_ros() {{ :; }}\nsource_stack() {{ :; }}\n')
    launcher = tmp_path / "launch_terminals.sh"
    launcher.write_text('#!/usr/bin/env bash\n'
        'trap \'mkdir -p "$AGILEX_BAG_PATH"; sleep 0.2; touch "$AGILEX_BAG_PATH/metadata.yaml"; '
        'echo flushed >> "$STACK_TEST_AUDIT"; exit 130\' INT\n'
        'echo started >> "$STACK_TEST_AUDIT"\nwhile true; do sleep 0.1; done\n')
    launcher.chmod(0o755)
    interpreter = tmp_path / ".venv-mapping/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text('#!/usr/bin/env bash\necho created >> "$STACK_TEST_AUDIT"\n')
    interpreter.chmod(0o755)
    audit = tmp_path / "audit"
    env = dict(os.environ, STACK_TEST_AUDIT=str(audit))
    env.pop("BAG_ROOT", None)
    proc = subprocess.Popen([str(scripts / "map.sh"), "record", "new_lab"], env=env,
                            start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 5
        while not audit.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert audit.exists()
        os.killpg(proc.pid, signal.SIGINT)
        assert proc.wait(timeout=5) == 0
        assert audit.read_text().splitlines() == ["started", "flushed", "created"]
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def test_vehicle_geometry_matches_planner_and_mpc():
    import ast
    import yaml
    def parameters(path):
        return yaml.safe_load((ROOT / path).read_text())["/**"]["ros__parameters"]
    planner = parameters("src/planning/truck_trailer_hybrid_astar/planner/config/v5_planner.param.yaml")
    mpc = yaml.safe_load((ROOT / "src/control/truck_trailer_mpc/config/core/vehicle.yaml").read_text())["geom"]
    vehicle = parameters("src/vehicle/agilex_vehicle/config/hunter_can.param.yaml")
    sim = parameters("src/sim/agilex_sim/config/sim.param.yaml")
    truck = parameters("src/control/truck_mpc/config/truck_mpc.param.yaml")
    hybrid = parameters("src/planning/truck_hybrid_astar/config/truck_hybrid_astar.param.yaml")["vehicle"]
    assert planner["l1"] == 0.65
    assert planner["l1c"] == 0.28
    assert planner["trailer_front_overhang"] == 0.395
    assert hybrid["wheelbase"] == truck["wheel_base"]
    assert hybrid["length"] == pytest.approx(planner["l1"] + planner["truck_front_overhang"] + planner["truck_rear_overhang"])
    assert hybrid["width"] == planner["truck_width"]
    assert hybrid["rear_overhang"] == planner["truck_rear_overhang"]
    assert vehicle["wheel_base"] == sim["wheel_base"] == truck["wheel_base"] == planner["l1"] == mpc["L1"]
    assert vehicle["max_speed_mps"] == sim["max_speed"] == truck["max_speed_mps"]
    assert truck["max_steer_rad"] == pytest.approx(sim["max_steer"])
    assert truck["max_steer_rate_rad_s"] == sim["steer_rate_limit"]
    assert truck["speed_time_constant_s"] == sim["speed_time_constant_s"]
    assert sim["hitch_offset"] == planner["l1c"] == mpc["L1c"]
    assert sim["trailer_wheelbase"] == planner["l2"] == mpc["L2"]
    tree = ast.parse((ROOT / "src/bringup/agilex_bringup/agilex_bringup/viz_node.py").read_text())
    defaults = next(ast.literal_eval(node.value) for node in ast.walk(tree)
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "defaults" for t in node.targets))
    import xml.etree.ElementTree as ET
    xacro = ET.parse(ROOT / "src/vehicle/agilex_description/urdf/agilex.urdf.xacro").getroot()
    measured = ("wheelbase", "hitch_offset", "trailer_wheelbase", "trailer_front_overhang",
                "trailer_rear_overhang", "trailer_width")
    model = {element.get("name"): float(element.get("value")) for element in xacro
             if element.tag.endswith("property") and element.get("name") in measured}
    assert sorted(model) == sorted(measured)
    for source in (defaults, model):
        assert source["wheelbase"] == planner["l1"]
        assert source["hitch_offset"] == planner["l1c"]
        assert source["trailer_wheelbase"] == planner["l2"]
        assert source["trailer_front_overhang"] == planner["trailer_front_overhang"]
        assert source["trailer_rear_overhang"] == planner["trailer_rear_overhang"]
        assert source["trailer_width"] == planner["trailer_width"]
    localization = parameters("src/localization/agilex_localization/config/localization.param.yaml")
    assert localization["hitch_offset_m"] == planner["l1c"]
    assert localization["trailer_front_overhang_m"] == planner["trailer_front_overhang"]
    for name in ("lidar_hitch_angle", "trailer_self_filter"):
        perception = parameters(f"src/perception/lidar_hitch_angle/config/{name}.param.yaml")
        assert perception["tractor_base2hinge"] == planner["l1c"]
        assert perception["trailer_front_oh"] == planner["trailer_front_overhang"]
        assert perception["trailer_wheel_base"] == planner["l2"]
    obstacles = parameters("src/perception/lidar_obstacles/config/lidar_obstacles.param.yaml")
    for name, value in (("truck_wheelbase", "l1"), ("hitch_offset", "l1c"), ("trailer_wheelbase", "l2"),
                        ("truck_front_overhang", "truck_front_overhang"),
                        ("truck_rear_overhang", "truck_rear_overhang"), ("truck_width", "truck_width"),
                        ("trailer_front_overhang", "trailer_front_overhang"),
                        ("trailer_rear_overhang", "trailer_rear_overhang"), ("trailer_width", "trailer_width")):
        assert obstacles[name] == planner[value], name


@pytest.mark.parametrize('trailer,package', [(False, 'truck_hybrid_astar'), (True, 'planner')])
def test_default_planner_matches_vehicle_and_native_controller_format(trailer, package, monkeypatch, tmp_path):
    from launch import LaunchContext
    from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
    from launch_ros.actions import Node
    module = load(ROOT / 'src/bringup/agilex_bringup/launch/agilex.launch.py', 'native_launch')
    class ObservedNode(Node):
        def __init__(self, **kwargs):
            self.raw_parameters = kwargs.get('parameters', [])
            super().__init__(**kwargs)
    monkeypatch.setattr(module, 'Node', ObservedNode)
    monkeypatch.setattr(module, '_share', lambda pkg, *parts: str(tmp_path / pkg / Path(*parts)))
    monkeypatch.setattr(module, '_resolve_map', lambda _: tmp_path)
    (tmp_path / 'lanelet2_map.osm').touch()
    context = LaunchContext()
    context.launch_configurations.update(component='planning', sim='true', trailer=str(trailer).lower(),
                                         planner='auto', map='test', planner_param_file='', vehicle_profile=VEHICLE)
    if trailer:
        with pytest.raises(RuntimeError, match='profile-based trailer'):
            module._setup(context)
        return
    nodes = [a for a in module._setup(context) if isinstance(a, Node)]
    assert len(nodes) == 1
    assert perform_substitutions(context, normalize_to_list_of_substitutions(nodes[0].node_package)) == package
    context.launch_configurations.update(component='control', controller='auto')
    nodes = [a for a in module._setup(context) if isinstance(a, Node)]
    assert len(nodes) == 1
    if not trailer:
        assert any(p.get('reference_format') == 'hybrid_astar' for p in nodes[0].raw_parameters if isinstance(p, dict))


def test_rviz_keeps_the_gpu_driver_unless_software_is_chosen(monkeypatch):
    module = load(ROOT / 'src/bringup/agilex_bringup/launch/agilex.launch.py', 'render_launch')
    monkeypatch.setenv('XDG_SESSION_TYPE', 'wayland')
    monkeypatch.setenv('DISPLAY', ':0')
    monkeypatch.delenv('QT_QPA_PLATFORM', raising=False)
    monkeypatch.delenv('LIBGL_ALWAYS_SOFTWARE', raising=False)
    monkeypatch.delenv('__GLX_VENDOR_LIBRARY_NAME', raising=False)
    keys = ('QT_QPA_PLATFORM', 'LIBGL_ALWAYS_SOFTWARE', '__GLX_VENDOR_LIBRARY_NAME')
    renderer = lambda *args: {k: v for k, v in module._rviz_environment(*args).items() if k in keys}  # noqa: E731
    # Software rendering flickers under XWayland: auto leaves the computer's driver alone.
    assert renderer() == {'QT_QPA_PLATFORM': 'xcb'}
    assert renderer('hardware') == {'QT_QPA_PLATFORM': 'xcb', 'LIBGL_ALWAYS_SOFTWARE': '0'}
    # Software also selects Mesa's GLX: NVIDIA's ignores LIBGL_ALWAYS_SOFTWARE.
    assert renderer('software') == {'QT_QPA_PLATFORM': 'xcb', 'LIBGL_ALWAYS_SOFTWARE': '1',
                                    '__GLX_VENDOR_LIBRARY_NAME': 'mesa'}
    # Always 1:1 pixels: RViz's tools misplace the arrows under Qt high-DPI scaling.
    assert module._rviz_environment()['QT_SCALE_FACTOR'] == '1'

    monkeypatch.setenv('LIBGL_ALWAYS_SOFTWARE', '1')
    assert module._rviz_environment()['__GLX_VENDOR_LIBRARY_NAME'] == 'mesa'
    monkeypatch.setenv('__GLX_VENDOR_LIBRARY_NAME', 'nvidia')
    assert '__GLX_VENDOR_LIBRARY_NAME' not in module._rviz_environment('software')
    monkeypatch.setenv('XDG_SESSION_TYPE', 'x11')
    monkeypatch.delenv('WAYLAND_DISPLAY', raising=False)
    monkeypatch.delenv('LIBGL_ALWAYS_SOFTWARE')
    assert renderer() == {}
    with pytest.raises(RuntimeError, match='rviz_rendering'):
        module._rviz_environment('unknown')


def test_terminals_follow_each_log_and_wait_for_later_ones(tmp_path):
    import json
    logs = tmp_path / "gui_1"
    logs.mkdir()
    for name in ("sim", "tf"):
        (logs / f"{name}.log").write_text(f"{name} output\n")
    fake = tmp_path / "bin/terminator"
    fake.parent.mkdir()
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$(dirname "$0")/args"\n')
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake.parent}:{os.environ['PATH']}")
    subprocess.run([str(ROOT / "scripts/watch_logs.sh"), str(logs), "planning", "control", "sim"], env=env, check=True)
    args = (fake.parent / "args").read_text().splitlines()
    assert "--title=AgileX logs: gui_1" in args
    layout = json.loads(Path(args[args.index("--config-json") + 1]).read_text())
    assert [pane["title"] for row in layout["layout"]["AgileX"] for pane in row["children"]] == \
        ["sim", "tf", "planning", "control"]
    shown = subprocess.run(["timeout", "1", "bash", str(logs / ".terminals/sim.command.sh")],
                           capture_output=True, text=True).stdout
    assert shown == "sim output\n"
    waiting = subprocess.run(["timeout", "1", "bash", str(logs / ".terminals/planning.command.sh")],
                             capture_output=True, text=True).stdout
    assert waiting == "planning has not started yet.\n"
