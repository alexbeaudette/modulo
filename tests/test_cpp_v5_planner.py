"""Independent Python audit of the native planner; Python is test-only here."""
from __future__ import annotations

import csv
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def binary():
    executable = os.environ.get('CPP_V5_OFFLINE')
    if not executable or not Path(executable).is_file():
        pytest.skip('set CPP_V5_OFFLINE to the built cpp_v5_plan_offline executable')
    return str(Path(executable).resolve())


def test_cpp_launch_and_gui_selection(monkeypatch, tmp_path):
    import importlib.util
    from launch import LaunchContext
    spec = importlib.util.spec_from_file_location('cpp_launch_contract', ROOT /
        'src/bringup/agilex_bringup/launch/agilex.launch.py')
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    monkeypatch.setattr(launch, '_share', lambda package, *parts: str(tmp_path / package / Path(*parts)))
    monkeypatch.setattr(launch, '_resolve_map', lambda _: tmp_path)
    monkeypatch.setattr(launch, '_supervise', lambda actions: actions)
    monkeypatch.setattr(launch, 'Node', lambda **kwargs: kwargs)
    (tmp_path / 'lanelet2_map.osm').touch()
    context = LaunchContext()
    context.launch_configurations.update(component='planning', sim='true', trailer='true',
                                         planner='cpp_v5_planner', map='test', planner_param_file='')
    nodes = launch._setup(context)
    assert len(nodes) == 1
    assert nodes[0]['package'] == nodes[0]['executable'] == 'cpp_v5_planner'
    assert nodes[0]['name'] == 'planner'
    assert nodes[0]['parameters'][0].endswith('cpp_v5_planner.param.yaml')
    assert nodes[0]['parameters'][1] == {'lanelet2_map_path': str(tmp_path / 'lanelet2_map.osm')}
    context.launch_configurations['trailer'] = 'false'
    with pytest.raises(RuntimeError, match='requires trailer'):
        launch._setup(context)


def test_cpp_parameter_defaults_preserve_python_tuning():
    import yaml
    source = ROOT / 'src/planning/truck_trailer_hybrid_astar/planner/config/v5_planner.param.yaml'
    native = ROOT / 'src/planning/cpp_v5_planner/config/cpp_v5_planner.param.yaml'
    defaults = yaml.safe_load(native.read_text())
    assert defaults['/**']['ros__parameters'].pop('prefer_reverse_entry') is False
    assert yaml.safe_load(source.read_text()) == defaults


def test_native_lab_map_matches_python_raster_cell_for_cell(binary, tmp_path):
    from planner.lanelet2_map import load_lanelet2_map, rasterize
    source = ROOT / 'maps/lab_T_map_oct_21/lanelet2_map.osm'
    exported = tmp_path / 'map.json'
    subprocess.run([binary, '--map', str(source), '--dump-map', str(exported)], check=True, timeout=10)
    native = json.loads(exported.read_text())
    python = rasterize(load_lanelet2_map(source), .05, padding=1.)
    assert (native['width'], native['height']) == (python.width, python.height)
    assert native['origin_x'] == pytest.approx(python.origin_x, abs=1e-12)
    assert native['origin_y'] == pytest.approx(python.origin_y, abs=1e-12)
    assert native['resolution'] == python.resolution
    np.testing.assert_array_equal(np.asarray(native['data']).reshape(python.data.shape), python.data)


@pytest.mark.parametrize('xmin,xmax', [(-.93, -.78), (-.92, .23)])
def test_native_fractional_map_matches_python_raster(binary, tmp_path, xmin, xmax):
    from planner.lanelet2_map import load_lanelet2_map, rasterize
    source = tmp_path / 'fractional.osm'
    points = [(xmin, -.92), (xmax, -.92), (xmax, .23), (xmin, .23)]
    nodes = ''.join(f'<node id="{i}"><tag k="local_x" v="{x}"/>'
                    f'<tag k="local_y" v="{y}"/></node>' for i, (x, y) in enumerate(points, 1))
    source.write_text('<osm>' + nodes + '<way id="10">' +
                      ''.join(f'<nd ref="{i}"/>' for i in (1, 2, 3, 4, 1)) +
                      '<tag k="type" v="parking_lot"/></way></osm>')
    exported = tmp_path / 'map.json'
    subprocess.run([binary, '--map', str(source), '--dump-map', str(exported)], check=True, timeout=10)
    native = json.loads(exported.read_text())
    python = rasterize(load_lanelet2_map(source), .05, padding=1.)
    assert (native['width'], native['height']) == (python.width, python.height)
    np.testing.assert_array_equal(np.asarray(native['data']).reshape(python.data.shape), python.data)


@pytest.fixture(scope='module')
def native_lab_plan(binary, tmp_path_factory):
    prefix = tmp_path_factory.mktemp('native-lab') / 'plan'
    process = subprocess.run([binary, '--map', str(ROOT / 'maps/lab_T_map_oct_21/lanelet2_map.osm'),
        '--start', '2.89', '-0.04', '-2.9', '--goal', '6.07', '8.42', '-82.5',
        '--seconds', '15', '--direct-seconds', '12', '--three-gear-seconds', '0',
        '--output', str(prefix)], capture_output=True, text=True, timeout=22)
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(prefix.with_suffix('.robot.json').read_text())
    assert report['success'] and report['segment_count'] >= 1
    with prefix.with_suffix('.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    return prefix, report, rows


def test_native_controls_pass_original_python_dense_replay(native_lab_plan):
    from planner.v5_adapter import GoalPose, RobotV5Planner
    from planner.lanelet2_map import load_lanelet2_map
    from planner_core.common import PlannerState
    from planner_core.full_mission_repair.validation import validate_control_mission
    from planner_core.v5 import AnyGearGoalRegion

    _, _, rows = native_lab_plan
    planner = RobotV5Planner(load_lanelet2_map(ROOT / 'maps/lab_T_map_oct_21/lanelet2_map.osm'))
    states = []
    reverse = False
    for row in rows:
        if float(row['signed_distance_m']):
            reverse = int(row['direction']) < 0
        states.append(PlannerState(*(float(row[name]) for name in ('x1', 'y1', 'psi1', 'psi2')), reverse))
    limits = planner.configuration.replay
    replay = validate_control_mission(states[0], tuple(float(r['steering_rad']) for r in rows[1:]),
        tuple(abs(float(r['signed_distance_m'])) for r in rows[1:]),
        tuple(int(r['direction']) for r in rows[1:]), planner.geometry, planner.checker,
        initial_steering=float(rows[0]['steering_rad']),
        stationary_steering_durations=tuple(float(r['stationary_seconds']) for r in rows[1:]),
        stationary_steering_rate=limits.stationary_steering_rate,
        maximum_steering=limits.maximum_steering,
        maximum_steering_change_per_metre=limits.maximum_steering_change_per_metre,
        maximum_articulation=limits.maximum_articulation,
        minimum_direction_switch_distance=limits.minimum_direction_switch_distance,
        expected_states=tuple(states), replay_tolerance=limits.replay_tolerance,
        propagation_resolution=limits.dense_replay_resolution)
    assert replay.valid, replay.conflict
    physical = tuple(replace(s, x1=s.x1 * planner.scale, y1=s.y1 * planner.scale) for s in states)
    assert planner.verify_real_world(physical) == ''
    goal = GoalPose(6.07, 8.42, math.radians(-82.5))
    nominal = planner.goal_state(goal, -1)
    settings = planner.settings
    region = AnyGearGoalRegion(nominal, planner.real_geometry, -1,
        front_margin=settings.goal_front_margin_m, rear_margin=settings.goal_rear_margin_m,
        left_margin=settings.goal_left_margin_m, right_margin=settings.goal_right_margin_m,
        maximum_abs_articulation=settings.goal_maximum_articulation_rad,
        maximum_abs_steering=settings.maximum_steering_rad, parking_orientation_policy='nominal_polarity',
        maximum_abs_trailer_yaw_error=settings.goal_maximum_trailer_yaw_error_rad)
    terminal = region.evaluate(physical[-1], steering=float(rows[-1]['steering_rad']),
        arrival_direction=int(rows[-1]['direction']), stopped=True, collision_checker=planner.real_checker)
    assert terminal.parking_region_reached, terminal.rejection_reasons


def test_native_reference_conversion_matches_original_python(native_lab_plan):
    from planner.v5_adapter import RobotGeometry, build_segments
    from planner_core.common import PlannerState
    prefix, report, rows = native_lab_plan
    scale = report['planning_scale']
    states = tuple(PlannerState(float(r['x1']) * scale, float(r['y1']) * scale,
                               float(r['psi1']), float(r['psi2'])) for r in rows)
    expected = build_segments(states, tuple(int(r['direction']) for r in rows),
        tuple(float(r['velocity_mps']) * scale for r in rows), RobotGeometry().planner_geometry(),
        minimum_speed_mps=.1, maximum_speed_mps=.3)
    with prefix.with_suffix('.reference.csv').open(newline='') as stream:
        actual = list(csv.DictReader(stream))
    index = 0
    for segment_index, segment in enumerate(expected):
        for point in segment:
            row = actual[index]
            assert int(row['segment']) == segment_index
            for name in ('truck_x', 'truck_y', 'truck_yaw', 'trailer_x', 'trailer_y', 'trailer_yaw', 'velocity_mps'):
                assert float(row[name]) == pytest.approx(getattr(point, name), abs=1e-12)
            index += 1
    assert index == len(actual)
