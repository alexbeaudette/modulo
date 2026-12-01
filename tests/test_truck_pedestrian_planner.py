"""Run the native packet/overlay/detour gate without requiring ROS imports."""
import os
import json
from dataclasses import replace
from pathlib import Path
import subprocess

import pytest


def test_native_pedestrian_planner_gate():
    binary = os.environ.get("TRUCK_PEDESTRIAN_TEST_BINARY")
    if not binary or not Path(binary).is_file():
        pytest.skip("set TRUCK_PEDESTRIAN_TEST_BINARY to the built truck_pedestrian_gate_test executable")
    result = subprocess.run([str(Path(binary).resolve())], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "full-margin detour checks passed" in result.stdout


def test_native_truck_detour_clears_execution_supervisor():
    binary = os.environ.get('TRUCK_PEDESTRIAN_TEST_BINARY')
    if not binary or not Path(binary).is_file():
        pytest.skip('set TRUCK_PEDESTRIAN_TEST_BINARY to the built truck_pedestrian_gate_test executable')
    from agilex_bringup.obstacle_layer import Bounds
    from agilex_bringup.pedestrian_runtime import PedestrianRuntime, RoutePoint, TruckBody
    from test_pedestrian_runtime import config
    run = subprocess.run([str(Path(binary).resolve()), '--dump-reference'], capture_output=True, text=True, timeout=15)
    assert run.returncode == 0, run.stdout+run.stderr
    samples = json.loads(next(line.removeprefix('reference=') for line in run.stdout.splitlines()
                             if line.startswith('reference=')))
    route = tuple(RoutePoint(x, y, yaw, direction*.3, direction) for x, y, yaw, direction in samples)
    policy = PedestrianRuntime(replace(config(), path_clearance_m=.10), TruckBody(1.10, .74, .15))
    policy.set_route(route)
    report, _ = policy.step(0., route[0].pose, 0., fresh=True, boxes=(Bounds(1.8, -.4, 2.4, .4),))
    assert report['obstacle_distance_m'] is None, report
    assert not report['stop_requested'], report
