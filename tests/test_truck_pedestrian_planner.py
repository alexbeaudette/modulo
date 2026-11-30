"""Run the native packet/overlay/detour gate without requiring ROS imports."""
import os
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
