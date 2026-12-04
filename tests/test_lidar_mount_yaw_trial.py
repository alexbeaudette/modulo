"""Recorded-angle comparison and shared transform for the observation trial."""
import ast
import json
import math
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def mounting():
    tree = ast.parse((ROOT / "src/bringup/agilex_bringup/launch/agilex.launch.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "STATIC_TRANSFORMS" for t in node.targets):
            return ast.literal_eval(node.value)["lidar"]
    raise AssertionError("missing mounting transform")


def test_live_and_mapping_transforms_match():
    transform = mounting()
    mapper = yaml.safe_load((ROOT / "scripts/mapping.yaml").read_text())
    assert mapper["lidar_xyz_m"] == list(transform[:3])
    assert mapper["lidar_rpy_rad"] == list(transform[3:])
    assert transform[:3] == (0.82, 0.0, 0.305)
    assert math.degrees(transform[-1]) == pytest.approx(-1.5)


def test_trial_rotation_improves_both_sides_of_labelled_angle_captures():
    samples = json.loads((ROOT / "tests/fixtures/lidar_mount_yaw_trial_dec2.json").read_text())
    yaw = math.degrees(mounting()[-1])
    assert samples["status"] == "candidate_pending_physical_validation"
    for capture in samples["captures"]:
        assert capture["fitted_span_m"] > 2.0
        assert capture["fit_rms_m"] < 0.01
        nominal = capture["labelled_hitch_deg"]
        apparent = capture["side_implied_hitch_with_zero_mount_yaw_deg"]
        corrected = apparent - yaw
        assert abs(corrected - nominal) < 0.25
        assert abs(corrected - nominal) < abs(apparent - nominal)
