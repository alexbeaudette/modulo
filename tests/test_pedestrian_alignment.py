"""Measured registration direction, geometry rejection and portable calibration output."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/gui/agilex_app"))
from agilex_app.pedestrian_alignment import fit_alignment, load_alignment


def test_measured_sensor_to_map_rotation_translation_and_independent_point(tmp_path):
    # A 90 degree rotation and translation (10, -3); no shared origin assumed.
    source = np.array([[0., 0.], [4., 0.], [0., 3.], [2., 2.]])
    target = np.column_stack((10 - source[:, 1], -3 + source[:, 0]))
    alignment = fit_alignment(np.column_stack((source, target)), "lab")
    assert alignment.yaw == pytest.approx(np.pi / 2)
    assert (alignment.x, alignment.y) == pytest.approx((10, -3))
    np.testing.assert_allclose(alignment.apply([[1., 1.]]), [[9., -2.]])
    assert alignment.matches("lab", "ground_aligned_3")
    assert not alignment.matches("new_map", "ground_aligned_3")
    path = tmp_path / "alignment.json"
    path.write_text(json.dumps(alignment.as_dict()))
    assert load_alignment(path) == alignment


@pytest.mark.parametrize("pairs", [
    [[0, 0, 1, 1], [1, 1, 2, 2]],  # too few points
    [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]],  # one line
    [[0, 0, 0, 0], [4, 0, -4, 0], [0, 3, 0, 3]],  # reflection
    [[0, 0, 0, 0], [4, 0, 8, 0], [0, 3, 0, 6]],  # wrong scale
    [[0, 0, 0, 0], [4, 0, 4, 0], [0, 3, 1, 5]],  # bad correspondence
    [[0, 0, 0, 0], [4, 0, 4, 0], [0, 3, 0, float("nan")]],
])
def test_bad_calibrations_are_rejected(pairs):
    with pytest.raises(ValueError):
        fit_alignment(pairs, "lab")


@pytest.mark.parametrize('failure', ['wrong_map', 'missing_map', 'write_failure'])
def test_failed_verification_preserves_saved_alignment(tmp_path, monkeypatch, failure):
    import json
    import agilex_app.pedestrian_alignment as module

    source = tmp_path / 'candidate.json'
    source.write_text(json.dumps(module.Alignment('lab', 'ground_aligned_3', 0., 0., 0., .01, .02).as_dict()))
    destination = tmp_path / 'pedestrian_alignment.json'
    destination.write_bytes(source.read_bytes())
    original = destination.read_bytes()
    map_file = tmp_path / 'lanelet2_map.osm'
    if failure != 'missing_map':
        map_file.write_text('<osm/>')
    if failure == 'write_failure':
        def fail_replace(*args):
            raise OSError('Read-only map')
        monkeypatch.setattr(module.os, 'replace', fail_replace)
    with pytest.raises((OSError, ValueError)):
        module.verify_map_alignment(source, destination, 'other' if failure == 'wrong_map' else 'lab', map_file)
    assert destination.read_bytes() == original
    assert not list(tmp_path.glob('.pedestrian_alignment-*'))


def test_cli_creates_loadable_file_and_preserves_existing_output(tmp_path):
    points = tmp_path / "points.csv"
    points.write_text("0,0,10,-3\n4,0,10,1\n0,3,7,-3\n")
    output = tmp_path / "alignment.json"
    command = [sys.executable, str(ROOT / "scripts/calibrate_pedestrians.py"),
               str(points), str(output), "--map-name", "lab"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert load_alignment(output).map_name == "lab"
    saved = output.read_bytes()
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert output.read_bytes() == saved


def test_cloud_candidate_keeps_method_and_validation_status(tmp_path):
    path = tmp_path / "candidate.json"
    from agilex_app.pedestrian_alignment import Alignment
    payload = Alignment("lab", "ground_aligned_3", 7., 8., 1.6, .04, .08).as_dict()
    payload["method"] = "global_raster_search_then_robust_planar_icp"
    path.write_text(json.dumps(payload))
    alignment = load_alignment(path)
    assert alignment.method == payload["method"]
    assert alignment.physical_validation == "not_performed"
    # Old point-pair files still load with the same conservative default.
    del payload["method"]
    del payload["physical_validation"]
    path.write_text(json.dumps(payload))
    assert load_alignment(path).method == "point_pairs"
