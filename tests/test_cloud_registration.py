"""Unknown sensor poses, changed clutter and malformed export metadata."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/localization/agilex_localization"))
from agilex_localization.cloud_registration import register_cloud, rotation, validate_transform
from agilex_localization.scan_matcher import yaw_of

spec = importlib.util.spec_from_file_location("align_pedestrian_cloud", ROOT / "scripts/align_pedestrian_cloud.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def test_calculation_requires_explicit_map_instead_of_using_the_old_map(tmp_path):
    output = tmp_path / "result"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/align_pedestrian_cloud.py"),
                             "cloud.npz", "metadata.json", str(output)], capture_output=True, text=True)
    assert result.returncode == 2
    assert "--map" in result.stderr
    assert not output.exists()


def test_global_search_recovers_unknown_pose_with_clutter():
    rng = np.random.default_rng(73)
    corners = np.array([[-4, -3], [5, -3], [5, 1], [2, 1], [2, 4], [-4, 4], [-4, -3]])
    parts = []
    for a, b in zip(corners[:-1], corners[1:]):
        xy = np.linspace(a, b, int(np.linalg.norm(b-a)/.1)+1)
        z = np.arange(.3, 1.5, .12)
        parts.append(np.column_stack((np.repeat(xy, len(z), axis=0), np.tile(z, len(xy)))))
    target = np.vstack(parts)
    yaw, translation = np.radians(-137.), np.array([-8.4, 6.3])
    selected = target[rng.random(len(target)) < .8]
    source = selected.copy()
    source[:, :2] = (source[:, :2]-translation) @ rotation(yaw)
    source += rng.normal(0, .006, source.shape)
    clutter = rng.uniform(source.min(axis=0), source.max(axis=0), (100, 3))
    source = np.vstack((source, clutter))
    result = register_cloud(source, target, 0., candidate_count=32, yaw_step_degrees=6.)
    assert result.pose[:2, 3] == pytest.approx(translation, abs=.08)
    assert np.degrees(yaw_of(result.pose)) == pytest.approx(-137., abs=.7)
    assert result.report["point_plane_inlier_fraction"] > .8
    assert result.report["physical_validation"] == "not_performed"
    assert len(result.report["height_band_refits"]) == 3


def test_symmetric_geometry_retains_competing_alignments():
    corners = np.array([[-3, -3], [3, -3], [3, 3], [-3, 3], [-3, -3]])
    parts = []
    z = np.arange(.32, 1.5, .12)
    for a, b in zip(corners[:-1], corners[1:]):
        xy = np.linspace(a, b, 61)
        parts.append(np.column_stack((np.repeat(xy, len(z), axis=0), np.tile(z, len(xy)))))
    room = np.vstack(parts)
    result = register_cloud(room, room, 0., candidate_count=32, yaw_step_degrees=6.)
    alternatives = result.report["alternatives"]
    assert len(alternatives) >= 2
    assert alternatives[0]["inlier_fraction"]-alternatives[1]["inlier_fraction"] < .04


@pytest.mark.parametrize("matrix", [np.zeros((4, 4)), np.eye(3), np.diag([-1., 1, 1, 1]),
                                    np.diag([2., 1, 1, 1]), np.full((4, 4), float("nan"))])
def test_bad_transforms_are_rejected(matrix):
    with pytest.raises(ValueError):
        validate_transform(matrix)


def export(tmp_path):
    cloud = tmp_path / "cloud.npz"
    points = np.arange(90).reshape(30, 3).astype(np.float32)
    np.savez_compressed(cloud, points_xyz=points)
    matrix = np.eye(4)
    matrix[:3, 3] = [2., 3., 4.]
    metadata = dict(schema="indoorperception.node3_geometry_export.v1",
                    export_file=dict(sha256=hashlib.sha256(cloud.read_bytes()).hexdigest()),
                    cloud=dict(export_frame="rslidar_front", coordinate_units="metres", shape=[30, 3]),
                    transform=dict(source_frame="rslidar_front", target_frame="ground_aligned_3",
                                   coordinate_and_translation_units="metres",
                                   constant_over_recorded_tf_and_selected_scans=True,
                                   missing_required_edges=[], changing_or_inconsistent_transforms=[],
                                   matrix_target_from_source=matrix.tolist()))
    return cloud, points, metadata


def test_export_applies_recorded_tf_in_the_correct_direction(tmp_path):
    cloud, points, metadata = export(tmp_path)
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(metadata))
    transformed, _, _ = cli.read_export(cloud, path)
    np.testing.assert_allclose(transformed, points+[2., 3., 4.])


@pytest.mark.parametrize("damage", ["checksum", "frame", "units", "changing", "missing", "shape"])
def test_export_corruption_is_rejected(tmp_path, damage):
    cloud, _, metadata = export(tmp_path)
    if damage == "checksum":
        metadata["export_file"]["sha256"] = "wrong"
    elif damage == "frame":
        metadata["transform"]["source_frame"] = "rslidar_front_1"
    elif damage == "units":
        metadata["cloud"]["coordinate_units"] = "millimetres"
    elif damage == "changing":
        metadata["transform"]["constant_over_recorded_tf_and_selected_scans"] = False
    elif damage == "missing":
        metadata["transform"]["missing_required_edges"] = ["alias"]
    else:
        metadata["cloud"]["shape"] = [35, 3]
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        cli.read_export(cloud, path)
