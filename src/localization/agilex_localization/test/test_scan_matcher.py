"""ScanMatcher recovers known offsets on a synthetic room."""

from __future__ import annotations

from math import radians

import numpy as np
import pytest

from agilex_localization.pcd_io import load_pcd_xyz, voxel_downsample
from agilex_localization.scan_matcher import ScanMatcher, pose_from_xyz_yaw, transform_points, yaw_of


def _plane(origin, u, v, extent_u, extent_v, step=0.05):
    a = np.arange(0.0, extent_u, step)
    b = np.arange(0.0, extent_v, step)
    aa, bb = np.meshgrid(a, b)
    return np.asarray(origin) + aa.reshape(-1, 1) * np.asarray(u) + bb.reshape(-1, 1) * np.asarray(v)


def _room() -> np.ndarray:
    """An L-shaped 3D room with a floor, walls and a few boxes, so x, y and yaw
    are all observable (a plain rectangle is not: it is symmetric)."""
    x, y, z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    parts = [
        _plane((-5, -4, 0), x, y, 14, 8),  # floor
        _plane((-5, -4, 0), x, z, 14, 2.5),  # south wall
        _plane((-5, 4, 0), x, z, 9, 2.5),  # north wall (short: the L)
        _plane((4, 4, 0), y, z, 4, 2.5),  # inner corner wall
        _plane((4, 8, 0), x, z, 5, 2.5),
        _plane((-5, -4, 0), y, z, 8, 2.5),  # west wall
        _plane((9, -4, 0), y, z, 12, 2.5),  # east wall
    ]
    for cx, cy in ((0.0, -2.0), (2.5, 1.5), (6.0, 5.0)):  # boxes
        parts += [
            _plane((cx, cy, 0), x, z, 0.6, 1.0),
            _plane((cx, cy, 0), y, z, 0.6, 1.0),
            _plane((cx + 0.6, cy, 0), y, z, 0.6, 1.0),
            _plane((cx, cy + 0.6, 0), x, z, 0.6, 1.0),
        ]
    return np.vstack(parts)


@pytest.fixture(scope="module")
def room() -> np.ndarray:
    return _room()


@pytest.fixture(scope="module")
def matcher(room) -> ScanMatcher:
    return ScanMatcher(room, map_voxel_m=0.15)


def _scan_from(room: np.ndarray, true_pose: np.ndarray, seed: int = 0) -> np.ndarray:
    """Room points seen from ``true_pose``, in base_link, with noise and clutter."""
    rng = np.random.default_rng(seed)
    local = transform_points(np.linalg.inv(true_pose), room)
    local = local[np.linalg.norm(local[:, :2], axis=1) < 12.0]
    local = voxel_downsample(local, 0.3)
    local = local + rng.normal(scale=0.01, size=local.shape)
    clutter = rng.uniform([-3, -3, 0], [3, 3, 1.5], size=(150, 3))  # not in the map
    scan = np.vstack([local, clutter])
    return scan[rng.permutation(scan.shape[0])[:3000]]


def test_tracking_recovers_small_offset(room, matcher):
    true_pose = pose_from_xyz_yaw(1.0, 0.5, 0.0, radians(15.0))
    scan = _scan_from(room, true_pose)
    guess = pose_from_xyz_yaw(1.3, 0.3, 0.1, radians(18.0))
    result = matcher.align(scan, guess)
    assert np.linalg.norm(result.pose[:3, 3] - true_pose[:3, 3]) < 0.03
    assert abs(yaw_of(result.pose) - radians(15.0)) < radians(0.5)
    assert result.inlier_ratio > 0.8
    assert result.rmse < 0.05


def test_planar_mode_keeps_z_roll_pitch(room, matcher):
    true_pose = pose_from_xyz_yaw(-1.0, -0.5, 0.0, radians(-20.0))
    scan = _scan_from(room, true_pose, seed=1)
    guess = pose_from_xyz_yaw(-0.8, -0.7, 0.0, radians(-24.0))
    result = matcher.align(scan, guess, planar=True)
    assert np.linalg.norm(result.pose[:2, 3] - true_pose[:2, 3]) < 0.03
    assert result.pose[2, 3] == pytest.approx(0.0)
    assert abs(result.pose[2, 0]) < 1e-9 and abs(result.pose[2, 1]) < 1e-9  # no roll/pitch


def test_initial_alignment_recovers_large_heading_error(room, matcher):
    true_pose = pose_from_xyz_yaw(2.0, 0.0, 0.0, radians(40.0))
    scan = _scan_from(room, true_pose, seed=2)
    guess = pose_from_xyz_yaw(2.4, 0.4, 0.0, radians(15.0))  # 25 deg off
    plain = matcher.align(scan, guess)
    seeded = matcher.initial_alignment(scan, guess)
    assert abs(yaw_of(seeded.pose) - radians(40.0)) < radians(1.0)
    assert np.linalg.norm(seeded.pose[:2, 3] - true_pose[:2, 3]) < 0.05
    assert seeded.inlier_ratio >= plain.inlier_ratio


def test_bad_pose_scores_low(room, matcher):
    true_pose = pose_from_xyz_yaw(0.0, 0.0, 0.0, 0.0)
    scan = _scan_from(room, true_pose, seed=3)
    good, _ = matcher.score(scan, true_pose)
    bad, _ = matcher.score(scan, pose_from_xyz_yaw(1.5, -1.0, 0.0, radians(30.0)))
    assert good > 0.8
    assert bad < 0.5 * good


def test_ground_height(matcher):
    assert matcher.ground_height(0.0, 0.0) == pytest.approx(0.0, abs=0.05)
    assert matcher.ground_height(100.0, 100.0) is None


def test_pcd_roundtrip(tmp_path, room):
    points = room[:1000].astype(np.float32)
    header = (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(points)}\n"
    )
    binary = tmp_path / "map_binary.pcd"
    binary.write_bytes((header + "DATA binary\n").encode() + points.tobytes())
    ascii_path = tmp_path / "map_ascii.pcd"
    ascii_path.write_text(header + "DATA ascii\n" + "\n".join(" ".join(f"{v:.6f}" for v in p) for p in points) + "\n")
    np.testing.assert_allclose(load_pcd_xyz(binary), points, atol=1e-6)
    np.testing.assert_allclose(load_pcd_xyz(ascii_path), points, atol=1e-5)
    compressed = tmp_path / "map_compressed.pcd"
    compressed.write_bytes((header + "DATA binary_compressed\n").encode() + b"\0" * 16)
    with pytest.raises(ValueError, match="binary_compressed"):
        load_pcd_xyz(compressed)


def test_blend_toward():
    from agilex_localization.scan_matcher import blend_toward

    start = pose_from_xyz_yaw(1.0, 2.0, 0.0, radians(10.0))
    target = pose_from_xyz_yaw(1.2, 1.8, 0.0, radians(14.0))
    np.testing.assert_allclose(blend_toward(start, target, 1.0), target)
    np.testing.assert_allclose(blend_toward(start, target, 0.0), start, atol=1e-12)
    half = blend_toward(start, target, 0.5)
    assert yaw_of(half) == pytest.approx(radians(12.0), abs=1e-9)
    # Applying half the remaining correction twice more closes 87.5 % of the gap.
    closer = blend_toward(blend_toward(half, target, 0.5), target, 0.5)
    assert np.linalg.norm(closer[:2, 3] - target[:2, 3]) < 0.15 * np.linalg.norm(start[:2, 3] - target[:2, 3])
