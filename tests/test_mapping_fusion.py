"""Checks for real sensor influence, coverage, and conservative V5 export."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mapping_fusion import Samples, decode_legacy_frame, fuse_trajectory, preintegrate, remap_differential_velocity
from parking_map import make_floor_map, export_parking_map, reachable_floor

CONFIG = yaml.safe_load((ROOT / "scripts/mapping.yaml").read_text())


@pytest.mark.parametrize("speed,yaw,expected", [(0., -3., (.3, 0.)), (-.1, 0., (0., 1.)), (0., 3., (-.3, 0.))])
def test_reversed_right_encoder_recovered_from_recorded_body_twist(speed, yaw, expected):
    old = dict(track_width=.2, swap_wheels=True, left_feedback_sign=-1., right_feedback_sign=1.)
    new = dict(old, right_feedback_sign=-1.)
    assert remap_differential_velocity(speed, yaw, old, new) == pytest.approx(expected)


def test_encoder_remapping_preserves_measurements_across_swap_and_track_edits():
    old = dict(track_width=.2, swap_wheels=True, left_feedback_sign=-1., right_feedback_sign=1.)
    new = dict(track_width=.35, swap_wheels=False, left_feedback_sign=1., right_feedback_sign=-1.)
    for v, w in ((.2, 0.), (0., -.8), (-.3, 1.2)):
        corrected = remap_differential_velocity(v, w, old, new)
        assert remap_differential_velocity(*corrected, new, old) == pytest.approx((v, w))


def pose(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    matrix = np.eye(4)
    matrix[:2, :2] = [[c, -s], [s, c]]
    matrix[:2, 3] = [x, y]
    return matrix


def test_old_recording_frame_layout():
    # Exact frame captured from lab_20261009_110656 (0x251, empty Header frame_id).
    raw = bytes.fromhex("000100000000000000000000010000000000000051020000080000003b00000f5f000000")
    identifier, data = decode_legacy_frame(raw)
    assert identifier == 0x251 and data == bytes.fromhex("0000003b00000f5f")
    with pytest.raises(ValueError, match="Truncated"):
        decode_legacy_frame(raw[:20])
    assert decode_legacy_frame(raw[:-1] + b"\x01") is None


def test_preintegration_preserves_reverse_motion():
    samples = [(i * 100_000_000, -0.2) for i in range(21)]
    gyro = [(stamp, 0.0) for stamp, _ in samples]
    edges, _ = preintegrate([0, 1_000_000_000, 2_000_000_000], samples, gyro, CONFIG["fusion"])
    np.testing.assert_allclose(edges[:, 0], -0.2, atol=1e-12)
    np.testing.assert_allclose(edges[:, 1:3], 0, atol=1e-12)


def test_wheel_and_gyro_correct_biased_lidar_motion():
    stamps = np.arange(6, dtype=np.int64) * 1_000_000_000
    lidar = [pose(i * 0.3, 0, i * 0.04) for i in range(6)]
    wheel = [(i * 100_000_000, 0.2) for i in range(51)]
    gyro = [(stamp, 0.0) for stamp, _ in wheel]
    confidence = dict(CONFIG["fusion"], gyro_rate_std_radps=0.001,
                      wheel_speed_std_mps=0.001, wheel_slip_fraction=0.01)
    fused, report = fuse_trajectory(stamps, lidar, wheel, gyro, confidence)
    assert 1.0 < fused[-1, 0, 3] < 1.5  # both wheel and LiDAR influence translation
    assert 0 < math.atan2(fused[-1, 1, 0], fused[-1, 0, 0]) < 0.1  # gyro constrains yaw
    assert report["sensors"] == ["lidar", "wheel_speed", "imu_gyro"]


def test_missing_or_stale_motion_fails_instead_of_lidar_fallback():
    with pytest.raises(ValueError, match="wheel"):
        Samples([], 0, 0.25, "wheel speed")
    samples = Samples([(0, 0), (1_000_000_000, 0)], 0, 0.25, "gyro")
    with pytest.raises(ValueError, match="Gap"):
        samples.interval(0, 1)
    with pytest.raises(ValueError, match="cover"):
        samples.interval(2, 3)


def test_gyro_bias_only_estimated_during_stationary_opening():
    timestamps = [i * 100_000_000 for i in range(21)]
    wheel = [(stamp, 0.0) for stamp in timestamps]
    gyro = [(stamp, 0.006) for stamp in timestamps]
    edges, report = preintegrate([0, 1_000_000_000, 2_000_000_000], wheel, gyro, CONFIG["fusion"])
    assert report["gyro_bias_radps"] == pytest.approx(0.006)
    np.testing.assert_allclose(edges[:, :3], 0, atol=1e-12)


@pytest.mark.parametrize("wheel_rate", [.4, None, 0.])
def test_differential_mapping_bias_requires_stationary_wheels(wheel_rate):
    timestamps = [i * 100_000_000 for i in range(21)]
    wheel = [(stamp, 0.) for stamp in timestamps]
    gyro = [(stamp, .4 if wheel_rate else .006) for stamp in timestamps]
    wheel_yaw = None if wheel_rate is None else [(stamp, wheel_rate) for stamp in timestamps]
    edges, report = preintegrate([0, 1_000_000_000, 2_000_000_000], wheel, gyro,
        dict(CONFIG["fusion"], require_wheel_yaw_for_bias=True), wheel_yaw=wheel_yaw)
    assert report["gyro_bias_radps"] == pytest.approx(.006 if wheel_rate == 0. else 0.)
    if wheel_rate:
        np.testing.assert_allclose(edges[:, 2], .4, atol=1e-12)


def test_green_region_excludes_walls_and_unknown_and_v5_reads_it(tmp_path):
    q = np.linspace(-2, 2, 200)
    points = np.vstack([np.column_stack([q, np.full_like(q, side), np.full_like(q, 0.8)]) for side in (-2, 2)]
                       + [np.column_stack([np.full_like(q, side), q, np.full_like(q, 0.8)]) for side in (-2, 2)])
    config = dict(CONFIG["parking"], ground_z_m=0.0)
    floor = make_floor_map(points, config)
    for _ in range(3):
        floor.observe(np.array([0.0, 0.0]), points)
    region = floor.region()
    assert not np.any(region & floor.occupied)
    assert not np.any(region & ~floor.observed)
    middle = floor.cell([0, 0])
    assert region[middle[1], middle[0]]
    assert not region[0, 0]
    report = export_parking_map(tmp_path, floor, [[0, 0, 0]])
    sys.path.insert(0, str(ROOT / "src/planning/truck_trailer_hybrid_astar/planner"))
    from planner.lanelet2_map import load_lanelet2_map, point_in_polygon
    yard = load_lanelet2_map(tmp_path / "lanelet2_map.osm")
    assert len(yard.drivable) == 1
    assert point_in_polygon(0, 0, yard.drivable[0])
    assert not point_in_polygon(2.5, 2.5, yard.drivable[0])
    assert report["unobserved_is_drivable"] is False
    assert (tmp_path / "preview.png").is_file() and (tmp_path / "occupancy.pgm").is_file()
    from PIL import Image
    physical = np.asarray(Image.open(tmp_path / "planning_occupancy.pgm"))[::-1]
    np.testing.assert_array_equal(physical == 254, floor.observed & ~floor.occupied)
    assert np.all(physical[floor.occupied] == 0)
    assert np.all(physical[~floor.observed & ~floor.occupied] == 205)
    metadata = yaml.safe_load((tmp_path / "planning_occupancy.yaml").read_text())
    assert metadata["footprint_model"] == "oriented_rectangle"
    with np.load(tmp_path / "display_mask.npz") as data:
        assert np.all(data["mask"][region])
        assert not data["mask"][0, 0]


def test_repeated_free_scans_clear_a_transient_obstacle():
    q = np.linspace(-2, 2, 200)
    walls = np.vstack([np.column_stack([q, np.full_like(q, side), np.full_like(q, 0.8)]) for side in (-2, 2)]
                      + [np.column_stack([np.full_like(q, side), q, np.full_like(q, 0.8)]) for side in (-2, 2)])
    transient = np.array([[0.0, 0.0, 0.8]])
    floor = make_floor_map(np.vstack([walls, transient]), dict(CONFIG["parking"], ground_z_m=0.0))
    for _ in range(3):
        floor.observe(np.array([-1.0, 0.0]), np.vstack([walls, transient]))
    for _ in range(20):
        floor.observe(np.array([-1.0, 0.0]), walls)
    region = floor.region()
    origin = floor.cell([0, 0])
    assert not floor.occupied[origin[1], origin[0]]
    assert region[origin[1], origin[0]]


def test_later_clear_rays_remove_a_longer_transient_without_erasing_unseen_walls():
    q = np.linspace(-2, 2, 200)
    walls = np.vstack([np.column_stack([q, np.full_like(q, side), np.full_like(q, 0.8)]) for side in (-2, 2)]
                      + [np.column_stack([np.full_like(q, side), q, np.full_like(q, 0.8)]) for side in (-2, 2)])
    transient = np.array([[0., 0., 0.8]])
    floor = make_floor_map(np.vstack([walls, transient]), dict(CONFIG['parking'], ground_z_m=0.0))
    for _ in range(60):
        floor.observe(np.array([-1., 0.]), np.vstack([walls, transient]))
    for _ in range(25):
        floor.observe(np.array([-1., 0.]), walls)
    region = floor.region()
    x, y = floor.cell([0., 0.])
    assert floor.hit_votes[y, x] > floor.free_votes[y, x] * CONFIG['parking']['hit_to_free_ratio']
    assert not floor.occupied[y, x] and region[y, x]
    x, y = floor.cell([-2., 0.])
    assert floor.occupied[y, x]
    # Scans with no endpoints provide no evidence that old walls disappeared.
    evidence = floor.evidence.copy()
    floor.observe(np.array([-1., 0.]), np.empty((0, 3)))
    np.testing.assert_array_equal(floor.evidence, evidence)


def test_vehicle_width_removes_narrow_branch_and_room_behind_narrow_door():
    observed = np.zeros((100, 120), dtype=bool)
    observed[30:60, 5:65] = True  # 3 m wide main corridor
    observed[5:30, 25:31] = True  # 0.6 m branch
    observed[41:47, 65:85] = True  # 0.6 m doorway
    observed[25:65, 85:115] = True  # large room behind narrow doorway
    occupied = np.zeros_like(observed)
    occupied[40:46, 40:46] = True  # an obstacle must survive edge restoration
    region = reachable_floor(observed, occupied, [15, 45], 0.1, CONFIG["parking"])
    assert region[32, 15] and region[57, 15]  # edges restored, no wholesale shrinking
    assert not region[10, 28]
    assert not region[44, 100]
    assert not np.any(region & ~observed) and not np.any(region & occupied)
    # A genuinely wide connection retains the side room.
    observed[37:52, 65:85] = True
    wide = reachable_floor(observed, occupied, [15, 45], 0.1, CONFIG["parking"])
    assert wide[44, 100]


def test_unknown_slit_is_a_barrier_and_origin_needs_clearance():
    observed = np.ones((40, 80), dtype=bool)
    observed[:, 40] = False
    region = reachable_floor(observed, np.zeros_like(observed), [20, 20], 0.1, CONFIG["parking"])
    assert not region[:, 41:].any()
    with pytest.raises(ValueError, match="vehicle clearance"):
        reachable_floor(observed, np.zeros_like(observed), [1, 1], 0.1, CONFIG["parking"])
    with pytest.raises(ValueError, match="outside"):
        reachable_floor(observed, np.zeros_like(observed), [-1, 1], 0.1, CONFIG["parking"])
