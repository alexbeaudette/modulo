"""Stationary calibration, configured estimator geometry, persistence and ROS output."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/perception/lidar_hitch_angle'))
from lidar_hitch_angle.calibration import CalibrationWindow, save_calibration


def fill_window(window, angle=3.0):
    for now in np.arange(0, 4.1, 0.1):
        window.speed(0., float(now))
        window.add(angle, float(now))


def test_zero_window_requires_stationary_fresh_continuous_stable_data():
    window = CalibrationWindow()
    fill_window(window)
    assert window.summary(4.1)['ready']
    assert window.summary(4.1)['mean_deg'] == pytest.approx(3.)
    assert not window.summary(5.)['ready']
    window.speed(0.1, 4.2)
    assert not window.samples
    fill_window(window)
    window.add(3., 5.)
    assert len(window.samples) == 1  # missing scans restart collection
    for now in np.arange(6., 10.1, 0.1):
        window.speed(0., now)
        window.add(10. * (-1 if int(now * 10) % 2 else 1), now)
    assert not window.summary(10.1)['ready']


def test_calibration_file_is_replaced_and_readable(tmp_path):
    path = tmp_path / 'config/hitch.yaml'
    save_calibration(path, {'hitch_angle_offset_deg': 3.})
    save_calibration(path, {'hitch_angle_offset_deg': -2.})
    assert yaml.safe_load(path.read_text()) == {'hitch_angle_offset_deg': -2.}
    assert list(path.parent.iterdir()) == [path]


@pytest.fixture
def estimator(tmp_path):
    rclpy = pytest.importorskip('rclpy')
    from lidar_hitch_angle.hitch_filter_vis import HitchAngleEstimatorFiltered
    config = ROOT / 'src/perception/lidar_hitch_angle/config/lidar_hitch_angle.param.yaml'
    rclpy.init(args=['--ros-args', '--params-file', str(config), '-p',
                    f'calibration_file:={tmp_path / "hitch.yaml"}'])
    node = HitchAngleEstimatorFiltered()
    try:
        yield node
    finally:
        node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize('angle', [-80., -60., -30., -15., 0., 15., 30., 60., 80.])
def test_front_face_angles_and_sign_follow_geometry(estimator, angle):
    from builtin_interfaces.msg import Time
    theta = np.radians(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    lateral, height = np.meshgrid(np.linspace(-0.31, 0.31, 30), np.linspace(0.1, 0.6, 5))
    xy = np.column_stack([np.full(lateral.size, 0.395), lateral.ravel()]) @ rotation.T + [-1.10, 0.]
    points = np.column_stack([xy, height.ravel()])
    estimator.kf_x[0, 0] = angle
    selected, _ = estimator._filter_roi(points)
    assert len(selected) >= 10
    raw = estimator._compute_hitch_angle_lshape(selected)
    assert raw == pytest.approx(angle, abs=0.3)
    published = []
    estimator.trailer_state_pub = SimpleNamespace(publish=published.append)
    estimator._publish_trailer_state(raw, Time())
    assert np.degrees(published[0].hitch_angle) == pytest.approx(-angle, abs=0.3)


@pytest.mark.parametrize('sign', [-1., 1.])
def test_short_visible_corner_tracks_across_forty_five_degrees(estimator, sign):
    rng = np.random.default_rng(14)
    for angle in sign * np.arange(30., 81., 2.):
        # Only 8 cm of each face is visible around the nearest front corner.
        # Their diagonal must never become the fitted trailer heading.
        front = np.column_stack([np.full(60, 0.395), sign * np.linspace(-0.31, -0.23, 60)])
        side = np.column_stack([np.linspace(0.315, 0.395, 60), np.full(60, -sign * 0.31)])
        theta = np.radians(angle)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        xy = np.vstack([front, side]) @ rotation.T + [-1.10, 0.]
        xy += rng.normal(0., 0.002, xy.shape)
        points = np.column_stack([xy, np.full(len(xy), 0.3)])
        raw = estimator._compute_hitch_angle_lshape(points)
        assert raw == pytest.approx(angle, abs=1.5)
        estimator.kf_x[0, 0] = raw


@pytest.mark.parametrize('angle', [-70., 70.])
def test_cold_start_with_bent_trailer_publishes_without_zero_heading_prior(estimator, angle):
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header
    states = []
    estimator.trailer_state_pub = SimpleNamespace(publish=states.append)
    theta = np.radians(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    xy = np.column_stack([np.full(80, 0.395), np.linspace(-0.31, 0.31, 80)]) @ rotation.T + [-1.10, 0.]
    points = np.column_stack([xy, np.full(80, 0.3)])
    header = Header(frame_id='lidar')
    header.stamp.sec = 1
    estimator.pointcloud_callback(point_cloud2.create_cloud_xyz32(header, points.astype(np.float32)))
    assert len(states) == 1
    assert np.degrees(states[0].hitch_angle) == pytest.approx(-angle, abs=0.3)


def test_zero_service_saves_offset_and_rejects_stale_or_moving_data(estimator, monkeypatch):
    from std_srvs.srv import Trigger
    import lidar_hitch_angle.hitch_filter_vis as module
    from rclpy.parameter import Parameter
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: 4.1))
    fill_window(estimator.calibration)
    response = estimator._zero(Trigger.Request(), Trigger.Response())
    assert response.success
    assert estimator.get_parameter('hitch_angle_offset_deg').value == pytest.approx(3.)
    saved = yaml.safe_load(Path(estimator._calibration_file).read_text())
    assert saved['hitch_angle_offset_deg'] == pytest.approx(3.)
    assert saved['hitch_angle_sign'] == -1.
    assert not estimator._zero(Trigger.Request(), Trigger.Response()).success
    rejected = estimator.set_parameters_atomically([Parameter('roi_x_min', value=10.)])
    assert not rejected.successful
    assert estimator.get_parameter('roi_x_min').value == -1.2
    assert yaml.safe_load(Path(estimator._calibration_file).read_text()) == saved


@pytest.mark.parametrize('angle', [-30., -15., 0., 15., 30.])
def test_full_front_direction_tolerates_surface_offset_from_hinge_prior(estimator, angle):
    theta = np.radians(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    # The visible surface is 3 cm behind the nominal body dimension. Its
    # direction still measures heading; an anchored-only fit rotated it away.
    lateral, height = np.meshgrid(np.linspace(-0.31, 0.31, 80), np.linspace(0.1, 0.6, 5))
    xy = np.column_stack([np.full(lateral.size, 0.365), lateral.ravel()]) @ rotation.T + [-1.10, 0.]
    points = np.column_stack([xy, height.ravel()])
    measured = estimator._compute_hitch_angle_lshape(points)
    assert measured == pytest.approx(angle, abs=0.3)


@pytest.mark.parametrize('sign', [-1., 1.])
def test_recorded_recessed_front_keeps_publishing_through_face_flip(estimator, sign):
    import json
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header

    # L_B_f_SWMPC_2 selected clouds 528..534, one return per 1 cm XY
    # cell as in the estimator. Scans 529..533 used to fit -66..-64 deg
    # and reset the filter on the fifth scan. Also check the mirrored bend.
    states, statuses = [], []
    estimator.trailer_state_pub = SimpleNamespace(publish=states.append)
    estimator.calibration_pub = SimpleNamespace(publish=statuses.append)
    with np.load(ROOT / 'tests/fixtures/hitch_front_swmpc_2.npz') as scans:
        for i in range(7):
            points = scans[f'scan_{528 + i}']
            points[:, 1] *= sign
            header = Header(frame_id='lidar')
            header.stamp.sec, header.stamp.nanosec = 1, i * 100_000_000
            estimator.pointcloud_callback(point_cloud2.create_cloud_xyz32(header, points))
            status = json.loads(statuses[-1].data)
            assert status['fit_source'] == 'visible_front'
            assert status['raw_deg'] == pytest.approx(sign * 12., abs=1.)
            assert status['rejection_reason'] is None
            assert len(states) == i + 1
            assert states[-1].stamp == header.stamp
            assert np.degrees(states[-1].hitch_angle) == pytest.approx(-sign * 12., abs=1.)


def test_measured_curve_is_persistent_monotonic_and_shared_by_status_and_feedback(estimator, monkeypatch):
    from rclpy.parameter import Parameter
    from std_msgs.msg import String
    from builtin_interfaces.msg import Time
    from std_srvs.srv import Trigger
    import json
    import lidar_hitch_angle.hitch_filter_vis as module
    curve = dict(hitch_angle_correction_input_deg=[-40., -20., 0., 16., 32., 48.],
                 hitch_angle_correction_output_deg=[-45., -15., 0., 15., 30., 45.])
    result = estimator.set_parameters_atomically([Parameter(k, value=v) for k, v in curve.items()])
    assert result.successful
    assert estimator._calibrated_angle(-16.) == pytest.approx(15.)
    assert estimator._calibrated_angle(-24.) == pytest.approx(22.5)
    # Beyond the last reference keep a positive slope; do not clamp to 45°.
    assert estimator._calibrated_angle(-64.) == pytest.approx(60.)
    state, status = [], []
    estimator.trailer_state_pub = SimpleNamespace(publish=state.append)
    estimator.calibration_pub = SimpleNamespace(publish=status.append)
    estimator._publish_calibration(100, -16., -16.)
    estimator.kf_x[1, 0] = 2.
    estimator._publish_trailer_state(-16., Time())
    assert json.loads(status[-1].data)['angle_deg'] == pytest.approx(15.)
    assert np.degrees(state[-1].hitch_angle) == pytest.approx(15.)
    assert np.degrees(state[-1].hitch_rate) == pytest.approx(-1.875)
    # Zeroing and changing the ROI must retain the measured curve on disk.
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: 4.1))
    fill_window(estimator.calibration)
    assert estimator._zero(Trigger.Request(), Trigger.Response()).success
    assert estimator._calibrated_angle(3.) == pytest.approx(0.)
    assert estimator.set_parameters_atomically([Parameter('roi_y_half', value=0.7)]).successful
    saved = yaml.safe_load(Path(estimator._calibration_file).read_text())
    for key, value in curve.items():
        assert saved[key] == value
    # New node startup reads the same saved references.
    from lidar_hitch_angle.hitch_filter_vis import HitchAngleEstimatorFiltered
    reloaded = HitchAngleEstimatorFiltered()
    try:
        for key, value in curve.items():
            assert list(reloaded.get_parameter(key).value) == value
        assert reloaded._calibrated_angle(3.) == pytest.approx(0.)
    finally:
        reloaded.destroy_node()


@pytest.mark.parametrize('inputs,outputs', [
    ([-20., 0., 20.], [-20., 0.]),
    ([-20., 0., 0.], [-20., 0., 20.]),
    ([-20., 0., 20.], [20., 0., -20.]),
    ([-20., 0., 20.], [-20., 1., 20.]),
    ([-20., 0., float('nan')], [-20., 0., 20.]),
])
def test_invalid_curve_cannot_replace_saved_calibration(estimator, inputs, outputs):
    from rclpy.parameter import Parameter
    assert estimator.set_parameters_atomically([Parameter('roi_y_half', value=0.7)]).successful
    before = Path(estimator._calibration_file).read_bytes()
    result = estimator.set_parameters_atomically([
        Parameter('hitch_angle_correction_input_deg', value=inputs),
        Parameter('hitch_angle_correction_output_deg', value=outputs)])
    assert not result.successful
    assert Path(estimator._calibration_file).read_bytes() == before


def test_sensor_qos_and_callback_publish_selected_points_and_diagnostics(estimator):
    from rclpy.qos import ReliabilityPolicy
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header
    import json
    assert estimator.subscription.qos_profile.reliability == ReliabilityPolicy.BEST_EFFORT
    selected, status = [], []
    estimator.selected_pub = SimpleNamespace(publish=selected.append)
    estimator.calibration_pub = SimpleNamespace(publish=status.append)
    points = np.column_stack([np.full(50, -0.705), np.linspace(-0.31, 0.31, 50), np.full(50, 0.3)])
    header = Header(frame_id='lidar')
    header.stamp.sec = 1
    estimator.pointcloud_callback(point_cloud2.create_cloud_xyz32(header, points.astype(np.float32)))
    assert selected[0].width == 50
    assert json.loads(status[0].data)['points'] == 50
    assert not json.loads(status[0].data)['ready']  # no CAN feedback


def test_partial_face_width_prior_cannot_flip_heading_by_ninety_degrees(estimator):
    # A partly visible side is 0.62 m long but only 0.20 m wide. Matching its
    # longitudinal extent to trailer_width previously overruled continuity.
    x, y = np.meshgrid(np.linspace(-1.1, -0.48, 30), np.linspace(-0.1, 0.1, 10))
    points = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 0.3)])
    angle = estimator._compute_hitch_angle_lshape(points)
    assert not np.isfinite(angle) or abs(angle) < 10.


def visible_side(angle, *, offset=0., end=.36):
    """Tall trailer panel in the LiDAR frame, with no visible front face."""
    u, z = np.meshgrid(np.linspace(-.48, end, 96), np.linspace(-.05, .24, 6))
    theta = np.radians(angle)
    c, s = np.cos(theta), np.sin(theta)
    v = -np.sign(angle) * (.31 + offset)
    xy = np.column_stack([u.ravel() * c - v * s - 1.10, u.ravel() * s + v * c])
    xy += np.random.default_rng(42).normal(0., .003, xy.shape)
    return np.column_stack([xy, z.ravel()])


@pytest.mark.parametrize('sign', [-1., 1.])
def test_high_angle_clutter_recovers_from_current_side_measurements(estimator, sign):
    import json
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header

    states, statuses = [], []
    estimator.trailer_state_pub = SimpleNamespace(publish=states.append)
    estimator.calibration_pub = SimpleNamespace(publish=statuses.append)
    header = Header(frame_id='lidar')
    header.stamp.sec = 1
    # Establish tracking with a clean scan before the front ROI fills with clutter.
    initial = visible_side(sign * 65.)
    estimator.pointcloud_callback(point_cloud2.create_cloud_xyz32(header, initial.astype(np.float32)))
    assert len(states) == 1
    clutter = np.random.default_rng(15).uniform(
        [-.66, .55, .05], [-.41, .81, .25], size=(260, 3))
    clutter[:, 1] *= sign
    angles = sign * np.arange(65.5, 85.5, .5)
    for i, angle in enumerate(angles, 1):
        points = np.vstack([visible_side(angle), clutter])
        header.stamp.sec, header.stamp.nanosec = divmod(1_000_000_000 + i * 100_000_000, 1_000_000_000)
        estimator.pointcloud_callback(point_cloud2.create_cloud_xyz32(header, points.astype(np.float32)))
        status = json.loads(statuses[-1].data)
        assert status['fit_source'] == 'visible_side'
        assert status['rejection_reason'] is None
        assert status['raw_deg'] == pytest.approx(angle, abs=.3)
        assert len(states) == i + 1
        assert states[-1].stamp == header.stamp
        assert np.degrees(states[-1].hitch_angle) == pytest.approx(-angle, abs=1.0)
    # Once the panel disappears, the previous estimate must not refresh feedback.
    header.stamp.nanosec += 100_000_000
    estimator.pointcloud_callback(point_cloud2.create_cloud_xyz32(header, clutter.astype(np.float32)))
    assert len(states) == 1 + len(angles)
    assert json.loads(statuses[-1].data)['rejection_reason'] == 'unsupported_geometry'


@pytest.mark.parametrize('sign', [-1., 1.])
def test_side_only_start_and_wrong_face_recovery(estimator, sign, monkeypatch):
    import json
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header

    states, statuses = [], []
    estimator.trailer_state_pub = SimpleNamespace(publish=states.append)
    estimator.calibration_pub = SimpleNamespace(publish=statuses.append)
    header = Header(frame_id='lidar')
    header.stamp.sec = 1
    clutter = np.random.default_rng(15).uniform(
        [-.66, .55, .05], [-.41, .81, .25], size=(260, 3))
    clutter[:, 1] *= sign
    for index, angle in enumerate(sign * np.array([79., 80., 81., 82.])):
        if index == 1:
            # A finite wrong-face result used to prevent the side retry.
            monkeypatch.setattr(estimator, '_compute_hitch_angle_lshape', lambda pts: -sign * 90.)
        header.stamp.nanosec = [0, 100_000_000, 200_000_000, 700_000_000][index]
        points = np.vstack([visible_side(angle), clutter])
        estimator.pointcloud_callback(point_cloud2.create_cloud_xyz32(header, points.astype(np.float32)))
        assert len(states) == index + 1
        assert states[-1].stamp == header.stamp
        status = json.loads(statuses[-1].data)
        assert status['fit_source'] == 'visible_side'
        assert status['raw_deg'] == pytest.approx(angle, abs=.3)
        assert np.degrees(states[-1].hitch_angle) == pytest.approx(-angle, abs=2.)


def test_side_recovery_rejects_walls_sparse_and_diffuse_returns(estimator):
    panel = visible_side(67.)
    flat = panel.copy()
    flat[:, 2] = .1
    clutter = np.random.default_rng(1).uniform(
        [-1.2, -.65, -.09], [-.35, .65, .3], size=(20000, 3))
    for points in (flat, panel[:12], visible_side(67., offset=.06),
                   visible_side(67., end=.78), visible_side(55.), clutter):
        assert not np.isfinite(estimator._fit_visible_side(points, 67.))
    for points in (flat, panel[:12], visible_side(67., offset=.06),
                   visible_side(67., end=.78), clutter):
        assert not np.isfinite(estimator._acquire_visible_side(points))


@pytest.mark.parametrize('wrong_axis', [-102., 65.7])
def test_repeated_kalman_rejects_cannot_extrapolate_or_admit_wrong_axis(estimator, wrong_axis):
    estimator.kf_x[:] = [[-12.], [-11.]]
    estimator.kf_P = np.diag([1., 1.])
    estimator._supported_angle = wrong_axis
    for _ in range(100):
        assert estimator._kalman_update(wrong_axis, 0.1) is None
    assert estimator.kf_x[:, 0] == pytest.approx([-12., 0.])
    assert estimator._kalman_update(-13., 0.1) == pytest.approx(-12.2740, abs=0.01)


@pytest.mark.parametrize('sign', [-1., 1.])
def test_gate_lockout_recovers_nearby_heading_then_tracks_large_angles(estimator, sign):
    estimator.kf_x[:] = [[sign * 50.], [0.]]
    estimator.kf_P = np.diag([1., 1.])
    for angle in [60., 60.5, 61., 61.5]:
        assert estimator._kalman_update(sign * angle, 0.1) is None
    assert estimator._kalman_update(sign * 62., 0.1) == pytest.approx(sign * 62.)
    for angle in np.linspace(62., 85., 100):
        result = estimator._kalman_update(sign * angle, 0.1)
        assert result is not None
        assert result == pytest.approx(sign * angle, abs=2.)


def test_inconsistent_or_interrupted_rejects_do_not_reacquire(estimator):
    estimator.kf_P = np.diag([1., 1.])
    for angle in [15., -15.] * 10:
        assert estimator._kalman_update(angle, 0.1) is None
    for _ in range(3):
        assert estimator._kalman_update(15., 0.1) is None
    assert estimator._kalman_update(float('nan'), 0.1) is None
    for _ in range(4):
        assert estimator._kalman_update(15., 0.1) is None
    assert estimator._kalman_update(15., 0.5) is None
    assert estimator.kf_x[0, 0] == 0.


def test_rejected_fit_is_diagnostic_only_and_does_not_refresh_trailer_state(estimator, monkeypatch):
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header
    import json

    states, statuses, raw = [], [], []
    estimator.trailer_state_pub = SimpleNamespace(publish=states.append)
    estimator.calibration_pub = SimpleNamespace(publish=statuses.append)
    estimator.angle_raw_pub = SimpleNamespace(publish=raw.append)
    estimator.kf_P = np.diag([1., 1.])
    monkeypatch.setattr(estimator, '_compute_hitch_angle_lshape', lambda pts: 90.)
    points = np.column_stack([np.full(50, -0.705), np.linspace(-0.31, 0.31, 50), np.full(50, 0.3)])
    header = Header(frame_id='lidar')
    header.stamp.sec = 1
    estimator.pointcloud_callback(point_cloud2.create_cloud_xyz32(header, points.astype(np.float32)))
    assert raw[-1].data == 90.
    assert json.loads(statuses[-1].data)['filtered_deg'] is None
    assert not states


def test_consistent_nearby_fits_restore_published_feedback_after_lockout(estimator, monkeypatch):
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header

    states = []
    estimator.trailer_state_pub = SimpleNamespace(publish=states.append)
    estimator.kf_x[:] = [[60.], [0.]]
    estimator.kf_P = np.diag([1., 1.])
    monkeypatch.setattr(estimator, '_compute_hitch_angle_lshape', lambda pts: 72.)
    points = np.column_stack([np.full(50, -0.705), np.linspace(-0.31, 0.31, 50), np.full(50, 0.3)])
    for index in range(7):
        header = Header(frame_id='lidar')
        header.stamp.sec, header.stamp.nanosec = 1, index * 100_000_000
        estimator.pointcloud_callback(point_cloud2.create_cloud_xyz32(header, points.astype(np.float32)))
        if index < 4:
            assert not states
    assert len(states) == 3
    assert np.degrees(states[-1].hitch_angle) == pytest.approx(-72.)


def test_out_of_range_state_is_withheld_instead_of_clamped_to_ninety(estimator):
    from builtin_interfaces.msg import Time
    states = []
    estimator.trailer_state_pub = SimpleNamespace(publish=states.append)
    estimator._publish_trailer_state(-102., Time())
    assert not states


def test_gui_bridge_can_call_zero_service_and_save_region(estimator):
    import time
    sys.path.insert(0, str(ROOT / 'src/gui/agilex_app'))
    from agilex_app.ros import RosBridge
    bridge = RosBridge()
    # The launch renames the estimator; this fixture uses its unremapped name.
    from rcl_interfaces.srv import SetParametersAtomically
    bridge.node.destroy_client(bridge._hitch_parameters)
    bridge._hitch_parameters = bridge.node.create_client(
        SetParametersAtomically, '/hitch_angle_estimator_filtered/set_parameters_atomically')
    bridge._executor.add_node(estimator)
    bridge.status.set(SimpleNamespace(mode='robot', trailer=True, state=6))
    bridge.start()
    def wait_for(predicate):
        deadline = time.monotonic() + 5.
        while not predicate() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert predicate()
    try:
        wait_for(lambda: bridge._zero_client.service_is_ready() and bridge._hitch_parameters.service_is_ready())
        now = time.monotonic()
        for stamp in np.linspace(now - 4., now, 41):
            estimator.calibration.speed(0., stamp)
            estimator.calibration.add(2., stamp)
        bridge.calibrate_hitch()
        wait_for(lambda: bridge.hitch_reply is not None and bridge.hitch_reply[1] != 'Saving calibration…')
        assert bridge.hitch_reply[0], bridge.hitch_reply
        assert estimator.get_parameter('hitch_angle_offset_deg').value == pytest.approx(2.)
        bridge.status.set(SimpleNamespace(mode='robot', trailer=True, state=6))
        bridge.calibrate_hitch({'roi_y_half': 0.8})
        wait_for(lambda: bridge.hitch_reply[1] != 'Saving calibration…')
        assert bridge.hitch_reply[0], bridge.hitch_reply
        assert estimator.get_parameter('roi_y_half').value == 0.8
        bridge.status.set(SimpleNamespace(mode='robot', trailer=True, state=3))
        bridge.calibrate_hitch()
        assert not bridge.hitch_reply[0]
    finally:
        bridge._executor.remove_node(estimator)
        bridge.shutdown()
