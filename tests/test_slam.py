"""2D mapping sensor geometry, planner export, and runtime boundaries."""
import importlib.util
from math import pi
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
for path in ('src/localization/agilex_localization', 'src/bringup/agilex_bringup',
             'src/planning/differential_planner'):
    sys.path.insert(0, str(ROOT / path))
from agilex_localization.slam_io import occupied_points, project_scan, save_map
from agilex_localization.pcd_io import load_pcd_xyz
from agilex_bringup.session import SessionConfig
from agilex_bringup.vehicle_profiles import load_profile
from agilex_bringup.vehicle_runtime import resolve_runtime


def test_projection_uses_sensor_origin_nearest_return_and_self_height_filters():
    points = np.array([[2., 0, .5], [3., 0, .5], [.1, 0, .5],
                       [2., 0, .1], [2., 0, 2.], [1., 1., .5],
                       [4., 0, np.nan], [-2., 0, .5]])
    ranges = project_scan(points, [1., 0], [-.5, .5, -.5, .5],
                          [[.9, 1.1, .9, 1.1, .2, .8]], bins=8)
    assert ranges[4] == pytest.approx(1.)
    assert ranges[0] == pytest.approx(3.)  # +/- pi wrap to the same angular bin
    assert np.isfinite(ranges).sum() == 2
    assert np.isinf(project_scan(np.empty((0, 3)), [0, 0], [-1, 1, -1, 1])).all()


def test_export_preserves_unknown_and_coordinates_and_is_selectable(tmp_path):
    from differential_planner.grid import load_map
    profile = load_profile(ROOT / 'config/vehicles/diff_drive_robot.json')
    data = np.full((20, 25), -1)
    data[2:18, 2:23] = 0
    data[2, 2:23] = 100
    data[17, 2:23] = 100
    data[4, 4] = 50  # ambiguous occupancy must remain blocked
    origin = (-2., 3., pi / 2)
    output = save_map(tmp_path, 'room', data, .05, origin, profile)
    metadata = yaml.safe_load((output / 'map.yaml').read_text())
    assert metadata['origin'] == list(origin)
    from PIL import Image
    image = np.asarray(Image.open(output / 'map.pgm'))[::-1]
    assert np.all(image[data == -1] == 205)
    assert np.all(image[data == 100] == 0)
    assert np.all(image[data == 0] == 254)
    assert image[4, 4] == 205
    grid = load_map(output / 'planning_occupancy.yaml')
    assert grid.blocked[0, 0] and grid.blocked[4, 4]
    assert not grid.blocked[3, 3]
    points = load_pcd_xyz(output / 'pointcloud_map.pcd')
    expected = occupied_points(data, .05, origin)
    assert np.allclose(np.unique(points[:, :2], axis=0), np.unique(expected[:, :2], axis=0))
    assert np.ptp(points[:, 2]) > 1.  # vertical wall normals for existing point-to-plane localizer
    report = yaml.safe_load((output / 'map_metadata.yaml').read_text())
    assert report['loop_closure'] and report['localization_mode'] == '2d'
    assert report['lidar_projection_version'] == profile['sensors'][0]['lidar_projection_version']
    with pytest.raises(ValueError, match='already exists'):
        save_map(tmp_path, 'room', data, .05, origin, profile)
    with pytest.raises(ValueError):
        save_map(tmp_path, '../escape', data, .05, origin, profile)
    with pytest.raises(ValueError, match='free space'):
        save_map(tmp_path, 'empty', np.zeros((10, 10)), .05, origin, profile)
    assert not (tmp_path / 'empty').exists()
    assert not list(tmp_path.glob('.slam_*'))


def test_mapping_runtime_needs_lidar_but_no_prior_map_or_imu():
    profile = load_profile(ROOT / 'config/vehicles/diff_drive_robot.json')
    profile['sensors'] = [s for s in profile['sensors'] if s['type'] == 'airy']
    plan = resolve_runtime(profile, mode='robot', operation='mapping')
    plan.require_supported()
    assert {'slam', 'lidar', 'base', 'joy', 'visualization'} == set(plan.components)
    assert 'Pose' in plan.feedback
    assert not {'planning', 'control', 'localization'} & set(plan.components)
    state = next(n for n in plan.nodes if n.name == 'differential_state')
    assert state.parameters['odom_frame'] == 'odom' and state.parameters['odom_topic'] == '/odom'
    assert not any(n.name == 'localization' for n in plan.nodes)
    profile['sensors'] = []
    assert 'LiDAR' in resolve_runtime(profile, mode='robot', operation='mapping').problem
    assert resolve_runtime(profile, mode='simulation', operation='mapping').problem
    config = SessionConfig(vehicle_profile=str(ROOT / 'config/vehicles/diff_drive_robot.json'),
                           mode='robot', operation='mapping', map_name='')
    assert config.updated(mode='simulation', map_name='lab').operation == 'autonomy'


def test_mapping_launch_has_lifecycle_autostart_and_no_old_map(monkeypatch):
    pytest.importorskip('launch')
    from launch import LaunchContext
    from launch.actions import RegisterEventHandler
    from launch_ros.actions import LifecycleNode, Node
    spec = importlib.util.spec_from_file_location('slam_launch', ROOT / 'src/bringup/agilex_bringup/launch/agilex.launch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, '_resolve_map', lambda _: pytest.fail('Mapping resolved an existing map'))
    monkeypatch.setenv('ROS_DISTRO', 'lyrical')
    config = SessionConfig(vehicle_profile=str(ROOT / 'config/vehicles/diff_drive_robot.json'),
                           mode='robot', operation='mapping')
    context = LaunchContext()
    context.launch_configurations.update(dict(a.split(':=', 1) for a in config.arguments('all')))
    actions = module._setup(context)
    nodes = [a for a in actions if isinstance(a, Node)]
    assert sum(isinstance(a, LifecycleNode) for a in nodes) == 1
    assert len([a for a in actions if isinstance(a, RegisterEventHandler)]) == len(nodes) + 2
    assert not any(a.node_executable in ('differential_controller', 'differential_planner', 'localization') for a in nodes)


def test_projected_scan_and_corrected_pose_use_real_ros_messages(tmp_path):
    rclpy = pytest.importorskip('rclpy')
    from types import SimpleNamespace
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
    from std_msgs.msg import Header, String
    from agilex_localization.slam_node import SlamBridge
    from differential_drive.state_node import StateNode
    path = ROOT / 'config/vehicles/diff_drive_robot.json'
    rclpy.init(args=['--ros-args', '-p', f'vehicle_profile:={path}', '-p', f'maps_root:={tmp_path}',
                     '-p', 'odom_frame:=odom', '-p', 'odom_topic:=/odom',
                     '-p', 'left_feedback_sign:=-1.0', '-p', 'right_feedback_sign:=-1.0'])
    state, bridge = None, None
    try:
        state, bridge = StateNode(), SlamBridge()
        odometry, transforms, scans, poses = [], [], [], []
        state.publisher = SimpleNamespace(publish=odometry.append)
        state.tf = SimpleNamespace(sendTransform=transforms.append)
        bridge.scans = SimpleNamespace(publish=scans.append)
        bridge.poses = SimpleNamespace(publish=poses.append)
        # Two alternating pairs establish the encoder baseline and stationary readiness.
        for _ in range(4):
            state.feedback(String(data='{"LEFT_Feedback": 0, "RIGHT_Feedback": 0, "position_ok": true}'))
        state.tick()
        assert odometry[-1].header.frame_id == 'odom'
        assert transforms[-1].header.frame_id == 'odom'
        bridge.odometry(odometry[-1])
        correction = TransformStamped()
        correction.header = Header(stamp=bridge.get_clock().now().to_msg(), frame_id='map')
        correction.child_frame_id = 'odom'
        correction.transform.translation.x = 1.
        correction.transform.rotation.w = 1.
        bridge.buffer.set_transform(correction, 'test')
        angles = np.linspace(-pi, pi, 100, endpoint=False)
        points = np.column_stack((3 * np.cos(angles) + bridge.origin[0],
                                  3 * np.sin(angles) + bridge.origin[1], np.full(100, .5)))
        stamp = bridge.get_clock().now().to_msg()
        bridge.cloud(create_cloud_xyz32(Header(stamp=stamp, frame_id='base_link'), points))
        bridge.tick()
        assert scans[-1].header.frame_id == 'slam_laser'
        assert np.allclose(np.asarray(scans[-1].ranges)[np.isfinite(scans[-1].ranges)], 3., atol=1e-6)
        assert poses[-1].header.frame_id == 'map'
        assert poses[-1].pose.pose.position.x == pytest.approx(1.)
        before = len(poses)
        bridge.odom_at = -float('inf')
        bridge.tick()
        assert len(poses) == before  # stale feedback must not be presented as fresh localization
    finally:
        for node in (state, bridge):
            if node is not None:
                node.destroy_node()
        rclpy.shutdown()


def test_exported_wall_reference_can_localize_planar_scans(tmp_path):
    from agilex_localization.scan_matcher import ScanMatcher, pose_from_xyz_yaw
    data = np.zeros((80, 100), dtype=int)
    data[[0, -1], :] = 100
    data[:, [0, -1]] = 100
    profile = load_profile(ROOT / 'config/vehicles/diff_drive_robot.json')
    output = save_map(tmp_path, 'room', data, .1, (-5., -4., 0.), profile)
    points = load_pcd_xyz(output / 'pointcloud_map.pcd')
    matcher = ScanMatcher(points, map_voxel_m=.2, normal_k=12, normal_max_radius_m=1.)
    result = matcher.align(points[::3], pose_from_xyz_yaw(.08, -.06, 0., .02), planar=True)
    assert result.inlier_ratio > .9
    assert np.linalg.norm(result.pose[:2, 3]) < .03


@pytest.mark.skipif(__import__('os').environ.get('RUN_ROS_INTEGRATION') != '1',
                    reason='Requires local DDS and installed SLAM Toolbox')
def test_real_slam_toolbox_builds_and_saves_a_map_without_hardware(tmp_path):
    import os
    import subprocess
    import time
    import rclpy
    from ament_index_python.packages import get_package_prefix, PackageNotFoundError
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from nav_msgs.msg import OccupancyGrid, Odometry
    from std_msgs.msg import Header, String
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
    from agilex_msgs.srv import SessionCommand
    from agilex_bringup.session import terminate
    try:
        get_package_prefix('slam_toolbox')
    except PackageNotFoundError:
        pytest.skip('Install SLAM Toolbox to run the algorithm integration check')
    rclpy.init()
    node = Node('slam_synthetic_sensors')
    feedback = node.create_publisher(String, '/vehicle/status_json', 10)
    clouds = node.create_publisher(PointCloud2, '/rslidar_points', qos_profile_sensor_data)
    maps, poses = [], []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(OccupancyGrid, '/map', maps.append, latched)
    node.create_subscription(Odometry, '/localization/kinematic_state', poses.append, 10)
    client = node.create_client(SessionCommand, '/agilex/slam/save')
    x, y = np.linspace(-5, 5, 300), np.linspace(-4, 4, 240)
    xy = np.concatenate((np.column_stack((x, np.full_like(x, -4))),
                         np.column_stack((x, np.full_like(x, 4))),
                         np.column_stack((np.full_like(y, -5), y)),
                         np.column_stack((np.full_like(y, 5), y))))
    points = np.column_stack((xy, np.full(len(xy), .6))).astype(np.float32)
    env = {**os.environ, 'AGILEX_MAPS': str(tmp_path / 'maps')}
    log_path = tmp_path / 'slam.log'
    process = None
    try:
        with log_path.open('w') as log:
            process = subprocess.Popen(['ros2', 'launch', 'agilex_bringup', 'agilex.launch.py',
                f'vehicle_profile:={ROOT / "config/vehicles/diff_drive_robot.json"}',
                'operation:=mapping', 'component:=slam', 'sim:=false'],
                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline, last_cloud = time.monotonic() + 25, 0.
        while time.monotonic() < deadline and not (maps and poses):
            assert process.poll() is None, log_path.read_text()
            feedback.publish(String(data='{"LEFT_Feedback": 0, "RIGHT_Feedback": 0, "position_ok": true}'))
            now = time.monotonic()
            if now - last_cloud > .15:
                clouds.publish(create_cloud_xyz32(Header(stamp=node.get_clock().now().to_msg(), frame_id='base_link'), points))
                last_cloud = now
            rclpy.spin_once(node, timeout_sec=.04)
        assert maps and poses, log_path.read_text()
        assert maps[-1].header.frame_id == 'map'
        assert 0 in maps[-1].data and 100 in maps[-1].data
        assert poses[-1].header.frame_id == 'map'
        assert client.wait_for_service(timeout_sec=2.)
        future = client.call_async(SessionCommand.Request(map='synthetic_room'))
        rclpy.spin_until_future_complete(node, future, timeout_sec=10.)
        assert future.done(), log_path.read_text()
        assert future.result().accepted, future.result().message
        output = tmp_path / 'maps/generated/synthetic_room'
        assert (output / 'planning_occupancy.yaml').is_file()
        assert len(load_pcd_xyz(output / 'pointcloud_map.pcd')) > 100
    finally:
        if process is not None:
            terminate(process)
        node.destroy_node()
        rclpy.shutdown()
