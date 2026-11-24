"""Run the real native ROS node on synthetic stationary feedback, without hardware.

Requires the built agilex_msgs overlay and ROS Python environment. It verifies
reference pairing, signed speeds, stopped goal acceptance, collision stopping,
and bounded worker/process shutdown. This is a ROS contract test, not tracking.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable', required=True)
    parser.add_argument('--direction', choices=('forward', 'reverse'), default='forward')
    args = parser.parse_args()
    # Isolate discovery from any robot or ordinary simulator session.
    os.environ['ROS_DOMAIN_ID'] = str(50 + os.getpid() % 40)
    os.environ['ROS_LOCALHOST_ONLY'] = '1'

    import rclpy
    from agilex_msgs.msg import SteeringReport, TrailerState, Trajectory
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, Path as RosPath
    from rcl_interfaces.srv import SetParameters
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Bool, String

    direction = 1 if args.direction == 'forward' else -1
    rclpy.init()
    node = rclpy.create_node('cpp_v5_contract_probe')
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
    odom_pub = node.create_publisher(Odometry, '/localization/kinematic_state', 1)
    hitch_pub = node.create_publisher(TrailerState, '/vehicle/trailer_state', 1)
    steer_pub = node.create_publisher(SteeringReport, '/vehicle/status/steering_status', 1)
    goal_pub = node.create_publisher(PoseStamped, '/planning/mission_planning/goal', 1)
    cloud_pub = node.create_publisher(PointCloud2, '/perception/obstacle_points', 1)
    map_stop_pub = node.create_publisher(Bool, '/safety/collision_stop/map', latched)
    lidar_stop_pub = node.create_publisher(Bool, '/safety/collision_stop/lidar', latched)
    parameter_client = node.create_client(SetParameters, '/planner/set_parameters')
    trajectories, paths, statuses = [], [], []
    node.create_subscription(Trajectory, '/planning/planner/trajectory', trajectories.append, latched)
    node.create_subscription(RosPath, '/planning/planner/trailer_path', paths.append, latched)
    node.create_subscription(String, '/planner/status', lambda msg: statuses.append(msg.data), latched)
    truck_x, truck_y, yaw, hitch, speed = 8.0, 10.0, 0.0, 0.0, 0.0

    def feedback():
        stamp = node.get_clock().now().to_msg()
        odom = Odometry()
        odom.header.frame_id, odom.child_frame_id = 'map', 'base_link'
        odom.header.stamp = stamp
        odom.pose.pose.position.x, odom.pose.pose.position.y = truck_x, truck_y
        odom.pose.pose.orientation.z = math.sin(yaw / 2)
        odom.pose.pose.orientation.w = math.cos(yaw / 2)
        odom.twist.twist.linear.x = speed
        odom_pub.publish(odom)
        angle = TrailerState()
        angle.stamp, angle.hitch_angle = stamp, hitch
        hitch_pub.publish(angle)
        steering = SteeringReport()
        steering.stamp = stamp
        steer_pub.publish(steering)

    def wait_for(predicate, timeout, activity=None):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            if process.poll() is not None:
                raise AssertionError(f'planner exited unexpectedly: {process.returncode}')
            feedback()
            if activity:
                activity()
            rclpy.spin_once(node, timeout_sec=.02)
            if predicate():
                return
        raise AssertionError(f'timed out; planner status: {statuses[-6:]}')

    def goal(x, y=10., angle=0.):
        msg = PoseStamped()
        msg.header.frame_id, msg.header.stamp = 'map', node.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y = x, y
        msg.pose.orientation.z, msg.pose.orientation.w = math.sin(angle / 2), math.cos(angle / 2)
        goal_pub.publish(msg)

    def set_parameters(**values):
        wait_for(parameter_client.service_is_ready, 4.)
        request = SetParameters.Request()
        request.parameters = [Parameter(name, value=value).to_parameter_msg() for name, value in values.items()]
        future = parameter_client.call_async(request)
        wait_for(future.done, 3.)
        assert all(item.successful for item in future.result().results), future.result()

    def observe(duration, activity=None):
        """Spin for a bounded observation window, with continuous feedback."""
        end = time.monotonic() + duration
        wait_for(lambda: time.monotonic() >= end, duration + 1., activity)

    def signature(header):
        return header.frame_id, header.stamp.sec, header.stamp.nanosec

    def matching_pair():
        if not trajectories or not paths:
            return None
        trajectory, path = trajectories[-1], paths[-1]
        return (trajectory, path) if signature(trajectory.header) == signature(path.header) else None

    with tempfile.TemporaryDirectory(prefix='cpp_v5_ros_probe_') as temporary:
        root = Path(temporary)
        map_path = root / 'open_floor.osm'
        nodes = ''.join(f'<node id="{i}" lat="0" lon="0"><tag k="local_x" v="{x}"/>'
                        f'<tag k="local_y" v="{y}"/></node>'
                        for i, (x, y) in enumerate(((0, 0), (20, 0), (20, 20), (0, 20)), 1))
        map_path.write_text('<osm version="0.6">' + nodes +
                            '<way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/>'
                            '<nd ref="4"/><nd ref="1"/><tag k="type" v="parking_lot"/></way></osm>')
        command = [args.executable, '--ros-args', '-p', f'lanelet2_map_path:={map_path}',
                   '-p', 'total_seconds:=5.0', '-p', 'direct_time_budget_s:=4.0',
                   '-p', 'direct_three_gear_s:=0.0', '-p', 'stopped_hold_s:=0.1',
                   '-p', 'stall_replan_s:=0.0', '-p', f'arrival_direction:={args.direction}']
        with (root / 'node.log').open('w+') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_for(lambda: any(text.startswith('ready:') for text in statuses), 8.)
                wait_for(lambda: goal_pub.get_subscription_count() > 0, 4.)
                # Truck rear axle x=8; trailer rear axle x=8-.28-2.75=4.97.
                goal(4.97 + direction * 2.)
                wait_for(lambda: matching_pair() is not None, 12.)
                trajectory, path = matching_pair()
                assert len(trajectory.points) == len(path.poses) >= 2
                assert trajectory.header.frame_id == 'map'
                assert all(signature(p.header) == signature(path.header) for p in path.poses)
                assert all(direction * p.longitudinal_velocity_mps > 0 for p in trajectory.points[:-1])
                assert trajectory.points[-1].longitudinal_velocity_mps == 0.
                assert all(math.hypot(a.pose.position.x - b.pose.position.x,
                                      a.pose.position.y - b.pose.position.y) > 1e-6
                           for a, b in zip(path.poses, path.poses[1:]))
                # Synthetic measured endpoint tests the state machine only.
                end = trajectory.points[-1].pose
                trailer_end = path.poses[-1].pose
                truck_x, truck_y = end.position.x, end.position.y
                yaw = math.atan2(2 * end.orientation.w * end.orientation.z,
                                 1 - 2 * end.orientation.z ** 2)
                trailer_yaw = math.atan2(2 * trailer_end.orientation.w * trailer_end.orientation.z,
                                         1 - 2 * trailer_end.orientation.z ** 2)
                hitch = yaw - trailer_yaw
                wait_for(lambda: any(text.startswith('goal reached:') for text in statuses), 3.)
                assert not any('planning error' in text or 'reference rejected' in text for text in statuses)

                # A new short reference lets a synthetic measured crawl exercise
                # the independent two-scan LiDAR stop; no controller is launched.
                previous_stamp = signature(trajectory.header)
                goal(trailer_end.position.x + direction * 1.)
                wait_for(lambda: matching_pair() is not None and
                         signature(matching_pair()[0].header) != previous_stamp, 12.)
                speed = direction * .05

                def obstacle_scan(empty=False):
                    cloud = PointCloud2()
                    cloud.header.frame_id = 'base_link'
                    cloud.header.stamp = node.get_clock().now().to_msg()
                    cloud.height, cloud.width, cloud.point_step, cloud.row_step = 1, 0 if empty else 3, 8, 0 if empty else 24
                    cloud.fields = [PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                                    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1)]
                    cloud.data = b'' if empty else b''.join(struct.pack('<ff', .2, y) for y in (-.1, 0., .1))
                    cloud_pub.publish(cloud)

                set_parameters(collision_stop_lidar=False)
                status_index = len(statuses)
                observe(.4, obstacle_scan)
                assert not any(text.startswith('collision stop:') for text in statuses[status_index:]), statuses[-6:]
                lidar_stop_pub.publish(Bool(data=True))
                wait_for(lambda: any(text.startswith('collision stop:') and 'LiDAR' in text and 'stopping' in text
                                     for text in statuses[status_index:]), 3., obstacle_scan)
                speed = 0.
                wait_for(lambda: any('Send the goal again to continue' in text for text in statuses), 3.)

                # A second reference verifies map-source toggles independently.
                # Move only synthetic feedback to a boundary-overlapping pose;
                # no controller or chassis process exists in this test domain.
                set_parameters(collision_stop_map=False, replan_deviation_m=0.)
                previous_stamp = signature(trajectories[-1].header)
                obstacle_scan(empty=True)
                goal(trailer_end.position.x + direction * 1.)
                wait_for(lambda: matching_pair() is not None and
                         signature(matching_pair()[0].header) != previous_stamp, 12.,
                         lambda: obstacle_scan(empty=True))
                valid_pose = truck_x, truck_y, yaw, hitch
                truck_x, truck_y, yaw, hitch, speed = 1., 10., 0., 0., direction * .05
                status_index = len(statuses)
                observe(.3, lambda: obstacle_scan(empty=True))
                assert not any(text.startswith('collision stop:') for text in statuses[status_index:]), statuses[-6:]
                map_stop_pub.publish(Bool(data=True))
                wait_for(lambda: any(text.startswith('collision stop:') and 'mapped wall' in text and
                                     'stopping' in text for text in statuses[status_index:]), 3.,
                         lambda: obstacle_scan(empty=True))
                truck_x, truck_y, yaw, hitch = valid_pose
                speed = 0.
                wait_for(lambda: any('Send the goal again to continue' in text
                                     for text in statuses[status_index:]), 3.)
                set_parameters(replan_deviation_m=.5)

                # Supersede a nontrivial goal immediately after the real node
                # reports that its native worker started. The replacement's
                # endpoint must correspond to the replacement goal, not the old
                # worker's rotated goal.
                status_index = len(statuses)
                previous_stamp = signature(trajectories[-1].header)
                goal(12., 12., math.pi / 2)
                wait_for(lambda: any(text.startswith('planning:') for text in statuses[status_index:]), 3.)
                replacement_x = truck_x - .28 * math.cos(yaw) - 2.75 * math.cos(yaw - hitch) + direction * .8
                goal(replacement_x)
                wait_for(lambda: matching_pair() is not None and
                         signature(matching_pair()[0].header) != previous_stamp, 12.,
                         lambda: obstacle_scan(empty=True))
                _, replacement_path = matching_pair()
                endpoint = replacement_path.poses[-1].pose.position
                assert math.hypot(endpoint.x - replacement_x, endpoint.y - 10.) <= .20

                # Request shutdown during a newly started native solve, rather
                # than only after an already finished planning call.
                status_index = len(statuses)
                goal(12., 12., math.pi / 2)
                wait_for(lambda: any(text.startswith('planning:') for text in statuses[status_index:]), 3.)
                process.send_signal(signal.SIGINT)
                process.wait(timeout=5.)
                assert process.returncode == 0, process.returncode
                print(f'C++ V5 ROS {args.direction} pair, goal, map/LiDAR toggles, '
                      'superseded-goal cancellation and in-flight shutdown passed')
            except BaseException:
                log.flush()
                log.seek(0)
                print(log.read())
                raise
            finally:
                process.send_signal(signal.SIGINT) if process.poll() is None else None
                try:
                    process.wait(timeout=5.)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.)
                    raise AssertionError('native planner did not stop and join its worker within five seconds')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
