"""Exercise local collision exceptions on synthetic feedback, without hardware."""
import argparse
import json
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
    parser.add_argument('--source', choices=('map', 'lidar'), required=True)
    parser.add_argument('--pedestrian', action='store_true')
    args = parser.parse_args()
    os.environ['ROS_DOMAIN_ID'] = str(100 + os.getpid() % 80)
    os.environ['ROS_LOCALHOST_ONLY'] = '1'

    import rclpy
    from agilex_msgs.msg import TrailerState, Trajectory
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Bool, Float64MultiArray, String

    rclpy.init()
    node = rclpy.create_node('collision_override_probe')
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    odom_pub = node.create_publisher(Odometry, '/localization/kinematic_state', 1)
    hitch_pub = node.create_publisher(TrailerState, '/vehicle/trailer_state', 1)
    goal_pub = node.create_publisher(PoseStamped, '/planning/mission_planning/goal', 1)
    cloud_pub = node.create_publisher(PointCloud2, '/perception/obstacle_points', 1)
    command_pub = node.create_publisher(Bool, '/safety/collision_override/command', 1)
    pedestrian_pub = node.create_publisher(Float64MultiArray, '/safety/pedestrian/planner', 1)
    trajectories, statuses, reports = [], [], []
    node.create_subscription(Trajectory, '/planning/planner/trajectory', trajectories.append, latched)
    node.create_subscription(String, '/planner/status', lambda m: statuses.append(m.data), latched)
    node.create_subscription(String, '/safety/collision_override/status',
                             lambda m: reports.append(json.loads(m.data)), 1)
    truck_x, speed = 8., 0.
    obstacle = False
    second_obstacle = False
    feedback_enabled = True
    supervisor_enabled = True
    pedestrian_packet = [1., 0., 0.]

    def activity():
        if args.pedestrian and supervisor_enabled:
            pedestrian_pub.publish(Float64MultiArray(data=pedestrian_packet))
        if feedback_enabled:
            stamp = node.get_clock().now().to_msg()
            odom = Odometry()
            odom.header.frame_id = 'map'
            odom.header.stamp = stamp
            odom.pose.pose.position.x, odom.pose.pose.position.y = truck_x, 10.
            odom.pose.pose.orientation.w = 1.
            odom.twist.twist.linear.x = speed
            odom_pub.publish(odom)
            hitch = TrailerState()
            hitch.stamp = stamp
            hitch_pub.publish(hitch)
        if args.source == 'lidar':
            # Fixed world locations: the exception must not follow the truck.
            points = [(8.5 - truck_x, y) for y in (-.1, 0., .1)] if obstacle else []
            if second_obstacle:
                points += [(5. - truck_x, y) for y in (-.1, 0., .1)]
            cloud = PointCloud2()
            cloud.header.frame_id = 'base_link'
            cloud.header.stamp = node.get_clock().now().to_msg()
            cloud.height, cloud.width = 1, len(points)
            cloud.point_step, cloud.row_step = 8, 8 * len(points)
            cloud.fields = [PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1)]
            cloud.data = b''.join(struct.pack('<ff', *p) for p in points)
            cloud_pub.publish(cloud)

    def wait_for(predicate, timeout=5.):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            assert process.poll() is None, f'planner exited: {process.returncode}'
            activity()
            rclpy.spin_once(node, timeout_sec=.02)
            if predicate():
                return
        raise AssertionError(f'timeout: {statuses[-5:]}; override={reports[-2:]}')

    def observe(seconds):
        end = time.monotonic() + seconds
        wait_for(lambda: time.monotonic() >= end, seconds + 1.)

    def goal():
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.pose.position.x, msg.pose.position.y = 6.97, 10.
        msg.pose.orientation.w = 1.
        goal_pub.publish(msg)

    def moving_reference_after(index):
        return any(len(m.points) > 6 and m.points[0].longitudinal_velocity_mps > 0
                   for m in trajectories[index:])

    with tempfile.TemporaryDirectory(prefix='agilex_override_') as temporary:
        root = Path(temporary)
        coordinates = [(0, 0), (20, 0), (20, 20), (0, 20)]
        if args.source == 'map':
            coordinates += [(8.4, 9.9), (8.6, 9.9), (8.6, 10.1), (8.4, 10.1)]
        nodes = ''.join(f'<node id="{i}"><tag k="local_x" v="{x}"/>'
                        f'<tag k="local_y" v="{y}"/></node>'
                        for i, (x, y) in enumerate(coordinates, 1))
        ways = '<way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/>' \
               '<nd ref="1"/><tag k="type" v="parking_lot"/></way>'
        if args.source == 'map':
            ways += '<way id="11"><nd ref="5"/><nd ref="6"/><nd ref="7"/><nd ref="8"/>' \
                    '<nd ref="5"/><tag k="type" v="obstacle"/></way>'
        map_path = root / 'floor.osm'
        map_path.write_text('<osm>' + nodes + ways + '</osm>')
        command = [args.executable, '--ros-args', '-p', f'lanelet2_map_path:={map_path}',
                   '-p', 'total_seconds:=3.0', '-p', 'direct_time_budget_s:=2.0',
                   '-p', 'direct_three_gear_s:=0.0', '-p', 'arrival_direction:=forward',
                   '-p', 'stopped_hold_s:=0.1', '-p', 'stall_replan_s:=0.0']
        if args.pedestrian:
            command += ['-p', 'pedestrian_safety_enabled:=true']
        with (root / 'planner.log').open('w+') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_for(lambda: reports and command_pub.get_subscription_count() > 0)
                command_pub.publish(Bool(data=True))
                observe(.2)
                assert not reports[-1]['active'] and not reports[-1]['available']
                goal()
                if args.source == 'map':
                    # The original map rejects the start. The same exception
                    # must reach search, replay and runtime checking on retry.
                    wait_for(lambda: any('V5 failed' in s for s in statuses), 8.)
                else:
                    wait_for(lambda: moving_reference_after(0), 8.)
                    obstacle = True
                    # A stop must also be possible before the vehicle starts.
                    wait_for(lambda: any('collision stop:' in s for s in statuses))
                wait_for(lambda: reports[-1]['available'])
                assert reports[-1]['source'] == args.source
                if args.pedestrian:
                    # Enabling supervision alone must not hide recovery. An
                    # actual hold or missing heartbeat must still reject it.
                    pedestrian_packet[1] = 1.
                    wait_for(lambda: reports[-1]['blocked_reason'] == 'pedestrian_hold')
                    assert not reports[-1]['available']
                    reference_index = len(trajectories)
                    command_pub.publish(Bool(data=True))
                    observe(.2)
                    assert not reports[-1]['active'] and not moving_reference_after(reference_index)
                    supervisor_enabled = False
                    pedestrian_packet[1] = 0.
                    observe(.4)
                    command_pub.publish(Bool(data=True))
                    observe(.2)
                    assert not reports[-1]['active'] and not reports[-1]['available']
                    supervisor_enabled = True
                    wait_for(lambda: reports[-1]['available'])
                    if args.source == 'map':
                        # Even a clear permission packet cannot erase person
                        # occupancy in exactly the static cells being ignored.
                        pedestrian_packet += [8.4, 9.9, 8.6, 10.1]
                        observe(.15)
                        status_index = len(statuses)
                        command_pub.publish(Bool(data=True))
                        wait_for(lambda: reports[-1]['active'])
                        wait_for(lambda: any('V5 failed' in s for s in statuses[status_index:]), 8.)
                        assert not moving_reference_after(reference_index)
                        command_pub.publish(Bool(data=False))
                        wait_for(lambda: not reports[-1]['active'])
                        pedestrian_packet[:] = [1., 0., 0.]
                        wait_for(lambda: reports[-1]['available'])
                speed = .05
                wait_for(lambda: not reports[-1]['available'])
                command_pub.publish(Bool(data=True))
                observe(.2)
                assert not reports[-1]['active']
                speed = 0.
                wait_for(lambda: reports[-1]['available'])
                reference_index = len(trajectories)
                command_pub.publish(Bool(data=True))
                wait_for(lambda: reports[-1]['active'])
                wait_for(lambda: moving_reference_after(reference_index), 8.)
                assert reports[-1]['source'] == args.source
                if args.pedestrian:
                    pedestrian_packet[1] = 1.
                    wait_for(lambda: reports[-1]['blocked_reason'] == 'pedestrian_hold')
                    assert reports[-1]['active'] and not reports[-1]['available']
                    reference_index = len(trajectories)
                    command_pub.publish(Bool(data=True))
                    observe(.2)
                    assert not moving_reference_after(reference_index)
                    pedestrian_packet[1] = 0.
                    wait_for(lambda: reports[-1]['blocked_reason'] == '')
                status_index = len(statuses)
                observe(.4)
                assert not any('collision stop:' in s for s in statuses[status_index:])

                if args.source == 'lidar':
                    # A separate obstacle under the trailer remains checked.
                    second_obstacle = True
                    wait_for(lambda: any('collision stop:' in s and 'trailer' in s
                                         for s in statuses[status_index:]))
                    assert reports[-1]['active']
                    second_obstacle = False
                command_pub.publish(Bool(data=False))
                wait_for(lambda: not reports[-1]['active'])
                wait_for(lambda: reports[-1]['available'])
                assert reports[-1]['source'] == args.source

                # Ignore again, then move 1.01 m with synthetic odometry.
                command_pub.publish(Bool(data=True))
                wait_for(lambda: reports[-1]['active'])
                truck_x += 1.01
                wait_for(lambda: not reports[-1]['active'])
                truck_x = 8.
                # Reaching the original location must stop again after expiry.
                wait_for(lambda: reports[-1]['available'])
                command_pub.publish(Bool(data=True))
                wait_for(lambda: reports[-1]['active'])
                feedback_enabled = False
                wait_for(lambda: not reports[-1]['active'])
                assert not reports[-1]['available']
                command_pub.publish(Bool(data=True))
                observe(.2)
                assert not reports[-1]['active']
                feedback_enabled = True
                wait_for(lambda: reports[-1]['available'])
                command_pub.publish(Bool(data=True))
                wait_for(lambda: reports[-1]['active'])
                goal()
                wait_for(lambda: not reports[-1]['active'])
                print(f'{args.source}: local override, retained goal/path, other detections, '
                      'restore, distance, stale feedback and new-goal reset passed')
            except BaseException:
                log.flush()
                log.seek(0)
                print(log.read())
                raise
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                process.wait(timeout=5.)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
