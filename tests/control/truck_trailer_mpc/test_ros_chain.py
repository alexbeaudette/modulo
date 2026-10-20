"""V5 planner -> truck-trailer MPC -> simulated rig, using actual ROS topics."""
import math
import re
import time
from contextlib import contextmanager

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor


def _lot_osm(length, width):
    """An empty parking_lot rectangle along +x (local coordinates)."""
    corners = [(0.0, 0.0), (length, 0.0), (length, width), (0.0, width)]
    nodes = "".join(
        f'<node id="{index}" lat="0" lon="0"><tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/>'
        f'<tag k="ele" v="0.0"/></node>'
        for index, (x, y) in enumerate(corners, start=1))
    refs = "".join(f'<nd ref="{index}"/>' for index in (1, 2, 3, 4, 1))
    return (f'<osm version="0.6">{nodes}<way id="500">{refs}<tag k="type" v="parking_lot"/>'
            f'<tag k="area" v="yes"/></way></osm>')


@contextmanager
def _chain(tmp_path, lot, start, lidar=False):
    """Simulated rig, V5 planner, truck-trailer MPC (and lidar_obstacles) in one executor."""
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from std_msgs.msg import Bool, String

    from agilex_sim.sim_node import SimNode
    from planner.reference_publisher import reference_qos
    from planner.v5_planner import V5PlannerNode
    from truck_trailer_mpc.node import TruckTrailerMpcNode

    osm = tmp_path / "lanelet2_map.osm"
    osm.write_text(_lot_osm(*lot))
    rclpy.init(args=["--ros-args", "-p", f"planner:lanelet2_map_path:={osm}"])
    executor = SingleThreadedExecutor()
    nodes, mpc = [], None
    try:
        sim, planner, mpc = SimNode(), V5PlannerNode(), TruckTrailerMpcNode()
        probe = Node("test_v5_probe")
        nodes = [sim, planner, mpc._node, probe]
        if lidar:
            from lidar_obstacles.node import LidarObstaclesNode
            nodes.append(LidarObstaclesNode())
        for node in nodes:
            executor.add_node(node)
        chain = type("Chain", (), {})()
        chain.sim, chain.planner, chain.probe, chain.statuses = sim, planner, probe, []
        probe.create_subscription(String, "/planner/status", lambda msg: chain.statuses.append(msg.data), 10)
        goal_pub = probe.create_publisher(PoseStamped, "/planning/mission_planning/goal", 1)
        switches = {source: probe.create_publisher(Bool, f"/safety/collision_stop/{source}", reference_qos())
                    for source in ("map", "lidar")}

        def spin_until(condition, timeout_s):
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline and not condition():
                executor.spin_once(timeout_sec=0.01)
            return condition()

        def said(text):
            return any(text in status for status in chain.statuses)

        def send_goal(x, y):
            goal = PoseStamped()
            goal.header.frame_id = "map"
            goal.pose.position.x, goal.pose.position.y = x, y          # parked trailer rear axle, heading +x
            goal.pose.orientation.w = 1.0
            goal_pub.publish(goal)

        chain.spin_until, chain.said, chain.send_goal = spin_until, said, send_goal
        chain.switch = lambda source, on: switches[source].publish(Bool(data=on))
        sim.model.reset(*start)
        assert spin_until(lambda: goal_pub.get_subscription_count() > 0 and planner.odometry is not None
                          and planner.trailer_state is not None, 5.0)
        yield chain
    finally:
        executor.shutdown()
        for node in nodes:
            if mpc is None or node is not mpc._node:
                node.destroy_node()
        if mpc is not None:
            mpc.destroy()
        rclpy.shutdown()


def test_v5_replans_off_the_path_and_stops_before_a_mapped_wall(tmp_path):
    from dataclasses import replace

    from planner.v5_adapter import StartState

    with _chain(tmp_path, (30.0, 6.0), (5.0, 3.0, 0.0)) as chain:
        sim, spin_until, said, statuses = chain.sim, chain.spin_until, chain.said, chain.statuses
        chain.send_goal(18.0, 3.0)
        assert spin_until(lambda: said("V5 solved"), 60.0), statuses
        assert spin_until(lambda: sim.model.state.x > 6.0, 20.0)

        sim.model.state.y += 0.7                                     # shoved sideways: both axles 0.7 m off
        assert spin_until(lambda: said("leaving the plan: trailer"), 3.0), statuses
        assert spin_until(lambda: said("replanning from here"), 10.0), statuses
        assert abs(sim.model.state.velocity) < 0.03                 # stopped before replanning
        stopped_x, stopped_y = sim.model.state.x, sim.model.state.y
        assert stopped_y > 3.0 + 0.5

        def starts():
            return re.findall(r"planning: start \(([-\d.]+), ([-\d.]+),", "\n".join(statuses))

        assert spin_until(lambda: len(starts()) == 2, 2.0), statuses
        x, y = map(float, starts()[1])
        assert abs(x - stopped_x) < 0.05 and abs(y - stopped_y) < 0.05     # replanned from where it stopped
        assert spin_until(lambda: sum(status.startswith("V5 solved") for status in statuses) == 2, 90.0), statuses

        # Driving forward, turned towards the lot edge with the truck's front corner
        # 4 cm outside the collision margin: the look-ahead (0.1 m even when the
        # controller slows down) stops it before the truck touches the edge.
        assert spin_until(lambda: sim.model.state.velocity > 0.1, 10.0)
        sim.model.state.y, sim.model.state.yaw = 0.97, math.radians(-30.0)
        assert spin_until(lambda: said("collision stop: truck would come within 0.10 m of a mapped wall in"), 1.0), \
            statuses
        assert spin_until(lambda: said("Send the goal again"), 5.0), statuses
        assert abs(sim.model.state.velocity) < 0.03
        s, planner = sim.model.state, chain.planner.planner
        state = planner.start_state(StartState(s.x, s.y, s.yaw, s.gamma))
        body = replace(planner.real_geometry, collision_margin=1e-6)
        assert planner.real_checker.state_map_collision_reason(state, body) is None


def test_v5_stops_for_lidar_obstacles_only_when_switched_on(tmp_path):
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header
    from tf2_ros import StaticTransformBroadcaster

    wall_x, mount = 9.5, (0.82, 0.0, 0.305)                         # a wall across the lot, not in the map
    with _chain(tmp_path, (20.0, 4.5), (5.0, 2.25, 0.0), lidar=True) as chain:
        sim, spin_until, said, statuses, probe = chain.sim, chain.spin_until, chain.said, chain.statuses, chain.probe
        broadcaster = StaticTransformBroadcaster(probe)
        transform = TransformStamped()
        transform.header.frame_id, transform.child_frame_id = "base_link", "lidar"
        transform.transform.translation.x, transform.transform.translation.z = mount[0], mount[2]
        transform.transform.rotation.w = 1.0
        broadcaster.sendTransform(transform)
        scans = probe.create_publisher(PointCloud2, "/rslidar_points", 10)
        wall = np.array([(wall_x, y, z) for y in np.arange(0.3, 4.2, 0.05) for z in (0.3, 0.6)])

        def scan():
            s = sim.model.state
            cosine, sine = math.cos(s.yaw), math.sin(s.yaw)
            dx, dy = wall[:, 0] - s.x, wall[:, 1] - s.y
            local = np.column_stack((dx * cosine + dy * sine - mount[0], -dx * sine + dy * cosine,
                                     wall[:, 2] - mount[2]))
            scans.publish(point_cloud2.create_cloud_xyz32(
                Header(frame_id="lidar", stamp=probe.get_clock().now().to_msg()), local.astype(np.float32)))

        probe.create_timer(0.1, scan)
        chain.switch("lidar", False)
        chain.send_goal(10.0, 2.25)
        assert spin_until(lambda: said("V5 solved"), 60.0), statuses
        front = lambda: sim.model.state.x + 0.95                    # noqa: E731 - truck front (wheelbase + overhang)
        # Off: it drives past where the stop would have come (0.10 m margin + 0.3 m ahead).
        assert spin_until(lambda: front() > wall_x - 0.3, 30.0), statuses
        assert not said("collision stop") and sim.model.state.velocity > 0.1
        chain.switch("lidar", True)
        assert spin_until(lambda: said("collision stop: truck would come within 0.10 m of a LiDAR obstacle"), 1.0), \
            statuses
        assert spin_until(lambda: abs(sim.model.state.velocity) < 0.03, 5.0)
        assert front() < wall_x                                     # stopped short of the wall
