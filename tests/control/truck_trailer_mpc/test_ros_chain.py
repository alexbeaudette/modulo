"""V5 planner -> truck-trailer MPC -> simulated rig, using actual ROS topics."""
import re
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor


def _lot_osm(length=30.0, width=6.0):
    """An empty parking_lot rectangle along +x (local coordinates)."""
    corners = [(0.0, 0.0), (length, 0.0), (length, width), (0.0, width)]
    nodes = "".join(
        f'<node id="{index}" lat="0" lon="0"><tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/>'
        f'<tag k="ele" v="0.0"/></node>'
        for index, (x, y) in enumerate(corners, start=1))
    refs = "".join(f'<nd ref="{index}"/>' for index in (1, 2, 3, 4, 1))
    return (f'<osm version="0.6">{nodes}<way id="500">{refs}<tag k="type" v="parking_lot"/>'
            f'<tag k="area" v="yes"/></way></osm>')


def test_v5_stops_when_pushed_off_the_path_or_against_a_wall(tmp_path):
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from std_msgs.msg import String

    from agilex_sim.sim_node import SimNode
    from planner.v5_planner import V5PlannerNode
    from truck_trailer_mpc.node import TruckTrailerMpcNode

    osm = tmp_path / "lanelet2_map.osm"
    osm.write_text(_lot_osm())
    rclpy.init(args=["--ros-args", "-p", f"planner:lanelet2_map_path:={osm}"])
    executor = SingleThreadedExecutor()
    nodes, mpc = [], None
    try:
        sim, planner, mpc = SimNode(), V5PlannerNode(), TruckTrailerMpcNode()
        probe = Node("test_v5_probe")
        nodes = [sim, planner, mpc._node, probe]
        for node in nodes:
            executor.add_node(node)
        statuses = []
        probe.create_subscription(String, "/planner/status", lambda msg: statuses.append(msg.data), 10)
        goal_pub = probe.create_publisher(PoseStamped, "/planning/mission_planning/goal", 1)

        def spin_until(condition, timeout_s):
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline and not condition():
                executor.spin_once(timeout_sec=0.01)
            return condition()

        def said(text):
            return any(text in status for status in statuses)

        sim.model.reset(5.0, 3.0, 0.0)
        assert spin_until(lambda: goal_pub.get_subscription_count() > 0 and planner.odometry is not None
                          and planner.trailer_state is not None, 5.0)
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.pose.position.x, goal.pose.position.y = 18.0, 3.0      # parked trailer rear axle, heading +x
        goal.pose.orientation.w = 1.0
        goal_pub.publish(goal)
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

        # Shoved against the lot edge: inside the collision margin, so it stops at once and
        # V5 cannot plan from there.
        assert spin_until(lambda: abs(sim.model.state.velocity) > 0.1, 10.0)
        sim.model.state.y = 0.4
        assert spin_until(lambda: said("leaving the plan: truck footprint collides"), 1.0), statuses
        assert spin_until(lambda: said("move the vehicle"), 10.0), statuses
        assert abs(sim.model.state.velocity) < 0.03
    finally:
        executor.shutdown()
        for node in nodes:
            if mpc is None or node is not mpc._node:
                node.destroy_node()
        if mpc is not None:
            mpc.destroy()
        rclpy.shutdown()
