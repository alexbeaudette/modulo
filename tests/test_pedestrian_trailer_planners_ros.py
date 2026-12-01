"""Both trailer planners retain goals through holds and stopped detour failures."""
import json
from pathlib import Path
import subprocess
import time

import pytest

rclpy = pytest.importorskip('rclpy')
from ament_index_python.packages import get_package_prefix
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float64MultiArray, String
from geometry_msgs.msg import PoseStamped
from agilex_msgs.msg import Trajectory
from agilex_sim.sim_node import SimNode
from test_pedestrian_ros_chain import experiment_files


@pytest.mark.parametrize('planner', ['v5_planner', 'cpp_v5_planner'])
@pytest.mark.parametrize('direction', [1, -1])
def test_trailer_planner_hold_and_same_goal_detour(tmp_path, planner, direction):
    map_file, _ = experiment_files(tmp_path, 'http://127.0.0.1:1/human-presence')
    arrival = 'forward' if direction > 0 else 'reverse'
    rclpy.init(args=['--ros-args', '-p', f'planner:lanelet2_map_path:={map_file}',
                    '-p', 'planner:pedestrian_safety_enabled:=true',
                    '-p', 'planner:stall_replan_s:=0.3', '-p', 'planner:stopped_hold_s:=0.1',
                    '-p', f'planner:arrival_direction:={arrival}',
                    '-p', 'planner:total_seconds:=6.0', '-p', 'planner:direct_time_budget_s:=5.0'])
    executor = SingleThreadedExecutor()
    nodes = []
    process = None
    with (tmp_path / 'trailer_planner.log').open('w') as log:
        try:
            sim = SimNode()
            harness = Node('pedestrian_trailer_planner_harness')
            nodes = [sim, harness]
            if planner == 'v5_planner':
                from planner.v5_planner import V5PlannerNode
                nodes.append(V5PlannerNode())
            else:
                executable = Path(get_package_prefix(planner)) / f'lib/{planner}/{planner}'
                process = subprocess.Popen([str(executable), '--ros-args', '-p', f'lanelet2_map_path:={map_file}',
                    '-p', 'pedestrian_safety_enabled:=true', '-p', 'stall_replan_s:=0.3',
                    '-p', 'stopped_hold_s:=0.1', '-p', f'arrival_direction:={arrival}',
                    '-p', 'total_seconds:=6.0', '-p', 'direct_time_budget_s:=5.0'], stdout=log, stderr=subprocess.STDOUT)
            for node in nodes:
                executor.add_node(node)
            packet = [1., 1., 0.]
            overlay = harness.create_publisher(Float64MultiArray, '/safety/pedestrian/planner', 1)
            harness.create_timer(.05, lambda: overlay.publish(Float64MultiArray(data=packet)))
            goal_pub = harness.create_publisher(PoseStamped, '/planning/mission_planning/goal', 1)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            references, statuses, results = [], [], []
            harness.create_subscription(Trajectory, '/planning/planner/trajectory', references.append, latched)
            harness.create_subscription(String, '/planner/status', lambda msg: statuses.append(msg.data), latched)
            harness.create_subscription(String, '/safety/pedestrian/planner_status',
                                         lambda msg: results.append(json.loads(msg.data)), 1)

            def spin_until(predicate, timeout=10.):
                deadline = time.monotonic()+timeout
                while not predicate() and time.monotonic() < deadline:
                    executor.spin_once(timeout_sec=.005)
                    assert process is None or process.poll() is None
                assert predicate(), f'{planner}: {statuses[-4:]} {results}'

            def spin_for(seconds):
                deadline = time.monotonic()+seconds
                while time.monotonic() < deadline:
                    executor.spin_once(timeout_sec=.005)

            spin_until(lambda: goal_pub.get_subscription_count() > 0)
            spin_for(.3)
            goal = PoseStamped()
            goal.header.frame_id = 'map'
            goal.pose.position.x = -3.03+direction*1.5  # trailer rear axle
            goal.pose.orientation.w = 1.
            goal_pub.publish(goal)
            spin_until(lambda: bool(references))
            original = references[-1]
            spin_for(.8)  # longer than the ordinary stall timeout
            assert references[-1] == original
            assert not any('stalled' in s for s in statuses)
            # Impossible detour: the measured start intersects the dynamic layer.
            applied_speed = [.15]
            harness.create_timer(.05, lambda: sim.model.command(applied_speed[0], 0.))
            spin_until(lambda: sim.model.state.velocity > .08)
            packet[:] = [1., 1., 1., -.2, -.2, .2, .2]
            spin_for(.3)
            assert not any(r['generation'] == 1 for r in results)  # no search before measured rest
            applied_speed[0] = 0.
            spin_until(lambda: any(r['generation'] == 1 and r['state'] == 'failed' for r in results))
            assert references[-1] == original
            # A new stopped generation uses the same retained goal and static map.
            packet[:] = [1., 1., 2., 4., 2., 4.2, 2.2]
            spin_until(lambda: any(r['generation'] == 2 and r['state'] == 'accepted' for r in results))
            spin_for(.4)
            assert abs(references[-1].points[-1].pose.position.x-original.points[-1].pose.position.x) < .2
            assert packet[1] == 1.  # planning success never changes supervisor permission
            assert sim.model._speed_target == 0.
        finally:
            if process is not None:
                process.terminate()
                process.wait(timeout=5.)
            executor.shutdown()
            for node in reversed(nodes):
                node.destroy_node()
            rclpy.shutdown()
