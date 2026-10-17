"""Planner -> truck MPC -> simulated velocity actuator, using actual ROS topics."""
import time

import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor

from agilex_sim.sim_node import SimNode
from planner.straight_line_planner import StraightLinePlanner
from truck_mpc.node import TruckMpcNode


@pytest.mark.parametrize("direction", [1, -1])
def test_planner_mpc_sim_chain_launches_and_stops(direction):
    rclpy.init(args=["--ros-args", "-p", "agilex_sim:trailer_enabled:=false",
                    "-p", "planner:length_m:=1.0", "-p", "planner:start_margin_m:=0.0",
                    "-p", f"planner:velocity_mps:={direction * 0.3}"])
    nodes = []
    executor = SingleThreadedExecutor()
    try:
        model, planner, controller = SimNode(), StraightLinePlanner(), TruckMpcNode()
        nodes = [model, planner, controller]
        for node in nodes:
            executor.add_node(node)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and not controller.follower.finished:
            executor.spin_once(timeout_sec=0.01)
        assert controller.follower.finished
        assert model.model.state.x == pytest.approx(direction, abs=0.06)
        assert abs(model.model.state.velocity) < 0.03
        assert abs(model.model.state.y) < 0.01
        assert controller._last_reason is None
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.shutdown()


def test_native_hybrid_astar_mpc_sim_chain(tmp_path):
    """Build-produced C++ node -> native trajectory -> MPC -> delayed actuator."""
    import subprocess
    from pathlib import Path
    from ament_index_python.packages import get_package_prefix
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.parameter import Parameter

    (tmp_path / 'free.pgm').write_bytes(b'P5\n200 200\n255\n' + bytes([254]) * 40000)
    map_file = tmp_path / 'free.yaml'
    map_file.write_text('image: free.pgm\nresolution: 0.05\norigin: [-5., -5., 0.]\n'
                        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.2\n')
    executable = Path(get_package_prefix('hybrid_astar_truck_planner')) / 'lib/hybrid_astar_truck_planner/hybrid_astar_truck_planner_node'
    rclpy.init(args=['--ros-args', '-p', 'agilex_sim:trailer_enabled:=false'])
    executor = SingleThreadedExecutor()
    nodes = []
    with (tmp_path / 'planner.log').open('w+') as log:
        process = subprocess.Popen([str(executable), '--ros-args', '-p', f'map_file:={map_file}'],
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            model = SimNode()
            controller = TruckMpcNode(parameter_overrides=[
                Parameter('reference_format', value='hybrid_astar'),
                Parameter('reference_trajectory_topic', value='/planning/hybrid_astar/trajectory')])
            sender = Node('test_truck_goal')
            nodes = [model, controller, sender]
            for node in nodes:
                executor.add_node(node)
            publisher = sender.create_publisher(PoseStamped, '/planning/mission_planning/goal', 1)
            deadline = time.monotonic() + 5
            while publisher.get_subscription_count() == 0 and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.02)
            assert publisher.get_subscription_count() > 0
            goal = PoseStamped()
            goal.header.frame_id = 'map'
            goal.pose.position.x = 1.
            goal.pose.orientation.w = 1.
            publisher.publish(goal)
            deadline = time.monotonic() + 18
            while time.monotonic() < deadline and not controller.follower.finished:
                executor.spin_once(timeout_sec=.01)
                assert process.poll() is None
            assert controller.follower.finished
            assert model.model.state.x == pytest.approx(1., abs=.06)
            assert abs(model.model.state.velocity) < .03
            assert controller._last_reason is None
        finally:
            process.terminate()
            process.wait(timeout=5)
            executor.shutdown()
            for node in nodes:
                node.destroy_node()
            rclpy.shutdown()
