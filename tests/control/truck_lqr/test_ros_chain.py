"""Native C++ planner -> launched LQR parameters -> delayed simulated actuator."""
import time

import pytest

pytest.importorskip("rclpy")
import rclpy
from rclpy.executors import SingleThreadedExecutor

from agilex_sim.sim_node import SimNode
from truck_lqr.node import TruckLqrNode


def test_native_hybrid_astar_lqr_sim_chain(tmp_path):
    """Build-produced C++ node -> native trajectory -> LQR -> delayed actuator."""
    import subprocess
    from pathlib import Path
    from ament_index_python.packages import get_package_prefix
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node

    (tmp_path / 'free.pgm').write_bytes(b'P5\n200 200\n255\n' + bytes([254]) * 40000)
    map_file = tmp_path / 'free.yaml'
    map_file.write_text('image: free.pgm\nresolution: 0.05\norigin: [-5., -5., 0.]\n'
                        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.2\n')
    executable = Path(get_package_prefix('truck_hybrid_astar')) / 'lib/truck_hybrid_astar/truck_hybrid_astar_node'
    rclpy.init(args=['--ros-args', '-p', 'agilex_sim:trailer_enabled:=false'])
    executor = SingleThreadedExecutor()
    nodes = []
    with (tmp_path / 'planner.log').open('w+') as log:
        process = subprocess.Popen([str(executable), '--ros-args', '-p', f'map_file:={map_file}'],
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            model = SimNode()
            # Exercise launch_ros parameter files and the node-name remap, rather
            # than parameter_overrides, which hides YAML selector precedence.
            from ament_index_python.packages import get_package_share_directory
            config = Path(get_package_share_directory('truck_lqr')) / 'config/truck_lqr.param.yaml'
            overrides = tmp_path / 'launch_params.yaml'
            overrides.write_text('/**:\n  ros__parameters:\n    reference_format: hybrid_astar\n'
                                 '    reference_trajectory_topic: /planning/hybrid_astar/trajectory\n')
            controller = TruckLqrNode(cli_args=[
                '--ros-args', '-r', '__node:=truck_lqr', '--params-file', str(config),
                '--params-file', str(overrides)])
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
