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
