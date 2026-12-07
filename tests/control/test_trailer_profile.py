"""Actual ROS reference/controller/simulator chains using saved rig geometry."""
import math
import os
import time

import pytest
import yaml

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from agilex_msgs.msg import Control
from agilex_bringup.vehicle_profiles import TRAILER_TEMPLATE, load_profile, new_profile, parameter_overrides, save_profile
from agilex_sim.sim_node import SimNode
from planner.straight_line_planner import StraightLinePlanner
from truck_lqr.node import TruckLqrNode
from truck_mpc.node import TruckMpcNode
from truck_trailer_lqr.node import TruckTrailerLqrNode
from truck_trailer_mpc.node import TruckTrailerMpcNode


@pytest.mark.skipif(os.environ.get("RUN_ROS_INTEGRATION") != "1", reason="Requires local DDS sockets")
@pytest.mark.parametrize("attached,controller_type", [(False, TruckMpcNode), (False, TruckLqrNode),
    (True, TruckTrailerMpcNode), (True, TruckTrailerLqrNode)])
@pytest.mark.parametrize("direction", [1, -1])
def test_profile_smoke_reference_drives_forward_reverse_and_stops_on_feedback_loss(
        tmp_path, monkeypatch, attached, controller_type, direction):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    monkeypatch.setenv("ROS_DOMAIN_ID", str(140 + os.getpid() % 40))
    profile = new_profile()
    profile["name"] = "Unbranded workshop rig"
    profile["geometry"].update(wheelbase=1.05, length=1.8, rear_overhang=.3)
    profile["hitch"].update(enabled=True, offset=.5)
    profile["trailer"] = {**TRAILER_TEMPLATE, "wheelbase": 3.4}
    profile["limits"].update(forward_speed=.35, reverse_speed=.23, steering_angle_deg=32.)
    values = parameter_overrides(load_profile(save_profile(profile)), trailer=attached)
    controller_name = {TruckMpcNode: "truck_mpc", TruckLqrNode: "truck_lqr",
                       TruckTrailerMpcNode: "truck_trailer_mpc", TruckTrailerLqrNode: "truck_trailer_lqr"}[controller_type]
    limit = profile["limits"]["forward_speed" if direction > 0 else "reverse_speed"]
    parameters = tmp_path / "nodes.yaml"
    parameters.write_text(yaml.safe_dump({
        "/agilex_sim": {"ros__parameters": {**values["sim"], "trailer_enabled": attached}},
        "/planner": {"ros__parameters": {**values["paired_planning"], "length_m": 2.,
                                          "start_margin_m": .3, "velocity_mps": direction * limit}},
        f"/{controller_name}": {"ros__parameters": values["control"]},
    }))
    rclpy.init(args=["--ros-args", "--params-file", str(parameters)])
    executor = SingleThreadedExecutor()
    nodes, adapter = [], None
    try:
        sim = SimNode()
        nodes.append(sim)
        planner = StraightLinePlanner()
        nodes.append(planner)
        adapter = controller_type()
        control = adapter._node if isinstance(adapter, TruckTrailerMpcNode) else adapter
        nodes.append(control)
        probe = Node("profile_smoke_probe")
        nodes.append(probe)
        commands = []
        probe.create_subscription(Control, "/control/command/control_cmd", commands.append, 10)
        for node in nodes:
            executor.add_node(node)

        def spin_until(condition, seconds):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.01)
                if condition():
                    return True
            return False

        assert sim.model.params.wheel_base == planner.l1 == 1.05
        if attached:
            assert sim.model.params.trailer_wheelbase == planner.l2 == 3.4
            if isinstance(adapter, TruckTrailerMpcNode):
                assert adapter._controller.config.geom.L2 == 3.4
                assert adapter._controller.config.V1_min_mps == -.23
            else:
                assert float(adapter.p("trailer_length_m")) == 3.4
        assert spin_until(lambda: direction * sim.model.state.x > .12, 8.), commands[-3:]
        assert any(direction * message.longitudinal.velocity > .05 for message in commands)
        assert all(-.23 - 1e-6 <= message.longitudinal.velocity <= .35 + 1e-6 for message in commands)
        assert all(abs(message.lateral.steering_tire_angle) <= math.radians(32) + 1e-6 for message in commands)

        # A stale pose must stop the real controller even when the reference
        # remains latched. Keep ticking the plant without publishing feedback.
        for timer in list(sim.timers):
            timer.cancel()
        probe.create_timer(.01, lambda: sim.model.advance(.01))
        before = len(commands)
        assert spin_until(lambda: len(commands) > before + 4 and abs(sim.model.state.velocity) < .02, 2.)
        assert abs(commands[-1].longitudinal.velocity) < .001
    finally:
        executor.shutdown()
        for node in reversed(nodes):
            node.destroy_node()
        rclpy.shutdown()
