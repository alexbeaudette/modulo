"""Waiting for a planner must publish stops rather than terminate the node."""
import time

import rclpy

from agilex_msgs.msg import Control
from truck_trailer_mpc.node import TruckTrailerMpcNode


def test_waiting_for_first_reference_keeps_publishing_stop():
    rclpy.init()
    adapter = TruckTrailerMpcNode()
    commands = []
    try:
        adapter._node.create_subscription(Control, "/control/command/control_cmd", commands.append, 10)
        deadline = time.monotonic() + 0.25
        while time.monotonic() < deadline:
            rclpy.spin_once(adapter._node, timeout_sec=0.01)
        assert len(commands) >= 2
        assert all(message.longitudinal.velocity == 0.0 for message in commands)
    finally:
        adapter.destroy()
        rclpy.shutdown()
