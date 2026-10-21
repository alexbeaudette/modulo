"""Live delay changes must affect the actuator, not only the ROS parameter store."""
import math

import pytest
import rclpy
from rclpy.parameter import Parameter

from agilex_sim.sim_node import SimNode


def test_live_steering_delay_changes_response_and_rejects_invalid_values():
    rclpy.init(args=[])
    node = None
    try:
        node = SimNode()
        model = node.model
        result = node.set_parameters_atomically([Parameter('steer_delay_s', value=0.2)])
        assert result.successful
        model.command(0.0, 0.1)
        model.advance(0.2)
        assert model.state.steer == 0.0
        model.advance(0.01)
        assert model.state.steer > 0.0

        # A rejected atomic update cannot change the model or parameter store.
        for value in [-0.1, math.nan, math.inf]:
            result = node.set_parameters_atomically([Parameter('steer_delay_s', value=value)])
            assert not result.successful
            assert model.params.steer_delay_s == 0.2
            assert node.get_parameter('steer_delay_s').value == 0.2

        # Reducing the delay releases an already queued command without reset.
        model.command(0.0, -0.1)
        result = node.set_parameters_atomically([Parameter('steer_delay_s', value=0.0)])
        assert result.successful
        before = model.state.steer
        model.advance(0.01)
        assert model.state.steer < before
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
