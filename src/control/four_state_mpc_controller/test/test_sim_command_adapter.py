"""Planning-simulator command adapter: speed command -> acceleration law."""

import pytest

from four_state_mpc_controller.sim_command_adapter import acceleration_command


def test_acceleration_follows_the_speed_error_and_saturates():
    assert acceleration_command(0.3, 0.2, 2.0, 0.5) == pytest.approx(0.2)
    assert acceleration_command(-0.3, 0.0, 2.0, 0.5) == pytest.approx(-0.5)
    assert acceleration_command(0.0, -0.1, 2.0, 0.5) == pytest.approx(0.2)
