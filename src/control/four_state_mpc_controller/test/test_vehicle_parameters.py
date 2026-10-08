"""Vehicle parameter alignment with the existing trailer controllers."""

import pytest

from four_state_mpc import FourStateMpcConfig, load_controller_config


def assert_shared_vehicle_parameters(config):
    assert config.geom.L1 == pytest.approx(0.70)
    assert config.geom.L1c == pytest.approx(0.20)
    assert config.geom.L2 == pytest.approx(2.75)
    assert config.umin == pytest.approx(-0.436332)
    assert config.umax == pytest.approx(0.436332)


def test_default_vehicle_parameters_match_other_trailer_controllers():
    assert_shared_vehicle_parameters(FourStateMpcConfig())


def test_yaml_vehicle_parameters_match_other_trailer_controllers():
    assert_shared_vehicle_parameters(load_controller_config())
