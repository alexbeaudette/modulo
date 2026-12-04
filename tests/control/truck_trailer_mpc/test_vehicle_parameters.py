"""Vehicle parameter alignment with the existing trailer controllers."""

import pytest

from truck_trailer_mpc.core import TruckTrailerMpcConfig, load_controller_config


def assert_shared_vehicle_parameters(config, trailer_length=2.75):
    assert config.geom.L1 == pytest.approx(0.65)
    assert config.geom.L1c == pytest.approx(0.28)
    assert config.geom.L2 == pytest.approx(trailer_length)
    assert config.umin == pytest.approx(-0.3665191429188092)
    assert config.umax == pytest.approx(0.3665191429188092)


def test_default_vehicle_parameters_match_other_trailer_controllers():
    assert_shared_vehicle_parameters(TruckTrailerMpcConfig())


def test_yaml_vehicle_parameters_match_other_trailer_controllers():
    assert_shared_vehicle_parameters(load_controller_config(), trailer_length=2.82)
