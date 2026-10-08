import pytest

from four_state_mpc.reference_builder import terminal_gamma_scale


def test_terminal_gamma_scale_is_continuous_and_bounded():
    assert terminal_gamma_scale(3.0, 3.0) == pytest.approx(1.0)
    assert terminal_gamma_scale(1.5, 3.0) == pytest.approx(0.5)
    assert terminal_gamma_scale(0.0, 3.0) == pytest.approx(0.0)
    assert terminal_gamma_scale(10.0, 3.0) == pytest.approx(1.0)
    assert terminal_gamma_scale(-1.0, 3.0) == pytest.approx(0.0)
