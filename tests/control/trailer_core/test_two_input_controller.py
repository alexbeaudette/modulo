"""Focused tests for joint physical steering and signed-speed optimization."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from truck_trailer_mpc.core import TruckTrailerMpcConfig, TruckTrailerMpcController, PathReference
from truck_trailer_mpc.core.models import continuous_dynamics
from truck_trailer_mpc.core.multi_input_qp import build_multi_input_constraints
from truck_trailer_mpc.core.two_input_model import build_affine_v1_input_model


def straight_path_with_velocity(values) -> PathReference:
    velocity = np.asarray(values, dtype=float)
    x = np.arange(velocity.size, dtype=float) * 0.25
    zeros = np.zeros(velocity.size)
    return PathReference(
        x=x, y=zeros, theta=zeros, s=x, kappa=zeros,
        direction=np.where(velocity < 0.0, -1.0, 1.0),
        label=np.ones(velocity.size), velocity=velocity,
    )


def test_two_input_affine_model_preserves_operating_point_and_speed_column():
    config = TruckTrailerMpcConfig()
    state = np.array([1.0, -0.4, 0.3, -0.2])
    delta = 0.12
    speed = -0.6
    model = build_affine_v1_input_model(state, delta, speed, config)
    expected = continuous_dynamics(state, delta, speed, config)
    reconstructed = model.A @ state + model.B @ np.array([delta, speed]) + model.W
    np.testing.assert_allclose(reconstructed, expected, atol=1.0e-12)
    np.testing.assert_allclose(
        model.B[:, 1], continuous_dynamics(state, delta, 1.0, config), atol=1.0e-12
    )
    assert model.B.shape == (4, 2)
    assert model.Bd.shape == (4, 2)


def test_multi_input_constraints_are_stage_major_and_anchor_measured_speed():
    config = TruckTrailerMpcConfig(N=3)
    _, offset, lower, upper, lower_rate, upper_rate = build_multi_input_constraints(
        np.zeros((4, 2)), config.N, np.array([0.1, -0.4]),
        np.array([config.umin, config.V1_min_mps]),
        np.array([config.umax, config.V1_max_mps]),
        np.array([config.delta_umin, config.V1_rate_min]),
        np.array([config.delta_umax, config.V1_rate_max]),
    )
    np.testing.assert_allclose(offset[:2], [0.1, -0.4])
    np.testing.assert_allclose(lower[:4], [config.umin, config.V1_min_mps] * 2)
    np.testing.assert_allclose(upper[:4], [config.umax, config.V1_max_mps] * 2)
    assert lower_rate[1] == pytest.approx(-0.4 + config.V1_rate_min)
    assert upper_rate[1] == pytest.approx(-0.4 + config.V1_rate_max)


def test_path_reference_velocity_round_trip_and_length_validation():
    path = straight_path_with_velocity([0.2, 0.4, 0.0])
    restored = PathReference.from_array(path.as_array())
    np.testing.assert_allclose(restored.velocity, path.velocity)
    with pytest.raises(ValueError, match="velocity must match"):
        replace(path, velocity=np.array([0.2, 0.4]))


def test_controller_uses_stage_velocity_and_returns_optimized_speed():
    pytest.importorskip("scipy")
    pytest.importorskip("osqp")
    config = TruckTrailerMpcConfig(N=5)
    path = straight_path_with_velocity(np.linspace(0.2, 0.8, 20))
    state = np.array([path.x[0], path.y[0], path.theta[0], 0.0])
    output = TruckTrailerMpcController(config).step(
        state, 0.0, 0.2, path, measured_V1=0.0
    )
    assert output.debug["model"].Bd.shape == (4, 2)
    assert output.debug["u_plan"].shape == (2, config.N)
    assert np.all(output.debug["V1_reference_indices"] >= 0)
    assert output.command.V1 == pytest.approx(output.debug["u_plan"][1, 0])
    assert 0.0 <= output.command.V1 <= config.V1_rate_max + 5.0e-6
    assert output.debug["solver_status"] in ("solved", "solved inaccurate")


@pytest.mark.parametrize('direction', [1, -1])
@pytest.mark.parametrize('reference_mode', ['planned', 'measured'])
def test_pedestrian_limit_bounds_every_optimized_speed_and_reference(direction, reference_mode):
    config = TruckTrailerMpcConfig(N=5)
    if reference_mode == 'planned':
        config = replace(config, gamma_reference_mode='planned')
    path = straight_path_with_velocity(np.full(20, direction*.3))
    if direction < 0:
        path = replace(path, x=-path.x)
    if reference_mode == 'planned':
        path = replace(path, gamma=np.zeros(path.length))
    original_velocity = path.velocity.copy()
    output = TruckTrailerMpcController(config).step(np.zeros(4), np.array([0., direction*.08]),
        direction*.3, path, measured_V1=direction*.08, speed_limit_mps=.1)
    assert abs(output.command.V1) <= .1
    assert np.max(np.abs(output.debug['u_plan'][1])) <= .10001
    assert np.max(np.abs(output.debug['u_reference'][1])) <= .1
    np.testing.assert_array_equal(path.velocity, original_velocity)
