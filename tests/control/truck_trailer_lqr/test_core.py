"""Independent rear-hitch identities, Jacobians and nonlinear recovery checks."""

import math

import numpy as np
import pytest
from scipy.linalg import expm
from truck_lqr.core import Limits
from truck_trailer_lqr.core import (
    TrailerLQR,
    error_dynamics,
    moving_model,
    plant_dynamics,
)


def jacobian(function, point):
    eps = 1e-6
    eye = np.eye(len(point)) * eps
    return np.column_stack(
        [(function(point + d) - function(point - d)) / (2 * eps) for d in eye]
    )


@pytest.mark.parametrize("speed", [-0.5, -0.05, 0.05, 0.5])
@pytest.mark.parametrize("steering,gamma", [(0.0, 0.0), (0.13, -0.17), (-0.2, 0.35)])
def test_moving_reference_jacobians(speed, steering, gamma):
    """Includes non-equilibrium articulation and rotating curved reference frame."""
    controls = np.array([speed, steering])
    a, b = moving_model(speed, steering, gamma)
    actual_a = jacobian(
        lambda z: error_dynamics(z, controls, controls, gamma), np.zeros(4)
    )
    actual_b = jacobian(
        lambda u: error_dynamics(np.zeros(4), u, controls, gamma), controls
    )
    np.testing.assert_allclose(a, actual_a, atol=1e-9)
    np.testing.assert_allclose(b, actual_b, atol=1e-9)
    np.testing.assert_allclose(
        error_dynamics(np.zeros(4), controls, controls, gamma), 0.0
    )


def test_rearward_hitch_rigid_body_velocity():
    psi1, psi2, speed, steer = 0.7, 0.35, -0.4, 0.12
    h, l1, l2 = 0.28, 0.65, 2.75
    truck_velocity = speed * np.array([np.cos(psi1), np.sin(psi1)])
    truck_rate = speed / l1 * np.tan(steer)
    hitch_velocity = truck_velocity - h * truck_rate * np.array(
        [-np.sin(psi1), np.cos(psi1)]
    )
    trailer_axis = np.array([np.cos(psi2), np.sin(psi2)])
    trailer_normal = np.array([-np.sin(psi2), np.cos(psi2)])
    rate = np.dot(hitch_velocity, trailer_normal) / l2
    expected = np.r_[
        np.dot(hitch_velocity, trailer_axis) * trailer_axis, rate, truck_rate - rate
    ]
    np.testing.assert_allclose(
        plant_dynamics([0, 0, psi2, psi1 - psi2], [speed, steer]), expected
    )


def full_state(x, speed, backend):
    psi1 = x[2] + x[3]
    truck_x = (
        x[0]
        + backend.trailer_length * np.cos(x[2])
        + backend.hitch_offset * np.cos(psi1)
    )
    truck_y = (
        x[1]
        + backend.trailer_length * np.sin(x[2])
        + backend.hitch_offset * np.sin(psi1)
    )
    return np.array([truck_x, truck_y, psi1, x[2], speed])


def reference_row(x, speed, steer, backend):
    full = full_state(x, speed, backend)
    return np.r_[full[:3], x[:3], speed, steer, np.sign(speed)]


@pytest.mark.parametrize("speed", [-0.4, 0.4])
@pytest.mark.parametrize("steer,gamma", [(0.0, 0.0), (0.1, 0.22), (-0.08, -0.15)])
def test_discrete_gain_stabilizes_nonzero_trim(speed, steer, gamma):
    backend = TrailerLQR()
    a, b = moving_model(speed, steer, gamma)
    aug = np.zeros((6, 6))
    aug[:4, :4], aug[:4, 4:] = a, b
    discrete = expm(aug * backend.config.dt)
    gain = backend.gain(speed, steer, gamma)
    eigenvalues = np.linalg.eigvals(discrete[:4, :4] - discrete[:4, 4:] @ gain)
    assert np.max(np.abs(eigenvalues)) < 1
    row = reference_row(np.array([1.0, 2.0, 0.4, gamma]), speed, steer, backend)
    state = full_state(np.array([1.0, 2.0, 0.4, gamma]), speed, backend)
    np.testing.assert_allclose(
        backend.feedback(state, row, speed), [speed, steer, 0.0], atol=1e-12
    )


def rk4(x, u, dt):
    a = plant_dynamics(x, u)
    b = plant_dynamics(x + dt * a / 2, u)
    c = plant_dynamics(x + dt * b / 2, u)
    d = plant_dynamics(x + dt * c, u)
    return x + dt * (a + 2 * b + 2 * c + d) / 6


@pytest.mark.parametrize("speed", [-0.4, 0.4])
@pytest.mark.parametrize("steer", [0.0, 0.06, -0.06])
def test_nonlinear_straight_and_curved_recovery(speed, steer):
    backend = TrailerLQR()
    k = np.tan(steer) / backend.config.wheelbase
    gamma = math.asin(
        backend.trailer_length * k / np.sqrt(1 + (backend.hitch_offset * k) ** 2)
    )
    gamma += math.atan(backend.hitch_offset * k)
    ref = np.array([0.0, 0.0, 0.1, gamma])
    actual = ref + [0.1, 0.1, 0.02, 0.02]
    initial = np.linalg.norm(
        backend.errors(
            full_state(actual, speed, backend),
            reference_row(ref, speed, steer, backend),
        )
    )
    for _ in range(800):
        row = reference_row(ref, speed, steer, backend)
        command_speed, command_steer, _ = backend.feedback(
            full_state(actual, speed, backend), row, speed
        )
        command = [
            np.clip(command_speed, -0.5, 0.5),
            np.clip(command_steer, -np.deg2rad(25), np.deg2rad(25)),
        ]
        actual = rk4(actual, command, 0.05)
        ref = rk4(ref, [speed, steer], 0.05)
    final = np.linalg.norm(
        backend.errors(
            full_state(actual, speed, backend),
            reference_row(ref, speed, steer, backend),
        )
    )
    assert final < 0.01
    assert final < initial / 10


def test_nonzero_articulation_reference_and_station_speed():
    backend = TrailerLQR()
    ref = np.array([1.0, 2.0, 0.4, 0.23])
    row = reference_row(ref, -0.3, 0.1, backend)
    state = full_state(ref, -0.3, backend)
    np.testing.assert_allclose(backend.tracking_point(state), ref[:2])
    np.testing.assert_allclose(backend.errors(state, row), 0.0, atol=1e-15)
    expected = np.linalg.norm(plant_dynamics(ref, [-0.3, 0.1])[:2])
    assert backend.station_speed(row, -0.3) == pytest.approx(expected)
    assert backend.station_speed(row, -0.3) != pytest.approx(0.3)


@pytest.mark.parametrize(
    "kwargs",
    [{"hitch_offset": -0.1}, {"trailer_length": 0}, {"q": [1, 2, 3]}, {"r": [1, -1]}],
)
def test_invalid_model_config(kwargs):
    with pytest.raises(ValueError):
        TrailerLQR(**kwargs)


def test_wrapped_heading_and_zero_speed_gain_guard():
    backend = TrailerLQR(config=Limits())
    row = reference_row(np.array([0.0, 0.0, np.pi - 0.01, 0.02]), 0.3, 0.0, backend)
    state = full_state(np.array([0.0, 0.0, -np.pi + 0.01, 0.02]), 0.3, backend)
    assert backend.errors(state, row)[2] == pytest.approx(0.02)
    with pytest.raises(ValueError):
        backend.gain(0.0, 0.0, 0.0)


@pytest.mark.parametrize("planned", [False, True])
def test_excessive_articulation_rejected_in_pure_backend(planned):
    backend = TrailerLQR()
    ref = np.array([0.0, 0.0, 0.0, 0.1])
    row = reference_row(ref, 0.3, 0.0, backend)
    state = full_state(ref, 0.3, backend)
    if planned:
        row[2] = row[5] + np.deg2rad(81)
    else:
        state[2] = state[3] + np.deg2rad(81)
    with pytest.raises(ValueError, match="articulation"):
        backend.feedback(state, row, 0.3)
