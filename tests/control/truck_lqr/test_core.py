import numpy as np
import pytest
from truck_lqr.core import Limits, TruckLQR, discrete_lqr
from truck_lqr.reference import split_path, truck_rows


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("steering", [0.0, 0.2, -0.2])
def test_curved_bicycle_jacobian_and_stable_discrete_feedback(direction, steering):
    c = Limits()
    v = 0.3 * direction
    omega = v * np.tan(steering) / c.wheelbase
    a = np.array([[0, omega, 0], [-omega, 0, v], [0, 0, 0.0]])
    b = np.array(
        [
            [1, 0],
            [0, 0],
            [np.tan(steering) / c.wheelbase, v / c.wheelbase / np.cos(steering) ** 2],
        ]
    )

    def rates(z, u):
        return np.array(
            [
                (v + u[0]) * np.cos(z[2]) - v + omega * z[1],
                (v + u[0]) * np.sin(z[2]) - omega * z[0],
                (v + u[0]) * np.tan(steering + u[1]) / c.wheelbase - omega,
            ]
        )

    eps = 1e-6
    numerical_a = np.column_stack(
        [
            (rates(np.eye(3)[i] * eps, [0, 0]) - rates(-np.eye(3)[i] * eps, [0, 0]))
            / (2 * eps)
            for i in range(3)
        ]
    )
    numerical_b = np.column_stack(
        [
            (
                rates(np.zeros(3), np.eye(2)[i] * eps)
                - rates(np.zeros(3), -np.eye(2)[i] * eps)
            )
            / (2 * eps)
            for i in range(2)
        ]
    )
    np.testing.assert_allclose(a, numerical_a, atol=1e-9)
    np.testing.assert_allclose(b, numerical_b, atol=1e-9)
    k, ad, bd, p = discrete_lqr(a, b, TruckLQR.q, TruckLQR.r, c.dt)
    assert np.max(np.abs(np.linalg.eigvals(ad - bd @ k))) < 1
    residual = ad.T @ p @ ad - p - ad.T @ p @ bd @ k + TruckLQR.q
    np.testing.assert_allclose(residual, 0, atol=1e-9)


def test_body_error_wrap_rotation_and_speed_channel():
    backend = TruckLQR()
    row = np.array([0, 0, np.pi / 2, 0, 0, np.pi / 2, 0.3, 0, 1])
    state = np.array([-0.2, -0.1, np.pi / 2 + 0.05, np.pi / 2, 0.3])
    np.testing.assert_allclose(backend.errors(state, row), [-0.1, 0.2, 0.05])
    speed, _, cost = backend.feedback(state, row, 0.3)
    assert speed > 0.3  # behind virtual reference, request longitudinal correction
    assert cost > 0


@pytest.mark.parametrize("direction", [-1, 1])
def test_legacy_curved_feedforward_is_signed_body_curvature(direction):
    s = np.linspace(0, 2, 41)
    points = np.column_stack(
        [
            direction * 5 * np.sin(s / 5),
            5 * (1 - np.cos(s / 5)),
            direction * s / 5,
            direction * np.full_like(s, 0.3),
        ]
    )
    rows = truck_rows(points, Limits())
    np.testing.assert_allclose(rows[:, 7], np.arctan(0.65 / 5), atol=1e-5)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("turn", [-1, 1])
@pytest.mark.parametrize("step", [0.03, 0.05, 0.2])
def test_sampled_full_lock_arc_is_accepted_without_relaxing_limits(direction, turn, step):
    backend = TruckLQR()
    delta = turn * backend.config.max_steering
    curvature = np.tan(delta) / backend.config.wheelbase
    distance = direction * np.arange(10) * step
    heading = curvature * distance
    # Rotate near the angle wrap to exercise signed turns across +/-pi.
    initial = np.pi - .01
    x, y = np.sin(heading) / curvature, (1 - np.cos(heading)) / curvature
    points = np.column_stack([x*np.cos(initial)-y*np.sin(initial),
                              x*np.sin(initial)+y*np.cos(initial),
                              np.arctan2(np.sin(heading+initial), np.cos(heading+initial)),
                              np.full(len(x), direction*.3)])
    points[-1, 3] = 0.
    rows = truck_rows(points, backend.config)
    np.testing.assert_allclose(rows[:, 7], delta, atol=1e-12)
    assert len(split_path(rows, backend)) == 1
    rows[:, 7] = turn * (backend.config.max_steering + np.deg2rad(.1))
    with pytest.raises(ValueError, match="reference steering"):
        split_path(rows, backend)


@pytest.mark.parametrize(
    "kw",
    [{"dt": 0}, {"wheelbase": float("nan")}, {"max_steering": 2}, {"gain_floor": 0.8}],
)
def test_invalid_configuration_rejected(kw):
    with pytest.raises(ValueError):
        Limits(**kw)
