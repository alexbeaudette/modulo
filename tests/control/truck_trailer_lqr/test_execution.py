"""Closed-loop checks against AgileX's independent actuator-delay plant."""

import numpy as np
import pytest
from agilex_sim.model import ModelParams, TruckTrailerModel, steady_state_hitch_angle
from truck_lqr.execution import PathFollower
from truck_lqr.reference import truck_rows
from truck_trailer_lqr.core import TrailerLQR


def curved_rows(backend, direction, steer, length=3.0):
    distance = direction * np.linspace(0, length, int(length / 0.05) + 1)
    k = np.tan(steer) / backend.config.wheelbase
    heading = k * distance
    x = np.sin(heading) / k if k else distance
    y = (1 - np.cos(heading)) / k if k else np.zeros(len(x))
    points = np.column_stack([x, y, heading, np.full(len(x), direction * 0.3)])
    points[-1, 3] = 0.0
    rows = truck_rows(points, backend.config)
    gamma = steady_state_hitch_angle(1 / k, 0.28, 2.75) if k else 0.0
    rows[:, 5] = heading - gamma
    rows[:, 3] = x - 0.28 * np.cos(heading) - 2.75 * np.cos(rows[:, 5])
    rows[:, 4] = y - 0.28 * np.sin(heading) - 2.75 * np.sin(rows[:, 5])
    return rows, gamma


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("steer", [0.0, -0.06, 0.06])
@pytest.mark.parametrize("offset", [0.02, 0.2])
def test_forward_reverse_curves_with_steering_delay(direction, steer, offset):
    backend = TrailerLQR()
    follower = PathFollower(backend)
    # Longer references allow the existing, untuned lateral gains to recover
    # a 20 cm offset before terminal braking; short references are not a proof
    # of endpoint capture from arbitrary initial error.
    rows, gamma = curved_rows(backend, direction, steer, 12.0 if offset > 0.1 else 3.0)
    follower.set_path(rows)
    model = TruckTrailerModel(ModelParams())
    model.state.gamma = gamma
    model.state.y = offset
    maximum_error = 0.0
    for _ in range(1400):
        state = model.state
        full = [state.x, state.y, state.yaw, state.trailer_yaw, state.velocity]
        speed, steering = follower.step(full, state.steer)
        assert abs(speed) <= 0.5
        assert direction * speed >= 0.0
        assert abs(steering - state.steer) <= 1.18 * 0.05 + 1e-12
        assert abs(steering) <= backend.config.max_steering
        model.command(speed, steering)
        model.advance(0.05)
        point = np.array(model.trailer_pose()[:2])
        maximum_error = max(
            maximum_error, np.min(np.linalg.norm(rows[:, 3:5] - point, axis=1))
        )
        assert not model.jackknifed
        if follower.finished:
            break
    assert follower.finished
    assert maximum_error < offset + 0.03
    assert np.linalg.norm(np.array(model.trailer_pose()[:2]) - rows[-1, 3:5]) < 0.06
    assert abs(model.state.velocity) < 0.03


def test_forward_reverse_cusp_requires_measured_stop():
    backend = TrailerLQR()
    first, _ = curved_rows(backend, 1, 0.0)
    second = first[-2::-1].copy()
    second[:, 6], second[:, 8] = -0.3, -1.0
    second[-1, 6] = 0.0
    rows = np.vstack([first, second])
    follower = PathFollower(backend)
    follower.set_path(rows)
    model = TruckTrailerModel(ModelParams())
    transition_velocity = None
    last_index = 0
    for _ in range(2500):
        state = model.state
        full = [state.x, state.y, state.yaw, state.trailer_yaw, state.velocity]
        speed, steering = follower.step(full, state.steer)
        if follower.index != last_index:
            transition_velocity = state.velocity
            assert abs(state.velocity) <= follower.stopped_speed
            assert speed == 0.0
        last_index = follower.index
        if speed < 0:
            assert follower.index == 1
        model.command(speed, steering)
        model.advance(0.05)
        if follower.finished:
            break
    assert transition_velocity is not None
    assert follower.finished
    assert abs(model.state.x) < 0.06


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("steer", [0.0, -0.06, 0.06])
def test_short_reference_with_large_offset_holds_without_false_completion(
    direction, steer
):
    """An LQR path option is not a global parking/endpoint capture controller."""
    backend = TrailerLQR()
    follower = PathFollower(backend)
    rows, gamma = curved_rows(backend, direction, steer)
    follower.set_path(rows)
    model = TruckTrailerModel(ModelParams())
    model.state.gamma, model.state.y = gamma, 0.2
    for _ in range(1400):
        state = model.state
        command = follower.step(
            [state.x, state.y, state.yaw, state.trailer_yaw, state.velocity],
            state.steer,
        )
        model.command(*command)
        model.advance(0.05)
    assert not follower.finished
    assert follower.index == 0
    assert follower.status == "endpoint_deviation"
    assert command[0] == 0.0
    assert abs(model.state.velocity) < 0.03
    error = np.linalg.norm(np.array(model.trailer_pose()[:2]) - rows[-1, 3:5])
    assert error > follower.stop_distance
    assert not model.jackknifed
