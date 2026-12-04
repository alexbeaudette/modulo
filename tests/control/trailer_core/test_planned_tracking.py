"""Stop/reverse and articulation recovery with the real simulated actuators."""

import math

import numpy as np
import pytest

from agilex_sim.model import ModelParams, TruckTrailerModel
from truck_trailer_mpc.core import PathReference, TruckTrailerMpcController, load_controller_config
from truck_trailer_mpc.core.models import propagate_state
from truck_trailer_mpc.core.planned_tracking import planned_tracking_reference
from truck_trailer_mpc.core.qp_solver import build_time_varying_prediction_matrices
from truck_trailer_mpc.path_conversion import remaining_distance_to_path_end


def curved_plan(state, delta, speed, config, seconds=6.0):
    states = [np.array(state, dtype=float)]
    for _ in range(round(seconds / config.Ts)):
        states.append(propagate_state(states[-1], delta, speed, config))
    states = np.array(states)
    station = np.r_[0.0, np.cumsum(np.hypot(np.diff(states[:, 0]), np.diff(states[:, 1])))]
    return PathReference(
        x=states[:, 0], y=states[:, 1], theta=states[:, 2], gamma=states[:, 3],
        s=station, kappa=np.zeros(len(states)), direction=np.full(len(states), np.sign(speed)),
        label=np.ones(len(states)), velocity=np.r_[np.full(len(states) - 1, speed), 0.0],
    )


def test_stagewise_prediction_matches_independent_affine_replay():
    rng = np.random.default_rng(71)
    As = rng.normal(size=(5, 4, 4)) / 4 + np.eye(4)
    Bs, Ws = rng.normal(size=(5, 4, 2)), rng.normal(size=(5, 4))
    inputs, initial = rng.normal(size=(5, 2)), rng.normal(size=4)
    state, expected = initial.copy(), []
    for A, B, W, u in zip(As, Bs, Ws, inputs):
        state = A @ state + B @ u + W
        expected.extend(state)
    Ax, Bu, D = build_time_varying_prediction_matrices(As, Bs, Ws)
    np.testing.assert_allclose(Ax @ initial + Bu @ inputs.ravel() + D, expected, atol=1e-12)


@pytest.mark.parametrize("speed", [-0.2, 0.2])
def test_matched_preview_uses_signed_truck_speed_at_large_articulation(speed):
    config = load_controller_config()
    gamma = math.radians(60.0)
    # Steady articulation: truck curvature = sin(gamma)/(L2 + M*cos(gamma)).
    delta = math.atan(config.geom.L1 * math.sin(gamma)
                      / (config.geom.L2 + config.geom.L1c * math.cos(gamma)))
    state = np.array([0.0, 0.0, math.radians(179.9), gamma])
    path = curved_plan(state, delta, speed, config)
    out = TruckTrailerMpcController(config).step(state, [delta, speed], speed, path)
    ref, inputs, _ = planned_tracking_reference(state, out.debug["ref"], path, 1.0, speed, config)
    np.testing.assert_allclose(inputs[0, :10], delta, atol=3e-4)
    expected_next = propagate_state(state, delta, speed, config)
    np.testing.assert_allclose([ref.X_des[0], ref.Y_des[0]], expected_next[:2], atol=1e-5)
    heading_difference = math.remainder(ref.theta_des[0] - expected_next[2], 2 * math.pi)
    assert abs(heading_difference) < 1e-5
    # All angular references use a continuous branch near the measured heading.
    assert np.max(np.abs(np.diff(ref.theta_des))) < 0.1


@pytest.mark.parametrize("tiny_speed", [0.0, -1e-12, -1e-6])
def test_stopped_controller_keeps_planned_steering_authority(tiny_speed):
    config = load_controller_config()
    state = np.array([0.0, 0.0, 0.0, math.radians(62.8)])
    path = curved_plan(state, 0.3, -0.2, config)
    out = TruckTrailerMpcController(config).step(
        state, [0.0, 0.0], -0.2, path, measured_V1=tiny_speed, measured_delta=0.0,
    )
    assert out.debug["prediction_mode"] == "planned_rollout"
    assert out.debug["u_reference"][0, 0] > 0.29
    assert out.command.delta > 0.02
    assert out.command.V1 <= 0.0


@pytest.mark.parametrize("gamma,initial_steering,planned_steering,speed", [
    (0.0, math.radians(21.0), -0.3, -0.2),    # forward-to-reverse cusp, robot cap
    (0.0, math.radians(-21.0), 0.3, 0.2),     # reverse-to-forward cusp, robot cap
    (math.radians(62.8), 0.0, 0.3, -0.2),     # stopped, highly articulated rig
])
def test_segment_starts_and_finishes_without_stall_or_gear_recovery(
    gamma, initial_steering, planned_steering, speed,
):
    config = load_controller_config()
    state = np.array([0.0, 0.0, 0.0, gamma])
    path = curved_plan(state, planned_steering, speed, config)
    model = TruckTrailerModel(ModelParams())
    truck_yaw = state[2] + state[3]
    model.reset(config.geom.L2 + config.geom.L1c * math.cos(truck_yaw),
                config.geom.L1c * math.sin(truck_yaw), truck_yaw)
    model.state.gamma = gamma
    model.state.steer = initial_steering
    controller = TruckTrailerMpcController(config)
    previous = np.array([initial_steering, 0.0])
    index, first_motion, max_stopped, stopped = 0, None, 0.0, 0.0
    for tick in range(400):
        s = model.state
        state = np.array([
            s.x - config.geom.L1c * math.cos(s.yaw) - config.geom.L2 * math.cos(s.trailer_yaw),
            s.y - config.geom.L1c * math.sin(s.yaw) - config.geom.L2 * math.sin(s.trailer_yaw),
            s.trailer_yaw, s.gamma,
        ])
        nearest = index + int(np.argmin(np.hypot(path.x[index:] - state[0], path.y[index:] - state[1])))
        remaining = remaining_distance_to_path_end(path, state[0], state[1], nearest)
        if remaining is not None and remaining <= 0.03:
            break
        speed_ref = float(path.velocity[nearest]) or speed
        out = controller.step(state, previous, speed_ref, path, index,
                              measured_V1=s.velocity, measured_delta=s.steer)
        command = np.array([out.command.delta, out.command.V1])
        # Preserve configured input and command-rate limits, including the gear lock.
        assert config.umin - 1e-3 <= command[0] <= config.umax + 1e-3
        assert config.V1_min_mps <= command[1] <= config.V1_max_mps
        assert command[1] * speed >= 0.0
        assert abs(command[0] - previous[0]) <= config.delta_umax + 1e-3
        assert abs(command[1] - previous[1]) <= config.V1_rate_max + 1e-3
        model.command(*command[::-1])
        model.advance(config.Ts)
        previous, index = command, out.search_start_idx
        stopped = stopped + config.Ts if abs(s.velocity) < 0.02 else 0.0
        max_stopped = max(max_stopped, stopped)
        if first_motion is None and s.velocity * np.sign(speed) > 0.02:
            first_motion = (tick + 1) * config.Ts
        assert not model.jackknifed
    else:
        pytest.fail("Segment reference did not finish within 20 seconds")
    assert first_motion is not None and first_motion < 2.0
    assert max_stopped < 2.0
    if gamma > 0:
        assert model.state.gamma < gamma - math.radians(5.0)
