"""Small deterministic integration checks for the truck rear-axle MPC."""

import numpy as np
import osqp
import pytest

from truck_mpc import MPCConfig, TruckMPC, propagate


@pytest.mark.parametrize("direction", [1, -1])
def test_launch_from_rest_and_stopped_direction_change(config, direction):
    controls = ([[0, 0.5 * direction]] * 20 + [[0, 0]] * 10
                + [[0, -0.5 * direction]] * 20 + [[0, 0]] * 10
                + [[0, -0.5 * direction]] * 20 + [[0, 0]] * 40)
    reference = trajectory(config, [0, 0, 0, 0], controls)
    state = reference[0].copy()
    previous = np.zeros(2)
    controller = TruckMPC(config)
    for k in range(95):
        result = controller.step(state, reference[k:k + config.horizon + 1], previous)
        assert_feasible(result, previous, config)
        previous = np.array([result.steering, result.acceleration])
        state = propagate(state, previous, config.dt, config.wheelbase)
        assert np.linalg.norm(state[:2] - reference[k + 1, :2]) < 0.2
        if k == 59:
            assert abs(state[3]) < 0.1
    assert state[3] * direction < -0.9


@pytest.mark.parametrize("failure", ["status", "nonfinite", "infeasible"])
def test_finite_unsuccessful_or_invalid_solver_results_are_rejected(config, monkeypatch, failure):
    original = osqp.OSQP.solve

    def invalid_solve(self, *args, **kwargs):
        solution = original(self, *args, **kwargs)
        if failure == "status":
            solution.info.status_val = 7
            solution.info.status = "maximum iterations reached"
        elif failure == "nonfinite":
            solution.x[0] = np.nan
        else:
            solution.x[:] = 100.0
        return solution

    monkeypatch.setattr(osqp.OSQP, "solve", invalid_solve)
    state = np.array([0, 0, 0, 1.0])
    result = TruckMPC(config).step(state, np.tile(state, (config.horizon + 1, 1)), [0.2, 0])
    assert not result.success
    assert result.steering == pytest.approx(0.2)
    assert 0 <= result.speed < state[3]


@pytest.fixture
def config():
    return MPCConfig(
        wheelbase=2.95,
        dt=0.1,
        horizon=20,
        min_speed=-2.0,
        max_speed=2.0,
        min_acceleration=-0.8,
        max_acceleration=0.8,
        max_steering=np.deg2rad(30.0),
        max_steering_rate=np.deg2rad(30.0),
    )


def trajectory(config, initial, controls):
    states = [np.asarray(initial, dtype=float)]
    for control in controls:
        states.append(propagate(states[-1], control, config.dt, config.wheelbase))
    return np.asarray(states)


def assert_feasible(result, previous, config):
    assert result.success, result.status
    assert np.isfinite(result.predicted_states).all()
    assert np.isfinite(result.controls).all()
    assert result.predicted_states.shape == (config.horizon + 1, 4)
    assert result.controls.shape == (config.horizon, 2)
    tolerance = 1e-5
    assert np.max(np.abs(result.controls[:, 0])) <= config.max_steering + tolerance
    assert np.min(result.controls[:, 1]) >= config.min_acceleration - tolerance
    assert np.max(result.controls[:, 1]) <= config.max_acceleration + tolerance
    steering_steps = np.diff(np.r_[previous[0], result.controls[:, 0]])
    assert np.max(np.abs(steering_steps)) <= config.max_steering_rate * config.dt + tolerance
    speeds = result.predicted_states[:, 3]
    assert np.min(speeds) >= config.min_speed - tolerance
    assert np.max(speeds) <= config.max_speed + tolerance
    assert result.steering == pytest.approx(result.controls[0, 0])
    assert result.acceleration == pytest.approx(result.controls[0, 1])


@pytest.mark.parametrize("speed", [1.0, -1.0])
@pytest.mark.parametrize("steering", [0.0, 0.12])
def test_closed_loop_tracking(config, speed, steering):
    """Track a physically generated moving reference in both gears."""
    reference = trajectory(config, [0, 0, 0, speed], [[steering, 0]] * 130)
    state = reference[0] + np.array([0.1, 0.25, 0.04, -0.2 * np.sign(speed)])
    previous = np.zeros(2)
    controller = TruckMPC(config)
    errors = []
    for k in range(100):
        result = controller.step(state, reference[k : k + config.horizon + 1], previous)
        assert_feasible(result, previous, config)
        previous = np.array([result.steering, result.acceleration])
        state = propagate(state, previous, config.dt, config.wheelbase)
        errors.append(np.linalg.norm(state[:2] - reference[k + 1, :2]))
    assert np.mean(errors[-10:]) < 0.2
    assert abs(state[3] - speed) < 0.1


@pytest.mark.parametrize("speed", [1.0, -1.0])
def test_tracks_stop_without_creeping(config, speed):
    controls = [[0, -0.5 * np.sign(speed)]] * 20 + [[0, 0]] * 80
    reference = trajectory(config, [0, 0, 0, speed], controls)
    state = reference[0].copy()
    previous = np.zeros(2)
    controller = TruckMPC(config)
    for k in range(70):
        result = controller.step(state, reference[k : k + config.horizon + 1], previous)
        assert_feasible(result, previous, config)
        previous = np.array([result.steering, result.acceleration])
        state = propagate(state, previous, config.dt, config.wheelbase)
    assert abs(state[3]) < 0.05
    assert np.linalg.norm(state[:2] - reference[-1, :2]) < 0.15


def test_heading_wrap_is_equivalent(config):
    reference = trajectory(config, [0, 0, np.pi + 0.03, 1], [[0.1, 0]] * config.horizon)
    state = reference[0] + np.array([0, 0.1, 0, 0])
    expected = TruckMPC(config).step(state, reference, np.zeros(2))
    wrapped = reference.copy()
    wrapped[:, 2] = (wrapped[:, 2] + np.pi) % (2 * np.pi) - np.pi
    state[2] -= 2 * np.pi
    actual = TruckMPC(config).step(state, wrapped, np.zeros(2))
    assert expected.success and actual.success
    assert actual.steering == pytest.approx(expected.steering, abs=1e-5)
    assert actual.acceleration == pytest.approx(expected.acceleration, abs=1e-5)


def test_demanding_reference_respects_actuator_bounds(config):
    state = np.array([0, 0, 0, 1.9])
    reference = np.tile([10, 5, 0.7, 2.0], (config.horizon + 1, 1))
    previous = np.array([0.2, 0])
    result = TruckMPC(config).step(state, reference, previous)
    assert_feasible(result, previous, config)
    assert result.speed == pytest.approx(state[3] + config.dt * result.acceleration)


@pytest.mark.parametrize("speed", [0.03, -0.03, 0.0])
def test_solver_failure_holds_steering_and_brakes_without_crossing_zero(config, monkeypatch, speed):
    def fail_solve(*args, **kwargs):
        raise RuntimeError("deliberate solver failure")

    monkeypatch.setattr(osqp.OSQP, "solve", fail_solve)
    state = np.array([0, 0, 0, speed])
    result = TruckMPC(config).step(state, np.tile(state, (config.horizon + 1, 1)), [0.2, 0])
    assert not result.success
    assert result.status
    assert result.steering == pytest.approx(0.2)
    assert config.min_acceleration <= result.acceleration <= config.max_acceleration
    next_state = propagate(state, [result.steering, result.acceleration], config.dt, config.wheelbase)
    assert abs(next_state[3]) <= abs(speed) + 1e-12
    assert next_state[3] * speed >= -1e-12
    assert result.speed == pytest.approx(next_state[3])


@pytest.mark.parametrize("bad_input", ["state_shape", "reference_shape", "nan", "control_shape"])
def test_invalid_inputs_are_rejected(config, bad_input):
    state = np.zeros(4)
    reference = np.zeros((config.horizon + 1, 4))
    previous = np.zeros(2)
    if bad_input == "state_shape":
        state = np.zeros(3)
    elif bad_input == "reference_shape":
        reference = reference[:-1]
    elif bad_input == "nan":
        reference[2, 0] = np.nan
    else:
        previous = np.zeros(3)
    with pytest.raises(ValueError):
        TruckMPC(config).step(state, reference, previous)
