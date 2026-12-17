"""Adapter checks against the stack's delayed-steering, velocity-driven plant."""
import numpy as np
import pytest

from agilex_sim.model import ModelParams, TruckTrailerModel
from truck_mpc import MPCConfig
from truck_mpc.follower import PathFollower
from truck_mpc.reference import split_path, timed_reference


@pytest.fixture
def config():
    return MPCConfig(wheelbase=0.65, dt=0.05, horizon=40, min_speed=-0.5, max_speed=0.5,
                     min_acceleration=-0.5, max_acceleration=0.5,
                     max_steering=np.deg2rad(25), max_steering_rate=1.18)


def path(direction=1, curved=False):
    s = np.linspace(0, 3, 61)
    yaw = direction * s / 5 if curved else s * 0
    x = direction * 5 * np.sin(s / 5) if curved else direction * s
    y = 5 * (1 - np.cos(s / 5)) if curved else s * 0
    return np.column_stack([x, y, yaw, np.full_like(s, direction * 0.3)])


@pytest.mark.parametrize("direction", [1, -1])
def test_planned_braking_starts_before_the_stop_gate(config, direction):
    from dataclasses import replace

    config = replace(config, max_acceleration=.20, min_acceleration=-.20)
    segment = split_path(path(direction), config.max_speed, .20)[0]
    approach = timed_reference(segment, 2.70, direction*.30, config, stop_distance=.05)
    assert 0. < direction*approach[1, 3] < .30
    assert np.all(np.diff(direction*approach[:, 3]) <= 1.e-9)
    assert abs(approach[-1, 3]) <= .04


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("curved", [False, True])
def test_velocity_interface_tracks_and_holds_end_with_actuator_delays(config, direction, curved):
    model = TruckTrailerModel(ModelParams(trailer_enabled=False))
    follower = PathFollower(config)
    reference = path(direction, curved)
    follower.set_path(reference)
    errors = []
    previous_speed = 0.0
    for _ in range(500):
        state = model.state
        acceleration = (state.velocity - previous_speed) / config.dt
        previous_speed = state.velocity
        speed, steer = follower.step([state.x, state.y, state.yaw, state.velocity],
                                      state.steer, acceleration)
        assert abs(speed) <= config.max_speed
        assert abs(steer) <= config.max_steering
        assert speed * direction >= 0
        model.command(speed, steer)
        model.advance(config.dt)
        errors.append(np.min(np.linalg.norm(reference[:, :2] - [state.x, state.y], axis=1)))
        if follower.finished:
            break
    assert follower.finished
    assert max(errors) < 0.1
    assert np.linalg.norm(reference[-1, :2] - [state.x, state.y]) < 0.06
    assert abs(state.velocity) < 0.03
    # A latched/republished identical mission must never restart after the stop.
    follower.set_path(reference.copy())
    for _ in range(3):
        assert follower.step([state.x, state.y, state.yaw, state.velocity], state.steer)[0] == 0


def test_time_sampling_launches_from_zero_and_is_independent_of_path_density(config):
    sparse = np.array([[0, 0, 0, 0.3], [3, 0, 0, 0.3]])
    for points in (sparse, path()):
        segment = split_path(points, 0.5, 0.5)[0]
        ref = timed_reference(segment, 0, 0, config)
        assert ref.shape == (config.horizon + 1, 4)
        assert ref[1, 3] > 0
        assert np.all(np.diff(ref[:, 0]) >= 0)
        assert np.max(np.abs(np.diff(ref[:, 3]))) <= 0.5 * config.dt + 1e-9


def test_cusp_waits_for_measured_stop_before_reversing(config):
    points = np.array([[0, 0, 0, 0.3], [1, 0, 0, 0], [0, 0, 0, -0.3]])
    follower = PathFollower(config)
    follower.set_path(points)
    assert follower.step([1, 0, 0, 0.2], 0)[0] == 0
    assert follower.index == 0
    assert follower.step([1, 0, 0, 0], 0)[0] == 0
    assert follower.index == 1
    assert follower.step([1, 0, 0, 0], 0)[0] < 0


@pytest.mark.parametrize("bad", [
    [[0, 0, 0, 0.3], [1, 0, 0, -0.3]],  # no stop at reversal
    [[0, 0, 0, 0.6], [1, 0, 0, 0.6]],
    [[0, 0, 0, 0.3], [float("nan"), 0, 0, 0.3]],
    [[0, 0, 0, 0.3], [0, 0, 0, 0.3]],
])
def test_invalid_replacement_cancels_previous_mission(config, bad):
    follower = PathFollower(config)
    follower.set_path(path())
    with pytest.raises(ValueError):
        follower.set_path(bad)
    assert follower.step([0, 0, 0, 0], 0)[0] == 0


def test_new_mission_resets_end_hold(config):
    follower = PathFollower(config)
    follower.set_path(path())
    follower.step([3, 0, 0, 0], 0)
    assert follower.finished
    follower.set_path(path(-1))
    assert not follower.finished
    assert follower.step([0, 0, 0, 0], 0)[0] < 0


def test_presteer_waits_for_stop_and_feedback_at_each_leg(config):
    # Full planner output: the cusp still has the preceding leg's gear/angle.
    points = np.array([[0, 0, 0, .2, .3, 1], [1, 0, 0, 0, .3, 1],
                       [.9, 0, 0, -.2, -.2, -1], [0, 0, 0, 0, -.2, -1]])
    follower = PathFollower(config)
    follower.set_path(points)
    assert follower.step([0, 0, 0, .1], 0) == (0, 0)
    assert follower.step([0, 0, 0, 0], 0) == (0, .3)
    assert follower.step([0, 0, 0, 0], .3)[0] > 0
    assert follower.step([1, 0, 0, .1], .3)[0] == 0
    assert follower.index == 0
    assert follower.step([1, 0, 0, 0], .3)[0] == 0
    assert follower.index == 1
    assert follower.step([1, 0, 0, 0], .3) == (0, -.2)
    assert follower.step([1, 0, 0, 0], -.2)[0] < 0


def test_new_segment_and_reset_require_presteering_again(config):
    follower = PathFollower(config)
    points = np.array([[0, 0, 0, .2, .3, 1], [1, 0, 0, 0, .3, 1]])
    follower.set_path(points)
    assert follower.step([0, 0, 0, 0], 0) == (0, .3)
    assert follower.step([0, 0, 0, 0], .3)[0] > 0
    follower.reset()
    assert follower.step([0, 0, 0, 0], 0) == (0, .3)
    follower.set_path(np.array([[1, 0, 0, -.2, -.2, -1], [0, 0, 0, 0, -.2, -1]]))
    assert follower.step([1, 0, 0, 0], .3) == (0, -.2)


@pytest.mark.parametrize('steering,direction', [(float('nan'), 1), (.5, 1), (.2, -1)])
def test_invalid_planner_controls_cancel_old_path(config, steering, direction):
    follower = PathFollower(config)
    follower.set_path(path())
    with pytest.raises(ValueError):
        follower.set_path([[0, 0, 0, .2, steering, direction], [1, 0, 0, 0, .2, 1]])
    assert follower.step([0, 0, 0, 0], 0)[0] == 0


@pytest.mark.parametrize("sign", [-1, 1])
def test_full_lock_roundoff_accepts_replan_and_preserves_progress(sign):
    config = MPCConfig(wheelbase=0.65, max_steering=np.deg2rad(21))
    follower = PathFollower(config)
    follower.set_path(path())
    # The failing December 4 bag published 21.00000080240327 degrees.
    steering = sign * 0.3665191569233882
    points = np.array([[0, 0, 0, .2, steering, 1], [1, 0, 0, 0, steering, 1]])
    original = points.copy()
    follower.set_path(points)
    assert follower.step([0, 0, 0, 0], 0) == (0, sign * config.max_steering)
    assert follower.step([0, 0, 0, 0], sign * config.max_steering)[0] > 0
    station = follower.station
    follower.set_path(points.copy())
    assert follower.station == station and not follower._presteer
    np.testing.assert_array_equal(points, original)
    # A real limit violation must still cancel the accepted mission.
    points[:, 4] = sign * (config.max_steering + 2e-6)
    with pytest.raises(ValueError, match="reference steering exceeds"):
        follower.set_path(points)
    assert follower.step([0, 0, 0, 0], 0)[0] == 0


def test_prediction_exists_only_while_the_mpc_tracks(config):
    follower = PathFollower(config)
    assert follower.prediction is None
    follower.set_path(path())
    follower.step([0.0, 0.0, 0.0, 0.0], 0.0)
    assert follower.prediction.shape == (config.horizon + 1, 4)
    np.testing.assert_allclose(follower.prediction[0], [0.0, 0.0, 0.0, 0.0], atol=1e-9)
    follower.step([0.0, 0.0, 0.0, -0.2], 0.0)  # rolling backwards on a forward leg: safe stop
    assert follower.prediction is None
