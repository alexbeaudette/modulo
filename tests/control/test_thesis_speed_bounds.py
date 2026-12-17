"""December 2 regression: MPC must optimize the speed the follower publishes."""
from pathlib import Path
import json

import numpy as np
import pytest

from thesis_controllers.backend import ThesisBackend
from thesis_controllers.execution import ThesisFollower, path_reference, stage_reference
from truck_lqr.core import Limits
from truck_lqr.reference import split_path

CONFIG = Path(__file__).resolve().parents[2] / 'src/control/thesis_controllers/config'


def backend(name='thesis_new_mpc'):
    return ThesisBackend(
        name, Limits(dt=.1, max_steering_rate=np.deg2rad(20), gain_floor=.1),
        trailer_length=2.82, directory=CONFIG,
    )


def straight(direction=1, speed=.3):
    rows = np.zeros((401, 9))
    rows[:, 3] = direction * np.linspace(0., 20., len(rows))
    rows[:, 0] = rows[:, 3] + 3.10
    rows[:, 6], rows[:, 8] = direction * speed, direction
    rows[-1, 6] = 0.
    return rows


@pytest.mark.parametrize('name', ['thesis_new_mpc', 'thesis_baseline_mpc'])
@pytest.mark.parametrize('direction', [1, -1])
def test_mpc_prediction_respects_follower_speed_ceiling(name, direction):
    b = backend(name)
    segment = split_path(straight(direction), b)[0]
    row = segment.sample(1.)
    state = np.array([row[0], row[1] + .15, .04, -.02, direction * .3])
    previous = np.array([0., direction * .3])
    kwargs = {'path': path_reference(segment)} if name == 'thesis_baseline_mpc' else {
        'preview': stage_reference(segment, 1., b, previous, speed_limit_mps=.3),
    }
    result = b.evaluate(state, row, previous, speed_limit=.3, **kwargs)
    assert 0 <= direction * result.speed <= .3 + 2e-6
    assert np.max(np.abs(result.debug['u_plan'][1])) <= .3 + 2e-6
    # A temporary per-path ceiling must not replace the chassis configuration.
    assert b.controller.config.V1_max_abs_mps == .5


def test_reduced_path_speed_keeps_feasible_deceleration_and_prediction():
    b = backend()
    follower = ThesisFollower(b)
    follower.set_path(straight(speed=.1))
    follower.previous = np.array([0., .3])
    follower._presteer = False
    speed, _ = follower.step([3.6, 0., 0., 0., .3], 0., now_s=1.)
    core_speed = follower.last_debug['raw_speed']
    assert speed == pytest.approx(.25, abs=2e-6)
    assert core_speed == pytest.approx(speed, abs=2e-6)
    assert np.max(np.abs(follower.last_debug['preview']['controls'][:, 1])) <= .25 + 1e-9


def test_recorded_stagewise_solve_cannot_predict_speed_clipped_by_follower():
    recorded = json.loads((CONFIG.parents[3] / 'tests/fixtures/stagewise_speed_clip_dec2.json').read_text())
    b = backend()
    preview = recorded['preview']
    preview['positions'] = np.array(preview['positions'])
    preview['controls'] = np.array(preview['controls'])
    # The old adapter optimized about 0.35 m/s on this curve, then published
    # only 0.30 m/s. The retained prediction must obey that same ceiling.
    assert abs(recorded['recorded_raw_speed']) > .34
    ceiling = recorded['published_path_speed_ceiling']
    result = b.evaluate(
        np.array(recorded['measured_state']), np.array(recorded['reference_row']),
        np.array(recorded['previous_command']), preview=preview, speed_limit=ceiling,
    )
    assert abs(result.speed) <= ceiling + 2e-6
    assert np.max(np.abs(result.debug['u_plan'][1])) <= ceiling + 2e-6


CONTROLLERS = ['thesis_lqr', 'thesis_baseline_mpc', 'thesis_new_mpc']


def tracking_follower(name, direction, cap=.3):
    dt = .1 if name == 'thesis_new_mpc' else .05
    b = ThesisBackend(name, Limits(dt=dt, max_speed=cap, max_steering_rate=np.deg2rad(20),
                                   gain_floor=min(cap, .1)), trailer_length=2.82, directory=CONFIG)
    follower = ThesisFollower(b)
    follower.set_path(straight(direction, cap))
    follower.previous = np.array([0., direction * cap])
    follower._presteer = False
    follower.station = follower.reference_station = 4.5
    follower.previous_point = np.array([direction * 4.5, 0.])
    return follower


@pytest.mark.parametrize('name', CONTROLLERS)
@pytest.mark.parametrize('direction', [1, -1])
def test_dec15_speed_excursions_keep_tracking_and_obey_cap(name, direction):
    f = tracking_follower(name, direction)
    # L_L_F_LQR_1, first overshoot plus the smaller subsequent spikes.
    samples = [.322916, .331936, .304876, .298, .295, .299, .301268, .299, .298]
    dt = f.config.dt
    for i, v in enumerate(samples[::2] if dt == .1 else samples):
        x = 3.10 + direction * (4.5 + .3 * dt * (i+1))
        previous = abs(f.previous[1])
        speed, _ = f.step([x, 0., 0., 0., direction*v], 0., now_s=i*dt)
        assert f.status == 'tracking'
        assert f.station >= 4.5 and f.reference_station >= 4.5
        assert f.last_debug['measured_state'][4] == direction*v
        assert 0. < direction*speed <= .30
        if v > .3:
            assert abs(speed) <= previous + 1e-8
            assert abs(speed) <= max(.30 - (v-.30), previous - .5*dt) + 1e-6
            if name != 'thesis_lqr':
                predicted = f.last_debug['shared_core']['u_plan'][1]
                assert np.max(np.abs(predicted)) <= max(.30 - (v-.30), previous - .5*dt) + 2e-6


@pytest.mark.parametrize('name', CONTROLLERS)
@pytest.mark.parametrize('direction', [1, -1])
def test_sustained_overspeed_stops_and_resumes_at_current_station(name, direction):
    f = tracking_follower(name, direction)
    def step(t, v):
        x = 3.1 + direction * (4.5 + min(.1, .31*t))
        return f.step([x, 0., 0., 0., direction*v], 0., now_s=t)[0]
    measured = .321
    assert direction*step(0., measured) > 0
    assert direction*step(.1, measured) > 0
    assert step(.2, measured) == 0
    assert f.status == 'overspeed_stop' and f.previous[1] == 0.
    assert step(.3, .15) == 0
    assert f.status == 'overspeed_stop'
    speed = step(.6, 0.)
    assert f.status == 'tracking'
    assert f.last_debug['reference_station_m'] == pytest.approx(4.6)
    assert 0 < direction*speed <= f.config.max_acceleration*f.config.dt + 1e-8


@pytest.mark.parametrize('name', CONTROLLERS)
@pytest.mark.parametrize('direction', [1, -1])
def test_corrects_small_overspeed_and_restarts_timer(name, direction):
    f = tracking_follower(name, direction)
    # Second stop in L_B_f_r_SWMPC_2, followed by a sustained overshoot
    # interrupted at the tolerance boundary, then a fresh 200 ms excursion.
    samples = [.308484, .333740, .301268, .325, .325, .320, .325, .325, .325]
    for i, measured in enumerate(samples):
        x = 3.10 + direction * (4.5 + .03*i)
        previous = abs(f.previous[1])
        speed, _ = f.step([x, 0., 0., 0., direction*measured], 0., now_s=i*.1)
        if i == len(samples)-1:
            assert speed == 0 and f.status == 'overspeed_stop'
        else:
            assert f.status == 'tracking'
            target = max(.6-measured, previous - f.config.max_acceleration*f.config.dt)
            assert 0 < direction*speed <= min(previous, target) + 1e-6
        if measured <= .320:
            assert f.last_debug['overspeed_elapsed_s'] == 0.


@pytest.mark.parametrize('name', CONTROLLERS)
@pytest.mark.parametrize('direction', [1, -1])
def test_sustained_small_overshoot_keeps_tracking_at_030(name, direction):
    f = tracking_follower(name, direction, cap=.3)
    # Keep feedback above the command cap for longer than the 200 ms timeout.
    for i, measured in enumerate([.301268, .308484, .310, .320, .320, .320, .320, .320]):
        x = 3.1 + direction * (4.5 + .3 * i * f.config.dt)
        previous = abs(f.previous[1])
        speed, _ = f.step([x, 0., 0., 0., direction*measured], 0., now_s=i*f.config.dt)
        assert f.status == 'tracking'
        assert f.last_debug['overspeed_elapsed_s'] == 0.
        assert f.last_debug['measured_state'][4] == direction*measured
        assert 0 < direction*speed <= min(previous, .6-measured) + 1e-6
        if name != 'thesis_lqr':
            assert np.max(np.abs(f.last_debug['shared_core']['u_plan'][1])) <= .3 + 2e-6


@pytest.mark.parametrize('name', CONTROLLERS)
@pytest.mark.parametrize('cap, measured', [(.3, .341), (.1, .116), (.49, .501), (.5, .501)])
def test_tolerance_never_delays_immediate_stop(name, cap, measured):
    f = tracking_follower(name, 1, cap)
    assert f.step([7.6, 0., 0., 0., measured], 0., now_s=0.)[0] == 0.
    assert f.status == 'overspeed_stop'
    assert f.step([7.6, 0., 0., 0., cap], 0., now_s=.1)[0] == 0.
    assert f.status == 'overspeed_stop'


@pytest.mark.parametrize('cap, speed', [(.30, .341), (.49, .501), (.5, .501), (.1, .116)])
def test_large_speed_error_stops_immediately_even_across_replan(cap, speed):
    f = tracking_follower('thesis_lqr', 1, cap)
    assert f.step([7.6, 0., 0., 0., speed], 0., now_s=0.)[0] == 0.
    assert f.status == 'overspeed_stop'
    f.set_path(straight(1, cap/2))
    assert f.step([7.6, 0., 0., 0., cap*.8], 0., now_s=.05)[0] == 0.
    assert f.status == 'overspeed_stop'


def test_brief_feedback_at_threshold_respects_deceleration_and_keeps_progress():
    f = tracking_follower('thesis_lqr', 1)
    speed, _ = f.step([7.6, 0., 0., 0., .34], 0., now_s=0.)
    assert f.status == 'tracking'
    assert f.last_debug['overspeed_ceiling_mps'] == pytest.approx(.26)
    assert speed == pytest.approx(.30 - f.config.max_acceleration * f.config.dt)
    assert f.reference_station == pytest.approx(4.5)


def test_overspeed_does_not_override_pedestrian_or_steering_guards():
    f = tracking_follower('thesis_lqr', 1)
    state = [7.6, 0., 0., 0., .31]
    assert f.step(state, 0., speed_limit_mps=.12)[0] <= .12
    assert f.step(state, 0., stop_requested=True)[0] == 0.
    with pytest.raises(ValueError, match='steering'):
        f.step(state, .6)
