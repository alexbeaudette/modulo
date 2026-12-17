"""Normal speed ramps are separate from emergency holds and gear changes."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from agilex_safety.speed_profile import approach_speed
from thesis_controllers.backend import ThesisBackend
from thesis_controllers.execution import ThesisFollower
from truck_lqr.core import Limits, TruckLQR
from truck_lqr.execution import PathFollower
from truck_trailer_lqr.core import TrailerLQR
from truck_trailer_mpc.core import load_controller_config


CONTROL = Path(__file__).resolve().parents[2] / 'src/control'


def parameters(package):
    path = CONTROL / package / 'config' / (package + '.param.yaml')
    return yaml.safe_load(path.read_text())['/**']['ros__parameters']


def test_deployed_ramp_rates():
    for package in ('thesis_controllers', 'truck_lqr', 'truck_trailer_lqr', 'truck_mpc'):
        assert parameters(package)['max_acceleration_mps2'] == pytest.approx(.2)
    assert parameters('truck_mpc')['min_acceleration_mps2'] == pytest.approx(-.2)
    assert load_controller_config().max_V1_rate_mps2 == pytest.approx(.2)


@pytest.mark.parametrize('period', [.05, .1])
def test_braking_envelope_allows_for_response_and_one_cycle(period):
    distance = .05 + .30 * (.1 + period) + .30**2 / (2 * .2)
    assert approach_speed(distance, .05, .2, period) == pytest.approx(.30)
    speeds = [approach_speed(d, .05, .2, period) for d in np.linspace(distance, .05, 40)]
    assert np.all(np.diff(speeds) <= 0.)
    assert speeds[-1] == pytest.approx(.04)


@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('name', ['truck_lqr', 'truck_trailer_lqr', 'thesis_lqr',
                                  'thesis_baseline_mpc', 'thesis_new_mpc'])
def test_drive_ramps_then_holds_immediately(name, direction):
    period = .1 if name == 'thesis_new_mpc' else .05
    limits = Limits(dt=period, max_acceleration=.2, max_speed=.3, gain_floor=.1)
    if name.startswith('thesis'):
        follower = ThesisFollower(ThesisBackend(name, limits, trailer_length=2.82))
    else:
        backend = TruckLQR(limits) if name == 'truck_lqr' else TrailerLQR(limits, trailer_length=2.82)
        follower = PathFollower(backend)
    rows = np.zeros((41, 9))
    rows[:, 0] = direction * np.linspace(0., 2., len(rows))
    rows[:, 3] = rows[:, 0] - 3.10
    rows[:, 6], rows[:, 8] = direction * .30, direction
    rows[-1, 6] = 0.
    follower.set_path(rows)
    state = np.zeros(5)
    for i in range(4):
        speed, _ = follower.step(state, 0.)
        assert 0. < direction*speed <= (i+1)*.2*period + 2e-6
        state[4] = speed
        state[0] += speed * period
    assert follower.step(state, 0., stop_requested=True)[0] == 0.
    state[4] = 0.
    assert abs(follower.step(state, 0.)[0]) <= .2*period + 2e-6


def test_slow_approach_can_close_small_offset_without_restarting_a_stop():
    f = ThesisFollower(ThesisBackend('thesis_lqr', Limits(max_acceleration=.2, gain_floor=.1), trailer_length=2.82))
    rows = np.zeros((21, 9))
    rows[:, 3] = np.linspace(0., 1., len(rows))
    rows[:, 0] = rows[:, 3] + 3.10
    rows[:, 6], rows[:, 8] = .30, 1.
    rows[-1, 6] = 0.
    f.set_path(rows)
    f.status = 'tracking'
    f._presteer = False
    f.previous = np.array([0., .04])
    state = [4.051, .023, 0., 0., .04]
    assert 0. < f.step(state, 0.)[0] <= .04
    state[0] = 4.06
    assert f.step(state, 0.)[0] == 0.
    state[0] = 4.051
    assert f.step(state, 0.)[0] == 0.
