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
