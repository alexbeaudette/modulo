"""Robot steering costs retain lateral recovery with delayed, noisy feedback."""
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import yaml

from agilex_sim.model import ModelParams, TruckTrailerModel
from thesis_controllers.backend import ThesisBackend
from thesis_controllers.execution import ThesisFollower
from truck_lqr.core import Limits

CONFIG = Path(__file__).resolve().parents[2] / 'src/control/thesis_controllers/config'


def robot_backend(max_acceleration=.5):
    p = yaml.safe_load((CONFIG / 'thesis_controllers.param.yaml').read_text())['/**/thesis_new_mpc']['ros__parameters']
    return ThesisBackend('thesis_new_mpc',
        Limits(dt=p['control_period_s'], max_acceleration=max_acceleration,
               max_steering_rate=np.deg2rad(20), gain_floor=.1),
        trailer_length=2.82, directory=CONFIG,
        minimum_moving_speed_mps=p['stagewise_minimum_moving_speed_mps'],
        steering_reference_weight=p['stagewise_steering_reference_weight'],
        steering_increment_weight=p['stagewise_steering_increment_weight'],
        stagewise_options=dict(fast_assembly=p['stagewise_fast_assembly'],
            longitudinal_weight=p['stagewise_longitudinal_weight'],
            qp_formulation=p['stagewise_qp_formulation'], solver_backend=p['stagewise_solver_backend'],
            terminal_cost=p['stagewise_terminal_cost']))


@pytest.mark.parametrize('keyword', ['steering_reference_weight', 'steering_increment_weight'])
@pytest.mark.parametrize('value', [-1., np.nan, np.inf])
def test_invalid_steering_cost_is_rejected(keyword, value):
    with pytest.raises(ValueError, match='finite and nonnegative'):
        ThesisBackend('thesis_new_mpc', directory=CONFIG, **{keyword: value})


def test_costs_survive_resets_and_preserve_speed_costs_and_frozen_profile():
    backend = robot_backend()
    for _ in range(3):
        c = backend.controller.config
        np.testing.assert_array_equal(c.R_v1, [[120., 0.], [0., 80.]])
        np.testing.assert_array_equal(c.P_v1, [[12800., 0.], [0., 50.]])
        assert c.R == 120. and c.P == 12800.
        assert c.Q_rev[2, 2] == 150.
        assert backend.controller.terminal_cost == 'dare_steering_increment'
        assert backend.controller.longitudinal_weight == 400.
        assert backend.profile['controller_config']['R_v1'][0][0] == 15.
        assert backend.profile['controller_config']['P_v1'][0][0] == 50.
        backend.reset()
    original = ThesisBackend('thesis_new_mpc', directory=CONFIG)
    assert original.controller.longitudinal_weight == 0.
    assert original.controller.config.R_v1[0, 0] == 15.
    assert original.controller.config.P_v1[0, 0] == 50.


def test_stagewise_recovers_from_speed_floor_on_december_15_bend():
    """Reconstruct the constant-steering preview near station 4.255 m in L_B_f_SWMPC_1."""
    plant = TruckTrailerModel(ModelParams(trailer_wheelbase=2.82, steer_delay_s=0.))
    plant.reset(6.06002, -1.56729, -.60952)
    s = plant.state
    s.gamma = s.yaw + .27469
    s.steer, s.velocity = -.09151, .3
    rows = []
    for _ in range(81):
        rows.append([s.x, s.y, s.yaw, *plant.trailer_pose(), .3, s.steer, 1.])
        plant.command(.3, s.steer)
        plant.advance(.1)
    rows[-1][6] = 0.
    follower = ThesisFollower(robot_backend(max_acceleration=.2))
    follower.set_path(rows)
    follower.previous = np.array([-.05826, .1])
    follower._presteer = False
    speed, _ = follower.step([6.01549, -1.71855, -.61507, -.30595, .09561], -.05826)
    assert follower.status == 'tracking'
    assert .1001 < speed <= .12 + 2e-6
    assert speed == pytest.approx(follower.last_debug['raw_speed'], abs=2e-6)


@pytest.mark.parametrize('direction', [1, -1])
def test_robot_corrects_offset_without_steering_hunting_with_delay_and_noise(direction):
    """The earlier terminal profile develops a reverse limit cycle here.

    Exercise the real follower with 25 cm initial offset, 1.2 turning gain,
    steering deadtime/lag and separately delayed pose/hitch feedback. This is
    a model regression, not a qualification of the physical robot.
    """
    backend = robot_backend()
    follower = ThesisFollower(backend)
    station = np.linspace(0., 20., 501)
    rows = np.zeros((len(station), 9))
    rows[:, 0], rows[:, 3] = direction*station + 3.10, direction*station
    rows[:, 6], rows[:, 8] = direction*.3, direction
    rows[-1, 6] = 0.
    follower.set_path(rows)
    plant = TruckTrailerModel(ModelParams(wheel_base=.65/1.2,
        trailer_wheelbase=2.82, steer_delay_s=.13))
    plant.state.x, plant.state.y = 3.10, .25
    poses = deque([[3.10, .25, 0.]]*2, maxlen=2)
    hitches = deque([0.]*3, maxlen=3)
    rng = np.random.default_rng(217)
    commands, errors = [], []
    for tick in range(400):
        s = plant.state
        poses.append([s.x, s.y, s.yaw])
        hitches.append(s.gamma)
        pose = poses[0]
        measured = np.array([*pose, pose[2]-hitches[0], s.velocity])
        measured[2:4] += rng.normal(0., .002)
        measured[3] += rng.normal(0., .005)
        speed, delta = follower.step(measured, s.steer, now_s=tick*.1)
        assert 0. <= direction*speed <= .3+2e-6
        assert abs(delta) <= backend.config.max_steering+2e-6
        assert follower.status in ('presteer', 'tracking')
        if tick > 50:
            assert follower.status == 'tracking'
        if follower.last_debug.get('shared_core'):
            core = follower.last_debug['shared_core']
            assert core['terminal_cost']['applied']
            assert core['max_constraint_residual'] <= 2e-6
        commands.append(delta)
        errors.append(plant.trailer_pose()[1])
        plant.command(speed, delta)
        plant.advance(.1)
        assert abs(plant.state.gamma) < backend.max_articulation_rad
    rate = np.diff(np.r_[0., commands])/.1
    assert np.max(abs(rate)) <= backend.config.max_steering_rate+2e-6
    # Retain both lateral recovery and a quiet settled steering response. The
    # December 4 P=3200 candidate exceeded these reverse noise-response bounds.
    assert np.rad2deg(np.sqrt(np.mean(rate**2))) < 4.
    assert np.rad2deg(np.percentile(abs(rate), 95)) < 8.
    settled_rate = np.diff(commands[200:])/.1
    assert np.rad2deg(np.sqrt(np.mean(settled_rate**2))) < 3.
    assert np.mean(abs(rate) > np.deg2rad(19.9)) < .01
    assert np.max(np.abs(commands)) < np.deg2rad(18.)
    assert np.max(abs(np.array(errors))) < .26
    assert abs(errors[-1]) < .01
