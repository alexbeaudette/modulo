"""Equivalent fast assembly, condensed constraints and reusable QP workspace."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from thesis_controllers.backend import ThesisBackend
from thesis_controllers.core.mpc import ExperimentalKinematicMpc
from thesis_controllers.core.mpc.experimental_mpc import batched_linearized_rk4, linearized_rk4, rk4_flow
from truck_lqr.core import Limits

CONFIG = Path(__file__).resolve().parents[2] / 'src/control/thesis_controllers/config'


def robot():
    return ThesisBackend('thesis_new_mpc', Limits(dt=.1, gain_floor=.1),
                         trailer_length=2.82, directory=CONFIG)


@pytest.mark.parametrize('speed_tau', [0., .3])
@pytest.mark.parametrize('physical', [False, True])
def test_batched_stage_maps_and_validation_flow_equal_scalar_rk4(speed_tau, physical):
    if speed_tau and physical:
        with pytest.raises(ValueError, match='cannot combine'):
            batched_linearized_rk4(np.zeros((2, 5)), np.zeros((2, 2)), robot().mpc_config,
                                   speed_tau=speed_tau, physical_speed=np.zeros(2))
        return
    rng = np.random.default_rng(216)
    cfg = robot().mpc_config
    states = rng.normal(size=(17, 5 if speed_tau else 4))
    states[:, 3] *= .3
    controls = rng.normal(size=(17, 2)) * .2
    profile = rng.uniform(-.5, .5, len(states)) if physical else None
    actual = batched_linearized_rk4(states, controls, cfg, speed_tau=speed_tau,
                                   physical_speed=profile)
    expected = [linearized_rk4(x, u, cfg, speed_tau=speed_tau,
                 physical_speed=None if profile is None else profile[i])
                for i, (x, u) in enumerate(zip(states, controls))]
    for a, e in zip(actual, zip(*expected)):
        np.testing.assert_allclose(a, np.asarray(e), atol=2e-14, rtol=2e-14)
    for i, (x, u) in enumerate(zip(states, controls)):
        flow = rk4_flow(x, u, cfg, speed_tau=speed_tau,
                       physical_speed=None if profile is None else profile[i])
        np.testing.assert_allclose(flow, expected[i][0], atol=2e-14, rtol=2e-14)


@pytest.mark.parametrize('direction', [1, -1])
@pytest.mark.parametrize('terminal', [None, 'dare_steering_increment'])
def test_fast_assembly_preserves_qp_objective_dynamics_and_constraints(direction, terminal):
    cfg = robot().mpc_config
    controls = np.tile([.06, direction*.3], (cfg.N, 1))
    positions = [np.array([0., 0., .2, .15])]
    for u in controls:
        positions.append(linearized_rk4(positions[-1], u, cfg)[0])
    positions = np.asarray(positions)
    reference = dict(positions=positions, controls=controls, direction=direction,
                     speed_transition=np.ones(cfg.N, dtype=bool),
                     state_inequalities=[dict(stage=7, A=[[1., 0., 0., 0.]], b=[100.])])
    state = positions[0] + [0., .1, .03, .02]
    problems, results = [], []
    def observe(phase, data):
        if phase == 'assembled':
            problems.append(data['problem'])
    for fast in [False, True]:
        c = ExperimentalKinematicMpc(cfg, fast_assembly=fast, terminal_cost=terminal,
            maximum_articulation=1.1999138607461013, solver_rho=10.,
            solver_row_scaling=True, solver_eps_abs=1e-7, solver_eps_rel=1e-7,
            qp_observer=observe)
        results.append(c.step(state, [.06, direction*.3], reference))
    for field in ['H', 'f', 'A', 'lower', 'upper']:
        a, e = getattr(problems[1], field), getattr(problems[0], field)
        if hasattr(a, 'toarray'):
            a, e = a.toarray(), e.toarray()
        np.testing.assert_allclose(a, e, atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(results[0].debug['u_plan'], results[1].debug['u_plan'], atol=2e-6, rtol=0)


@pytest.mark.parametrize('direction', [1, -1])
@pytest.mark.parametrize('backend', ['osqp', 'quadprog'])
def test_condensing_and_workspace_updates_preserve_original_qp_constraints(direction, backend):
    if backend == 'quadprog':
        pytest.importorskip('quadprog')
    b = robot()
    cfg = replace(b.mpc_config, N=12)
    reference = dict(positions=np.c_[np.arange(13)*direction*.3*cfg.Ts, np.zeros((13, 3))],
                     controls=np.tile([0., direction*.3], (12, 1)), direction=direction,
                     speed_transition=np.ones(12, dtype=bool))
    options = dict(fast_assembly=True, maximum_articulation=1.1999138607461013,
                   solver_eps_abs=1e-7, solver_eps_rel=1e-7, solver_rho=10., solver_row_scaling=True)
    sparse = ExperimentalKinematicMpc(cfg, **options)
    condensed = ExperimentalKinematicMpc(cfg, qp_formulation='condensed',
                                      solver_reuse_workspace=backend == 'osqp', solver_backend=backend, **options)
    state = np.array([0., .02, .005, .01])
    for cycle in range(3):
        out = condensed.step(state, [0., direction*.3], reference)
        original = sparse.step(state, [0., direction*.3], reference)
        np.testing.assert_allclose(out.debug['u_plan'], original.debug['u_plan'], atol=3e-6, rtol=0)
        assert out.debug['max_constraint_residual'] <= condensed.constraint_tolerance
        assert out.debug['solver_timing']['variables'] == 24
        assert out.debug['solver_timing']['workspace_reused'] == (cycle > 0 and backend == 'osqp')
        if backend == 'quadprog':
            assert out.debug['solver_timing']['stationarity_relative_residual'] <= 1e-8
            assert out.debug['solver_timing']['complementarity_relative_residual'] <= 1e-8
        state[1] *= .8


def test_robot_preview_allows_ramps_but_retains_an_interior_motion_floor():
    from thesis_controllers.execution import stage_reference
    from truck_lqr.reference import split_path
    b = ThesisBackend('thesis_new_mpc', Limits(dt=.1, gain_floor=.1),
        trailer_length=2.82, minimum_moving_speed_mps=.1, directory=CONFIG)
    rows = np.zeros((401, 9))
    rows[:, 3] = np.linspace(0., 20., len(rows))
    rows[:, 0] = rows[:, 3] + 3.10
    rows[:, 6], rows[:, 8] = .3, 1.
    rows[-1, 6] = 0.
    segment = split_path(rows, b)[0]
    preview = stage_reference(segment, 0., b, [0., 0.], speed_limit_mps=.3)
    assert not preview['speed_transition'].any()
    assert preview['controls'][0, 1] == pytest.approx(.05)
    assert preview['controls'][1, 1] == pytest.approx(.1)
    # Pedestrian holds remain explicit supervisor stops, independent of the
    # positive floor used only for the moving optimization domain.
    from thesis_controllers.execution import ThesisFollower
    f = ThesisFollower(b)
    f.set_path(rows)
    assert f.step([3.1, 0., 0., 0., 0.], 0., speed_limit_mps=0.) == (0., 0.)


def test_recorded_reverse_offset_does_not_stall_with_robot_terminal_profile():
    from collections import deque
    from agilex_sim.model import ModelParams, TruckTrailerModel
    from thesis_controllers.execution import ThesisFollower
    rows = np.load(CONFIG.parents[3] / 'tests/fixtures/stagewise_reverse_offset_dec2.npz')['rows']
    b = ThesisBackend('thesis_new_mpc', Limits(dt=.1, max_steering_rate=np.deg2rad(20), gain_floor=.1),
        trailer_length=2.82, minimum_moving_speed_mps=.1, directory=CONFIG,
        stagewise_options=dict(fast_assembly=True, qp_formulation='condensed',
            solver_backend='quadprog', terminal_cost='dare_steering_increment'))
    f = ThesisFollower(b)
    f.set_path(rows)
    plant = TruckTrailerModel(ModelParams(trailer_wheelbase=2.82, steer_delay_s=.16))
    theta, psi1 = rows[0, 5] + .04, rows[0, 2] + .04
    desired = rows[0, 3:5] + .15*np.array([-np.sin(rows[0, 5]), np.cos(rows[0, 5])])
    truck = desired + 2.82*np.array([np.cos(theta), np.sin(theta)]) + .28*np.array([np.cos(psi1), np.sin(psi1)])
    plant.state.x, plant.state.y = truck
    plant.state.yaw, plant.state.gamma = psi1, rows[0, 2]-rows[0, 5]
    history, rng = deque([plant.state.gamma]*2, maxlen=2), np.random.default_rng(217)
    previous_delta = 0.
    for tick in range(600):
        s = plant.state
        history.append(s.gamma)
        measured = np.array([s.x, s.y, s.yaw, s.yaw-history[0], s.velocity])
        measured[2:4] += rng.normal(0., .002)
        measured[3] += rng.normal(0., .005)
        speed, delta = f.step(measured, s.steer, now_s=tick*.1)
        assert -.3-2e-6 <= speed <= 0.
        assert abs(delta) <= b.config.max_steering + 2e-6
        assert abs(delta-previous_delta) <= b.config.max_steering_rate*.1 + 2e-6
        previous_delta = delta
        plant.command(speed, delta)
        plant.advance(.1)
        assert abs(plant.state.gamma) <= b.max_articulation_rad
        if f.finished or f.status == 'endpoint_deviation':
            break
    else:
        pytest.fail('MPC stalled instead of completing the recorded reverse segment')
    assert np.linalg.norm(np.array(plant.trailer_pose()[:2])-rows[-1, 3:5]) < .06


@pytest.mark.parametrize('direction', [1, -1])
@pytest.mark.parametrize('speed', [.1, .3])
@pytest.mark.parametrize('weights', [(15., 50.), (240., 12800.)])
def test_robot_terminal_profile_has_stable_nominal_low_speed_lateral_modes(direction, speed, weights):
    b = robot()
    cfg = b.mpc_config
    v = direction*speed
    preview = dict(positions=np.c_[np.arange(cfg.N+1)*v*cfg.Ts, np.zeros((cfg.N+1, 3))],
                   controls=np.tile([0., v], (cfg.N, 1)), direction=direction,
                   speed_transition=np.zeros(cfg.N, dtype=bool))
    r, p = cfg.R_v1.copy(), cfg.P_v1.copy()
    r[0, 0], p[0, 0] = weights
    cfg = replace(cfg, V1_min_abs_mps=.1, R_v1=r, P_v1=p)
    controller = ExperimentalKinematicMpc(cfg, fast_assembly=True, qp_formulation='condensed',
        solver_backend='quadprog', terminal_cost='dare_steering_increment',
        maximum_articulation=1.1999138607461013)
    def steering(z):
        return controller.step(np.r_[0., z[:3]], [z[3], v], preview, measured_V1=v).command.delta
    epsilon = 1e-3
    gain = np.array([(steering(epsilon*e)-steering(-epsilon*e))/(2*epsilon) for e in np.eye(4)])
    _, ad, bd, _ = linearized_rk4(np.zeros(4), [0., v], cfg)
    closed_loop = np.zeros((4, 4))
    closed_loop[:3, :3] = ad[1:, 1:]
    closed_loop += np.outer(np.r_[bd[1:, 0], 1.], gain)
    # Only the nominal moving model is assessed here; actuator and sensor
    # delays are covered by the separate recorded-reference simulation.
    assert max(abs(np.linalg.eigvals(closed_loop))) < .998
