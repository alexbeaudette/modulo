"""Current stagewise feasibility and bounded retries in the standalone core.

The near-limit candidate is retained from the simulation feasibility regression.
Robot geometry is exercised separately; no simulation controller import is used.
"""

from dataclasses import replace

import numpy as np
import pytest

from thesis_controllers.core.mpc import ExperimentalKinematicMpc, FourStateMpcConfig, Geometry
from thesis_controllers.core.mpc import experimental_mpc as module
from thesis_controllers.core.mpc.models import continuous_dynamics
from thesis_controllers.core.mpc.qp_solver import QpSolution


LIMIT = np.deg2rad(68.75)
ITERATION_LIMIT = "OSQP failed: maximum iterations reached"


def straight(config, speed):
    positions = np.zeros((config.N + 1, 4))
    positions[:, 0] = np.arange(config.N + 1) * config.Ts * speed
    return dict(positions=positions, controls=np.tile([0., speed], (config.N, 1)),
                direction=int(np.sign(speed)), speed_transition=np.ones(config.N, dtype=bool))


def euler(config):
    return lambda state, control, dt: state + dt * continuous_dynamics(state, *control, config)


def near_limit_case():
    config = replace(FourStateMpcConfig(), geom=Geometry(2.95, .127, 13.868), N=40, Ts=.05,
                     Q_fwd=np.diag([400., 50., 90.]), Q_rev=np.diag([200., 50., 150.]),
                     R_v1=np.diag([15., 80.]), P_v1=np.diag([50., 50.]),
                     V1_max_abs_mps=5., V1_rate_max_mps2=.5,
                     max_steer_rate_radps=np.deg2rad(20.), osqp_polish=True)
    state = np.array([41.9325136027639, 29.500826453572955,
                      1.82383838382081, -1.1998187208555224])
    previous = np.array([-.21638917547833503, .7945073152764203])
    unsafe = np.array([-.2032379182763876, .7856959718946924])
    controls = np.tile(unsafe, (config.N, 1))
    controls[:, 0] = np.minimum(0., unsafe[0] + np.arange(config.N)
                                * config.Ts * config.max_steer_rate_radps)
    positions = [state - [.2, -.3, 0., 0.]]
    for command in controls:
        positions.append(module.linearized_rk4(positions[-1], command, config)[0])
    reference = dict(positions=np.asarray(positions), controls=controls, direction=1,
                     speed_transition=np.ones(config.N, dtype=bool))
    return config, state, previous, unsafe, reference


def exact_reference_candidate(problem, config):
    count = (config.N + 1) * 4
    errors = np.linalg.solve(problem.A[:count, :count].toarray(), problem.lower[:count])
    vector = np.r_[errors, np.zeros(config.N * 2)]
    return QpSolution(vector, "solved", float(.5 * vector @ problem.H @ vector
                                            + problem.f @ vector), 1)


@pytest.mark.parametrize("terminal", [None, "dare_steering_increment"])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("backend", ["osqp", "quadprog"])
def test_strict_correction_preserves_objective_and_inputs(monkeypatch, terminal, fast, backend):
    if backend == "quadprog":
        pytest.importorskip("quadprog")
    config, state, previous, unsafe, reference = near_limit_case()
    assert euler(config)(state, unsafe, config.Ts)[3] < -LIMIT
    events, problems = [], []
    controller = ExperimentalKinematicMpc(
        config, maximum_articulation=LIMIT, applied_first_step=euler(config),
        terminal_cost=terminal, solver_eps_abs=1e-7, solver_eps_rel=1e-7,
        solver_rho=10., solver_row_scaling=True,
        fast_assembly=fast, solver_backend=backend,
        qp_formulation="condensed" if backend == "quadprog" else "sparse",
        qp_observer=lambda event, data: events.append((event, data)))
    original_solve = controller.solver.solve

    def inject_first(problem):
        problems.append(problem)
        if len(problems) == 1:
            return exact_reference_candidate(problem, config)
        return original_solve(problem)

    monkeypatch.setattr(controller.solver, "solve", inject_first)
    before_state, before_reference = state.copy(), reference["positions"].copy()
    result = controller.step(state, previous, reference)
    assert 1 <= result.debug["feasibility_corrections"] <= 3
    assert not result.debug["feasibility_candidates"][0]["accepted"]
    assert result.debug["feasibility_candidates"][-1]["accepted"]
    assert np.max(np.abs(result.debug["nonlinear_rollout"][:, 3])) <= LIMIT
    assert abs(result.debug["applied_first_step"][3]) <= LIMIT
    controls = result.debug["u_plan"].T
    np.testing.assert_array_equal([result.command.delta, result.command.V1], controls[0])
    assert controls[0, 0] > unsafe[0]
    differences = np.diff(np.vstack([previous, controls]), axis=0)
    assert np.max(np.abs(differences[:, 0])) <= config.Ts * config.max_steer_rate_radps + 2e-6
    assert np.max(np.abs(differences[:, 1])) <= config.Ts * config.V1_rate_max_mps2 + 2e-6
    for problem in problems[1:]:
        np.testing.assert_array_equal(problem.H.toarray(), problems[0].H.toarray())
        np.testing.assert_array_equal(problem.f, problems[0].f)
    correction = next(data for event, data in events if event == "correction")
    np.testing.assert_array_equal(correction["reference_positions"], before_reference)
    np.testing.assert_array_equal(correction["reference_controls"], reference["controls"])
    count = (config.N + 1) * 4
    np.testing.assert_allclose(problems[1].lower[4:count], problems[0].lower[4:count], atol=3e-14)
    np.testing.assert_array_equal(state, before_state)
    np.testing.assert_array_equal(reference["positions"], before_reference)


@pytest.mark.parametrize("direction", [-1, 1])
def test_safe_robot_geometry_needs_no_correction(direction):
    config = replace(FourStateMpcConfig(), geom=Geometry(.65, -.28, 2.75), N=5,
                     umin=-np.deg2rad(25), umax=np.deg2rad(25), V1_max_abs_mps=.5)
    previous = np.array([0., direction * .3])
    reference = straight(config, previous[1])
    base = ExperimentalKinematicMpc(config, maximum_articulation=LIMIT).step(
        np.zeros(4), previous, reference)
    certified = ExperimentalKinematicMpc(
        config, maximum_articulation=LIMIT, applied_first_step=euler(config)).step(
            np.zeros(4), previous, reference)
    np.testing.assert_array_equal(base.debug["u_plan"], certified.debug["u_plan"])
    assert base.debug["feasibility_corrections"] == certified.debug["feasibility_corrections"] == 0
    assert abs(certified.command.delta) <= np.deg2rad(25)
    assert certified.command.V1 * direction > 0


def test_nonconvergent_physical_map_rejects_after_three_corrections():
    config = replace(FourStateMpcConfig(), N=4)
    events = []

    def impossible(state, command, dt):
        value = state.copy()
        value[3] = LIMIT + .001 * np.exp(1000 * command[0])
        return value

    controller = ExperimentalKinematicMpc(
        config, maximum_articulation=LIMIT, applied_first_step=impossible,
        solver_rho=10., solver_row_scaling=True,
        qp_observer=lambda event, data: events.append((event, data)))
    with pytest.raises(RuntimeError, match="bounded feasibility correction exhausted"):
        controller.step(np.zeros(4), [0., .5], straight(config, .5))
    assert [data["correction_index"] for event, data in events if event == "candidate"] == [0, 1, 2, 3]
    assert not any(event == "solved" for event, _ in events)
    assert not controller._warm_history_ready


@pytest.mark.parametrize("warm", [False, True])
def test_conditioned_retry_is_bounded_and_keeps_identical_qp(monkeypatch, warm):
    config = replace(FourStateMpcConfig(), geom=Geometry(.65, -.28, 2.75), N=5,
                     osqp_polish=True)
    reference, events, calls = straight(config, .3), [], []
    controller = ExperimentalKinematicMpc(config, maximum_articulation=LIMIT,
                                          solver_rho=10., solver_row_scaling=True)
    if warm:
        controller.step(np.zeros(4), [0., .3], reference)
    controller.qp_observer = lambda event, data: events.append((event, data))
    original_solve = module.QpSolver.solve

    def fail_until_final_penalty(solver, problem):
        calls.append((solver, problem))
        if solver.rho != 1000.:
            raise RuntimeError(ITERATION_LIMIT)
        return original_solve(solver, problem)

    monkeypatch.setattr(module.QpSolver, "solve", fail_until_final_penalty)
    output = controller.step(np.zeros(4), [0., .3], reference)
    expected = [10., 10., 100., 1000.] if warm else [10., 100., 1000.]
    assert [solver.rho for solver, _ in calls] == expected
    assert all(problem is calls[0][1] for _, problem in calls)
    assert all(solver.max_iter == config.osqp_max_iter for solver, _ in calls)
    assert all(solver.eps_abs == controller.solver_config.osqp_eps_abs for solver, _ in calls)
    assert output.debug["solver_attempts"] == len(calls)
    assert output.debug["maximum_conditioned_retry_attempts"] == 2
    assert output.debug["feasibility_corrections"] == 0

    calls.clear()

    def always_fail(solver, problem):
        calls.append((solver, problem))
        raise RuntimeError(ITERATION_LIMIT)

    monkeypatch.setattr(module.QpSolver, "solve", always_fail)
    events.clear()
    with pytest.raises(RuntimeError, match="maximum iterations"):
        controller.step(np.zeros(4), [0., .3], reference)
    assert [solver.rho for solver, _ in calls] == [10., 100., 1000.]
    assert not any(event == "solved" for event, _ in events)
    assert not controller._warm_history_ready


def test_conditioned_solver_cannot_accept_tiny_unsafe_articulation(monkeypatch):
    config = replace(FourStateMpcConfig(), N=8, osqp_polish=True)
    reference, events, calls = straight(config, .7), [], []
    controller = ExperimentalKinematicMpc(config, maximum_articulation=.01,
                                          solver_rho=10., solver_row_scaling=True)
    controller.step(np.zeros(4), [0., .7], reference)
    controller.qp_observer = lambda event, data: events.append((event, data))

    def unsafe_after_retries(solver, problem):
        calls.append(solver)
        if len(calls) <= 2:
            raise RuntimeError(ITERATION_LIMIT)
        return exact_reference_candidate(problem, config)

    monkeypatch.setattr(module.QpSolver, "solve", unsafe_after_retries)
    state = np.array([0., 0., 0., .01 + 1e-9])
    before = state.copy()
    with pytest.raises(RuntimeError, match="articulation bound"):
        controller.step(state, [0., .7], reference)
    assert [solver.rho for solver in calls] == [10., 10., 100.]
    candidate = next(data for event, data in events if event == "candidate")
    assert candidate["max_constraint_residual"] < controller.constraint_tolerance
    assert not candidate["accepted"]
    assert not any(event == "solved" for event, _ in events)
    np.testing.assert_array_equal(state, before)
