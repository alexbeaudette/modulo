"""Local controller conversion and robot reference/stop guards, without ROS."""

from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest
from thesis_controllers.backend import (
    NAMES,
    ThesisBackend,
    require_fresh_command,
)
from thesis_controllers.execution import ThesisFollower, path_reference, stage_reference
from truck_lqr.core import Limits
from truck_lqr.reference import split_path

CONFIG = Path(__file__).resolve().parents[2] / "src/control/thesis_controllers/config"


def backend(name):
    return ThesisBackend(
        name,
        Limits(max_steering_rate=float(np.deg2rad(20)), gain_floor=0.1),
        directory=CONFIG,
    )


def straight_rows(direction=1, length=4.0, steering=0.0):
    station = np.linspace(0, length, 81)
    rows = np.zeros((len(station), 9))
    rows[:, 3] = direction * station
    rows[:, 0] = rows[:, 3] + 3.03
    rows[:, 6] = direction * 0.3
    rows[-1, 6] = 0.0
    rows[:, 8] = direction
    if steering:
        kappa = np.tan(steering) / 0.65
        heading = direction * station * kappa
        gamma = np.arcsin(2.75 * kappa / np.sqrt(1 + (0.28 * kappa) ** 2)) - np.arctan(
            0.28 * kappa
        )
        rows[:, 0] = 3.03 + np.sin(heading) / kappa
        rows[:, 1] = (1 - np.cos(heading)) / kappa
        rows[:, 2], rows[:, 5], rows[:, 7] = heading, heading - gamma, steering
        rows[:, 3] = rows[:, 0] - 0.28 * np.cos(heading) - 2.75 * np.cos(rows[:, 5])
        rows[:, 4] = rows[:, 1] - 0.28 * np.sin(heading) - 2.75 * np.sin(rows[:, 5])
    return rows


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("steering", [0.0, 0.04])
def test_adapter_commands_equal_direct_local_numerical_core(
    name, direction, steering
):
    adapted = backend(name)
    direct = backend(name)
    if name != "thesis_lqr":
        direct.controller.config = replace(
            direct.controller.config, V1_max_abs_mps=0.3,
            V1_min_abs_mps=min(direct.controller.config.V1_min_abs_mps, 0.3),
        )
    rows = straight_rows(direction, steering=steering)
    segment = split_path(rows, adapted)[0]
    row = segment.sample(0.2)
    state = np.array([row[0], row[1] + 0.02, row[2] + 0.01, row[5], direction * 0.3])
    previous = np.array([steering, direction * 0.3])
    for _ in range(3):
        kwargs = {}
        if name == "thesis_baseline_mpc":
            kwargs["path"] = path_reference(segment)
        if name == "thesis_new_mpc":
            kwargs["preview"] = stage_reference(segment, 0.2, adapted, previous)
        result = adapted.evaluate(state, row, previous, speed_limit=0.3, **kwargs)
        q = direct.physical_state(state)
        if name == "thesis_lqr":
            from thesis_controllers.core.lqr import (
                ArticulatedReferenceState,
                TrailerState,
                govern_reference,
            )

            measured = TrailerState(q[0], q[1], state[2], state[3])
            ref = ArticulatedReferenceState(
                row[3], row[4], row[5], row[6], row[2] - row[5], row[7]
            )
            governed = govern_reference(measured, ref, direct.controller.config)
            out = direct.controller.command(
                measured,
                governed.reference,
                speed_magnitude_limit=min(0.3, governed.speed_ceiling_mps),
                previous_delta=previous[0],
            )
        elif name == "thesis_baseline_mpc":
            out = direct.controller.step(
                q, previous, row[6], kwargs["path"], 0, measured_V1=state[4]
            ).command
        else:
            out = direct.controller.step(
                q, previous, kwargs["preview"], measured_V1=state[4]
            ).command
        assert result.delta == pytest.approx(out.delta, abs=1e-11)
        assert result.speed == pytest.approx(out.V1, abs=1e-11)
        previous = np.array([result.delta, result.speed])


def test_stage_preview_retains_planned_pose_and_gamma_not_measured_rollout():
    b = backend("thesis_new_mpc")
    segment = split_path(straight_rows(-1), b)[0]
    preview = stage_reference(segment, 0.5, b, [0.0, -0.3])
    assert preview["positions"].shape == (41, 4)
    assert preview["controls"].shape == (40, 2)
    assert preview["positions"][0, 0] == pytest.approx(-0.5)
    assert np.all(preview["controls"][:, 1] <= 0)
    assert preview["direction"] == -1
    assert b.mpc_config.geom.L1c == -0.28
    assert b.mpc_config.enable_adaptive_V1_reference is False
    assert b.mpc_config.Q_fwd[0, 0] == 400.0
    assert b.controller.residual_model is None
    assert b.controller.speed_tau == 0.0


def test_baseline_preserves_controller_generated_articulation_and_tuning():
    b = backend("thesis_baseline_mpc")
    assert b.mpc_config.gamma_reference_source == "controller_generated"
    assert b.mpc_config.enable_adaptive_V1_reference is True
    assert b.mpc_config.Q_fwd[0, 0] == 200.0
    assert b.mpc_config.geom.L1 == 0.65
    assert b.mpc_config.geom.L1c == -0.28
    assert b.mpc_config.geom.L2 == 2.75
    assert b.mpc_config.V1_max_abs_mps == 0.5
    assert b.mpc_config.umax == pytest.approx(np.deg2rad(21))


@pytest.mark.parametrize("direction", [-1, 1])
def test_planned_baseline_matches_both_references_after_reset(direction):
    b = ThesisBackend(
        "thesis_baseline_mpc", Limits(dt=.05, max_steering_rate=np.deg2rad(20)),
        baseline_use_planned_references=True, directory=CONFIG,
    )
    steering = -.09
    rows = straight_rows(direction, length=6., steering=steering)
    segment = split_path(rows, b)[0]
    path = path_reference(segment)
    row = segment.sample(1.)
    state = np.array([row[0], row[1], row[2], row[5], row[6]])
    previous = np.array([0., row[6]])
    for _ in range(2):
        b.reset()
        result = b.evaluate(state, row, previous, path=path, speed_limit=.3)
        debug = result.debug
        assert debug["ref"].gamma_reference_source_used == "rolling_plan"
        np.testing.assert_allclose(debug["ref"].gamma_ref_horizon, row[2] - row[5])
        assert debug["gamma_source_isolation"]["non_gamma_references_identical"]
        assert debug["steering_reference_source"] == "rolling_plan"
        assert debug["delta_ref_target"] == pytest.approx(steering)
        ramp = np.maximum(steering, -np.arange(1, 41) * np.deg2rad(1))
        np.testing.assert_allclose(debug["U_ref"][0], ramp)
        assert abs(result.delta) <= np.deg2rad(1) + 2e-6
        assert 0 < direction * result.speed <= .3 + 2e-6
    with pytest.raises(ValueError, match="path articulation"):
        b.evaluate(state, row, previous, path=replace(path, gamma=None))


@pytest.mark.parametrize("name", NAMES)
def test_stationary_robot_cannot_advance_reference(name):
    b = backend(name)
    follower = ThesisFollower(b)
    follower.set_path(straight_rows())
    state = np.array([3.03, 0.0, 0.0, 0.0, 0.0])
    for _ in range(3):
        follower.step(state, 0.0)
    assert follower.station == 0.0
    assert follower.reference_station == 0.0


def test_measured_stop_dwell_required_before_gear_changes():
    b = backend("thesis_lqr")
    first = straight_rows(1, 1.0)
    second = first[-2::-1].copy()
    second[:, 6], second[:, 8] = -0.3, -1.0
    second[-1, 6] = 0.0
    follower = ThesisFollower(b)
    follower.set_path(np.vstack([first, second]))
    follower.previous = np.array([0.12, 0.05])
    at_cusp = np.array([4.03, 0.0, 0.0, 0.0, 0.05])
    assert follower.step(at_cusp, 0.0, now_s=0.0)[0] == 0.0
    assert follower.index == 0
    at_cusp[-1] = 0.0
    follower.step(at_cusp, 0.0, now_s=0.1)
    follower.step(at_cusp, 0.0, now_s=0.9)
    assert follower.index == 0
    follower.step(at_cusp, 0.0, now_s=1.2)
    assert follower.index == 1
    assert follower.previous[0] == pytest.approx(0.12)
    _, steer = follower.step(at_cusp, 0.0, now_s=1.25)
    assert abs(steer - 0.12) <= np.deg2rad(20) * 0.05 + 1e-12


@pytest.mark.parametrize("name", NAMES)
def test_provenance_records_repository_local_numerical_sources(name):
    from hashlib import sha256

    source = backend(name).provenance()["source"]
    root = Path(source["module_root"])
    assert root.is_relative_to(CONFIG.parent / "thesis_controllers" / "core")
    assert source["source_sha256"]
    for filename, expected in source["source_sha256"].items():
        assert sha256((root/filename).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("angle", [-74.5, 74.5])
def test_baseline_tracks_forward_from_high_articulation(angle):
    b = ThesisBackend("thesis_baseline_mpc", baseline_use_planned_references=True, directory=CONFIG)
    follower = ThesisFollower(b)
    # Straight truck motion unwinds a bent trailer.
    x = np.linspace(0, 10, 201)
    gamma = 2 * np.arctan(np.tan(np.deg2rad(angle) / 2) * np.exp(-x / b.trailer_length))
    rows = np.zeros((len(x), 9))
    rows[:, 0] = x
    rows[:, 3] = x - b.hitch_offset - b.trailer_length * np.cos(gamma)
    rows[:, 4] = b.trailer_length * np.sin(gamma)
    rows[:, 5] = -gamma
    rows[:-1, 6] = 0.3
    rows[:, 8] = 1
    follower.set_path(rows)
    speed, _ = follower.step([0., 0., 0., -gamma[0], 0.], 0.)
    assert speed > 0


def test_articulation_guard_and_explicit_zero_speed_cusp():
    b = backend("thesis_lqr")
    follower = ThesisFollower(b)
    follower.set_path(straight_rows())
    with pytest.raises(ValueError, match="articulation"):
        follower.step([3.03, 0.0, np.deg2rad(81), 0.0, 0.0], 0.0)
    rows = straight_rows()
    rows[40:, 6], rows[40:, 8] = -0.3, -1.0
    with pytest.raises(ValueError, match="explicit zero-speed cusp"):
        follower.set_path(rows)


@pytest.mark.parametrize(
    "elapsed,now,stamps",
    [
        (0.31, 1.0, [0.99, 0.99, 0.99]),
        (0.01, 1.0, [0.6, 0.99, 0.99]),
        (0.01, 1.0, [1.1, 0.99, 0.99]),
    ],
)
def test_late_or_stale_command_is_discarded(elapsed, now, stamps):
    with pytest.raises(TimeoutError, match="command discarded"):
        require_fresh_command(elapsed, now, stamps, 0.3)


def test_fresh_command_passes_age_guard():
    require_fresh_command(0.02, 1.0, [0.98, 0.97, 0.99], 0.3)


def test_lqr_virtual_reference_end_does_not_strand_vehicle_short_of_stop_gate():
    follower = ThesisFollower(backend("thesis_lqr"))
    follower.set_path(straight_rows(length=1.0))
    follower.reference_station = 1.0
    speed, _ = follower.step([3.83, 0.0, 0.0, 0.0, 0.0], 0.0)
    assert follower.station == pytest.approx(0.8)
    assert speed > 0.0
    assert follower.status == "tracking"


@pytest.mark.parametrize("direction", [-1, 1])
def test_stagewise_robot_period_recovers_lateral_offset_with_actuator_lag(direction):
    """Offset recovery is checked with the real follower and simulated plant."""
    import yaml
    from agilex_sim.model import ModelParams, TruckTrailerModel

    settings = yaml.safe_load((CONFIG / "thesis_controllers.param.yaml").read_text())
    dt = settings["/**/thesis_new_mpc"]["ros__parameters"]["control_period_s"]
    b = ThesisBackend("thesis_new_mpc", Limits(dt=dt, max_steering_rate=float(np.deg2rad(20))),
                     directory=CONFIG)
    follower = ThesisFollower(b)
    follower.set_path(straight_rows(direction, length=15.))
    plant = TruckTrailerModel(ModelParams())
    plant.state.x, plant.state.y = 3.03, .25
    errors = []
    for step in range(round(18 / dt)):
        s = plant.state
        state = np.array([s.x, s.y, s.yaw, s.trailer_yaw, s.velocity])
        errors.append(abs(b.tracking_point(state)[1]))
        speed, steering = follower.step(state, s.steer, now_s=step*dt, speed_limit_mps=.3)
        assert 0 <= direction*speed <= .3
        assert abs(steering) <= b.config.max_steering
        plant.command(speed, steering)
        plant.advance(dt)
    assert max(errors) < .27
    assert errors[-1] < .08
    assert abs(plant.state.gamma) < b.max_articulation_rad
