"""Regression cases from trailer recordings: lag, presteer stalls and failures."""

from pathlib import Path

import numpy as np
import pytest

from thesis_controllers.backend import ControlResult, ThesisBackend, require_fresh_command
from thesis_controllers.execution import ThesisFollower
from truck_lqr.core import Limits


CONFIG = Path(__file__).resolve().parents[2] / "src/control/thesis_controllers/config"


def straight_rows(length=4.0):
    rows = np.zeros((81, 9))
    rows[:, 3] = np.linspace(0.0, length, len(rows))
    rows[:, 0] = rows[:, 3] + 3.03
    rows[:, 6], rows[:, 8] = 0.3, 1.0
    rows[-1, 6] = 0.0
    return rows


@pytest.fixture
def follower():
    # Explicit historical limit reproduces the December 1 unreachable-target
    # failure; deployed robot profiles now use the measured 21-degree cap.
    b = ThesisBackend("thesis_new_mpc", Limits(dt=0.1, max_steering=np.deg2rad(25)), directory=CONFIG)
    f = ThesisFollower(b)
    f.set_path(straight_rows())
    return f


def fixed_command(monkeypatch, follower, steering=0.0, speed=0.3):
    calls = []

    def evaluate(state, row, previous, **kwargs):
        calls.append(previous.copy())
        return ControlResult(steering, speed, steering, speed, {"solver_status": "solved"})

    monkeypatch.setattr(follower.backend, "evaluate", evaluate)
    return calls


def test_speed_cap_keeps_published_history_despite_actuator_lag(follower, monkeypatch):
    calls = fixed_command(monkeypatch, follower, steering=0.4)
    follower._presteer = False
    follower.previous = np.array([0.2, 0.1])
    speed, steer = follower.step([3.03, 0.0, 0.0, 0.0, 0.0], -0.2,
                                 now_s=0.0, speed_limit_mps=0.3)
    np.testing.assert_allclose(calls[0], [0.2, 0.1])
    assert speed == pytest.approx(0.15)
    assert steer == pytest.approx(0.2 + np.deg2rad(20) * 0.1)


def test_hold_records_zero_command_and_resume_does_not_follow_coasting_speed(follower, monkeypatch):
    calls = fixed_command(monkeypatch, follower, steering=0.1)
    follower._presteer = False
    follower.previous = np.array([0.2, 0.3])
    state = [3.03, 0.0, 0.0, 0.0, 0.2]
    assert follower.step(state, 0.1, now_s=0.0, stop_requested=True) == (0.0, 0.1)
    np.testing.assert_allclose(follower.previous, [0.1, 0.0])
    speed, _ = follower.step(state, 0.1, now_s=0.1, speed_limit_mps=0.3)
    np.testing.assert_allclose(calls[0], [0.1, 0.0])
    assert speed == pytest.approx(0.05)


def test_recorded_unreachable_presteer_latches_across_replans_and_resets(follower, monkeypatch):
    fixed_command(monkeypatch, follower, steering=np.deg2rad(23.6))
    state, measured = [3.03, 0.0, 0.0, 0.0, 0.0], np.deg2rad(21.6)
    for time_s in (0.0, 1.0, 4.9):
        assert follower.step(state, measured, now_s=time_s, speed_limit_mps=0.3)[0] == 0.0
    with pytest.raises(RuntimeError, match="presteer timeout"):
        follower.step(state, measured, now_s=5.0, speed_limit_mps=0.3)
    assert follower.status == "presteer_timeout"
    assert follower.last_debug["presteer_error_rad"] == pytest.approx(np.deg2rad(2.0))
    follower.set_path(straight_rows(length=5.0))
    follower.reset()
    with pytest.raises(RuntimeError, match="restart controller"):
        follower.step(state, measured, now_s=6.0)


def test_pedestrian_hold_pauses_presteer_timeout(follower, monkeypatch):
    fixed_command(monkeypatch, follower, steering=0.2)
    state = [3.03, 0.0, 0.0, 0.0, 0.0]
    follower.step(state, 0.0, now_s=0.0)
    follower.step(state, 0.0, now_s=1.0, stop_requested=True)
    follower.step(state, 0.0, now_s=20.0, stop_requested=True)
    assert follower.step(state, 0.0, now_s=20.1)[0] == 0.0
    assert follower.status == "presteer"
    assert follower.step(state, 0.2, now_s=20.2)[0] > 0.0
    assert follower.status == "tracking"


def test_failed_solve_retains_current_inputs_without_stale_solution(follower, monkeypatch):
    fixed_command(monkeypatch, follower)
    state = [3.03, 0.0, 0.0, 0.0, 0.0]
    follower.step(state, 0.0, now_s=0.0)
    assert "shared_core" in follower.last_debug

    def fail(*args, **kwargs):
        raise RuntimeError("OSQP failed: primal infeasible")

    monkeypatch.setattr(follower.backend, "evaluate", fail)
    state[1] = 0.1
    with pytest.raises(RuntimeError, match="primal infeasible"):
        follower.step(state, 0.0, now_s=0.1)
    assert "shared_core" not in follower.last_debug
    np.testing.assert_allclose(follower.last_debug["measured_state"], state)
    assert follower.last_debug["preview"]["positions"].shape == (41, 4)


def test_freshness_failure_reports_ages_without_relaxing_guard():
    with pytest.raises(TimeoutError, match="input_ages_s") as error:
        require_fresh_command(0.08, 1.0, [0.69, 0.99, 0.98], 0.3)
    assert "compute_s=0.080000" in str(error.value)


@pytest.mark.parametrize("timeout", [0.0, -1.0, np.inf, np.nan])
def test_invalid_presteer_timeout_is_rejected(follower, timeout):
    with pytest.raises(ValueError, match="presteer timeout"):
        ThesisFollower(follower.backend, presteer_timeout_s=timeout)
