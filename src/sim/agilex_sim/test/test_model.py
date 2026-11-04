"""Model tests: kinematics against closed-form results, actuators against their spec."""

from __future__ import annotations

from math import cos, exp, hypot, sin, sqrt, tan

import numpy as np
import pytest

from agilex_sim.model import ModelParams, TruckTrailerModel, steady_state_hitch_angle

DT = 0.01


def drive(model: TruckTrailerModel, speed: float, steer: float, duration_s: float) -> None:
    """Hold a command for ``duration_s``, re-sending it every step like a 100 Hz controller."""
    for _ in range(int(round(duration_s / DT))):
        model.command(speed, steer)
        model.advance(DT)


def test_straight_drive() -> None:
    model = TruckTrailerModel(ModelParams(), step_s=DT)
    drive(model, 0.5, 0.0, 4.0)
    s = model.state
    # First-order speed lag loses tau * v_final of distance relative to ideal.
    assert s.x == pytest.approx(0.5 * 4.0 - 0.5 * 0.1, abs=0.01)
    assert s.y == pytest.approx(0.0, abs=1e-9)
    assert s.yaw == pytest.approx(0.0, abs=1e-9)
    assert s.gamma == pytest.approx(0.0, abs=1e-9)


def test_reverse_is_signed_speed() -> None:
    model = TruckTrailerModel(ModelParams(), step_s=DT)
    drive(model, -0.3, 0.0, 2.0)
    assert model.state.velocity == pytest.approx(-0.3, abs=1e-3)
    assert model.state.x < -0.5


def test_speed_is_capped() -> None:
    model = TruckTrailerModel(ModelParams(), step_s=DT)
    drive(model, 2.0, 0.0, 2.0)
    assert model.state.velocity == pytest.approx(0.5, abs=1e-3)


@pytest.mark.parametrize("forward,reverse", [(.8, .2), (.2, .8)])
def test_directional_speed_limits(forward, reverse):
    model = TruckTrailerModel(ModelParams(trailer_enabled=False, max_speed=forward, max_reverse_speed=reverse))
    for command, expected in ((2., forward), (-2., -reverse)):
        model.reset()
        drive(model, command, 0., 3.)
        assert model.state.velocity == pytest.approx(expected, abs=1e-3)


def test_constant_steer_circle_radius() -> None:
    params = ModelParams(trailer_enabled=False)
    model = TruckTrailerModel(params, step_s=DT)
    steer, speed = 0.15, 0.3
    drive(model, speed, steer, 2.0)  # let steering and speed settle
    xs, ys = [], []
    for _ in range(300):
        drive(model, speed, steer, 0.2)
        xs.append(model.state.x)
        ys.append(model.state.y)
    # Algebraic least-squares circle fit: x^2 + y^2 + D x + E y + F = 0.
    x, y = np.array(xs), np.array(ys)
    a = np.column_stack([x, y, np.ones_like(x)])
    d, e, f = np.linalg.lstsq(a, -(x**2 + y**2), rcond=None)[0]
    radius = sqrt(d * d / 4 + e * e / 4 - f)
    assert radius == pytest.approx(params.wheel_base / tan(steer), rel=1e-3)
    assert model.state.yaw_rate == pytest.approx(speed * tan(steer) / params.wheel_base, rel=1e-6)


@pytest.mark.parametrize("steer", [0.12, -0.12, 0.2])
def test_trailer_steady_state_on_circle(steer: float) -> None:
    params = ModelParams()
    model = TruckTrailerModel(params, step_s=DT)
    drive(model, 0.5, steer, 120.0)
    radius = params.wheel_base / tan(steer)
    gamma = model.state.gamma
    m1, l2 = params.hitch_offset, params.trailer_wheelbase

    # The defining relation, and the closed form derived from it.
    assert sin(gamma) - (m1 / radius) * cos(gamma) == pytest.approx(l2 / radius, abs=1e-4)
    assert gamma == pytest.approx(steady_state_hitch_angle(radius, m1, l2), abs=1e-4)
    assert np.sign(gamma) == np.sign(steer)

    # Independent geometric check: the trailer axle circles the same centre at
    # radius sqrt(R^2 + M1^2 - L2^2) (hitch radius^2 minus L2^2, Pythagoras).
    s = model.state
    cx, cy = s.x - radius * sin(s.yaw), s.y + radius * cos(s.yaw)
    tx, ty, _ = model.trailer_pose()
    assert hypot(tx - cx, ty - cy) == pytest.approx(sqrt(radius**2 + m1**2 - l2**2), abs=1e-3)
    assert not model.jackknifed


def test_tight_forward_circle_jackknifes() -> None:
    params = ModelParams()
    # Full lock: R = 0.65 / tan(0.42) = 1.46 m < sqrt(L2^2 - M1^2) = 2.74 m.
    assert steady_state_hitch_angle(params.wheel_base / tan(0.42), params.hitch_offset, params.trailer_wheelbase) is None
    model = TruckTrailerModel(params, step_s=DT)
    drive(model, 0.5, 0.42, 60.0)
    assert model.jackknifed
    assert abs(model.state.gamma) == pytest.approx(params.max_hitch_angle)


def test_no_trailer_keeps_hitch_zero() -> None:
    model = TruckTrailerModel(ModelParams(trailer_enabled=False), step_s=DT)
    drive(model, 0.5, 0.3, 10.0)
    assert model.state.gamma == 0.0
    assert model.state.hitch_rate == 0.0


def test_steering_dead_time_then_first_order_lag() -> None:
    params = ModelParams()
    model = TruckTrailerModel(params, step_s=DT)
    step = 0.1  # small step: initial slew 0.1/0.11 = 0.91 rad/s, under the 1.18 limit
    drive(model, 0.0, step, params.steer_delay_s)
    assert model.state.steer == 0.0  # the full 0.09 s dead time passes untouched
    drive(model, 0.0, step, params.steer_time_constant_s)
    # One time constant after the dead time: 1 - e^-1 of the step.
    assert model.state.steer == pytest.approx(step * (1.0 - exp(-1.0)), rel=0.02)
    drive(model, 0.0, step, 2.0)
    assert model.state.steer == pytest.approx(step, abs=1e-6)


def test_steering_rate_limit_clips_large_steps() -> None:
    params = ModelParams()
    model = TruckTrailerModel(params, step_s=DT)
    drive(model, 0.0, 0.4, params.steer_delay_s + 0.1)
    # Unclipped, 0.1 s of lag would reach 0.4 * (1 - e^-0.91) = 0.24 rad.
    assert model.state.steer == pytest.approx(params.steer_rate_limit * 0.1, abs=0.012)


def test_steering_is_clamped_to_the_lock() -> None:
    model = TruckTrailerModel(ModelParams(), step_s=DT)
    drive(model, 0.0, 1.0, 3.0)
    assert model.state.steer == pytest.approx(model.params.max_steer)


def test_command_timeout_stops_the_robot() -> None:
    params = ModelParams()
    model = TruckTrailerModel(params, step_s=DT)
    model.command(0.5, 0.2)  # one command, then the controller goes silent
    model.advance(0.29)
    assert model.command_fresh()
    assert model.state.velocity > 0.4
    model.advance(1.5)
    assert not model.command_fresh()
    assert model.state.velocity == pytest.approx(0.0, abs=1e-3)
    assert model.state.steer == pytest.approx(0.2, abs=1e-3)  # steering holds


def test_reset_clears_everything() -> None:
    model = TruckTrailerModel(ModelParams(), step_s=DT)
    drive(model, 0.5, 0.3, 5.0)
    model.reset(1.0, 2.0, 0.5)
    s = model.state
    assert (s.x, s.y, s.yaw, s.gamma, s.velocity, s.steer) == (1.0, 2.0, 0.5, 0.0, 0.0, 0.0)
    model.advance(1.0)  # no stale command left in the delay queue
    assert model.state.steer == 0.0 and model.state.velocity == 0.0


@pytest.mark.parametrize('delay', [-0.1, float('nan'), float('inf')])
def test_invalid_steering_delay_rejected(delay):
    with pytest.raises(ValueError, match='steer_delay_s'):
        TruckTrailerModel(ModelParams(steer_delay_s=delay))
