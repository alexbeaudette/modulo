"""Offline policy checks; these do not simulate robot actuator behaviour."""

from dataclasses import FrozenInstanceError
import math

import pytest

from agilex_bringup.yield_supervisor import YieldConfig, YieldSupervisor


def policy(**kwargs):
    return YieldSupervisor(YieldConfig(**{
        "max_deceleration_mps2": 0.5, "reaction_time_s": 0.2,
        "stopping_margin_m": 0.1, "clear_hold_s": 0.5,
        "stopped_speed_mps": 0.02, **kwargs,
    }))


def step(supervisor, now, speed=0, request=0.5, distance=None, **kwargs):
    return supervisor.step(now, speed, request, available=kwargs.pop("available", True),
                           obstacle_distance_m=distance, **kwargs)


@pytest.mark.parametrize("direction", [-1, 1])
def test_clear_path_speed_limit_is_magnitude_and_retains_requested_speed(direction):
    result = step(policy(), 0, direction * 0.2, direction * 0.4)
    assert result.state == "CRUISE"
    assert result.speed_limit_mps == 0.4
    assert not result.stop_requested
    with pytest.raises(FrozenInstanceError):
        result.state = "HOLD"


@pytest.mark.parametrize("direction", [-1, 1])
def test_slowdown_cap_satisfies_reaction_and_braking_distance(direction):
    result = step(policy(), 0, direction * 0.1, direction * 0.5, 0.2)
    assert result.state == "SLOWING"
    assert 0 < result.speed_limit_mps < 0.5
    assert result.speed_limit_mps * 0.2 + result.speed_limit_mps ** 2 / 1.0 + 0.1 == pytest.approx(0.2)
    assert not result.stop_requested


def test_obstacle_beyond_speed_envelope_does_not_slow():
    result = step(policy(), 0, 0.1, distance=5)
    assert result.state == "CRUISE"
    assert result.speed_limit_mps == 0.5


def test_distance_at_measured_braking_envelope_commits_stop():
    supervisor = policy()
    # Reaction .1 m + braking .25 m + margin .1 m.
    result = step(supervisor, 0, speed=0.5, distance=0.45)
    assert result.braking_distance_m == pytest.approx(0.45)
    assert result.state == "BRAKING"
    assert result.speed_limit_mps == 0
    assert result.stop_requested
    # Clearing during braking must not cancel the measured stop.
    assert step(supervisor, 0.1, speed=0.3).state == "BRAKING"
    assert step(supervisor, 0.2).state == "CLEARING"
    assert step(supervisor, 0.69).stop_requested
    result = step(supervisor, 0.7)
    assert result.state == "CRUISE"
    assert result.speed_limit_mps == 0.5


def test_predicted_crossing_stops_even_if_current_obstruction_is_far():
    result = step(policy(), 0, speed=0.3, distance=20, predicted_conflict=True)
    assert result.state == "BRAKING"
    assert result.stop_requested


def test_person_lingering_keeps_hold_and_flicker_restarts_clearance():
    supervisor = policy()
    assert step(supervisor, 0, distance=0).state == "HOLD"
    assert step(supervisor, 5, distance=1).state == "HOLD"
    assert step(supervisor, 6).state == "CLEARING"
    assert step(supervisor, 6.4, distance=1).state == "HOLD"
    assert step(supervisor, 7).state == "CLEARING"
    assert step(supervisor, 7.49).stop_requested
    assert step(supervisor, 7.5).state == "CRUISE"


def test_input_loss_cannot_become_clearance_and_restoration_needs_hold():
    supervisor = policy()
    assert step(supervisor, 0, speed=0.2, available=False).state == "BRAKING"
    assert step(supervisor, 1, available=False).state == "HOLD"
    assert step(supervisor, 30, available=False).stop_requested
    assert step(supervisor, 31).state == "CLEARING"
    assert step(supervisor, 31.3, available=False).state == "HOLD"
    assert step(supervisor, 32).stop_requested
    assert step(supervisor, 32.5).state == "CRUISE"


def test_disable_does_not_release_on_reenable_without_fresh_clearance():
    supervisor = policy()
    assert step(supervisor, 0, enabled=False).state == "DISABLED"
    assert step(supervisor, 1, available=False).state == "HOLD"
    assert step(supervisor, 2).state == "CLEARING"
    assert step(supervisor, 2.5).state == "CRUISE"


def test_slowdown_release_requires_sustained_clearance_without_forcing_a_stop():
    supervisor = policy()
    initial = step(supervisor, 0, speed=0.1, distance=0.2)
    assert initial.state == "SLOWING"
    clearing = step(supervisor, 0.1, speed=0.1)
    assert clearing.state == "CLEARING"
    assert not clearing.stop_requested
    assert clearing.speed_limit_mps == initial.speed_limit_mps
    assert step(supervisor, 0.59, speed=0.1).state == "CLEARING"
    assert step(supervisor, 0.6, speed=0.1).state == "CRUISE"


def test_slowdown_clearance_flicker_does_not_release_early():
    supervisor = policy()
    step(supervisor, 0, speed=0.1, distance=0.2)
    step(supervisor, 0.1, speed=0.1)
    assert step(supervisor, 0.4, speed=0.1, distance=0.2).state == "SLOWING"
    assert step(supervisor, 0.5, speed=0.1).state == "CLEARING"
    assert step(supervisor, 0.99, speed=0.1).state == "CLEARING"
    assert step(supervisor, 1, speed=0.1).state == "CRUISE"


def test_equal_time_cannot_advance_clearance_but_backwards_time_is_rejected():
    supervisor = policy()
    step(supervisor, 0, distance=0)
    assert step(supervisor, 1).state == "CLEARING"
    assert step(supervisor, 1).state == "CLEARING"
    with pytest.raises(ValueError, match="backwards"):
        step(supervisor, 0.9)
    assert step(supervisor, 1.5).state == "CRUISE"


def test_zero_requested_speed_is_retained_after_release():
    supervisor = policy()
    step(supervisor, 0, distance=0)
    step(supervisor, 1)
    result = step(supervisor, 1.5, request=0)
    assert result.speed_limit_mps == 0
    assert not result.stop_requested


@pytest.mark.parametrize("name", ["max_deceleration_mps2", "reaction_time_s", "stopping_margin_m", "clear_hold_s", "stopped_speed_mps"])
@pytest.mark.parametrize("value", [True, -1, math.nan, math.inf])
def test_invalid_config_is_rejected(name, value):
    with pytest.raises(ValueError):
        policy(**{name: value})


@pytest.mark.parametrize("name", ["max_deceleration_mps2", "clear_hold_s"])
def test_zero_deceleration_or_clear_duration_is_rejected(name):
    with pytest.raises(ValueError):
        policy(**{name: 0})


@pytest.mark.parametrize("name", ["now_s", "measured_speed_mps", "requested_speed_mps", "obstacle_distance_m"])
@pytest.mark.parametrize("value", [True, math.nan, math.inf])
def test_invalid_step_number_is_rejected(name, value):
    args = dict(now_s=0, measured_speed_mps=0, requested_speed_mps=0.5,
                available=True, obstacle_distance_m=None)
    args[name] = value
    with pytest.raises(ValueError):
        policy().step(**args)


@pytest.mark.parametrize("name", ["available", "predicted_conflict", "enabled"])
def test_flags_must_be_booleans(name):
    args = dict(now_s=0, measured_speed_mps=0, requested_speed_mps=0.5,
                available=True, obstacle_distance_m=None)
    args[name] = 1
    with pytest.raises(ValueError):
        policy().step(**args)


@pytest.mark.parametrize("kwargs", [{"now": -1}, {"distance": -1}])
def test_negative_time_or_distance_rejected(kwargs):
    args = dict(now=0)
    args.update(kwargs)
    with pytest.raises(ValueError):
        step(policy(), **args)


@pytest.mark.parametrize("configuration,speed,distance", [
    ({}, 1e308, None),
    ({"reaction_time_s": 1e308}, 10, None),
    ({"max_deceleration_mps2": 1e308, "reaction_time_s": 10}, 0, 1),
    ({"max_deceleration_mps2": 1e308, "reaction_time_s": 1}, 0, 1e308),
])
def test_unrepresentable_derived_values_raise_without_advancing_policy(configuration, speed, distance):
    supervisor = policy(**configuration)
    initial = step(supervisor, 0, available=False)
    previous_state = vars(supervisor).copy()
    with pytest.raises(ValueError, match="derived"):
        step(supervisor, 10, speed=speed, distance=distance)
    assert vars(supervisor) == previous_state
    assert supervisor.state == initial.state
    # Failure at t=10 must not make this subsequent t=1 sample backwards.
    assert step(supervisor, 1).state == "CLEARING"


def test_large_representable_speed_does_not_overflow_before_deceleration_division():
    supervisor = policy(max_deceleration_mps2=1e200, reaction_time_s=0,
                        stopping_margin_m=0, stopped_speed_mps=0)
    result = step(supervisor, 0, speed=1e200, request=1e200, distance=1e200)
    assert result.state == "CRUISE"
    assert result.braking_distance_m == pytest.approx(5e199)
    assert math.isfinite(result.speed_limit_mps)
