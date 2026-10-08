"""Tests for controller input cache lifetime rules."""

from four_state_mpc_controller.node import CachedMessage, signed_model_velocity


def test_received_trajectory_remains_available_after_live_input_timeout():
    cache = CachedMessage(message=object(), stamp_s=1.0)

    assert cache.received()
    assert not cache.fresh(now_s=2.0, timeout_s=0.5)


def test_empty_cache_is_neither_received_nor_fresh():
    cache = CachedMessage()

    assert not cache.received()
    assert not cache.fresh(now_s=2.0, timeout_s=0.5)


def test_signed_model_velocity_uses_planned_direction_at_standstill():
    assert signed_model_velocity(0.0, -1.0, 0.1) == -0.1
    assert signed_model_velocity(0.0, 1.0, 0.1) == 0.1


def test_signed_model_velocity_keeps_measured_magnitude_and_zero_stop_reference():
    assert signed_model_velocity(0.4, -1.0, 0.1) == -0.4
    assert signed_model_velocity(0.0, 0.0, 0.1) == 0.0
