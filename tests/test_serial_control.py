"""Motion permissions, freshness and wire validation for the ESP32 base."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/vehicle/vehicle_serial"))
from vehicle_serial.control import Command, CommandSelector, base_diagnostic, parse_command, valid_feedback


def test_application_reset_releases_boot_pin_and_pulses_enable(monkeypatch):
    from vehicle_serial import reset
    events = []

    class Device:
        def __setattr__(self, name, value):
            events.append((name, value))

    monkeypatch.setattr(reset.time, "sleep", lambda duration: events.append(("sleep", duration)))
    reset.hard_reset(Device())
    assert events == [("dtr", False), ("rts", True), ("sleep", .2),
                      ("rts", False), ("sleep", .2)]


def inputs(selector, now=1., *, manual=True, auto=False, throttle=-1., turn=0., up=False, down=False):
    selector.base(True, now)
    selector.inhibit("manual", False, now)
    selector.inhibit("auto", False, now)
    selector.joy([turn, throttle, 0., 0.], [int(down), 0, 0, int(up), int(manual), int(auto)], now)


def armed():
    selector = CommandSelector()
    inputs(selector, manual=False)
    assert selector.select(1.) == (Command(), "disengaged")
    return selector


def test_manual_mixing_preserves_ratio_and_relay_interlock():
    selector = armed()
    inputs(selector, now=1.01, turn=1., up=True, down=True)
    command, source = selector.select(1.01)
    assert source == "manual"
    assert command == Command(150., 0., 0, 0)
    inputs(selector, now=1.02, throttle=1., turn=0., up=True)
    assert selector.select(1.02)[0] == Command(-150., -150., 1, 0)


@pytest.mark.parametrize("throttle,turn,expected", [
    (0., 1., Command(150., -150.)),
    (0., -1., Command(-150., 150.)),
    (-1., 1., Command(150., 0.)),
    (-1., -1., Command(0., 150.)),
    (1., 1., Command(0., -150.)),
    (1., -1., Command(-150., 0.)),
    (0., .04, Command()),
])
def test_left_stick_turns_in_place_and_while_driving(throttle, turn, expected):
    selector = armed()
    inputs(selector, now=1.01, throttle=throttle, turn=turn)
    assert selector.select(1.01) == (expected, "manual")
    inputs(selector, now=1.02, manual=False, throttle=throttle, turn=turn)
    assert selector.select(1.02) == (Command(), "disengaged")


def test_turn_axis_and_direction_remain_configurable():
    selector = CommandSelector(steering_axis=3, invert_steering_axis=True)
    inputs(selector, manual=False)
    selector.select(1.)
    inputs(selector, now=1.01, throttle=0.)
    selector.joy([0., 0., 0., 1.], [0, 0, 0, 0, 1, 0], 1.01)
    assert selector.select(1.01) == (Command(-150., 150.), "manual")


def test_startup_and_dual_bumpers_require_release():
    selector = CommandSelector()
    inputs(selector)
    assert selector.select(1.)[0] == Command()
    inputs(selector, now=1.01, manual=False)
    selector.select(1.01)
    inputs(selector, now=1.02)
    assert selector.select(1.02)[0].left == 150.
    inputs(selector, now=1.03, auto=True)
    assert selector.select(1.03)[0] == Command()
    inputs(selector, now=1.04)
    assert selector.select(1.04)[0] == Command()


@pytest.mark.parametrize("loss", ["joy", "base", "heartbeat"])
def test_input_loss_stops_and_recovery_requires_release(loss):
    selector = armed()
    inputs(selector, now=1.01)
    assert selector.select(1.01)[0].left == 150.
    if loss == "joy":
        selector.base(True, 1.4)
        selector.inhibit("manual", False, 1.4)
    elif loss == "base":
        inputs(selector, now=1.6)
        selector.base(False, 1.6)
    else:
        selector.base(True, 1.4)
        selector.joy([0., -1., 0., 0.], [0, 0, 0, 0, 1, 0], 1.4)
    now = 1.6 if loss == "base" else 1.4
    assert selector.select(now)[0] == Command()
    inputs(selector, now=now + .01)
    assert selector.select(now + .01)[0] == Command()


def test_autonomous_inhibit_does_not_disable_manual_and_drops_cached_rpm():
    selector = armed()
    inputs(selector, now=1.01)
    selector.inhibit("auto", True, 1.01)
    assert selector.select(1.01)[0].left == 150.
    inputs(selector, now=1.02, manual=False, auto=True)
    selector.inhibit("auto", True, 1.02)
    selector.rpm(50., 60., 1.02)
    assert selector.select(1.02)[0] == Command()
    inputs(selector, now=1.03, manual=False)
    selector.select(1.03)
    inputs(selector, now=1.04, manual=False, auto=True)
    selector.rpm(500., -500., 1.04)
    assert selector.select(1.04)[0] == Command(150., -150.)
    selector.rpm(float("nan"), 10., 1.05)
    assert selector.select(1.05)[0] == Command()


def test_manual_inhibit_heartbeat_preserves_autonomous_enable_until_auto_permission_is_lost():
    selector = CommandSelector()
    for i in range(10):
        now = 1. + i * .05
        selector.base(True, now)
        selector.inhibit("manual", True, now)
        selector.inhibit("auto", False, now)
        selector.rpm(10., 30., now)
        selector.joy([0., 0.], [0, 0, 0, 0, 0, int(i > 0)], now)
        command, source = selector.select(now)
        assert command == (Command(10., 30.) if i else Command())
    selector.inhibit("auto", True, now + .01)
    assert selector.select(now + .01)[0] == Command()
    selector.inhibit("auto", False, now + .02)
    selector.rpm(10., 30., now + .02)
    assert selector.select(now + .02)[0] == Command()


@pytest.mark.parametrize("data", ['null', '[]', '{"LEFT":true,"RIGHT":0}',
                                  '{"LEFT":NaN,"RIGHT":0}', '{"LEFT":0}',
                                  '{"LEFT":0,"RIGHT":0,"up":2}'])
def test_invalid_wire_commands_cannot_produce_motion(data):
    with pytest.raises(ValueError):
        parse_command(data)


def test_wire_clamps_final_rpm_and_keeps_relays_exclusive():
    assert parse_command('{"LEFT":900,"RIGHT":-900,"up":1,"down":1}', 80.) == Command(80., -80.)
    assert json.loads(Command().json()) == {"LEFT": 0., "RIGHT": 0., "up": 0, "down": 0}


def test_feedback_requires_finite_positions_health_and_sequence():
    value = dict(LEFT_Feedback=0., RIGHT_Feedback=0., motor_ok=True, position_ok=True, sequence=0)
    assert valid_feedback(value)
    assert not valid_feedback({"sequence": 1})
    assert not valid_feedback(dict(value, LEFT_Feedback=float("nan")))
    assert not valid_feedback(dict(value, motor_ok="yes"))


def test_connected_esp32_reports_flags_without_inventing_their_meaning():
    feedback = dict(sequence=1, LEFT_Feedback=0, RIGHT_Feedback=0, motor_ok=False, position_ok=False)
    assert valid_feedback(feedback)
    diagnostic = base_diagnostic(connected=True, feedback_age=.1, feedback=feedback, command_fresh=True)
    assert "USB connected" in diagnostic
    assert "motor_ok=false" in diagnostic and "position_ok=false" in diagnostic
    assert "ESP32 feedback current" in diagnostic
    assert "e-stop" not in diagnostic
    assert "disconnected" not in diagnostic


@pytest.mark.parametrize("connected,age,feedback,commands,expected", [
    (False, float("inf"), None, False, "USB disconnected"),
    (True, float("inf"), None, True, "waiting for the ESP32"),
    (True, .7, dict(motor_ok=True, position_ok=True), True, "feedback timed out"),
    (True, .1, dict(motor_ok=True, position_ok=True), False, "command selector"),
    (True, .1, dict(motor_ok=True, position_ok=True), True, "motor_ok=true, position_ok=true"),
    (True, .1, dict(motor_ok=False, position_ok=False), False, "command selector"),
])
def test_base_diagnostic_identifies_connection_stage(connected, age, feedback, commands, expected):
    assert expected in base_diagnostic(connected=connected, feedback_age=age, feedback=feedback, command_fresh=commands)
