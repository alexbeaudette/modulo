from agilex_vehicle import hunter_protocol as hp
from agilex_vehicle.command_logic import CommandArbiter, ModeSupervisor


def test_no_command_is_a_stop():
    arbiter = CommandArbiter()
    assert arbiter.select(10.0) == (0.0, 0.0, "no_command")


def test_fresh_command_passes_and_stale_command_stops_holding_steering():
    arbiter = CommandArbiter(cmd_timeout_s=0.3)
    arbiter.update_auto(0.4, 0.2, now_s=1.0)
    assert arbiter.select(1.1) == (0.4, 0.2, "auto")
    assert arbiter.select(1.31) == (0.0, 0.2, "command_timeout")


def test_joystick_deadman_overrides_controller():
    arbiter = CommandArbiter()
    arbiter.update_auto(0.4, 0.2, now_s=1.0)
    arbiter.update_joy(deadman=True, auto_enable=False, speed=-0.1, steer=-0.3, now_s=1.0)
    assert arbiter.select(1.1) == (-0.1, -0.3, "joystick")
    arbiter.update_joy(deadman=False, auto_enable=False, speed=-0.1, steer=-0.3, now_s=1.1)
    assert arbiter.select(1.2)[2] == "auto"


def test_stale_joystick_does_not_drive():
    arbiter = CommandArbiter(joy_timeout_s=0.5)
    arbiter.update_joy(deadman=True, auto_enable=False, speed=0.3, steer=0.0, now_s=1.0)
    assert arbiter.select(1.6)[2] == "no_command"


def test_require_deadman_for_auto():
    arbiter = CommandArbiter(require_deadman_for_auto=True)
    arbiter.update_auto(0.4, 0.2, now_s=1.0)
    assert arbiter.select(1.1)[2] == "auto_not_enabled"
    arbiter.update_joy(deadman=False, auto_enable=True, speed=0.0, steer=0.0, now_s=1.1)
    assert arbiter.select(1.15) == (0.4, 0.2, "auto")


def test_mode_requests_repeat_until_first_can_control():
    modes = ModeSupervisor(request_period_s=1.0)
    assert modes.should_request(0.0)
    assert not modes.should_request(0.5)
    modes.on_mode(hp.MODE_DISENGAGED)  # e-stop pressed at startup
    assert modes.should_request(1.0)
    modes.on_mode(hp.MODE_STANDBY)  # e-stop released
    assert modes.should_request(2.0)
    modes.on_mode(hp.MODE_CAN)
    assert not modes.should_request(3.0)


def test_after_estop_reengage_needs_explicit_request():
    modes = ModeSupervisor(request_period_s=1.0)
    modes.on_mode(hp.MODE_CAN)
    message = modes.on_mode(hp.MODE_DISENGAGED)
    assert "engage" in message
    modes.on_mode(hp.MODE_STANDBY)
    assert not modes.should_request(10.0)
    modes.request_engage()
    assert modes.should_request(10.1)


def test_auto_reengage():
    modes = ModeSupervisor(request_period_s=1.0, auto_reengage=True)
    modes.on_mode(hp.MODE_CAN)
    modes.on_mode(hp.MODE_STANDBY)
    assert modes.should_request(5.0)


def test_no_request_while_rc_remote_has_control():
    modes = ModeSupervisor()
    modes.on_mode(hp.MODE_REMOTE)
    assert not modes.should_request(0.0)
