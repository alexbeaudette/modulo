"""ESP32 wire validation and command arbitration, independent of ROS/serial."""
from dataclasses import dataclass
import json
import math


@dataclass(frozen=True)
class Command:
    left: float = 0.0
    right: float = 0.0
    up: int = 0
    down: int = 0

    def json(self):
        return json.dumps(dict(LEFT=self.left, RIGHT=self.right, up=self.up, down=self.down), allow_nan=False)


def physical_to_wire(left, right, *, swap_wheels=True, left_command_sign=1., right_command_sign=1.):
    """Map physical forward-positive RPM to the ESP32's legacy protocol labels.

    Manual stick mixing is deliberately unchanged. These configurable signs
    apply only to typed physical-wheel autonomous commands.
    """
    left, right = left * left_command_sign, right * right_command_sign
    return (right, left) if swap_wheels else (left, right)


def parse_command(data, limit=250.0):
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("command must be a JSON object")
    wheels = []
    for key in ("LEFT", "RIGHT"):
        rpm = value.get(key)
        if type(rpm) not in (int, float) or not math.isfinite(rpm):
            raise ValueError(f"{key} must be finite numeric RPM")
        wheels.append(max(-limit, min(limit, float(rpm))))
    relays = [value.get(key, 0) for key in ("up", "down")]
    if any(type(state) not in (bool, int) or state not in (0, 1) for state in relays):
        raise ValueError("relay requests must be 0 or 1")
    if all(relays):
        relays = [0, 0]
    return Command(*wheels, *map(int, relays))


def valid_feedback(value):
    """Validate the reply shape; controller flags are diagnostic values."""
    return (isinstance(value, dict)
            and type(value.get("sequence")) is int and 0 <= value["sequence"] <= 0xFFFFFFFF
            and all(type(value.get(key)) in (int, float) and math.isfinite(value[key])
                    for key in ("LEFT_Feedback", "RIGHT_Feedback"))
            and all(type(value.get(key)) in (bool, int) and value[key] in (0, 1)
                    for key in ("motor_ok", "position_ok")))


def base_diagnostic(*, connected, feedback_age, feedback, command_fresh, feedback_timeout=.5):
    """Report communication readiness separately from firmware status flags.

    The original manual driver exposes these flags without gating commands.
    The firmware isn't in this workspace, so don't assign them undocumented
    meanings such as an e-stop state or a startup handshake.
    """
    if not connected:
        return "USB disconnected; check the base cable and device path."
    if feedback is None:
        return "USB connected; waiting for the ESP32 to reply."
    if feedback_age > feedback_timeout:
        return "USB connected; ESP32 feedback timed out."
    flags = ", ".join(f"{key}={str(bool(feedback[key])).lower()}" for key in ("motor_ok", "position_ok"))
    selector = "" if command_fresh else " Waiting for the command selector."
    return f"USB connected; ESP32 feedback current. Firmware reports {flags}.{selector}"


class CommandSelector:
    """Exactly one input owns motion. Every loss of permission requires release.

    Manual and autonomous inhibition are separate: Disengage can preserve
    manual driving, while Stop/manager loss must inhibit both sources.
    """
    def __init__(self, *, max_rpm=150.0, deadzone=.08, throttle_axis=1, steering_axis=0,
                 invert_throttle_axis=True, invert_steering_axis=False, up_button=3, down_button=0,
                 gamepad_enable_button=4, ros_enable_button=5, joy_timeout=.25,
                 rpm_command_timeout=.3, require_session=True):
        if not math.isfinite(max_rpm) or not 0 < max_rpm <= 250:
            raise ValueError("max_rpm must be in (0, 250]")
        if not 0 <= deadzone < 1 or not all(math.isfinite(value) and value > 0
                                          for value in (joy_timeout, rpm_command_timeout)):
            raise ValueError("Invalid deadzone or command timeout")
        if gamepad_enable_button == ros_enable_button:
            raise ValueError("Manual and ROS enable buttons must differ")
        self.limit, self.deadzone = max_rpm, deadzone
        self.throttle, self.turn = throttle_axis, steering_axis
        self.invert_throttle, self.invert_turn = invert_throttle_axis, invert_steering_axis
        self.up, self.down = up_button, down_button
        self.manual_button, self.auto_button = gamepad_enable_button, ros_enable_button
        self.joy_timeout, self.rpm_timeout = joy_timeout, rpm_command_timeout
        self.require_session = require_session
        self.axes, self.buttons = [], []
        self.joy_at = self.rpm_at = self.base_at = -math.inf
        self.base_ok = False
        self.rpms = (0., 0.)
        self.inhibits = {"manual": (True, -math.inf), "auto": (True, -math.inf)}
        self.released = False

    def joy(self, axes, buttons, now):
        self.axes, self.buttons, self.joy_at = list(axes), list(buttons), now

    def rpm(self, left, right, now):
        if not all(math.isfinite(v) for v in (left, right)):
            self.rpm_at = -math.inf
            return
        self.rpms = tuple(max(-self.limit, min(self.limit, value)) for value in (left, right))
        self.rpm_at = now

    def base(self, ready, now):
        self.base_ok, self.base_at = ready, now
        if not ready:
            self.released = False
            self.rpm_at = -math.inf

    def inhibit(self, source, inhibited, now):
        self.inhibits[source] = (inhibited, now)
        if source == "auto" and inhibited:
            self.rpm_at = -math.inf
        if inhibited and self._button(self.manual_button if source == "manual" else self.auto_button):
            # Inhibiting the other source must not continuously disarm the
            # enabled one (autonomy sessions heartbeat manual_inhibit=True).
            self.released = False

    def _allowed(self, source, now):
        if not self.require_session:
            return True
        inhibited, received = self.inhibits[source]
        return not inhibited and 0 <= now - received <= .3

    def _button(self, index):
        return 0 <= index < len(self.buttons) and self.buttons[index] != 0

    def _axis(self, index, invert):
        value = float(self.axes[index]) * (-1 if invert else 1)
        value = max(-1., min(1., value))
        return math.copysign(max(0., abs(value) - self.deadzone) / (1. - self.deadzone), value)

    def select(self, now):
        if (not self.base_ok or not 0 <= now - self.base_at <= .5
                or not 0 <= now - self.joy_at <= self.joy_timeout
                or not all(0 <= index < len(self.axes) and math.isfinite(self.axes[index])
                           for index in (self.throttle, self.turn))):
            self.released = False
            return Command(), "not_ready"
        manual, auto = self._button(self.manual_button), self._button(self.auto_button)
        if not manual and not auto:
            self.released = self._allowed("manual", now) or self._allowed("auto", now)
            return Command(), "disengaged"
        if manual and auto:
            self.released = False
            return Command(), "disengaged"
        source = "manual" if manual else "auto"
        if not self.released or not self._allowed(source, now):
            self.released = False
            return Command(), "disengaged"
        if manual:
            throttle = self._axis(self.throttle, self.invert_throttle)
            turn = self._axis(self.turn, self.invert_turn)
            left, right = throttle + turn, throttle - turn
            scale = max(1., abs(left), abs(right))
            up, down = self._button(self.up), self._button(self.down)
            return Command(left / scale * self.limit, right / scale * self.limit,
                           int(up and not down), int(down and not up)), "manual"
        if not 0 <= now - self.rpm_at <= self.rpm_timeout:
            return Command(), "disengaged"
        return Command(*self.rpms), "auto"
