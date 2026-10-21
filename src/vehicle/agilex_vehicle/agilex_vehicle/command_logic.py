"""Command arbitration and chassis-mode supervision, without ROS or CAN.

Kept separate from the node so the safety behaviour is unit-testable:

- ``CommandArbiter`` decides what goes on the bus every cycle: joystick
  (deadman held), else the controller's command while it is fresh, else stop.
  The old canbridge kept repeating the last command forever if the controller
  died; here a command older than ``cmd_timeout_s`` becomes a stop.
- ``ModeSupervisor`` decides when to ask the chassis for CAN control. The old
  canbridge sent the request once at startup, so an e-stop pressed at startup
  left the chassis stuck until canbridge was restarted. Here the request is
  repeated until the chassis first enters CAN control. After that, if the
  chassis leaves CAN control (e-stop, RC remote), it is only re-requested on an
  explicit engage (service or joystick button), unless ``auto_reengage`` is set:
  releasing an e-stop should not by itself make the robot drive off again.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import hunter_protocol as hp


@dataclass
class _Stamped:
    speed: float = 0.0
    steer: float = 0.0
    stamp_s: float | None = None


class CommandArbiter:
    def __init__(
        self,
        cmd_timeout_s: float = 0.3,
        joy_timeout_s: float = 0.5,
        require_deadman_for_auto: bool = False,
    ) -> None:
        self.cmd_timeout_s = cmd_timeout_s
        self.joy_timeout_s = joy_timeout_s
        self.require_deadman_for_auto = require_deadman_for_auto
        self._auto = _Stamped()
        self._joy = _Stamped()
        self._deadman = False
        self._auto_enable = False
        self._last_steer = 0.0
        self._inhibit = False
        self._inhibit_stamp_s: float | None = None

    def update_inhibit(self, inhibit: bool, now_s: float) -> None:
        if (inhibit != self._inhibit or (self._inhibit_stamp_s is not None
                and not 0.0 <= now_s - self._inhibit_stamp_s <= 0.3)):
            # Never replay a command received before a feedback pause/recovery.
            self._auto = _Stamped()
        self._inhibit = inhibit
        self._inhibit_stamp_s = now_s

    def update_auto(self, speed: float, steer: float, now_s: float) -> None:
        self._auto = _Stamped(speed, steer, now_s)

    def update_joy(
        self, deadman: bool, auto_enable: bool, speed: float, steer: float, now_s: float
    ) -> None:
        self._joy = _Stamped(speed, steer, now_s)
        self._deadman = deadman
        self._auto_enable = auto_enable

    def _fresh(self, cmd: _Stamped, timeout_s: float, now_s: float) -> bool:
        return cmd.stamp_s is not None and 0.0 <= now_s - cmd.stamp_s <= timeout_s

    def select(self, now_s: float) -> tuple[float, float, str]:
        """(speed m/s, tire angle rad, source) to send this cycle.

        A stop keeps the last steering angle, so a timeout doesn't snap the
        wheels straight under the robot.
        """
        joy_fresh = self._fresh(self._joy, self.joy_timeout_s, now_s)
        if joy_fresh and self._deadman:
            self._last_steer = self._joy.steer
            return self._joy.speed, self._joy.steer, "joystick"
        # Standalone driving needs no session manager. Once supervised, loss
        # of its heartbeat must stop autonomous commands, even if MPC is alive.
        if self._inhibit_stamp_s is not None and (
            self._inhibit or not 0.0 <= now_s - self._inhibit_stamp_s <= 0.3
        ):
            return 0.0, self._last_steer, "feedback_inhibited"
        if self.require_deadman_for_auto and not (joy_fresh and self._auto_enable):
            return 0.0, self._last_steer, "auto_not_enabled"
        if self._fresh(self._auto, self.cmd_timeout_s, now_s):
            self._last_steer = self._auto.steer
            return self._auto.speed, self._auto.steer, "auto"
        source = "no_command" if self._auto.stamp_s is None else "command_timeout"
        return 0.0, self._last_steer, source


class ModeSupervisor:
    def __init__(self, request_period_s: float = 1.0, auto_reengage: bool = False) -> None:
        self.request_period_s = request_period_s
        self.auto_reengage = auto_reengage
        self.mode: int | None = None
        self._want_engage = True  # until the chassis first reaches CAN control
        self._last_request_s: float | None = None

    def on_mode(self, mode: int) -> str | None:
        """Record a chassis mode report. Returns a log message on a transition."""
        previous, self.mode = self.mode, mode
        if mode == previous:
            return None
        name = hp.MODE_NAMES.get(mode, f"unknown ({mode})")
        if mode == hp.MODE_CAN:
            self._want_engage = False
            return f"chassis mode: {name}"
        if previous == hp.MODE_CAN:
            if self.auto_reengage:
                self._want_engage = True
                return f"chassis left CAN control -> {name}; auto_reengage is on, will re-request"
            return (
                f"chassis left CAN control -> {name}. To drive again: release the e-stops / "
                "RC, then call the /vehicle/engage service or press the joystick engage button"
            )
        return f"chassis mode: {name}"

    def request_engage(self) -> None:
        self._want_engage = True
        self._last_request_s = None  # send on the next cycle

    def should_request(self, now_s: float) -> bool:
        """Whether to send the enter-CAN-mode sequence this cycle."""
        if not self._want_engage or self.mode in (hp.MODE_CAN, hp.MODE_REMOTE):
            return False
        if self._last_request_s is not None and now_s - self._last_request_s < self.request_period_s:
            return False
        self._last_request_s = now_s
        return True
