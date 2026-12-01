"""Receipt-time watchdog for the shared pedestrian supervisor JSON contract."""
from dataclasses import dataclass
import json
import math
import time


@dataclass(frozen=True)
class Decision:
    state: str
    speed_limit_mps: float
    stop_requested: bool


class PedestrianDecisionInput:
    """Invalid messages revoke the preceding permission immediately."""

    STATES = frozenset(("CRUISE", "SLOWING", "BRAKING", "HOLD", "REPLANNING",
                        "BLOCKED", "RESUMING", "STOPPING", "STOPPED", "CLEARING", "DISABLED"))

    def __init__(self, timeout=0.3, clock=time.monotonic):
        if isinstance(timeout, bool) or not math.isfinite(timeout) or not 0 < timeout <= .3:
            raise ValueError("pedestrian decision timeout must be finite, positive and <= 0.3 s")
        self.timeout, self.clock = timeout, clock
        self.received_at = self.decision = None

    def receive(self, payload):
        self.received_at = self.decision = None
        try:
            value = json.loads(payload)
            if not isinstance(value, dict) or value.get("schema") != "agilex.pedestrian_decision.v1":
                return
            state, limit, stop = value["state"], value["speed_limit_mps"], value["stop_requested"]
            if (not isinstance(state, str) or state not in self.STATES or
                    isinstance(limit, bool) or not isinstance(limit, (int, float)) or
                    not math.isfinite(limit) or limit < 0 or not isinstance(stop, bool)):
                return
            self.decision = Decision(state, float(limit), stop)
            if (value.get('enabled', True) is not True or state == 'DISABLED'
                    or value.get('source_fresh', True) is not True
                    or state in ('BRAKING', 'HOLD', 'REPLANNING', 'BLOCKED', 'STOPPING', 'STOPPED')):
                self.decision = Decision('STOPPED', 0.0, True)
            self.received_at = self.clock()
        except (KeyError, TypeError, ValueError, OverflowError):
            return

    def current(self):
        if self.received_at is None or not 0 <= self.clock() - self.received_at <= self.timeout:
            return Decision("STOPPED", 0.0, True)
        return self.decision


def install_guard(node):
    """Install the same volatile receipt watchdog at every command owner."""
    from std_msgs.msg import String
    defaults = dict(pedestrian_safety_enabled=False,
                    pedestrian_decision_topic='/safety/pedestrian/decision',
                    pedestrian_decision_timeout_s=0.3)
    for name, value in defaults.items():
        node.declare_parameter(name, value)
    enabled = bool(node.get_parameter('pedestrian_safety_enabled').value)
    guard = PedestrianDecisionInput(float(node.get_parameter('pedestrian_decision_timeout_s').value))
    if enabled:
        node.create_subscription(String, node.get_parameter('pedestrian_decision_topic').value,
                                 lambda msg: guard.receive(msg.data), 1)
    return enabled, guard


def limit_command(command, measured_steering, decision):
    """Final publication gate; re-read the watchdog after every solve."""
    speed, steer = command
    if decision.stop_requested or decision.speed_limit_mps == 0:
        return 0.0, measured_steering if math.isfinite(measured_steering) else 0.0
    return math.copysign(min(abs(speed), decision.speed_limit_mps), speed), steer
