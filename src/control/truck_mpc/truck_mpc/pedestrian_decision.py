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
        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("pedestrian decision timeout must be finite and positive")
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
            self.received_at = self.clock()
        except (KeyError, TypeError, ValueError, OverflowError):
            return

    def current(self):
        if self.received_at is None or not 0 <= self.clock() - self.received_at <= self.timeout:
            return Decision("STOPPED", 0.0, True)
        return self.decision
