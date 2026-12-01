"""Retained-goal planner heartbeat protocol; contains no controller policy."""
import math
import time


class PlannerGate:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.received_at = None
        self.generation = 0
        self.hold = True
        self.boxes = ()

    def receive(self, values):
        self.received_at = None
        try:
            if (len(values) < 3 or len(values) > 4099 or (len(values)-3) % 4
                    or not all(math.isfinite(v) for v in values)
                    or values[0] != 1 or values[1] not in (0, 1)
                    or not self.generation <= values[2] <= 2**53-1
                    or int(values[2]) != values[2]
                    or (values[2] > self.generation and values[1] != 1)):
                return
            boxes = tuple(tuple(values[i:i+4]) for i in range(3, len(values), 4))
            if any(abs(v) > 1e6 for b in boxes for v in b) or any(
                    b[0] > b[2] or b[1] > b[3] for b in boxes):
                return
            self.generation, self.hold, self.boxes = int(values[2]), bool(values[1]), boxes
            self.received_at = self.clock()
        except (TypeError, ValueError, OverflowError):
            return

    def fresh(self):
        return self.received_at is not None and 0 <= self.clock()-self.received_at <= .3

    def holding(self):
        return not self.fresh() or self.hold


def overlay_polygons(boxes, resolution):
    """Expand half a cell so centre rasterizers occupy every touched cell."""
    pad = resolution/2+1e-9
    return tuple(((a-pad, b-pad), (c+pad, b-pad), (c+pad, d+pad), (a-pad, d+pad))
                 for a, b, c, d in boxes)
