"""Single-source physical authorities for the frozen planner baseline."""

from __future__ import annotations

import math


# Keep this literal so serialized configurations reproduce the user-selected
# physical limit exactly.
HARD_ARTICULATION_LIMIT_RAD = 1.3962634015954636
HARD_ARTICULATION_LIMIT_DEG = 80.0

# Physical curb/obstacle fillets used by occupancy, collision, and map display.
T_INTERSECTION_PHYSICAL_INNER_CORNER_RADIUS_M = 2.0

# Independent lane-graph and Frenet-reference topology radius.
T_INTERSECTION_REFERENCE_TURN_RADIUS_M = 6.0

HIGH_CAPABILITY_STEERING_TARGET_DEGREES = tuple(range(-30, 31, 5))
HIGH_CAPABILITY_STEERING_TARGETS_RAD = tuple(
    math.radians(value) for value in HIGH_CAPABILITY_STEERING_TARGET_DEGREES
)

# Conservative Frenet candidate-generation envelope only, never a physical or
# replay-validity limit.
FRENET_SEARCH_ARTICULATION_ENVELOPE_RAD = 1.05


__all__ = [
    "FRENET_SEARCH_ARTICULATION_ENVELOPE_RAD",
    "HARD_ARTICULATION_LIMIT_DEG",
    "HARD_ARTICULATION_LIMIT_RAD",
    "HIGH_CAPABILITY_STEERING_TARGET_DEGREES",
    "HIGH_CAPABILITY_STEERING_TARGETS_RAD",
    "T_INTERSECTION_PHYSICAL_INNER_CORNER_RADIUS_M",
    "T_INTERSECTION_REFERENCE_TURN_RADIUS_M",
]
