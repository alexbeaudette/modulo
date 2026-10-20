"""Authoritative truck-trailer planning geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PlannerGeometry:
    """Truck-trailer geometry used by propagation and collision checks."""

    truck_wheelbase: float = 2.95
    hitch_offset: float = 0.127
    trailer_wheelbase: float = 8.0
    truck_width: float = 2.49
    truck_front_overhang: float = 1.35
    truck_rear_overhang: float = 0.81
    trailer_width: float = 2.54
    trailer_front_overhang: float = 0.395
    trailer_rear_overhang: float = 0.51
    collision_margin: float = 0.10

    def __post_init__(self) -> None:
        positive_lengths = {
            "truck_wheelbase": self.truck_wheelbase,
            "hitch_offset": self.hitch_offset,
            "trailer_wheelbase": self.trailer_wheelbase,
            "truck_width": self.truck_width,
            "truck_front_overhang": self.truck_front_overhang,
            "truck_rear_overhang": self.truck_rear_overhang,
            "trailer_width": self.trailer_width,
            "trailer_front_overhang": self.trailer_front_overhang,
            "trailer_rear_overhang": self.trailer_rear_overhang,
        }
        for name, value in positive_lengths.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite positive number")
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            isinstance(self.collision_margin, bool)
            or not isinstance(self.collision_margin, (int, float))
            or not math.isfinite(self.collision_margin)
            or self.collision_margin < 0.0
        ):
            raise ValueError("collision_margin must be finite and nonnegative")
