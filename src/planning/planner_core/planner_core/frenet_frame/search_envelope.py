"""Computational search-envelope limits for the forward Frenet lattice."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FrenetSearchEnvelope:
    """Optional limits used to prune plausible but unhelpful search states.

    These are computational limits, not physical validity constraints.  A
    ``None`` value disables the corresponding limit.
    """

    maximum_abs_truck_lateral_error: float | None = None
    maximum_abs_trailer_lateral_error: float | None = None
    maximum_abs_truck_heading_error: float | None = None
    maximum_abs_trailer_heading_error: float | None = None
    frenet_search_articulation_envelope: float | None = None

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be finite and positive or None")

    def invalid_reason(self, metrics: object) -> str | None:
        """Return the first deterministic envelope violation, if any."""

        checks = (
            (
                "truck_lateral_envelope_exceeded",
                "truck_lateral_error",
                self.maximum_abs_truck_lateral_error,
            ),
            (
                "trailer_lateral_envelope_exceeded",
                "trailer_lateral_error",
                self.maximum_abs_trailer_lateral_error,
            ),
            (
                "truck_heading_envelope_exceeded",
                "truck_heading_error",
                self.maximum_abs_truck_heading_error,
            ),
            (
                "trailer_heading_envelope_exceeded",
                "trailer_heading_error",
                self.maximum_abs_trailer_heading_error,
            ),
            (
                "frenet_search_articulation_envelope_exceeded",
                "articulation",
                self.frenet_search_articulation_envelope,
            ),
        )
        for reason, attribute, limit in checks:
            if limit is not None and abs(float(getattr(metrics, attribute))) > limit:
                return reason
        return None


__all__ = ["FrenetSearchEnvelope"]
