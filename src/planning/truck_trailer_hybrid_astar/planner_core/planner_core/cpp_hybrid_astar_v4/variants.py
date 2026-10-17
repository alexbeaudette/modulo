"""Manoeuvre variants available to V4: the V2 variants plus the reverse S."""

from __future__ import annotations

from planner_core.cpp_hybrid_astar_v2.cascade import MANEUVER_VARIANTS, ManeuverVariant


V4_MANEUVER_VARIANTS = {
    **MANEUVER_VARIANTS,
    # A single reverse leg of three steering sections: the reverse S-curve the
    # parallel escape catalogue found into bays with a free neighbour.
    "r_s_3": ManeuverVariant("R-S", "r_s_3", (-1,), (3,)),
}

__all__ = ["V4_MANEUVER_VARIANTS"]
