"""Hybrid A* planner package with compatibility exports."""

from . import planner as _planner
from .planner import (
    HybridAStar,
    HybridAStarParameters,
    PathValidationResult,
    ReferencePathDiagnostic,
    SearchDiagnostics,
    _SearchNode,
)
from .reeds_shepp import ReedsSheppPath, ReedsSheppState, ReedsSheppStateSpace
from ..common import (
    GridMap,
    PlannerGeometry,
    PlannerState,
    angle_difference,
    wrap_to_pi,
)

# Existing tests and downstream diagnostics patch this module path.
time = _planner.time

__all__ = [
    "GridMap",
    "HybridAStar",
    "HybridAStarParameters",
    "PathValidationResult",
    "PlannerGeometry",
    "PlannerState",
    "ReedsSheppPath",
    "ReedsSheppState",
    "ReedsSheppStateSpace",
    "ReferencePathDiagnostic",
    "SearchDiagnostics",
    "angle_difference",
    "wrap_to_pi",
]
