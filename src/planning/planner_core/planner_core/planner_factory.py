"""Planner construction helpers."""

from __future__ import annotations

from .frenet_frame import FrenetParameters, FrenetPlanner
from .hybrid_astar import HybridAStar, HybridAStarParameters, PlannerGeometry
from .lane_graph_global_planner import LaneGraphGlobalPlanner, LaneGraphParameters


def create_planner(
    planner_type: str = "hybrid_astar",
    geometry: PlannerGeometry | None = None,
    *,
    hybrid_parameters: HybridAStarParameters | None = None,
    frenet_parameters: FrenetParameters | None = None,
    lane_graph_config=None,
    lane_graph_parameters: LaneGraphParameters | None = None,
):
    """Create a planner by configuration name."""

    normalized = str(planner_type).strip().lower().replace("-", "_")
    if normalized in ("hybrid_astar", "hybrid_a_star"):
        if geometry is None:
            raise ValueError("geometry is required for HybridAStar")
        return HybridAStar(hybrid_parameters or HybridAStarParameters(), geometry)
    if normalized in ("frenet", "frenet_frame"):
        return FrenetPlanner(frenet_parameters)
    if normalized == "lane_graph":
        if lane_graph_config is None:
            raise ValueError("lane_graph_config is required for LaneGraphGlobalPlanner")
        return LaneGraphGlobalPlanner(lane_graph_config, lane_graph_parameters)
    raise ValueError(
        f"unknown planner type '{planner_type}'; expected "
        "'hybrid_astar', 'frenet', or 'lane_graph'"
    )


def create_local_planner(
    planner_type: str = "hybrid_astar",
    *,
    geometry: PlannerGeometry | None = None,
    hybrid_parameters: HybridAStarParameters | None = None,
    frenet_parameters: FrenetParameters | None = None,
):
    """Create a local planner while preserving Hybrid A* as the default."""

    return create_planner(
        planner_type,
        geometry,
        hybrid_parameters=hybrid_parameters,
        frenet_parameters=frenet_parameters,
    )
