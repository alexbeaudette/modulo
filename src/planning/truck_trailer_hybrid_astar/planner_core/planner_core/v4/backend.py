"""Selectable complete-mission planner construction."""

from __future__ import annotations

from typing import Any

from .planner import V4MissionPlanner

PYTHON_V4_BACKEND = "python_v4"
CPP_HYBRID_ASTAR_V1_BACKEND = "cpp_hybrid_astar_v1"
CPP_HYBRID_ASTAR_V2_BACKEND = "cpp_hybrid_astar_v2"
CPP_HYBRID_ASTAR_V4_BACKEND = "cpp_hybrid_astar_v4"
V5_GAUSSIAN_BACKEND = "v5_gaussian"
# Explicit name for the unchanged Gaussian-only cascade next to the new V5.
V5_GAUSSIAN_LEGACY_BACKEND = "v5_gaussian_legacy"
V5_BACKEND = "v5"


def create_v4_mission_planner(
    request,
    *,
    backend: str = PYTHON_V4_BACKEND,
    configuration: Any = None,
    library_path=None,
    circulation=None,
):
    """Build an explicit backend; native selection never silently falls back."""

    normalized = str(backend).strip().lower().replace("-", "_")
    if normalized == V5_BACKEND:
        from planner_core.v5 import V5MissionPlanner

        if library_path is not None:
            raise ValueError("v5 uses the shared Python search and accepts no native library path")
        return V5MissionPlanner(
            request.geometry, request.collision_checker, configuration=configuration,
            circulation=circulation,
        )
    if circulation is not None:
        raise ValueError("circulation maps are only used by the v5 backend")
    if normalized in {V5_GAUSSIAN_BACKEND, V5_GAUSSIAN_LEGACY_BACKEND}:
        from planner_core.v5_gaussian import V5GaussianMissionPlanner

        if library_path is not None:
            raise ValueError("v5-gaussian uses the Python fallback and accepts no native library path")
        return V5GaussianMissionPlanner(
            request.geometry, request.collision_checker, configuration=configuration,
        )
    if normalized in {PYTHON_V4_BACKEND, "python", "v4"}:
        if configuration is None:
            return V4MissionPlanner(request.geometry, request.collision_checker)
        if not isinstance(configuration, dict):
            raise TypeError("Python V4 configuration must be a keyword mapping")
        return V4MissionPlanner(request.geometry, request.collision_checker, **configuration)
    if normalized in {
        CPP_HYBRID_ASTAR_V1_BACKEND,
        "cpp_hybrid_astar",  # Compatibility with pre-V1 experiment manifests.
        "cpp",
        "alex",
    }:
        from planner_core.cpp_hybrid_astar_v1.planner import CppHybridAStarV1MissionPlanner

        return CppHybridAStarV1MissionPlanner(
            request.geometry,
            request.collision_checker,
            configuration=configuration,
            library_path=library_path,
        )
    if normalized == CPP_HYBRID_ASTAR_V2_BACKEND:
        from planner_core.cpp_hybrid_astar_v2 import CppHybridAStarV2MissionPlanner

        return CppHybridAStarV2MissionPlanner(
            request.geometry,
            request.collision_checker,
            configuration=configuration,
            library_path=library_path,
        )
    if normalized == CPP_HYBRID_ASTAR_V4_BACKEND:
        from planner_core.cpp_hybrid_astar_v4 import CppHybridAStarV4MissionPlanner

        return CppHybridAStarV4MissionPlanner(
            request.geometry,
            request.collision_checker,
            configuration=configuration,
            library_path=library_path,
        )
    raise ValueError(
        f"unknown V4 backend {backend!r}; expected {PYTHON_V4_BACKEND!r}, "
        f"{CPP_HYBRID_ASTAR_V1_BACKEND!r}, {CPP_HYBRID_ASTAR_V2_BACKEND!r}, "
        f"{CPP_HYBRID_ASTAR_V4_BACKEND!r}, {V5_GAUSSIAN_BACKEND!r} "
        f"({V5_GAUSSIAN_LEGACY_BACKEND!r}), or {V5_BACKEND!r}"
    )


__all__ = [
    "CPP_HYBRID_ASTAR_V1_BACKEND", "CPP_HYBRID_ASTAR_V2_BACKEND",
    "CPP_HYBRID_ASTAR_V4_BACKEND", "V5_BACKEND", "V5_GAUSSIAN_BACKEND", "V5_GAUSSIAN_LEGACY_BACKEND",
    "PYTHON_V4_BACKEND", "create_v4_mission_planner",
]
