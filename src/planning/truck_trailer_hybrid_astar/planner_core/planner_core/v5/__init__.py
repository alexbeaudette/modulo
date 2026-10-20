"""V5 yard planner: circulation stage, direct R/FR manoeuvres, Hybrid A*.

An explicitly selected research backend (``backend="v5"``). The earlier
Gaussian-only cascade remains available unchanged as ``planner_core.v5_gaussian``
(backend ``"v5_gaussian"``, alias ``"v5_gaussian_legacy"``).
"""

from .circulation import CirculationMap, ParkingSpace, circulation_map_from_yard
from .config import (
    V5_MODES,
    V5ApproachConfig,
    V5Config,
    V5DirectConnectorConfig,
    V5FallbackConfig,
    V5LaneConfig,
    V5RefinementConfig,
    V5StageToggles,
    V5TimingConfig,
    config_for_mode,
)
from .goals import AnyGearGoalRegion
from .planner import ParkingStart, V5MissionPlanner, V5PlanResult
from .seeds import SeedCache

V5_BACKEND = "v5"

__all__ = [
    "AnyGearGoalRegion", "CirculationMap", "ParkingSpace", "ParkingStart", "SeedCache", "V5ApproachConfig",
    "V5Config", "V5DirectConnectorConfig", "V5FallbackConfig", "V5LaneConfig", "V5MissionPlanner", "V5PlanResult",
    "V5RefinementConfig", "V5StageToggles", "V5TimingConfig", "V5_BACKEND", "V5_MODES",
    "circulation_map_from_yard", "config_for_mode",
]
