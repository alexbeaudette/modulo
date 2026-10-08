"""V5 Gaussian: standalone-style shooting with shared mission validation."""

from .config import V5GaussianConfig
from .planner import V5GaussianMissionPlanner, V5GaussianPlanResult

V5_GAUSSIAN_BACKEND = "v5_gaussian"

__all__ = [
    "V5_GAUSSIAN_BACKEND", "V5GaussianConfig", "V5GaussianMissionPlanner", "V5GaussianPlanResult",
]
