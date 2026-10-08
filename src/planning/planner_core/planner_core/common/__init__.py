"""Shared, planner-independent planning infrastructure."""

from .angles import angle_difference, wrap_to_pi
from .collision import (
    ArticulatedClearance,
    ArticulatedFootprintCorners,
    CollisionCheckStatistics,
    CollisionConfig,
    OccupancyGridCollisionChecker,
    OrientedFootprintRectangle,
    articulated_footprint_corners,
    articulated_footprint_rectangles,
    is_state_collision_free,
    oriented_rectangle_corners,
)
from .geometry import PlannerGeometry
from .configuration_space_collision import (
    ConfigurationClassification,
    ConfigurationLookupStatistics,
    OrientationIndexedCollisionChecker,
    OrientationIndexedFootprintLookup,
)
from .kinematics import propagate_curvature, propagate_steering
from .occupancy import GridMap, world_to_grid
from .parking_goal import (
    PARKING_ARTICULATION_LIMIT_RAD,
    PARKING_ORIENTATION_POLICY,
    PARKING_ORIENTATION_POLICY_EITHER,
    PARKING_ORIENTATION_POLICY_NOMINAL,
    PARKING_POSITION_MARGIN_M,
    PHYSICAL_STEERING_LIMIT_RAD,
    ParkingContainment,
    ParkingEnvelope,
    ParkingGoalEvaluation,
    ParkingGoalRegion,
    ParkingNominalPoseQuality,
)
from .state import (
    PlannerState,
    hitch_position,
    trailer_rear_axle_position,
)

__all__ = [
    "ArticulatedClearance",
    "ArticulatedFootprintCorners",
    "CollisionConfig",
    "CollisionCheckStatistics",
    "ConfigurationClassification",
    "ConfigurationLookupStatistics",
    "GridMap",
    "OccupancyGridCollisionChecker",
    "OrientedFootprintRectangle",
    "OrientationIndexedCollisionChecker",
    "OrientationIndexedFootprintLookup",
    "PlannerGeometry",
    "PlannerState",
    "PARKING_ARTICULATION_LIMIT_RAD",
    "PARKING_ORIENTATION_POLICY",
    "PARKING_ORIENTATION_POLICY_EITHER",
    "PARKING_ORIENTATION_POLICY_NOMINAL",
    "PARKING_POSITION_MARGIN_M",
    "PHYSICAL_STEERING_LIMIT_RAD",
    "ParkingContainment",
    "ParkingEnvelope",
    "ParkingGoalEvaluation",
    "ParkingGoalRegion",
    "ParkingNominalPoseQuality",
    "angle_difference",
    "articulated_footprint_corners",
    "articulated_footprint_rectangles",
    "hitch_position",
    "is_state_collision_free",
    "oriented_rectangle_corners",
    "propagate_curvature",
    "propagate_steering",
    "trailer_rear_axle_position",
    "world_to_grid",
    "wrap_to_pi",
]
