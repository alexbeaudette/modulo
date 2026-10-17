"""Planner-independent set-valued parking terminal contract."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, ClassVar, Mapping

from .angles import wrap_to_pi
from .collision import (
    ArticulatedFootprintCorners,
    OccupancyGridCollisionChecker,
    articulated_footprint_corners,
)
from .geometry import PlannerGeometry
from .state import PlannerState, trailer_rear_axle_position


PARKING_POSITION_MARGIN_M = 0.5
PARKING_ARTICULATION_LIMIT_RAD = 0.17453292519943295
PHYSICAL_STEERING_LIMIT_RAD = math.radians(30.0)
PARKING_ORIENTATION_POLICY_EITHER = "either_polarity"
PARKING_ORIENTATION_POLICY_NOMINAL = "nominal_polarity"
PARKING_ORIENTATION_POLICY = PARKING_ORIENTATION_POLICY_NOMINAL


@dataclass(frozen=True)
class ParkingEnvelope:
    """Axis-aligned bounds in the nominal parking-local frame."""

    minimum_longitudinal: float
    maximum_longitudinal: float
    minimum_lateral: float
    maximum_lateral: float


@dataclass(frozen=True)
class ParkingContainment:
    truck_contained: bool
    trailer_contained: bool
    front_free_margin: float
    rear_free_margin: float
    left_free_margin: float
    right_free_margin: float


@dataclass(frozen=True)
class ParkingNominalPoseQuality:
    longitudinal_offset: float
    lateral_offset: float
    truck_yaw_error: float
    trailer_yaw_error: float
    articulation: float
    steering: float


@dataclass(frozen=True)
class ParkingGoalEvaluation:
    parking_region_reached: bool
    containment: ParkingContainment
    arrival_direction_ok: bool
    truck_orientation_ok: bool
    trailer_orientation_ok: bool
    articulation_ok: bool
    steering_ok: bool
    stopped_ok: bool
    map_collision_free: bool
    map_collision_reason: str
    nominal_pose_quality: ParkingNominalPoseQuality
    rejection_reasons: tuple[str, ...]

    @property
    def rejection_reason(self) -> str:
        return ",".join(self.rejection_reasons)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParkingGoalRegion:
    """Reusable parking envelope and complete hard terminal evaluation."""

    SCHEMA: ClassVar[str] = "truck_trailer_parking_goal_region/v3"

    nominal_state: PlannerState
    geometry: PlannerGeometry
    requested_arrival_direction: int
    front_margin: float = PARKING_POSITION_MARGIN_M
    rear_margin: float = PARKING_POSITION_MARGIN_M
    left_margin: float = PARKING_POSITION_MARGIN_M
    right_margin: float = PARKING_POSITION_MARGIN_M
    maximum_abs_articulation: float = PARKING_ARTICULATION_LIMIT_RAD
    maximum_abs_steering: float = PHYSICAL_STEERING_LIMIT_RAD
    containment_tolerance: float = 1.0e-9
    parking_orientation_policy: str = PARKING_ORIENTATION_POLICY

    def __post_init__(self) -> None:
        if self.requested_arrival_direction not in (-1, 1):
            raise ValueError("requested_arrival_direction must be +1 or -1")
        positive = (
            self.front_margin,
            self.rear_margin,
            self.left_margin,
            self.right_margin,
            self.maximum_abs_articulation,
            self.maximum_abs_steering,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("parking margins and angular limits must be finite and positive")
        if not math.isfinite(self.containment_tolerance) or self.containment_tolerance < 0.0:
            raise ValueError("containment_tolerance must be finite and nonnegative")
        if self.parking_orientation_policy not in {
            PARKING_ORIENTATION_POLICY_EITHER,
            PARKING_ORIENTATION_POLICY_NOMINAL,
        }:
            raise ValueError("unsupported parking orientation policy")

    @property
    def parking_yaw(self) -> float:
        return self.nominal_state.psi2

    @property
    def state(self) -> PlannerState:
        """Compatibility alias used only as the nominal guidance target."""

        return self.nominal_state

    @property
    def requested_direction(self) -> int:
        """Compatibility alias for existing direction-aware planner guidance."""

        return self.requested_arrival_direction

    # These compatibility values preserve the v2 nominal-pose guidance and
    # diagnostic ranking. They are deliberately not consulted by evaluate(),
    # whose hard validity is defined solely by the parking-region contract.
    @property
    def terminal_steering(self) -> float:
        return 0.0

    @property
    def require_terminal_steering(self) -> bool:
        return False

    @property
    def position_tolerance(self) -> float:
        return 0.75

    @property
    def truck_yaw_tolerance(self) -> float:
        return math.radians(7.5)

    @property
    def trailer_yaw_tolerance(self) -> float:
        return math.radians(7.5)

    @property
    def steering_tolerance(self) -> float:
        return math.radians(10.0)

    @property
    def envelope(self) -> ParkingEnvelope:
        footprint = articulated_footprint_corners(self.nominal_state, self.geometry)
        local = tuple(self._to_local(point) for point in (*footprint.truck, *footprint.trailer))
        longitudinal = tuple(point[0] for point in local)
        lateral = tuple(point[1] for point in local)
        return ParkingEnvelope(
            min(longitudinal) - self.rear_margin,
            max(longitudinal) + self.front_margin,
            min(lateral) - self.right_margin,
            max(lateral) + self.left_margin,
        )

    @property
    def envelope_polygon(self) -> tuple[tuple[float, float], ...]:
        bounds = self.envelope
        return tuple(
            self._to_world(point)
            for point in (
                (bounds.maximum_longitudinal, bounds.maximum_lateral),
                (bounds.maximum_longitudinal, bounds.minimum_lateral),
                (bounds.minimum_longitudinal, bounds.minimum_lateral),
                (bounds.minimum_longitudinal, bounds.maximum_lateral),
            )
        )

    def evaluate(
        self,
        state: PlannerState,
        *,
        steering: float,
        arrival_direction: int,
        stopped: bool,
        collision_checker: OccupancyGridCollisionChecker,
    ) -> ParkingGoalEvaluation:
        if arrival_direction not in (-1, 1):
            raise ValueError("arrival_direction must be +1 or -1")
        if not isinstance(stopped, bool):
            raise TypeError("stopped must be bool")
        if not math.isfinite(steering):
            raise ValueError("steering must be finite")

        footprints = articulated_footprint_corners(state, self.geometry)
        containment = self._containment(footprints)
        map_reason = collision_checker.state_map_collision_reason(state, self.geometry)
        arrival_ok = arrival_direction == self.requested_arrival_direction
        articulation_ok = abs(state.gamma) <= self.maximum_abs_articulation + 1.0e-12
        steering_ok = abs(steering) <= self.maximum_abs_steering + 1.0e-12
        quality = self._quality(state, steering)
        if self.parking_orientation_policy == PARKING_ORIENTATION_POLICY_NOMINAL:
            truck_orientation_ok = abs(quality.truck_yaw_error) < math.pi / 2.0
            trailer_orientation_ok = abs(quality.trailer_yaw_error) < math.pi / 2.0
        else:
            truck_orientation_ok = True
            trailer_orientation_ok = True
        failures = []
        if not containment.truck_contained:
            failures.append("truck_not_contained")
        if not containment.trailer_contained:
            failures.append("trailer_not_contained")
        if map_reason is not None:
            failures.append("map_collision")
        if not stopped:
            failures.append("terminal_not_stopped")
        if not arrival_ok:
            failures.append("arrival_direction_mismatch")
        if not truck_orientation_ok:
            failures.append("truck_orientation_mismatch")
        if not trailer_orientation_ok:
            failures.append("trailer_orientation_mismatch")
        if not articulation_ok:
            failures.append("parking_articulation_limit_exceeded")
        if not steering_ok:
            failures.append("physical_steering_limit_exceeded")
        return ParkingGoalEvaluation(
            parking_region_reached=not failures,
            containment=containment,
            arrival_direction_ok=arrival_ok,
            truck_orientation_ok=truck_orientation_ok,
            trailer_orientation_ok=trailer_orientation_ok,
            articulation_ok=articulation_ok,
            steering_ok=steering_ok,
            stopped_ok=stopped,
            map_collision_free=map_reason is None,
            map_collision_reason=map_reason or "",
            nominal_pose_quality=quality,
            rejection_reasons=tuple(failures),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "nominal_state": asdict(self.nominal_state),
            "geometry": asdict(self.geometry),
            "requested_arrival_direction": self.requested_arrival_direction,
            "margins": {
                "front": self.front_margin,
                "rear": self.rear_margin,
                "left": self.left_margin,
                "right": self.right_margin,
            },
            "maximum_abs_articulation": self.maximum_abs_articulation,
            "maximum_abs_steering": self.maximum_abs_steering,
            "containment_tolerance": self.containment_tolerance,
            "envelope": asdict(self.envelope),
            "envelope_polygon": [list(point) for point in self.envelope_polygon],
            "parking_axis_semantics": "nominal_trailer_body_heading",
            "parking_orientation_policy": self.parking_orientation_policy,
            "footprint_semantics": "collision_margin_inflated_complete_body_rectangles",
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ParkingGoalRegion":
        schema = payload.get("schema")
        legacy_schemas = {
            "truck_trailer_parking_goal_region/v1",
            "truck_trailer_parking_goal_region/v2",
        }
        if schema not in {*legacy_schemas, cls.SCHEMA}:
            raise ValueError("unsupported parking goal region schema")
        orientation_policy = payload.get(
            "parking_orientation_policy", PARKING_ORIENTATION_POLICY_EITHER
        )
        if schema == "truck_trailer_parking_goal_region/v1" and (
            "parking_orientation_policy" in payload
        ):
            raise ValueError("schema v1 must not declare a parking orientation policy")
        if schema == "truck_trailer_parking_goal_region/v2" and (
            orientation_policy != PARKING_ORIENTATION_POLICY_EITHER
        ):
            raise ValueError("schema v2 requires either_polarity")
        if orientation_policy not in {
            PARKING_ORIENTATION_POLICY_EITHER,
            PARKING_ORIENTATION_POLICY_NOMINAL,
        }:
            raise ValueError("unsupported parking orientation policy")
        margins = payload["margins"]
        result = cls(
            nominal_state=PlannerState(**payload["nominal_state"]),
            geometry=PlannerGeometry(**payload["geometry"]),
            requested_arrival_direction=int(payload["requested_arrival_direction"]),
            front_margin=float(margins["front"]),
            rear_margin=float(margins["rear"]),
            left_margin=float(margins["left"]),
            right_margin=float(margins["right"]),
            maximum_abs_articulation=float(payload["maximum_abs_articulation"]),
            maximum_abs_steering=float(payload["maximum_abs_steering"]),
            containment_tolerance=float(payload["containment_tolerance"]),
            parking_orientation_policy=str(orientation_policy),
        )
        saved_envelope = ParkingEnvelope(**payload["envelope"])
        if saved_envelope != result.envelope:
            raise ValueError("serialized parking envelope disagrees with its construction rule")
        return result

    def _containment(self, footprints: ArticulatedFootprintCorners) -> ParkingContainment:
        bounds = self.envelope
        truck = tuple(self._to_local(point) for point in footprints.truck)
        trailer = tuple(self._to_local(point) for point in footprints.trailer)
        union = (*truck, *trailer)
        tolerance = self.containment_tolerance

        def contained(points: tuple[tuple[float, float], ...]) -> bool:
            return all(
                bounds.minimum_longitudinal - tolerance <= longitudinal <= bounds.maximum_longitudinal + tolerance
                and bounds.minimum_lateral - tolerance <= lateral <= bounds.maximum_lateral + tolerance
                for longitudinal, lateral in points
            )

        minimum_longitudinal = min(point[0] for point in union)
        maximum_longitudinal = max(point[0] for point in union)
        minimum_lateral = min(point[1] for point in union)
        maximum_lateral = max(point[1] for point in union)
        return ParkingContainment(
            truck_contained=contained(truck),
            trailer_contained=contained(trailer),
            front_free_margin=bounds.maximum_longitudinal - maximum_longitudinal,
            rear_free_margin=minimum_longitudinal - bounds.minimum_longitudinal,
            left_free_margin=bounds.maximum_lateral - maximum_lateral,
            right_free_margin=minimum_lateral - bounds.minimum_lateral,
        )

    def _quality(self, state: PlannerState, steering: float) -> ParkingNominalPoseQuality:
        x2, y2 = trailer_rear_axle_position(state, self.geometry)
        nominal_x2, nominal_y2 = trailer_rear_axle_position(self.nominal_state, self.geometry)
        offset = self._vector_to_local(x2 - nominal_x2, y2 - nominal_y2)
        return ParkingNominalPoseQuality(
            longitudinal_offset=offset[0],
            lateral_offset=offset[1],
            truck_yaw_error=wrap_to_pi(state.psi1 - self.parking_yaw),
            trailer_yaw_error=wrap_to_pi(state.psi2 - self.parking_yaw),
            articulation=state.gamma,
            steering=steering,
        )

    def _origin(self) -> tuple[float, float]:
        return trailer_rear_axle_position(self.nominal_state, self.geometry)

    def _vector_to_local(self, dx: float, dy: float) -> tuple[float, float]:
        cosine, sine = math.cos(self.parking_yaw), math.sin(self.parking_yaw)
        return cosine * dx + sine * dy, -sine * dx + cosine * dy

    def _to_local(self, point: tuple[float, float]) -> tuple[float, float]:
        origin_x, origin_y = self._origin()
        return self._vector_to_local(point[0] - origin_x, point[1] - origin_y)

    def _to_world(self, point: tuple[float, float]) -> tuple[float, float]:
        origin_x, origin_y = self._origin()
        cosine, sine = math.cos(self.parking_yaw), math.sin(self.parking_yaw)
        return (
            origin_x + cosine * point[0] - sine * point[1],
            origin_y + sine * point[0] + cosine * point[1],
        )


__all__ = [
    "PARKING_ARTICULATION_LIMIT_RAD",
    "PARKING_POSITION_MARGIN_M",
    "PARKING_ORIENTATION_POLICY",
    "PARKING_ORIENTATION_POLICY_EITHER",
    "PARKING_ORIENTATION_POLICY_NOMINAL",
    "PHYSICAL_STEERING_LIMIT_RAD",
    "ParkingContainment",
    "ParkingEnvelope",
    "ParkingGoalEvaluation",
    "ParkingGoalRegion",
    "ParkingNominalPoseQuality",
]
