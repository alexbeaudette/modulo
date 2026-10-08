"""Immutable forward articulated manoeuvre guides.

This module deliberately has no rolling-runtime dependencies.  It turns an
already validated, complete control-space result into immutable mission
geometry and provides the two read-only operations needed by a rolling
planner: measured-state projection and exact guide-window extraction.
"""

from __future__ import annotations

import math
import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from ..common import PlannerGeometry, trailer_rear_axle_position, wrap_to_pi
from .control_space_lattice import FrenetLatticeStatus
from .reference import FORWARD, REVERSE, FrenetReference


class ManeuverBoundaryClassification(str, Enum):
    GOAL_REACHED = "goal_reached"
    VALIDATED_MANOEUVRE_BOUNDARY = "validated_manoeuvre_boundary"
    INADEQUATE = "inadequate"


@dataclass(frozen=True)
class ForwardArticulatedState:
    x1: float
    y1: float
    psi1: float
    x2: float
    y2: float
    psi2: float

    @property
    def gamma(self) -> float:
        return wrap_to_pi(self.psi1 - self.psi2)


@dataclass(frozen=True)
class ManeuverProjection:
    raw_station: float
    accepted_station: float
    segment_index: int
    fraction: float
    x1: float
    y1: float
    psi1: float
    x2: float
    y2: float
    psi2: float
    gamma: float
    steering: float
    curvature: float
    position_error: float
    heading_error: float
    articulation_error: float


@dataclass(frozen=True)
class MissionGuideWindow:
    reference: FrenetReference
    accepted_station: float
    start_station: float
    planning_end_station: float
    end_station: float
    reaches_terminal_boundary: bool


def _immutable_diagnostic(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _immutable_diagnostic(item))
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_immutable_diagnostic(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(
            sorted((_immutable_diagnostic(item) for item in value), key=repr)
        )
    if isinstance(value, np.ndarray):
        return tuple(_immutable_diagnostic(item) for item in value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _readonly(values: Sequence[float]) -> np.ndarray:
    result = np.asarray(tuple(float(value) for value in values), dtype=float)
    result.setflags(write=False)
    return result


def _wrapped_interpolation(left: float, right: float, fraction: float) -> float:
    return wrap_to_pi(left + fraction * wrap_to_pi(right - left))


@dataclass(frozen=True)
class ArticulatedManeuver:
    """Tuple-backed fixed-direction guide constructed from an accepted plan."""

    states: tuple[ForwardArticulatedState, ...]
    front_steering: tuple[float, ...]
    travel_increments: tuple[float, ...]
    direction: float
    mission_station: tuple[float, ...]
    trailer_trace: tuple[tuple[float, float], ...]
    trailer_heading: tuple[float, ...]
    guide_curvature: tuple[float, ...]
    terminal_state: ForwardArticulatedState
    boundary_classification: ManeuverBoundaryClassification
    source_planner_status: FrenetLatticeStatus
    validation_diagnostics: tuple[tuple[str, Any], ...]

    @property
    def content_digest(self) -> str:
        """Stable digest used to prove that rolling refinement did not mutate it."""

        payload = repr(
            (
                self.states,
                self.front_steering,
                self.travel_increments,
                self.direction,
                self.mission_station,
                self.trailer_trace,
                self.trailer_heading,
                self.guide_curvature,
                self.terminal_state,
                self.boundary_classification.value,
                self.source_planner_status.value,
                self.validation_diagnostics,
            )
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_validated_plan(
        cls,
        states: Sequence[object],
        front_steering: Sequence[float],
        travel_increments: Sequence[float],
        guide_curvature: Sequence[float],
        *,
        geometry: PlannerGeometry,
        source_planner_status: FrenetLatticeStatus,
        boundary_classification: ManeuverBoundaryClassification,
        validation_diagnostics: Mapping[str, Any] | None = None,
        validated_boundary: bool = False,
    ) -> "ArticulatedManeuver":
        status = FrenetLatticeStatus(source_planner_status)
        classification = ManeuverBoundaryClassification(boundary_classification)
        if status is FrenetLatticeStatus.USABLE_PARTIAL:
            raise ValueError("usable_partial cannot construct a mission guide")
        if status not in (
            FrenetLatticeStatus.GOAL_REACHED,
            FrenetLatticeStatus.COMPLETE_HORIZON,
        ):
            raise ValueError("mission guide requires goal_reached or complete_horizon")
        if status is FrenetLatticeStatus.GOAL_REACHED:
            if classification is not ManeuverBoundaryClassification.GOAL_REACHED:
                raise ValueError("goal_reached status requires goal_reached classification")
        elif not (
            validated_boundary
            and classification
            is ManeuverBoundaryClassification.VALIDATED_MANOEUVRE_BOUNDARY
        ):
            raise ValueError(
                "complete_horizon requires a validated manoeuvre boundary"
            )

        source_states = tuple(states)
        steering = tuple(float(value) for value in front_steering)
        increments = tuple(float(value) for value in travel_increments)
        curvature = tuple(float(value) for value in guide_curvature)
        if len(source_states) < 2:
            raise ValueError("mission guide requires at least two states")
        expected_controls = len(source_states) - 1
        if len(steering) != expected_controls or len(increments) != expected_controls:
            raise ValueError("control and travel lengths must equal state count minus one")
        if len(curvature) != len(source_states):
            raise ValueError("curvature length must equal state count")
        if not all(math.isfinite(value) for value in steering + increments + curvature):
            raise ValueError("mission guide controls and geometry must be finite")
        if any(value <= 0.0 for value in increments):
            raise ValueError("mission travel increments must be strictly positive")

        source_directions = {bool(getattr(state, "reverse", False)) for state in source_states}
        if len(source_directions) != 1:
            raise ValueError("R1 mission guide requires one fixed travel direction")
        articulated: list[ForwardArticulatedState] = []
        for state in source_states:
            try:
                x1 = float(state.x1)
                y1 = float(state.y1)
                psi1 = float(state.psi1)
                psi2 = float(state.psi2)
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError("states must provide x1, y1, psi1, and psi2") from exc
            if hasattr(state, "x2") and hasattr(state, "y2"):
                x2, y2 = float(state.x2), float(state.y2)
            else:
                x2, y2 = trailer_rear_axle_position(state, geometry)
            values = (x1, y1, psi1, x2, y2, psi2)
            if not all(math.isfinite(value) for value in values):
                raise ValueError("mission guide states must be finite")
            articulated.append(ForwardArticulatedState(*values))

        station = [0.0]
        for increment in increments:
            station.append(station[-1] + increment)
        if any(right <= left for left, right in zip(station, station[1:])):
            raise ValueError("mission station must be strictly increasing")
        state_tuple = tuple(articulated)
        diagnostics = _immutable_diagnostic(validation_diagnostics or {})
        return cls(
            states=state_tuple,
            front_steering=steering,
            travel_increments=increments,
            direction=REVERSE if source_directions.pop() else FORWARD,
            mission_station=tuple(station),
            trailer_trace=tuple((state.x2, state.y2) for state in state_tuple),
            trailer_heading=tuple(state.psi2 for state in state_tuple),
            guide_curvature=curvature,
            terminal_state=state_tuple[-1],
            boundary_classification=classification,
            source_planner_status=status,
            validation_diagnostics=diagnostics,
        )

    def project_measured_state(
        self,
        measured_state: object,
        *,
        previous_accepted_station: float | None = None,
        maximum_backward_correction: float = 0.25,
        maximum_projection_distance: float = 3.0,
        ambiguity_distance_tolerance: float = 0.05,
    ) -> ManeuverProjection:
        if maximum_backward_correction < 0.0:
            raise ValueError("maximum backward correction must be nonnegative")
        if maximum_projection_distance <= 0.0:
            raise ValueError("maximum projection distance must be positive")
        if ambiguity_distance_tolerance < 0.0:
            raise ValueError("ambiguity tolerance must be nonnegative")
        try:
            mx2, my2 = float(measured_state.x2), float(measured_state.y2)
            mpsi1 = float(measured_state.psi1)
            mpsi2 = float(measured_state.psi2)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("measured state must provide x2, y2, psi1, and psi2") from exc
        if not all(math.isfinite(value) for value in (mx2, my2, mpsi1, mpsi2)):
            raise ValueError("measured state must be finite")
        previous = None if previous_accepted_station is None else float(previous_accepted_station)
        if previous is not None and not (
            math.isfinite(previous)
            and self.mission_station[0] <= previous <= self.mission_station[-1]
        ):
            raise ValueError("previous accepted station is outside the guide domain")

        candidates: list[tuple[float, int, float, float]] = []
        for index, ((x0, y0), (x1, y1)) in enumerate(
            zip(self.trailer_trace[:-1], self.trailer_trace[1:])
        ):
            if previous is not None and (
                self.mission_station[index + 1]
                < previous - maximum_backward_correction - 1.0e-12
            ):
                continue
            dx, dy = x1 - x0, y1 - y0
            length_squared = dx * dx + dy * dy
            if length_squared <= 0.0:
                raise ValueError("mission guide contains a zero-length trailer segment")
            raw_fraction = ((mx2 - x0) * dx + (my2 - y0) * dy) / length_squared
            fraction = min(1.0, max(0.0, raw_fraction))
            px, py = x0 + fraction * dx, y0 + fraction * dy
            distance = math.hypot(mx2 - px, my2 - py)
            candidates.append((distance, index, fraction, raw_fraction))
        if not candidates:
            raise ValueError("projection is outside the hinted guide domain")
        candidates.sort(key=lambda item: (item[0], item[1]))
        distance, index, fraction, raw_fraction = candidates[0]
        if distance > maximum_projection_distance + 1.0e-12:
            raise ValueError("projection is excessively distant from the mission guide")
        segment_length = math.hypot(
            self.trailer_trace[index + 1][0] - self.trailer_trace[index][0],
            self.trailer_trace[index + 1][1] - self.trailer_trace[index][1],
        )
        start_endpoint_residual = max(0.0, -raw_fraction) * segment_length
        tolerable_start_residual = (
            index == 0
            and previous is not None
            and abs(previous - self.mission_station[0]) <= 1.0e-12
            and start_endpoint_residual
            <= maximum_backward_correction + 1.0e-12
        )
        if (
            raw_fraction < -1.0e-9 and not tolerable_start_residual
        ) or raw_fraction > 1.0 + 1.0e-9:
            raise ValueError("projection is outside the mission-guide domain")
        best_station = (
            self.mission_station[index]
            + fraction * self.travel_increments[index]
        )
        ambiguous = []
        for item in candidates[1:]:
            candidate_distance, candidate_index, candidate_fraction, _ = item
            candidate_station = (
                self.mission_station[candidate_index]
                + candidate_fraction * self.travel_increments[candidate_index]
            )
            if (
                candidate_distance <= distance + ambiguity_distance_tolerance
                and abs(candidate_station - best_station) > 1.0
            ):
                ambiguous.append(item)
        if ambiguous:
            raise ValueError("projection is ambiguous between nearby guide segments")

        left_station = self.mission_station[index]
        raw_station = left_station + fraction * self.travel_increments[index]
        accepted_station = (
            raw_station if previous is None else max(previous, raw_station)
        )
        left, right = self.states[index], self.states[index + 1]
        linear = lambda a, b: float(a + fraction * (b - a))
        psi1 = _wrapped_interpolation(left.psi1, right.psi1, fraction)
        psi2 = _wrapped_interpolation(left.psi2, right.psi2, fraction)
        x2 = linear(left.x2, right.x2)
        y2 = linear(left.y2, right.y2)
        gamma = wrap_to_pi(psi1 - psi2)
        steering_right = (
            self.front_steering[index + 1]
            if index + 1 < len(self.front_steering)
            else self.front_steering[index]
        )
        steering = linear(self.front_steering[index], steering_right)
        curvature = linear(
            self.guide_curvature[index], self.guide_curvature[index + 1]
        )
        measured_gamma = wrap_to_pi(mpsi1 - mpsi2)
        return ManeuverProjection(
            raw_station=raw_station,
            accepted_station=accepted_station,
            segment_index=index,
            fraction=fraction,
            x1=linear(left.x1, right.x1),
            y1=linear(left.y1, right.y1),
            psi1=psi1,
            x2=x2,
            y2=y2,
            psi2=psi2,
            gamma=gamma,
            steering=steering,
            curvature=curvature,
            position_error=math.hypot(mx2 - x2, my2 - y2),
            heading_error=abs(wrap_to_pi(mpsi2 - psi2)),
            articulation_error=abs(wrap_to_pi(measured_gamma - gamma)),
        )

    def extract_window(
        self,
        accepted_station: float,
        *,
        prefix_distance: float,
        forward_horizon: float,
        terminal_continuation_distance: float,
        geometric_tail_distance: float,
    ) -> MissionGuideWindow:
        station = float(accepted_station)
        distances = (
            prefix_distance,
            forward_horizon,
            terminal_continuation_distance,
            geometric_tail_distance,
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in distances):
            raise ValueError("guide-window distances must be finite and nonnegative")
        if forward_horizon <= 0.0:
            raise ValueError("forward horizon must be positive")
        if not self.mission_station[0] <= station <= self.mission_station[-1]:
            raise ValueError("accepted station is outside the mission guide")
        start = max(self.mission_station[0], station - prefix_distance)
        planning_end = min(self.mission_station[-1], station + forward_horizon)
        end = min(
            self.mission_station[-1],
            station
            + forward_horizon
            + terminal_continuation_distance
            + geometric_tail_distance,
        )
        boundary_knots = (start, station, planning_end, end)
        knots = sorted(
            {
                *(float(value) for value in boundary_knots),
                *(value for value in self.mission_station if start < value < end),
            }
        )
        knots = [value for value in knots if start <= value <= end]
        if len(knots) < 2 and start == self.mission_station[-1]:
            knots.insert(0, self.mission_station[-2])
        samples = [self._sample_at_station(value) for value in knots]
        reference = FrenetReference(
            x2=_readonly([sample.x2 for sample in samples]),
            y2=_readonly([sample.y2 for sample in samples]),
            station=_readonly(knots),
            psi2=_readonly([sample.psi2 for sample in samples]),
            motion_yaw=_readonly([
                wrap_to_pi(sample.psi2 + (math.pi if self.direction == REVERSE else 0.0))
                for sample in samples
            ]),
            curvature=_readonly([sample.curvature for sample in samples]),
            direction=self.direction,
            x1=_readonly([sample.x1 for sample in samples]),
            y1=_readonly([sample.y1 for sample in samples]),
            front_steering=_readonly([sample.steering for sample in samples]),
            truck_heading=_readonly([sample.psi1 for sample in samples]),
            articulation=_readonly([sample.gamma for sample in samples]),
        )
        return MissionGuideWindow(
            reference=reference,
            accepted_station=station,
            start_station=start,
            planning_end_station=planning_end,
            end_station=end,
            reaches_terminal_boundary=math.isclose(
                end, self.mission_station[-1], abs_tol=1.0e-12
            ),
        )

    def _sample_at_station(self, station: float) -> ManeuverProjection:
        if station == self.mission_station[-1]:
            index, fraction = len(self.states) - 2, 1.0
        else:
            index = max(
                0,
                int(np.searchsorted(self.mission_station, station, side="right") - 1),
            )
            fraction = (
                (station - self.mission_station[index])
                / self.travel_increments[index]
            )
        left, right = self.states[index], self.states[index + 1]
        linear = lambda a, b: float(a + fraction * (b - a))
        psi1 = _wrapped_interpolation(left.psi1, right.psi1, fraction)
        psi2 = _wrapped_interpolation(left.psi2, right.psi2, fraction)
        steering_right = (
            self.front_steering[index + 1]
            if index + 1 < len(self.front_steering)
            else self.front_steering[index]
        )
        return ManeuverProjection(
            raw_station=station,
            accepted_station=station,
            segment_index=index,
            fraction=fraction,
            x1=linear(left.x1, right.x1),
            y1=linear(left.y1, right.y1),
            psi1=psi1,
            x2=linear(left.x2, right.x2),
            y2=linear(left.y2, right.y2),
            psi2=psi2,
            gamma=wrap_to_pi(psi1 - psi2),
            steering=linear(self.front_steering[index], steering_right),
            curvature=linear(
                self.guide_curvature[index], self.guide_curvature[index + 1]
            ),
            position_error=0.0,
            heading_error=0.0,
            articulation_error=0.0,
        )


class ForwardArticulatedManeuver(ArticulatedManeuver):
    """Compatibility wrapper retaining the established forward-only API."""

    @classmethod
    def from_validated_plan(cls, states, *args, **kwargs) -> "ForwardArticulatedManeuver":
        source_states = tuple(states)
        if any(bool(getattr(state, "reverse", False)) for state in source_states):
            raise ValueError("mission guides support forward states only")
        return super().from_validated_plan(source_states, *args, **kwargs)


__all__ = [
    "ArticulatedManeuver",
    "ForwardArticulatedManeuver",
    "ForwardArticulatedState",
    "ManeuverBoundaryClassification",
    "ManeuverProjection",
    "MissionGuideWindow",
]
