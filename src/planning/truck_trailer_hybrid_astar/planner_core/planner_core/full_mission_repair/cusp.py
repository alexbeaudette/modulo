"""Direction-neutral major-cusp proposals for structured mission planning.

This module deliberately stops at proposal generation.  A tractor
Reeds--Shepp path proposes a direction-switch configuration, but the resulting
articulated prefix is replayed with the shared physical model before the cusp
is exposed to fixed-direction segment connectors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..common import (
    OccupancyGridCollisionChecker,
    PlannerGeometry,
    PlannerState,
    trailer_rear_axle_position,
    wrap_to_pi,
)
from ..frenet_frame.edge_rollout import rollout_transition_edge
from ..hybrid_astar.reeds_shepp import ReedsSheppPath, ReedsSheppStateSpace
from .types import MissionTrajectory, build_mission_trajectory


FORWARD = 1
REVERSE = -1


def _direction(value: int) -> int:
    if isinstance(value, bool) or value not in (FORWARD, REVERSE):
        raise ValueError("direction must be +1 (forward) or -1 (reverse)")
    return int(value)


@dataclass(frozen=True)
class CuspState:
    """One physical configuration with distinct motion state on each side.

    Unlike :class:`PlannerState`, this type has no active ``reverse`` flag.
    The two direction-bearing planner views are constructed only when a
    fixed-direction connector is invoked.
    """

    x1: float
    y1: float
    psi1: float
    x2: float
    y2: float
    psi2: float
    incoming_direction: int
    incoming_steering: float
    outgoing_direction: int
    outgoing_steering: float
    stationary_duration: float

    def __post_init__(self) -> None:
        values = (
            self.x1,
            self.y1,
            self.psi1,
            self.x2,
            self.y2,
            self.psi2,
            self.incoming_steering,
            self.outgoing_steering,
            self.stationary_duration,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("cusp state values must be finite")
        _direction(self.incoming_direction)
        _direction(self.outgoing_direction)
        if self.incoming_direction == self.outgoing_direction:
            raise ValueError("a cusp must change travel direction")
        if self.stationary_duration < 0.0:
            raise ValueError("stationary duration must be nonnegative")

    @property
    def articulation(self) -> float:
        return wrap_to_pi(self.psi1 - self.psi2)

    def planner_view(self, direction: int) -> PlannerState:
        """Return a direction-bearing view without changing configuration."""

        requested = _direction(direction)
        if requested not in (self.incoming_direction, self.outgoing_direction):
            raise ValueError("requested direction is not a side of this cusp")
        return PlannerState(
            self.x1,
            self.y1,
            self.psi1,
            self.psi2,
            reverse=requested == REVERSE,
        )

    def incoming_view(self) -> PlannerState:
        return self.planner_view(self.incoming_direction)

    def outgoing_view(self) -> PlannerState:
        return self.planner_view(self.outgoing_direction)

    def geometry_residual(self, geometry: PlannerGeometry) -> float:
        """Maximum stored-versus-derived trailer-position disagreement."""

        derived = trailer_rear_axle_position(self.incoming_view(), geometry)
        return max(abs(derived[0] - self.x2), abs(derived[1] - self.y2))


@dataclass(frozen=True)
class CuspProposal:
    """One deterministic analytic proposal and its articulated reconstruction."""

    proposal_id: int
    source: str
    family: tuple[str, ...]
    signed_segment_lengths: tuple[float, ...]
    total_length: float
    cusp: CuspState | None
    incoming_reconstruction: MissionTrajectory | None
    reconstruction_valid: bool
    rejection_reason: str

    def __post_init__(self) -> None:
        if self.proposal_id <= 0:
            raise ValueError("proposal_id must be positive")
        if not math.isfinite(self.total_length) or self.total_length < 0.0:
            raise ValueError("proposal length must be finite and nonnegative")
        if self.reconstruction_valid != (self.cusp is not None):
            raise ValueError("valid cusp reconstructions must carry a cusp state")
        if self.reconstruction_valid and self.incoming_reconstruction is None:
            raise ValueError("valid cusp reconstructions require a replayed prefix")
        if self.reconstruction_valid and self.rejection_reason:
            raise ValueError("valid cusp reconstructions cannot have a rejection reason")
        if not self.reconstruction_valid and not self.rejection_reason:
            raise ValueError("rejected cusp proposals require a rejection reason")


def generate_one_cusp_rs_proposals(
    start: PlannerState,
    goal: PlannerState,
    geometry: PlannerGeometry,
    *,
    incoming_direction: int,
    outgoing_direction: int,
    initial_steering: float = 0.0,
    maximum_steering: float = math.radians(30.0),
    maximum_articulation: float = 1.20,
    stationary_steering_rate: float = math.radians(20.0),
    maximum_steering_change_per_metre: float = 0.35,
    propagation_resolution: float = 0.15,
    minimum_direction_switch_distance: float = 0.5,
    collision_checker: OccupancyGridCollisionChecker | None = None,
    maximum_proposals: int = 4,
    reeds_shepp: ReedsSheppStateSpace | None = None,
) -> tuple[CuspProposal, ...]:
    """Generate and reconstruct a bounded deterministic one-cusp RS set.

    Only paths whose nonzero segments start in ``incoming_direction``, end in
    ``outgoing_direction``, and contain exactly one sign change are retained.
    The incoming portion is then densely propagated with the shared
    articulated rollout.  RS remains a proposal mechanism; no tractor-only
    state is accepted as an authoritative cusp.
    """

    incoming = _direction(incoming_direction)
    outgoing = _direction(outgoing_direction)
    if incoming == outgoing:
        raise ValueError("one-cusp proposal directions must differ")
    if bool(start.reverse) != (incoming == REVERSE):
        raise ValueError("start direction does not match incoming direction")
    if bool(goal.reverse) != (outgoing == REVERSE):
        raise ValueError("goal direction does not match outgoing direction")
    positive = {
        "maximum_steering": maximum_steering,
        "maximum_articulation": maximum_articulation,
        "stationary_steering_rate": stationary_steering_rate,
        "maximum_steering_change_per_metre": maximum_steering_change_per_metre,
        "propagation_resolution": propagation_resolution,
        "minimum_direction_switch_distance": minimum_direction_switch_distance,
    }
    if not all(math.isfinite(value) and value > 0.0 for value in positive.values()):
        raise ValueError("proposal physical parameters must be finite and positive")
    if maximum_steering >= 0.5 * math.pi:
        raise ValueError("maximum_steering must be less than pi/2")
    if not math.isfinite(initial_steering) or abs(initial_steering) > maximum_steering:
        raise ValueError("initial steering is invalid")
    if (
        isinstance(maximum_proposals, bool)
        or not isinstance(maximum_proposals, int)
        or maximum_proposals <= 0
    ):
        raise ValueError("maximum_proposals must be a positive integer")

    state_space = reeds_shepp or ReedsSheppStateSpace(
        geometry.truck_wheelbase / math.tan(maximum_steering)
    )
    paths = state_space.candidate_paths(
        (start.x1, start.y1, start.psi1),
        (goal.x1, goal.y1, goal.psi1),
    )
    eligible = tuple(
        path
        for path in paths
        if _is_requested_one_cusp(path, incoming, outgoing)
    )[:maximum_proposals]
    return tuple(
        _reconstruct_proposal(
            proposal_id,
            path,
            start,
            geometry,
            initial_steering=initial_steering,
            incoming_direction=incoming,
            outgoing_direction=outgoing,
            maximum_steering=maximum_steering,
            maximum_articulation=maximum_articulation,
            stationary_steering_rate=stationary_steering_rate,
            maximum_steering_change_per_metre=(
                maximum_steering_change_per_metre
            ),
            propagation_resolution=propagation_resolution,
            minimum_direction_switch_distance=minimum_direction_switch_distance,
            collision_checker=collision_checker,
        )
        for proposal_id, path in enumerate(eligible, start=1)
    )


def splice_one_cusp_segments(
    incoming: MissionTrajectory,
    cusp: CuspState,
    outgoing: MissionTrajectory,
    *,
    stationary_steering_rate: float = math.radians(20.0),
    seam_tolerance: float = 1.0e-9,
) -> MissionTrajectory:
    """Structurally splice two fixed-direction segments around ``cusp``.

    This helper enforces the direction-neutral seam contract but does not
    replace authoritative full-mission validation.  Its returned states are
    arranged for ``validate_control_mission(expected_states=...)``: the
    stationary duplicate retains the incoming direction view, and the
    outgoing connector's initial direction view is omitted.
    """

    if not math.isfinite(stationary_steering_rate) or stationary_steering_rate <= 0.0:
        raise ValueError("stationary_steering_rate must be finite and positive")
    if not math.isfinite(seam_tolerance) or seam_tolerance < 0.0:
        raise ValueError("seam_tolerance must be finite and nonnegative")
    if not incoming.travel_increments or not outgoing.travel_increments:
        raise ValueError("both cusp connector segments must contain motion")
    if any(direction != cusp.incoming_direction for direction in incoming.directions):
        raise ValueError("incoming connector is not fixed-direction")
    if any(direction != cusp.outgoing_direction for direction in outgoing.directions):
        raise ValueError("outgoing connector is not fixed-direction")
    if outgoing.travel_increments[0] <= 0.0:
        raise ValueError("outgoing connector must begin with a moving interval")
    if bool(incoming.states[0].reverse) != (cusp.incoming_direction == REVERSE):
        raise ValueError("incoming connector has the wrong direction view")
    if bool(outgoing.states[0].reverse) != (cusp.outgoing_direction == REVERSE):
        raise ValueError("outgoing connector has the wrong direction view")

    incoming_terminal_steering = (
        incoming.steering[-1] if incoming.steering else incoming.initial_steering
    )
    if abs(incoming_terminal_steering - cusp.incoming_steering) > seam_tolerance:
        raise ValueError("incoming connector steering does not match cusp")
    if abs(outgoing.initial_steering - cusp.outgoing_steering) > seam_tolerance:
        raise ValueError("outgoing connector steering does not match cusp")
    _require_physical_seam(incoming.states[-1], cusp, seam_tolerance, "incoming")
    _require_physical_seam(outgoing.states[0], cusp, seam_tolerance, "outgoing")

    steering_change = abs(cusp.outgoing_steering - cusp.incoming_steering)
    required_duration = steering_change / stationary_steering_rate
    if cusp.stationary_duration + 1.0e-12 < required_duration:
        raise ValueError("cusp stationary duration is too short for steering change")

    states = list(incoming.states)
    steering = list(incoming.steering)
    increments = list(incoming.travel_increments)
    directions = list(incoming.directions)
    stationary = list(incoming.stationary_steering_durations)
    if cusp.stationary_duration > 0.0:
        # A zero-distance event does not rewrite PlannerState.reverse.  Keep the
        # incoming view here and let the first outgoing moving interval create
        # the outgoing direction-bearing state.
        states.append(incoming.states[-1])
        steering.append(cusp.outgoing_steering)
        increments.append(0.0)
        directions.append(cusp.outgoing_direction)
        stationary.append(cusp.stationary_duration)
    elif steering_change > seam_tolerance:
        raise ValueError("nonzero cusp steering change requires a stationary event")

    states.extend(outgoing.states[1:])
    steering.extend(outgoing.steering)
    increments.extend(outgoing.travel_increments)
    directions.extend(outgoing.directions)
    stationary.extend(outgoing.stationary_steering_durations)
    return build_mission_trajectory(
        "one-cusp fixed-direction splice",
        states,
        steering,
        increments,
        directions,
        incoming.initial_steering,
        stationary,
    )


def _require_physical_seam(
    state: PlannerState, cusp: CuspState, tolerance: float, label: str
) -> None:
    residual = max(
        math.hypot(state.x1 - cusp.x1, state.y1 - cusp.y1),
        abs(wrap_to_pi(state.psi1 - cusp.psi1)),
        abs(wrap_to_pi(state.psi2 - cusp.psi2)),
    )
    if residual > tolerance:
        raise ValueError(f"{label} connector physical state does not match cusp")


def _physical_segments(path: ReedsSheppPath) -> tuple[tuple[str, float], ...]:
    return tuple(
        (kind, float(length) * float(path.turning_radius))
        for kind, length in zip(path.segment_types, path.segment_lengths)
        if kind != "N" and abs(length) > 1.0e-10
    )


def _is_requested_one_cusp(
    path: ReedsSheppPath, incoming_direction: int, outgoing_direction: int
) -> bool:
    segments = _physical_segments(path)
    directions = tuple(FORWARD if length > 0.0 else REVERSE for _, length in segments)
    return bool(
        directions
        and directions[0] == incoming_direction
        and directions[-1] == outgoing_direction
        and sum(left != right for left, right in zip(directions, directions[1:])) == 1
    )


def _target_steering(kind: str, maximum_steering: float) -> float:
    if kind == "L":
        return maximum_steering
    if kind == "R":
        return -maximum_steering
    if kind == "S":
        return 0.0
    raise ValueError(f"unsupported Reeds-Shepp segment type: {kind}")


def _reconstruct_proposal(
    proposal_id: int,
    path: ReedsSheppPath,
    start: PlannerState,
    geometry: PlannerGeometry,
    *,
    initial_steering: float,
    incoming_direction: int,
    outgoing_direction: int,
    maximum_steering: float,
    maximum_articulation: float,
    stationary_steering_rate: float,
    maximum_steering_change_per_metre: float,
    propagation_resolution: float,
    minimum_direction_switch_distance: float,
    collision_checker: OccupancyGridCollisionChecker | None,
) -> CuspProposal:
    segments = _physical_segments(path)
    family = tuple(
        f"{kind}{'F' if length > 0.0 else 'R'}" for kind, length in segments
    )
    lengths = tuple(length for _, length in segments)
    common = dict(
        proposal_id=proposal_id,
        source="tractor_reeds_shepp",
        family=family,
        signed_segment_lengths=lengths,
        total_length=sum(abs(length) for length in lengths),
    )
    split = next(
        index
        for index, (_, length) in enumerate(segments)
        if (FORWARD if length > 0.0 else REVERSE) == outgoing_direction
    )
    incoming_segments = segments[:split]
    outgoing_segments = segments[split:]
    incoming_distance = sum(abs(length) for _, length in incoming_segments)
    outgoing_distance = sum(abs(length) for _, length in outgoing_segments)
    if incoming_distance + 1.0e-12 < minimum_direction_switch_distance:
        return CuspProposal(
            **common,
            cusp=None,
            incoming_reconstruction=None,
            reconstruction_valid=False,
            rejection_reason="incoming_minimum_direction_switch_distance",
        )
    if outgoing_distance + 1.0e-12 < minimum_direction_switch_distance:
        return CuspProposal(
            **common,
            cusp=None,
            incoming_reconstruction=None,
            reconstruction_valid=False,
            rejection_reason="outgoing_minimum_direction_switch_distance",
        )

    states = [start]
    steering: list[float] = []
    increments: list[float] = []
    directions: list[int] = []
    stationary_durations: list[float] = []
    current = start
    current_steering = float(initial_steering)

    for kind, signed_length in incoming_segments:
        target = _target_steering(kind, maximum_steering)
        steering_change = abs(target - current_steering)
        if steering_change > 1.0e-12:
            states.append(current)
            steering.append(target)
            increments.append(0.0)
            directions.append(incoming_direction)
            stationary_durations.append(
                steering_change / stationary_steering_rate
            )
            current_steering = target
        edge = rollout_transition_edge(
            current,
            target,
            target,
            abs(signed_length),
            geometry,
            None,
            propagation_resolution=propagation_resolution,
            maximum_steering=maximum_steering,
            maximum_steering_change_per_metre=(
                maximum_steering_change_per_metre
            ),
            maximum_articulation=maximum_articulation,
            collision_checker=collision_checker,
            direction=float(incoming_direction),
            allow_reference_direction_mismatch=True,
        )
        if not edge.valid:
            return CuspProposal(
                **common,
                cusp=None,
                incoming_reconstruction=None,
                reconstruction_valid=False,
                rejection_reason=f"incoming_replay:{edge.invalid_reason}",
            )
        states.extend(edge.states[1:])
        steering.extend(edge.steering_profile)
        increments.extend(edge.travel_increments)
        directions.extend((incoming_direction,) * len(edge.travel_increments))
        stationary_durations.extend((0.0,) * len(edge.travel_increments))
        current = edge.final_state
        current_steering = edge.final_steering

    outgoing_steering = _target_steering(outgoing_segments[0][0], maximum_steering)
    stationary_duration = (
        abs(outgoing_steering - current_steering) / stationary_steering_rate
    )
    x2, y2 = trailer_rear_axle_position(current, geometry)
    cusp = CuspState(
        current.x1,
        current.y1,
        current.psi1,
        x2,
        y2,
        current.psi2,
        incoming_direction,
        current_steering,
        outgoing_direction,
        outgoing_steering,
        stationary_duration,
    )
    reconstruction = build_mission_trajectory(
        "one-cusp RS incoming reconstruction",
        states,
        steering,
        increments,
        directions,
        initial_steering,
        stationary_durations,
    )
    return CuspProposal(
        **common,
        cusp=cusp,
        incoming_reconstruction=reconstruction,
        reconstruction_valid=True,
        rejection_reason="",
    )


__all__ = [
    "CuspProposal",
    "CuspState",
    "generate_one_cusp_rs_proposals",
    "splice_one_cusp_segments",
]
