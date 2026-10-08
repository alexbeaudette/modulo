"""Deterministic second-stage scheduling for expensive Frenet recovery solves.

The cheap recovery gate remains authoritative for deciding whether a state is a
plausible candidate.  This module only decides whether a gate-passing expanded
state is sufficiently distinct or sufficiently better than states already
tested in the same route-relative region to justify a full Frenet suffix solve.
It never changes OPEN ordering, physical constraints, or the state handed to
the recovery solver.

Clearance is deliberately represented as unavailable: the preceding cheap
gate already performs the binary authoritative collision check, and scheduling
must not add another footprint/clearance query to every passing state.  The
default retry threshold is one normalized step of the finest existing physical
search quantization, so retries require accumulated state-space-scale progress
rather than a new independently tuned recovery constant.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from ..common import trailer_rear_axle_position, wrap_to_pi


def _bin(value: float, width: float) -> int:
    """Quantize with deterministic half-away-from-zero boundary handling."""

    scaled = float(value) / float(width)
    return (
        int(math.floor(scaled + 0.5))
        if scaled >= 0.0
        else int(math.ceil(scaled - 0.5))
    )


@dataclass(frozen=True)
class RecoveryCandidateFeatures:
    route_station: float
    direction: int
    trailer_lateral_error: float
    truck_heading_error: float
    trailer_heading_error: float
    articulation: float
    steering: float
    clearance: float | None


@dataclass(frozen=True)
class RecoverySchedulingDecision:
    should_solve: bool
    cache_hit: bool
    quality_improved: bool
    quality: float
    station_bucket: int
    region_key: tuple[int, ...]
    failed_state_key: tuple[int, ...]
    features: RecoveryCandidateFeatures


@dataclass
class _RegionRecord:
    best_seen_quality: float
    last_tested_quality: float
    anchor: RecoveryCandidateFeatures


class FrenetRecoveryScheduler:
    """Select sparse, independently fair recovery attempts by route region.

    A region uses route-relative station, lateral, heading, articulation, and
    steering categories.  The first candidate in a region is tested.  Later
    candidates retry only after their cumulative quality improvement over the
    last tested state reaches one normalized state-quantization step.  Failed
    states are additionally cached using the finer physical-search bins, so an
    effectively identical state cannot bypass the quality policy.
    """

    def __init__(self, geometry, repair_parameters, state_space_parameters) -> None:
        self.geometry = geometry
        self.repair = repair_parameters
        self.state_space = state_space_parameters
        self._regions: dict[tuple[int, ...], _RegionRecord] = {}
        self._region_keys_by_station: dict[int, set[tuple[int, ...]]] = {}
        self._failed_states: set[tuple[int, ...]] = set()
        self._solve_counts: Counter[int] = Counter()

        usable_articulation = (
            self.repair.maximum_articulation
            - self.repair.recovery_articulation_reserve
        )
        usable_steering = (
            self.repair.maximum_steering
            - self.repair.recovery_steering_reserve
        )
        derived = min(
            self.state_space.xy_bin_width
            / self.repair.recovery_maximum_route_distance,
            self.state_space.truck_yaw_bin_width
            / self.repair.recovery_maximum_heading_error,
            self.state_space.trailer_yaw_bin_width
            / self.repair.recovery_maximum_heading_error,
            min(
                self.state_space.truck_yaw_bin_width,
                self.state_space.trailer_yaw_bin_width,
            )
            / usable_articulation,
            self.state_space.steering_bin_width / usable_steering,
        )
        configured = self.repair.recovery_scheduler_minimum_quality_improvement
        self.minimum_quality_improvement = (
            derived if configured is None else float(configured)
        )

    def consider(self, state, steering, direction, projection) -> RecoverySchedulingDecision:
        features = self._features(state, steering, direction, projection)
        station_bucket = _bin(
            features.route_station, self.repair.recovery_station_bucket
        )
        nominal_region_key = self._region_key(features, station_bucket)
        region_key = self._matching_region_key(features, station_bucket)
        if region_key is None:
            region_key = self._allocate_region_key(nominal_region_key)
        failed_state_key = self._failed_state_key(features, station_bucket)
        quality = self._quality(features)

        record = self._regions.get(region_key)
        if record is None:
            self._regions[region_key] = _RegionRecord(quality, quality, features)
            self._region_keys_by_station.setdefault(station_bucket, set()).add(
                region_key
            )
            self._solve_counts[station_bucket] += 1
            return RecoverySchedulingDecision(
                True, False, False, quality, station_bucket, region_key,
                failed_state_key, features,
            )

        improved = quality < record.best_seen_quality - 1.0e-12
        if improved:
            record.best_seen_quality = quality
        should_solve = (
            quality
            <= record.last_tested_quality
            - self.minimum_quality_improvement
            + 1.0e-12
        )
        if should_solve:
            record.last_tested_quality = quality
            self._solve_counts[station_bucket] += 1
        # A qualifying cumulative improvement always gets its principled
        # retry.  The finer failed-state cache only suppresses sub-threshold,
        # effectively redundant candidates; it can never preempt that retry.
        if not should_solve and failed_state_key in self._failed_states:
            return RecoverySchedulingDecision(
                False, True, improved, quality, station_bucket, region_key,
                failed_state_key, features,
            )
        return RecoverySchedulingDecision(
            should_solve, False, improved, quality, station_bucket, region_key,
            failed_state_key, features,
        )

    def record_failed_solve(self, decision: RecoverySchedulingDecision) -> None:
        self._failed_states.add(decision.failed_state_key)

    @property
    def solves_by_station_bucket(self) -> tuple[tuple[float, int], ...]:
        width = self.repair.recovery_station_bucket
        return tuple(
            (float(bucket * width), count)
            for bucket, count in sorted(self._solve_counts.items())
        )

    def _features(self, state, steering, direction, projection):
        motion_yaw = getattr(projection, "motion_yaw", None)
        suffix = tuple(getattr(projection, "suffix_route", ()))
        if motion_yaw is None:
            # Compatibility for injected test projections.  Native projections
            # always supply motion_yaw and suffix_route.
            motion_yaw = wrap_to_pi(
                state.psi2 + (math.pi if int(direction) < 0 else 0.0)
            )
        expected_body = wrap_to_pi(
            float(motion_yaw) + (math.pi if int(direction) < 0 else 0.0)
        )
        lateral = float(getattr(projection, "distance", 0.0))
        if suffix:
            x2, y2 = trailer_rear_axle_position(state, self.geometry)
            projected = suffix[0]
            dx, dy = x2 - float(projected.x2), y2 - float(projected.y2)
            lateral = -math.sin(motion_yaw) * dx + math.cos(motion_yaw) * dy
        return RecoveryCandidateFeatures(
            float(projection.route_station),
            int(direction),
            lateral,
            wrap_to_pi(state.psi1 - expected_body),
            wrap_to_pi(state.psi2 - expected_body),
            float(state.gamma),
            float(steering),
            None,
        )

    def _region_key(self, features, station_bucket):
        usable_articulation = (
            self.repair.maximum_articulation
            - self.repair.recovery_articulation_reserve
        )
        usable_steering = (
            self.repair.maximum_steering
            - self.repair.recovery_steering_reserve
        )
        return (
            station_bucket,
            features.direction,
            _bin(
                features.trailer_lateral_error,
                self.repair.recovery_maximum_route_distance,
            ),
            _bin(
                features.truck_heading_error,
                self.repair.recovery_maximum_heading_error,
            ),
            _bin(
                features.trailer_heading_error,
                self.repair.recovery_maximum_heading_error,
            ),
            _bin(features.articulation, usable_articulation),
            _bin(features.steering, usable_steering),
        )

    def _allocate_region_key(self, nominal_key):
        ordinal = 0
        while nominal_key + (ordinal,) in self._regions:
            ordinal += 1
        return nominal_key + (ordinal,)

    def _matching_region_key(self, features, station_bucket):
        """Merge near-identical candidates across coarse bin boundaries.

        Only immutable anchors in the current or adjacent station bucket are
        examined.  Anchoring prevents a chain of individually small candidate
        changes from walking a region indefinitely along the route.  Physical-
        search bin widths define nearness in every other recovery feature,
        keeping lookup local and deterministic while preventing half-bin
        aliasing from launching duplicate solves.  Besides the per-component
        one-bin bounds, the Euclidean norm of all normalized deltas must be at
        most one.  This is one multidimensional existing-bin step, so several
        near-limit differences cannot combine into a merge; no independently
        tuned distance constant is introduced.
        """

        articulation_width = min(
            self.state_space.truck_yaw_bin_width,
            self.state_space.trailer_yaw_bin_width,
        )
        matches = []
        for nearby_station in (
            station_bucket - 1, station_bucket, station_bucket + 1
        ):
            for key in sorted(
                self._region_keys_by_station.get(nearby_station, ())
            ):
                other = self._regions[key].anchor
                if other.direction != features.direction:
                    continue
                deltas = (
                    abs(other.route_station - features.route_station)
                    / self.repair.recovery_station_bucket,
                    abs(other.trailer_lateral_error-features.trailer_lateral_error)
                    / self.state_space.xy_bin_width,
                    abs(wrap_to_pi(
                        other.truck_heading_error-features.truck_heading_error
                    )) / self.state_space.truck_yaw_bin_width,
                    abs(wrap_to_pi(
                        other.trailer_heading_error-features.trailer_heading_error
                    )) / self.state_space.trailer_yaw_bin_width,
                    abs(wrap_to_pi(other.articulation-features.articulation))
                    / articulation_width,
                    abs(other.steering-features.steering)
                    / self.state_space.steering_bin_width,
                )
                aggregate = math.sqrt(sum(delta * delta for delta in deltas))
                if (
                    max(deltas) <= 1.0 + 1.0e-12
                    and aggregate <= 1.0 + 1.0e-12
                ):
                    matches.append((sum(deltas), key))
        return min(matches)[1] if matches else None

    def _failed_state_key(self, features, station_bucket):
        articulation_width = min(
            self.state_space.truck_yaw_bin_width,
            self.state_space.trailer_yaw_bin_width,
        )
        return (
            station_bucket,
            features.direction,
            _bin(features.trailer_lateral_error, self.state_space.xy_bin_width),
            _bin(features.truck_heading_error, self.state_space.truck_yaw_bin_width),
            _bin(
                features.trailer_heading_error,
                self.state_space.trailer_yaw_bin_width,
            ),
            _bin(features.articulation, articulation_width),
            _bin(features.steering, self.state_space.steering_bin_width),
        )

    def _quality(self, features):
        usable_articulation = (
            self.repair.maximum_articulation
            - self.repair.recovery_articulation_reserve
        )
        usable_steering = (
            self.repair.maximum_steering
            - self.repair.recovery_steering_reserve
        )
        quality = (
            abs(features.trailer_lateral_error)
            / self.repair.recovery_maximum_route_distance
            + abs(features.truck_heading_error)
            / self.repair.recovery_maximum_heading_error
            + abs(features.trailer_heading_error)
            / self.repair.recovery_maximum_heading_error
            + abs(features.articulation) / usable_articulation
            + abs(features.steering) / usable_steering
        )
        if features.clearance is not None:
            reserve = self.repair.suffix_minimum_clearance_reserve
            if reserve > 0.0:
                quality += max(0.0, 1.0 - features.clearance / reserve)
        return quality


__all__ = [
    "FrenetRecoveryScheduler",
    "RecoveryCandidateFeatures",
    "RecoverySchedulingDecision",
]
