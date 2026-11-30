"""Compare sensor observations with adapter-supplied full-body swept bounds.

No vehicle model is implemented here. A future runtime adapter must obtain truck
and trailer footprints from the existing authoritative helpers and enclose their
entire bounded motion over every forecast interval. Point samples alone are not
swept bounds. These conservative AABBs can cause earlier holds on curved paths.
"""
from dataclasses import dataclass

from .obstacle_layer import Bounds, finite


@dataclass(frozen=True)
class BodySweep:
    body: str
    bounds: Bounds

    def __post_init__(self):
        if not isinstance(self.body, str) or not self.body or not isinstance(self.bounds, Bounds):
            raise ValueError("Each sweep requires a body name and Bounds")


@dataclass(frozen=True)
class ForecastInterval:
    start_s: float
    end_s: float
    distance_m: float
    bodies: tuple[BodySweep, ...]

    def __post_init__(self):
        for name in ("start_s", "end_s", "distance_m"):
            finite(name, getattr(self, name), minimum=0)
        if self.end_s <= self.start_s:
            raise ValueError("Forecast interval must have positive duration")
        if (not isinstance(self.bodies, tuple) or not self.bodies
                or not all(isinstance(b, BodySweep) for b in self.bodies)
                or len({b.body for b in self.bodies}) != len(self.bodies)):
            raise ValueError("Forecast must include uniquely named bodies")


@dataclass(frozen=True)
class ObstacleAssessment:
    available: bool
    obstacle_distance_m: float | None
    predicted_conflict: bool
    issues: tuple[str, ...]
    threats: tuple[str, ...]


def assess_obstacles(snapshot, forecast, *, margin_m, minimum_horizon_s, required_bodies):
    """Assess the route as if continuing, even while the real vehicle holds.

    distance_m is nonnegative travel from the current measured tracking point
    to the interval's start, in either gear. It must be a lower bound, since it
    determines the available stopping reserve. The requested horizon must cover
    reaction and complete braking. An invalid/incomplete forecast holds rather
    than certifying clearance. Present occupancy and moving conflict are checked
    separately, like the distribution-yard supervisor.
    """
    finite("obstacle margin", margin_m, minimum=0)
    finite("minimum forecast horizon", minimum_horizon_s, minimum=0)
    if minimum_horizon_s == 0:
        raise ValueError("Minimum forecast horizon must be positive")
    if (not isinstance(required_bodies, tuple) or not required_bodies
            or not all(isinstance(n, str) and n for n in required_bodies)
            or len(set(required_bodies)) != len(required_bodies)):
        raise ValueError("Declare the unique body names required by the runtime mode")
    forecast = tuple(forecast)
    issues = list(snapshot.issues)
    cursor, distance, names = 0.0, 0.0, None
    for interval in forecast:
        if not isinstance(interval, ForecastInterval):
            raise ValueError("Expected ForecastInterval")
        current_names = frozenset(b.body for b in interval.bodies)
        if current_names != frozenset(required_bodies):
            issues.append("missing_or_unexpected_body")
        if (abs(interval.start_s-cursor) > 1e-9 or interval.distance_m < distance
                or (names is not None and names != current_names)):
            issues.append("invalid_forecast_continuity")
        cursor, distance, names = interval.end_s, interval.distance_m, current_names
    if not forecast or forecast[0].distance_m != 0 or cursor < minimum_horizon_s-1e-9:
        issues.append("insufficient_forecast")
    if issues:
        return ObstacleAssessment(False, None, False, tuple(dict.fromkeys(issues)), ())
    nearest, predicted, threats = None, False, set()
    for interval in forecast:
        for body in interval.bodies:
            swept = body.bounds.expanded(margin_m)
            if not any(b.contains(swept) for b in snapshot.coverage):
                issues.append("unobserved_corridor")
            for track in snapshot.obstacles:
                current = track.at(snapshot.timestamp_s)
                if swept.intersects(current):
                    nearest = interval.distance_m if nearest is None else min(nearest, interval.distance_m)
                    threats.add(f"{track.source}:{track.obstacle.id}:{body.body}")
                moving = track.at(snapshot.timestamp_s+interval.start_s).union(
                    track.at(snapshot.timestamp_s+interval.end_s))
                if swept.intersects(moving):
                    predicted = True
                    threats.add(f"{track.source}:{track.obstacle.id}:{body.body}")
    return ObstacleAssessment(not issues, nearest, predicted, tuple(dict.fromkeys(issues)), tuple(sorted(threats)))
