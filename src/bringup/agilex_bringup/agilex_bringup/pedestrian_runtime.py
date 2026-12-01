"""Truck and trailer pedestrian policy, independent of controllers, ROS and GUI.

Fresh snapshots replace the dynamic obstacle layer, including empty snapshots.
Route conflicts gate motion; recovery requires measured rest and a fresh clear dwell.
The lab source does not certify detection coverage or collision freedom.
Geometry comes from the active planner; no thesis/CarSim dimensions live here.
"""
from dataclasses import asdict, dataclass, replace
import math

from .obstacle_layer import Bounds, Circle, finite
from .yield_supervisor import YieldConfig, YieldSupervisor


@dataclass(frozen=True)
class PedestrianConfig:
    max_deceleration_mps2: float
    reaction_time_s: float
    stopping_margin_m: float
    clear_hold_s: float
    stopped_speed_mps: float
    forecast_horizon_s: float
    tracking_margin_m: float
    fallback_radius_m: float
    position_uncertainty_m: float
    person_speed_bound_mps: float
    acquisition_age_bound_s: float
    approach_fraction: float
    replan_delay_s: float
    replan_cooldown_s: float
    replan_timeout_s: float
    max_replans: int
    # Final occupied radius; legacy extent/age fields must not inflate it.
    person_radius_m: float = .3
    # Standalone default; coordinated launch resolves this from the planner.
    path_clearance_m: float = .05

    def __post_init__(self):
        for name, value in asdict(self).items():
            finite(name, value, minimum=0)
        for name in ('max_deceleration_mps2', 'clear_hold_s', 'forecast_horizon_s',
                     'fallback_radius_m', 'acquisition_age_bound_s',
                     'replan_cooldown_s', 'replan_timeout_s', 'person_radius_m'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if not 0 < self.approach_fraction < 1:
            raise ValueError('approach_fraction must be between zero and one')
        if type(self.max_replans) is not int or self.max_replans < 0:
            raise ValueError('max_replans must be a nonnegative integer')

    def yield_config(self):
        return YieldConfig(**{name: getattr(self, name) for name in YieldConfig.__dataclass_fields__})


@dataclass(frozen=True)
class TruckBody:
    length: float
    width: float
    rear_overhang: float

    def __post_init__(self):
        for name, value in asdict(self).items():
            finite(name, value, minimum=0)
        if min(self.length, self.width) <= 0 or self.rear_overhang >= self.length:
            raise ValueError('invalid active truck body')

    def bounds(self, pose):
        # Exact enclosure of the truck_hybrid_astar CollisionChecker rectangle:
        # rear-axle origin, front=length-rear_overhang, rear=-rear_overhang,
        # lateral=+/-width/2. This is body geometry, not vehicle propagation.
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        corners = tuple((x+c*longitudinal-s*lateral, y+s*longitudinal+c*lateral)
                        for longitudinal in (-self.rear_overhang, self.length-self.rear_overhang)
                        for lateral in (-self.width/2, self.width/2))
        return Bounds(min(p[0] for p in corners), min(p[1] for p in corners),
                      max(p[0] for p in corners), max(p[1] for p in corners))

    @property
    def radius(self):
        return math.hypot(max(self.rear_overhang, self.length-self.rear_overhang), self.width/2)


@dataclass(frozen=True)
class ArticulatedBody:
    truck: TruckBody
    trailer: TruckBody
    hitch_offset: float
    trailer_wheelbase: float

    def __post_init__(self):
        finite('rearward hitch offset', self.hitch_offset, minimum=0)
        finite('trailer wheelbase', self.trailer_wheelbase, minimum=0)
        if self.trailer_wheelbase <= 0:
            raise ValueError('trailer wheelbase must be positive')

    def trailer_pose(self, pose, trailer_yaw):
        x, y, yaw = pose
        return (x-self.hitch_offset*math.cos(yaw)-self.trailer_wheelbase*math.cos(trailer_yaw),
                y-self.hitch_offset*math.sin(yaw)-self.trailer_wheelbase*math.sin(trailer_yaw),
                trailer_yaw)


@dataclass(frozen=True)
class RoutePoint:
    x: float
    y: float
    yaw: float
    speed: float
    direction: int
    trailer_yaw: float | None = None

    def __post_init__(self):
        for name in ('x', 'y', 'yaw', 'speed'):
            finite(name, getattr(self, name))
        if self.direction not in (-1, 1) or self.speed*self.direction < -1e-9:
            raise ValueError('route must carry consistent explicit signed direction')
        if self.trailer_yaw is not None:
            finite('trailer yaw', self.trailer_yaw)

    @property
    def pose(self):
        return self.x, self.y, self.yaw


def route_from_measured(route, pose, previous_index=0, *, maximum_station=math.inf):
    """Project only forward on the retained segment; never advance a gear here."""
    if not route:
        return (), previous_index
    # Project onto segments, so sparse references never point backwards to an
    # old waypoint. Bound forward station by measured physical travel as well
    # as the local window: nearby geometric crossings cannot skip a loop.
    station = 0.0
    candidates = []
    for index, (a, b) in enumerate(zip(route, route[1:])):
        dx, dy = b.x-a.x, b.y-a.y
        length = math.hypot(dx, dy)
        if previous_index <= index < previous_index+81:
            fraction = (max(0., min(1., ((pose[0]-a.x)*dx+(pose[1]-a.y)*dy)/(length*length)))
                        if length else 0.)
            if station+fraction*length <= maximum_station+1e-9:
                x, y = a.x+fraction*dx, a.y+fraction*dy
                dyaw = math.atan2(math.sin(b.yaw-a.yaw), math.cos(b.yaw-a.yaw))
                trailer_yaw = a.trailer_yaw
                if trailer_yaw is not None and b.trailer_yaw is not None:
                    angle = math.atan2(math.sin(b.trailer_yaw-trailer_yaw), math.cos(b.trailer_yaw-trailer_yaw))
                    trailer_yaw += fraction*angle
                projected = replace(a, x=x, y=y, yaw=a.yaw+fraction*dyaw, trailer_yaw=trailer_yaw)
                candidates.append((math.hypot(pose[0]-x, pose[1]-y), index, projected))
        station += length
    if candidates:
        _, index, projected = min(candidates, key=lambda entry: (entry[0], entry[1]))
        suffix = (projected, *route[index+1:])
    else:
        index, suffix = previous_index, route[previous_index:]
    first = replace(route[index], x=pose[0], y=pose[1], yaw=pose[2],
                    trailer_yaw=pose[3] if len(pose) > 3 else route[index].trailer_yaw)
    return (first, *suffix), index


class _OrientedSweep(Bounds):
    """Body-frame swept rectangle; inherited fields are its display enclosure.

    A map-aligned enclosure alone fills the empty corners beside a turning
    vehicle. Keep that enclosure for reports, but test occupancy in body axes.
    """

    def __init__(self, local, origin, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        corners = tuple((origin[0]+c*x-s*y, origin[1]+s*x+c*y)
                        for x in (local.xmin, local.xmax) for y in (local.ymin, local.ymax))
        super().__init__(min(x for x, _ in corners), min(y for _, y in corners),
                         max(x for x, _ in corners), max(y for _, y in corners))
        object.__setattr__(self, '_local', local)
        object.__setattr__(self, '_origin', origin)
        object.__setattr__(self, '_axes', (c, s))

    def intersects(self, other):
        if not Bounds.intersects(self, other):
            return False
        c, s = self._axes
        def transform(x, y):
            dx, dy = x-self._origin[0], y-self._origin[1]
            return c*dx+s*dy, -s*dx+c*dy
        if isinstance(other, Circle):
            x, y = transform(other.x, other.y)
            return Circle(x, y, other.radius_m).intersects(self._local)
        # The broad phase tests the map axes; these test the body axes (SAT).
        corners = tuple(transform(x, y) for x in (other.xmin, other.xmax)
                        for y in (other.ymin, other.ymax))
        return not (max(x for x, _ in corners) < self._local.xmin
                    or min(x for x, _ in corners) > self._local.xmax
                    or max(y for _, y in corners) < self._local.ymin
                    or min(y for _, y in corners) > self._local.ymax)


def route_body_sweeps(route, body, margin):
    """Reference swept enclosures with a positive allowance between samples.

    Body-frame endpoint unions enclose linear translation; expansion covers
    nonlinear rotation and the articulated axle's intermediate displacement.
    This encloses every body under continuous linear pose interpolation, unlike
    uninflated point footprints. Tracking error is a separately declared bound.
    This checks a reference corridor; it does not certify physical tracking.
    """
    # Keep sparse references from inflating a single segment over metres of
    # unrelated space. Subdivision preserves the continuous enclosure bound.
    sampled = []
    for a, b in zip(route, route[1:]):
        dyaw = math.atan2(math.sin(b.yaw-a.yaw), math.cos(b.yaw-a.yaw))
        trailer_rotation = (math.atan2(math.sin(b.trailer_yaw-a.trailer_yaw),
                            math.cos(b.trailer_yaw-a.trailer_yaw))
                            if a.trailer_yaw is not None and b.trailer_yaw is not None else 0.)
        # Float32 ROS waypoints may differ from 5 cm by a few nanometres;
        # avoid doubling every such interval. Enclosure uses the actual ds.
        steps = max(1, math.ceil(math.hypot(b.x-a.x, b.y-a.y)/.05-1e-6),
                    math.ceil(abs(dyaw)/.05), math.ceil(abs(trailer_rotation)/.05))
        if steps == 1:
            sampled.append(a)
            continue
        for i in range(steps):
            t = i/steps
            sampled.append(replace(a, x=a.x+t*(b.x-a.x), y=a.y+t*(b.y-a.y),
                yaw=a.yaw+t*dyaw,
                trailer_yaw=a.trailer_yaw+t*trailer_rotation if a.trailer_yaw is not None else None))
    if route:
        sampled.append(route[-1])
    route = sampled
    distance = 0.0
    bodies = (('truck', body),) if isinstance(body, TruckBody) else (('truck', body.truck), ('trailer', body.trailer))
    inflated_bodies = tuple((name, TruckBody(rectangle.length+2*margin, rectangle.width+2*margin,
                                           rectangle.rear_overhang+margin)) for name, rectangle in bodies)
    def pose(point, name):
        if name == 'truck':
            return point.pose
        if point.trailer_yaw is None:
            raise ValueError('articulated route requires paired trailer headings')
        return body.trailer_pose(point.pose, point.trailer_yaw)
    for a, b in zip(route, route[1:]):
        ds = math.hypot(b.x-a.x, b.y-a.y)
        truck_rotation = abs(math.atan2(math.sin(b.yaw-a.yaw), math.cos(b.yaw-a.yaw)))
        for name, inflated in inflated_bodies:
            pa, pb = pose(a, name), pose(b, name)
            dyaw = abs(math.atan2(math.sin(pb[2]-pa[2]), math.cos(pb[2]-pa[2])))
            c, s = math.cos(pa[2]), math.sin(pa[2])
            dx, dy = pb[0]-pa[0], pb[1]-pa[1]
            local_b = (c*dx+s*dy, -s*dx+c*dy,
                       math.atan2(math.sin(pb[2]-pa[2]), math.cos(pb[2]-pa[2])))
            # Expand in vehicle axes, as the planners do. Rotated map AABBs
            # otherwise reject paths even when their body clearance is valid.
            local = inflated.bounds((0., 0., 0.)).union(inflated.bounds(local_b))
            # Linear interpolation error <= max |f''| / 8. Truck translation
            # is already enclosed; trailer axle also rotates about the hitch.
            deviation = inflated.radius*dyaw*dyaw/8
            if name == 'trailer':
                deviation += (body.hitch_offset*truck_rotation**2+body.trailer_wheelbase*dyaw**2)/8
            yield distance, ds, _OrientedSweep(local.expanded(deviation), pa[:2], pa[2]), name
        distance += ds
    if route:
        for name, rectangle in bodies:
            p = pose(route[-1], name)
            local = Bounds(-rectangle.rear_overhang-margin, -rectangle.width/2-margin,
                           rectangle.length-rectangle.rear_overhang+margin, rectangle.width/2+margin)
            yield distance, 0.0, _OrientedSweep(local, p[:2], p[2]), name


def route_sweeps(route, body, margin):
    for distance, length, bounds, _ in route_body_sweeps(route, body, margin):
        yield distance, length, bounds


def obstruction_distance(sweeps, boxes):
    for distance, _, bounds in sweeps:
        if any(bounds.intersects(box) for box in boxes):
            return distance
    return None


def forecast_conflict(sweeps, boxes, *, measured_speed, cap, config, horizon):
    """Check all travel reachable during reaction, slowing and cruise.

    Positions have no reliable velocities. Use the current configured person
    footprint against the reachable route, rather than treating every possible
    walking direction over the horizon as occupied.
    """
    v = abs(measured_speed)
    reaction = min(horizon, config.reaction_time_s)
    elapsed = horizon-reaction
    braking_time = max(0.0, (v-cap)/config.max_deceleration_mps2)
    slowing = min(elapsed, braking_time)
    reach = max(v, cap)*reaction + v*slowing - .5*config.max_deceleration_mps2*slowing**2
    reach += max(v-config.max_deceleration_mps2*slowing, cap)*(elapsed-slowing)
    for distance, _, bounds in sweeps:
        if distance > reach:
            break
        if any(bounds.intersects(b) for b in boxes):
            return True
    return False


class PedestrianRuntime:
    """Assess the continuing mission against current observations and retry bounded detours."""

    def __init__(self, config, body):
        self.config, self.body = config, body
        self.policy = YieldSupervisor(config.yield_config())
        self.route = ()
        self.index = 0
        self.retained = ()
        self.generation = 0
        self.replans = 0
        self.pending_since = None
        self.last_replan = -math.inf
        self.blocked_since = None
        self.replan_state = 'idle'
        self._last_now = None
        self._invalidated = False
        self._projection_pose = None
        self._distance_travelled = 0.0
        self._replan_route = None
        self._planner_accepted = False

    def set_route(self, route):
        route = tuple(route)
        if not all(isinstance(p, RoutePoint) for p in route):
            raise ValueError('expected validated route points')
        # A republish is not a new path and must not consume/reset progress.
        if route != self.route:
            self.route, self.index = route, 0
            self._projection_pose, self._distance_travelled = None, 0.0
            if route and self._planner_accepted and route != self._replan_route:
                self.pending_since = None
                self._planner_accepted = False

    def invalidate(self):
        """Force a stop on the next tick, even if feedback recovers between ticks."""
        self._invalidated = True

    def new_goal(self):
        self.replans = 0
        self.pending_since = None
        self.blocked_since = None
        self.replan_state = 'idle'
        self._planner_accepted = False

    def planner_result(self, generation, state):
        if generation == self.generation and self.pending_since is not None:
            self._planner_accepted = state == 'accepted'
            if state != 'accepted' or self.route != self._replan_route:
                self.pending_since = None
            self.replan_state = state

    def release(self, *, fresh, measured_speed, current_boxes):
        """Legacy refresh service; normal recovery is automatic after clear dwell."""
        finite('release measured speed', measured_speed)
        current_boxes = tuple(current_boxes)
        if not all(isinstance(box, (Bounds, Circle)) for box in current_boxes):
            raise ValueError('expected map obstacle geometry')
        if not fresh or abs(measured_speed) > self.config.stopped_speed_mps:
            return False, 'fresh source and measured rest are required'
        if self._invalidated:
            return False, 'wait for the supervisor to assess recovered feedback'
        if self.pending_since is not None:
            return False, 'wait for planning completion'
        self.retained = current_boxes
        if not self.route:
            return True, 'observations refreshed; waiting for a route; resend the goal to retry planning'
        return True, 'observations refreshed; automatic route checks and clear dwell still apply'

    def step(self, now, pose, measured_speed, *, fresh, boxes, enabled=True):
        finite('clock', now, minimum=0)
        if self._last_now is not None and now < self._last_now:
            raise ValueError('execution clock reversed')
        for value in (*pose, measured_speed):
            finite('measured state', value)
        boxes = tuple(boxes)
        if not all(isinstance(box, (Bounds, Circle)) for box in boxes):
            raise ValueError('expected map obstacle geometry')
        self._last_now = now
        c = self.config
        # A fresh batch is the current dynamic scene, not additional permanent
        # occupancy. Otherwise one old detection eventually expands over the
        # whole map. Unavailable data keeps the last layer and forces a stop;
        # it must never be interpreted as an empty, clear snapshot.
        if fresh:
            self.retained = boxes
        if self._projection_pose is not None:
            self._distance_travelled += math.hypot(pose[0]-self._projection_pose[0], pose[1]-self._projection_pose[1])
        self._projection_pose = tuple(pose)
        route, index = route_from_measured(self.route, pose, self.index,
            maximum_station=self._distance_travelled+c.tracking_margin_m)
        if abs(measured_speed) > c.stopped_speed_mps:
            self.index = index
        body_sweeps = tuple(route_body_sweeps(route, self.body, c.path_clearance_m))
        sweeps = tuple((d, length, bounds) for d, length, bounds, _ in body_sweeps)
        distance = obstruction_distance(sweeps, self.retained)
        speed = max((abs(p.speed) for p in route), default=0.0)
        horizon = max(c.forecast_horizon_s, c.reaction_time_s+abs(measured_speed)/c.max_deceleration_mps2)
        nominal = forecast_conflict(sweeps, self.retained, measured_speed=measured_speed,
                                    cap=speed, config=c, horizon=horizon)
        # An upcoming occupied corridor reduces speed. The measured stopping
        # envelope below decides when to brake, allowing a crossing person time
        # to leave without stopping for every distant route intersection.
        candidate = speed*c.approach_fraction
        slowed_conflict = forecast_conflict(sweeps, self.retained, measured_speed=measured_speed,
                                            cap=candidate, config=c, horizon=horizon)
        invalidated, self._invalidated = self._invalidated, False
        available = bool(fresh and route and not invalidated and self.pending_since is None)
        decision = self.policy.step(now, measured_speed, speed, available=available,
                                    obstacle_distance_m=distance,
                                    enabled=enabled)
        if nominal and not decision.stop_requested:
            decision = replace(decision, state='SLOWING', speed_limit_mps=min(candidate, decision.speed_limit_mps),
                               reason='person_on_upcoming_route')
        blocked = fresh and bool(route) and distance is not None and decision.stop_requested
        if enabled and blocked and abs(measured_speed) <= c.stopped_speed_mps:
            if self.blocked_since is None:
                self.blocked_since = now
        else:
            self.blocked_since = None
        if self.pending_since is not None and now-self.pending_since >= c.replan_timeout_s:
            self.pending_since = None
            self.replan_state = 'timeout'
        if (enabled and blocked and self.blocked_since is not None
                and now-self.blocked_since >= c.replan_delay_s
                and now-self.last_replan >= c.replan_cooldown_s
                and self.pending_since is None and self.replans < c.max_replans):
            self.generation += 1
            self.replans += 1
            self.last_replan = self.pending_since = now
            self._replan_route = self.route
            self._planner_accepted = False
            self.replan_state = 'requested'
            decision = replace(decision, state='HOLD', speed_limit_mps=0, stop_requested=True,
                               reason='persistent_obstacle_replan')
        reason = decision.reason
        if not fresh:
            reason = 'source_unavailable'
        elif not route:
            reason = 'waiting_for_route'
        elif invalidated:
            reason = 'feedback_invalidated'
        report = dict(schema='agilex.pedestrian_decision.v1', **asdict(decision))
        report.update(reason=reason, enabled=enabled, source_fresh=bool(fresh),
                      qualified_clear=False, operator_release_required=False,
                      obstacle_distance_m=distance, nominal_conflict=nominal,
                      slowed_conflict=slowed_conflict, forecast_horizon_s=horizon,
                      requested_speed_mps=speed,
                      path_clearance_m=c.path_clearance_m,
                      forecast_sweeps=[dict(distance_m=distance, length_m=length,
                          body=name, bounds=asdict(bounds)) for distance, length, bounds, name in body_sweeps],
                      replan_generation=self.generation, replan_state=self.replan_state,
                      replan_attempts=self.replans, route_index=self.index,
                      retained_boxes=[asdict(b.bounds if isinstance(b, Circle) else b) for b in self.retained],
                      retained_circles=[asdict(b) for b in self.retained if isinstance(b, Circle)])
        # Suppress planner stalls and handoffs throughout slowing/clearing too.
        hold = decision.stop_requested or decision.speed_limit_mps < speed
        overlay = [1.0, float(hold), float(self.generation)]
        # Keep the existing protocol's 1024-box limit even in crowded scenes.
        strips = min(16, max(1, 1024//max(1, len(self.retained))))
        for b in self.retained:
            for box in b.enclosing_strips(strips) if isinstance(b, Circle) else (b,):
                overlay.extend((box.xmin, box.ymin, box.xmax, box.ymax))
        return report, overlay
