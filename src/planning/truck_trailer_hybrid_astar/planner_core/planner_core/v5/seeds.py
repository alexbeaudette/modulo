"""Deterministic, cached, Gaussian and random seeds for goal-out shooting.

Seed order per family (the search interleaves families):

1. ``exit``: goal-out sections copied from approach-region exits whose end
   state is closest to the start (reversed, an exit is the arrival phase),
   preferring C++ V4 Reeds-Shepp prefixes with matching gear phases;
2. ``geometry``: the imported deterministic seeds. ``yard_maneuver_search``
   R seeds (heading-change steering, three lengths), the ``cascade`` FR
   approach/escape seeds, RFR/FRFR as those FR seeds after a short
   preparatory phase, plus Tracailer ``goalConnection`` seeds (a longer
   escape, compact S-bend escapes, a pure-reverse Dubins seed and S-shaped
   reverse seeds). Other section counts use a generalised pattern;
3. ``cache``: parameters that solved a previous mission for this family;
4. ``gaussian``: perturbations of good seeds or near-miss solutions;
5. ``random``: uniform draws inside the bounds.

Parameter order is the shooting order: start-side sections in execution
order, then the arrival phase in goal-out order (the imported code stores the
arrival phase in execution order and reverses it; the vectors below are the
same seeds, re-ordered).

All randomness comes from one ``numpy.random.Generator`` built from the
configured seed, so candidate generation is reproducible.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from itertools import zip_longest

import numpy as np

from planner_core.common import trailer_rear_axle_position, wrap_to_pi
from planner_core.cpp_hybrid_astar_v4.rs_seeds import _fit_sections, _legs
from planner_core.hybrid_astar.reeds_shepp import ReedsSheppStateSpace


@dataclass(frozen=True)
class ShootingSeed:
    family: str
    source: str
    seed_id: str
    vector: np.ndarray


class SeedCache:
    """Recently accepted parameter vectors per family (per planner instance)."""

    def __init__(self, maximum_per_family: int = 8):
        self.maximum = int(maximum_per_family)
        self._entries: dict[str, deque] = {}

    def add(self, family: str, vector) -> None:
        entries = self._entries.setdefault(family, deque(maxlen=self.maximum))
        entries.appendleft(np.asarray(vector, dtype=float).copy())

    def get(self, family: str) -> tuple[np.ndarray, ...]:
        return tuple(self._entries.get(family, ()))

    def __len__(self) -> int:
        return sum(len(entries) for entries in self._entries.values())


def _clip(problem, vector) -> np.ndarray:
    inset = np.minimum(1.0e-6, 0.25 * (problem.upper - problem.lower))
    return np.clip(np.asarray(vector, dtype=float), problem.lower + inset, problem.upper - inset)


def _pose_distance(first, second, geometry) -> float:
    ax, ay = trailer_rear_axle_position(first, geometry)
    bx, by = trailer_rear_axle_position(second, geometry)
    return math.hypot(ax - bx, ay - by) + geometry.trailer_wheelbase * (
        abs(wrap_to_pi(first.psi2 - second.psi2)) + 0.5 * abs(wrap_to_pi(first.gamma - second.gamma))
    )


def exit_seeds(problem, exits, limit: int) -> list[ShootingSeed]:
    """Seed the arrival from an exit and the prefix from its truck RS path.

    As in C++ V4, only paths whose gear legs match the requested prefix are
    used. These are geometric guesses, never authoritative trajectories:
    articulated shooting and replay still validate the complete manoeuvre.
    """

    family = problem.family
    spp = family.sections_per_phase
    if not exits or limit <= 0:
        return []
    geometry = problem.geometry
    ranked = sorted(
        (item for item in exits if item.gear == -family.arrival_gear),
        key=lambda item: (_pose_distance(item.end_state, problem.start, geometry), item.exit_id),
    )
    seeds = []
    prefix = family.prefix_section_count
    steering_rad = min(math.radians(25.0), problem.maximum_steering)
    # One RS prefix per configured steering angle (``exit_rs_steering_deg``);
    # gentler arcs swing the trailer less across an inside corner.
    angles = dict.fromkeys(min(math.radians(value), problem.maximum_steering)
                           for value in problem.config.exit_rs_steering_deg)
    spaces = [(angle, "" if len(angles) == 1 else f"{math.degrees(angle):.0f}",
               ReedsSheppStateSpace(geometry.truck_wheelbase / math.tan(angle))) for angle in angles]
    rs_seeds = {angle: [] for angle in angles}
    for goal_exit in ranked[:limit]:
        # Keep arrival sections in goal-out order: reconstruction reverses
        # this phase once, after integrating out from the parked state.
        arrival_lengths, arrival_steering = _fit_sections(
            [(value / steering_rad, length) for length, value in zip(goal_exit.lengths, goal_exit.steering)],
            spp, steering_rad, problem.config.minimum_section_length_m,
        )
        target = goal_exit.end_state
        for angle, tag, space in spaces if prefix else ():
            for path in space.candidate_paths(
                (problem.start.x1, problem.start.y1, problem.start.psi1),
                (target.x1, target.y1, target.psi1),
            ):
                legs = _legs(path)
                if tuple(gear for gear, _ in legs) != family.gears[:-1]:
                    continue
                if path.length > 5.0 * geometry.trailer_wheelbase:
                    continue
                lengths, steering = [], []
                for _, segments in legs:
                    fitted_lengths, fitted_steering = _fit_sections(
                        segments, spp, angle, problem.config.minimum_section_length_m,
                    )
                    lengths.extend(fitted_lengths)
                    steering.extend(fitted_steering)
                rs_seeds[angle].append((path.length + sum(arrival_lengths), ShootingSeed(
                    family.name, "exit", f"exit_{goal_exit.exit_id}_{goal_exit.template}_rs{tag}",
                    _clip(problem, lengths + arrival_lengths + steering + arrival_steering),
                )))
                break
        gap = math.hypot(goal_exit.end_state.x1 - problem.start.x1, goal_exit.end_state.y1 - problem.start.y1)
        prefix_length = max(problem.config.minimum_section_length_m * 2.0, min(gap, geometry.trailer_wheelbase) / 3.0)
        lengths = [prefix_length] * prefix + arrival_lengths
        steering = [0.0] * prefix + arrival_steering
        seeds.append(ShootingSeed(
            family.name, "exit", f"exit_{goal_exit.exit_id}_{goal_exit.template}",
            _clip(problem, lengths + steering),
        ))
    # Shortest first per steering angle, the angles taking turns.
    ranked_rs = [[seed for _, seed in sorted(group, key=lambda item: (item[0], item[1].seed_id))]
                 for group in rs_seeds.values()]
    interleaved = [seed for row in zip_longest(*ranked_rs) for seed in row if seed is not None]
    return (interleaved + seeds)[:limit]


def geometry_seeds(problem, limit: int) -> list[ShootingSeed]:
    """Mirror-symmetric geometric guesses for any gear-phase family."""

    if limit <= 0:
        return []
    family = problem.family
    spp = family.sections_per_phase
    geometry = problem.geometry
    start, goal = problem.start, problem.goal_state
    drawbar = float(geometry.trailer_wheelbase)
    maximum = min(math.radians(25.0), problem.maximum_steering)
    heading_change = wrap_to_pi(start.psi1 - goal.psi1)
    primary = 1.0 if heading_change >= 0.0 else -1.0
    direct = math.hypot(start.x1 - goal.x1, start.y1 - goal.y1)
    minimum_radius = geometry.truck_wheelbase / max(math.tan(problem.maximum_steering), 1e-9)
    dx, dy = start.x1 - goal.x1, start.y1 - goal.y1
    lateral = -math.sin(goal.psi1) * dx + math.cos(goal.psi1) * dy
    seeds = []
    for side in (primary, -primary):
        for escape in (0.6 * drawbar, 0.9 * drawbar, 1.2 * drawbar):
            # Arrival phase in goal-out order (imported cascade pattern).
            out_lengths = [escape, 0.72 * drawbar, 2.2 * drawbar]
            out_steering = [0.0, side * maximum, 0.0]
            if abs(heading_change) < math.radians(15.0):
                radius = max(0.75 * drawbar, 1.5 * minimum_radius)
                angle = math.acos(float(np.clip(1.0 - abs(lateral) / (2.0 * radius), -0.5, 0.999)))
                sign = 1.0 if lateral >= 0.0 else -1.0
                delta = math.atan(geometry.truck_wheelbase / radius) * sign * side
                out_lengths = [radius * angle, radius * angle, 2.0 * escape]
                out_steering = [delta, -delta, 0.0]
            elif abs(heading_change) < math.radians(75.0):
                out_lengths[1] = abs(heading_change) * geometry.truck_wheelbase / max(math.tan(maximum), 1e-9)
            # Other section counts repeat the three-section pattern.
            out_lengths = (out_lengths * spp)[:spp]
            out_steering = (out_steering * spp)[:spp]
            prefix_lengths, prefix_steering = [], []
            phases = len(family.gears) - 1
            for phase in range(phases):
                for local in range(spp):
                    if phase == 0 and local == 0:
                        prefix_lengths.append(min(direct + 0.8 * drawbar, problem.upper[0]) if phases == 1
                                              else max(0.5, min(direct / max(phases, 1), drawbar)))
                    else:
                        prefix_lengths.append(max(0.5, min(direct / (phases + 1), drawbar)) * (1.0 + 0.2 * local))
                    turn = ((phase + local) % 3)
                    prefix_steering.append(0.0 if turn == 0 else side * maximum * (1.0 if turn == 1 else -1.0))
            vector = _clip(problem, prefix_lengths + out_lengths + prefix_steering + out_steering)
            seeds.append(ShootingSeed(
                family.name, "geometry",
                f"geometry_{'left' if side > 0 else 'right'}_{escape / drawbar:.1f}", vector,
            ))
            if len(seeds) >= limit:
                return seeds
    return seeds


def _cascade_fr(problem):
    """The imported cascade FR seeds: [F x3 | goal-out x3], lengths then steering."""

    geometry = problem.geometry
    start, goal = problem.start, problem.goal_state
    drawbar = float(geometry.trailer_wheelbase)
    maximum = problem.maximum_steering
    heading_change = wrap_to_pi(start.psi1 - goal.psi1)
    primary = 1.0 if heading_change >= 0.0 else -1.0
    direct = math.hypot(start.x1 - goal.x1, start.y1 - goal.y1)
    approach = min(direct + 0.8 * drawbar, float(problem.upper[0]))
    minimum_radius = geometry.truck_wheelbase / max(math.tan(maximum), 1e-9)
    lateral = -math.sin(goal.psi1) * (start.x1 - goal.x1) + math.cos(goal.psi1) * (start.y1 - goal.y1)
    seeds = []
    # Escapes 0.6/0.9/1.2 are the imported cascade; 1.6 is Tracailer's extra one.
    for side in (primary, -primary):
        for escape in (0.6, 0.9, 1.2, 1.6):
            lengths = [approach, drawbar, 0.75 * drawbar, escape * drawbar, 0.72 * drawbar, 2.2 * drawbar]
            steering = [0.0, 0.0, 0.0, 0.0, side * min(math.radians(25.0), maximum), 0.0]
            if abs(heading_change) < math.radians(15.0):
                radius = max(0.75 * drawbar, 1.5 * minimum_radius)
                angle = math.acos(float(np.clip(1.0 - abs(lateral) / (2.0 * radius), -0.5, 0.999)))
                delta = math.atan(geometry.truck_wheelbase / radius) * (1.0 if lateral >= 0.0 else -1.0) * side
                lengths[3:6] = [radius * angle, radius * angle, 2.0 * escape * drawbar]
                steering[3:6] = [delta, -delta, 0.0]
            elif abs(heading_change) < math.radians(75.0):
                lengths[4] = abs(heading_change) * geometry.truck_wheelbase / math.tan(abs(steering[4]))
            seeds.append((f"cascade_{'primary' if side == primary else 'other'}_{escape:.1f}", side == primary,
                          lengths, steering))
    if abs(heading_change) < math.radians(90.0):
        # Tracailer compact S-bend escapes.
        for turn in (-1.0, 1.0):
            lengths = [max(direct, drawbar), 0.25 * drawbar, 0.25 * drawbar, 0.6 * drawbar, 0.6 * drawbar,
                       0.5 * drawbar]
            steering = [0.0, 0.0, 0.0, 0.3 * turn * maximum, -0.3 * turn * maximum, 0.0]
            seeds.append((f"s_bend_{'left' if turn > 0 else 'right'}", turn == primary, lengths, steering))
    return seeds


def _reverse_only(problem):
    """Imported R seeds, Tracailer's Dubins pure-reverse seed and S reverses."""

    geometry = problem.geometry
    start, goal = problem.start, problem.goal_state
    maximum = problem.maximum_steering
    drawbar = float(geometry.trailer_wheelbase)
    direct = math.hypot(start.x1 - goal.x1, start.y1 - goal.y1)
    distance = max(direct, 2.0)
    angle = wrap_to_pi(goal.psi1 - start.psi1)
    steering = float(np.clip(math.atan(-angle * geometry.truck_wheelbase / distance), -0.8 * maximum, 0.8 * maximum))
    seeds = []
    for scale in (1.0, 1.25, 1.5):
        for side in (1.0, -1.0):
            # Executed angles steering + side*(6, -6, 0) deg; goal-out order reversed.
            executed = [steering + side * math.radians(value) for value in (6.0, -6.0, 0.0)]
            seeds.append((f"reverse_{scale:.2f}_{'left' if side > 0 else 'right'}",
                          [distance * scale / 3.0] * 3, executed[::-1]))
    radius = geometry.truck_wheelbase / math.tan(maximum)
    try:
        paths = ReedsSheppStateSpace(radius).candidate_paths(
            (goal.x1, goal.y1, goal.psi1), (start.x1, start.y1, start.psi1)
        )
    except (RuntimeError, TypeError, ValueError, OverflowError):
        paths = ()
    for path in paths:
        segments = [(kind, length) for kind, length in zip(path.segment_types, path.segment_lengths)
                    if kind != "N" and abs(length) > 1e-9]
        if not segments or len(segments) > 3 or any(length < 0.0 for _, length in segments):
            continue
        # Goal-out forward Dubins path from the parked pose to the start pose.
        while len(segments) < 3:
            segments.append(("S", 0.0))
        lengths = [abs(length) * radius for _, length in segments]
        steering = [maximum if kind == "L" else -maximum if kind == "R" else 0.0 for kind, _ in segments]
        seeds.append(("dubins_reverse", lengths, steering))
        break
    for turn in (-1.0, 1.0):
        span = max(direct, drawbar)
        seeds.append((f"s_reverse_{'left' if turn > 0 else 'right'}", [0.35 * span, 0.35 * span, 0.3 * span],
                      [turn * 0.3 * maximum, -turn * 0.3 * maximum, 0.0]))
    return seeds


def reference_seeds(problem, limit: int) -> list[ShootingSeed]:
    """The imported deterministic seeds mapped onto one gear-phase family."""

    family = problem.family
    if limit <= 0:
        return []
    if family.sections_per_phase != 3 or family.arrival_gear != -1:
        return geometry_seeds(problem, limit)
    drawbar = float(problem.geometry.trailer_wheelbase)
    vectors = []
    if family.name == "R":
        for seed_id, lengths, steering in _reverse_only(problem):
            vectors.append((seed_id, lengths + steering))
    else:
        extra = family.prefix_section_count - 3
        for seed_id, primary, lengths, steering in _cascade_fr(problem):
            # RFR/FRFR: a real preparatory phase before the FR seed (0.18 L2
            # per phase, +-8 deg), turned to the seed's side as imported.
            side = 1.0 if primary else -1.0
            prefix_lengths = [0.18 * drawbar / 3.0] * extra
            prefix_steering = [side * math.radians(value) for value in (8.0, -8.0, 0.0)] * (extra // 3)
            vectors.append((seed_id, prefix_lengths + lengths[:3] + lengths[3:]
                            + prefix_steering + steering[:3] + steering[3:]))
    return [ShootingSeed(family.name, "geometry", seed_id, _clip(problem, vector))
            for seed_id, vector in vectors[:limit]]


def cache_seeds(problem, cache: SeedCache | None) -> list[ShootingSeed]:
    if cache is None:
        return []
    return [
        ShootingSeed(problem.family.name, "cache", f"cache_{index}", _clip(problem, vector))
        for index, vector in enumerate(cache.get(problem.family.name))
        if vector.shape == problem.lower.shape
    ]


def gaussian_seeds(problem, bases, count: int, generator, config) -> list[ShootingSeed]:
    """Perturb good bases; ``bases`` is a sequence of (seed_id, vector)."""

    if count <= 0 or not bases:
        return []
    sections = problem.family.section_count
    seeds = []
    for index in range(count):
        base_id, base = bases[index % len(bases)]
        sigma = np.concatenate((
            np.maximum(config.gaussian_length_sigma_fraction * base[:sections], config.gaussian_length_sigma_minimum_m),
            np.full(sections, config.gaussian_steering_sigma_rad),
        ))
        seeds.append(ShootingSeed(
            problem.family.name, "gaussian", f"gaussian_{index}_of_{base_id}",
            _clip(problem, generator.normal(base, sigma)),
        ))
    return seeds


def random_seeds(problem, count: int, generator) -> list[ShootingSeed]:
    if count <= 0:
        return []
    sections = problem.family.section_count
    wheelbase = problem.geometry.trailer_wheelbase
    seeds = []
    for index in range(count):
        lengths = generator.uniform(problem.lower[:sections], np.minimum(problem.upper[:sections], 1.5 * wheelbase))
        steering = generator.uniform(problem.lower[sections:], problem.upper[sections:])
        seeds.append(ShootingSeed(problem.family.name, "random", f"random_{index}", _clip(problem, np.r_[lengths, steering])))
    return seeds


__all__ = [
    "SeedCache", "ShootingSeed", "cache_seeds", "exit_seeds", "gaussian_seeds", "geometry_seeds", "random_seeds",
    "reference_seeds",
]
