"""ROS-independent Reeds-Shepp state space.

The path-family formulas are a Python adaptation of OMPL's BSD-licensed
``ReedsSheppStateSpace`` implementation (copyright 2010 Rice University).
They enumerate the complete 48-curve Reeds-Shepp family described in Sections
8.1--8.11 of the Reeds and Shepp paper.
"""

# The path-family formulas below are derived from OMPL. Its BSD notice follows:
#
# Copyright (c) 2010, Rice University
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 3. Neither the name of Rice University nor the names of its contributors may
#    be used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


_EPS = 10.0 * 2.220446049250313e-16
_NOP = "N"

_PATH_TYPES: tuple[tuple[str, ...], ...] = (
    ("L", "R", "L", _NOP, _NOP),
    ("R", "L", "R", _NOP, _NOP),
    ("L", "R", "L", "R", _NOP),
    ("R", "L", "R", "L", _NOP),
    ("L", "R", "S", "L", _NOP),
    ("R", "L", "S", "R", _NOP),
    ("L", "S", "R", "L", _NOP),
    ("R", "S", "L", "R", _NOP),
    ("L", "R", "S", "R", _NOP),
    ("R", "L", "S", "L", _NOP),
    ("R", "S", "R", "L", _NOP),
    ("L", "S", "L", "R", _NOP),
    ("L", "S", "R", _NOP, _NOP),
    ("R", "S", "L", _NOP, _NOP),
    ("L", "S", "L", _NOP, _NOP),
    ("R", "S", "R", _NOP, _NOP),
    ("L", "R", "S", "L", "R"),
    ("R", "L", "S", "R", "L"),
)


def _mod2pi(value: float) -> float:
    value = math.fmod(value, 2.0 * math.pi)
    if value < -math.pi:
        value += 2.0 * math.pi
    elif value > math.pi:
        value -= 2.0 * math.pi
    return value


def _polar(x: float, y: float) -> tuple[float, float]:
    return math.hypot(x, y), math.atan2(y, x)


def _tau_omega(
    u: float, v: float, xi: float, eta: float, phi: float
) -> tuple[float, float]:
    delta = _mod2pi(u - v)
    a = math.sin(u) - math.sin(delta)
    b = math.cos(u) - math.cos(delta) - 1.0
    t1 = math.atan2(eta * a - xi * b, xi * a + eta * b)
    t2 = 2.0 * (math.cos(delta) - math.cos(v) - math.cos(u)) + 3.0
    tau = _mod2pi(t1 + math.pi) if t2 < 0.0 else _mod2pi(t1)
    return tau, _mod2pi(tau - u + v - phi)


@dataclass(frozen=True)
class ReedsSheppState:
    """Planar truck pose used by :class:`ReedsSheppStateSpace`."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class ReedsSheppPath:
    """A shortest path with signed, turning-radius-normalized segments."""

    segment_types: tuple[str, ...]
    segment_lengths: tuple[float, ...]
    turning_radius: float

    @property
    def normalized_length(self) -> float:
        return sum(abs(value) for value in self.segment_lengths)

    @property
    def length(self) -> float:
        return self.turning_radius * self.normalized_length

    @property
    def reverse_ratio(self) -> float:
        total = self.normalized_length
        if total <= 1.0e-12:
            return 0.0
        return sum(abs(value) for value in self.segment_lengths if value < 0.0) / total

    @property
    def direction_switch_count(self) -> int:
        signs = [value < 0.0 for value in self.segment_lengths if abs(value) > 1.0e-12]
        return sum(left != right for left, right in zip(signs, signs[1:]))


def _candidate(type_index: int, *lengths: float) -> ReedsSheppPath:
    padded = tuple(lengths) + (0.0,) * (5 - len(lengths))
    return ReedsSheppPath(_PATH_TYPES[type_index], padded, 1.0)


def _lp_sp_lp(x: float, y: float, phi: float) -> tuple[float, float, float] | None:
    u, t = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if t < -_EPS:
        return None
    v = _mod2pi(phi - t)
    return (t, u, v) if v >= -_EPS else None


def _lp_sp_rp(x: float, y: float, phi: float) -> tuple[float, float, float] | None:
    u1, t1 = _polar(x + math.sin(phi), y - 1.0 - math.cos(phi))
    if u1 * u1 < 4.0:
        return None
    u = math.sqrt(max(0.0, u1 * u1 - 4.0))
    t = _mod2pi(t1 + math.atan2(2.0, u))
    v = _mod2pi(t - phi)
    return (t, u, v) if t >= -_EPS and v >= -_EPS else None


def _lp_rm_l(x: float, y: float, phi: float) -> tuple[float, float, float] | None:
    u1, theta = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if u1 > 4.0:
        return None
    u = -2.0 * math.asin(0.25 * u1)
    t = _mod2pi(theta + 0.5 * u + math.pi)
    v = _mod2pi(phi - t + u)
    return (t, u, v) if t >= -_EPS and u <= _EPS else None


def _lp_rup_lum_rm(x: float, y: float, phi: float) -> tuple[float, float, float] | None:
    xi = x + math.sin(phi)
    eta = y - 1.0 - math.cos(phi)
    rho = 0.25 * (2.0 + math.hypot(xi, eta))
    if rho > 1.0:
        return None
    u = math.acos(max(-1.0, min(1.0, rho)))
    t, v = _tau_omega(u, -u, xi, eta, phi)
    return (t, u, v) if t >= -_EPS and v <= _EPS else None


def _lp_rum_lum_rp(x: float, y: float, phi: float) -> tuple[float, float, float] | None:
    xi = x + math.sin(phi)
    eta = y - 1.0 - math.cos(phi)
    rho = (20.0 - xi * xi - eta * eta) / 16.0
    if not 0.0 <= rho <= 1.0:
        return None
    u = -math.acos(rho)
    if u < -0.5 * math.pi:
        return None
    t, v = _tau_omega(u, u, xi, eta, phi)
    return (t, u, v) if t >= -_EPS and v >= -_EPS else None


def _lp_rm_sm_lm(x: float, y: float, phi: float) -> tuple[float, float, float] | None:
    rho, theta = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if rho < 2.0:
        return None
    r = math.sqrt(max(0.0, rho * rho - 4.0))
    u = 2.0 - r
    t = _mod2pi(theta + math.atan2(r, -2.0))
    v = _mod2pi(phi - 0.5 * math.pi - t)
    return (t, u, v) if t >= -_EPS and u <= _EPS and v <= _EPS else None


def _lp_rm_sm_rm(x: float, y: float, phi: float) -> tuple[float, float, float] | None:
    rho, theta = _polar(-(y - 1.0 - math.cos(phi)), x + math.sin(phi))
    if rho < 2.0:
        return None
    t = theta
    u = 2.0 - rho
    v = _mod2pi(t + 0.5 * math.pi - phi)
    return (t, u, v) if t >= -_EPS and u <= _EPS and v <= _EPS else None


def _lp_rm_slm_rp(x: float, y: float, phi: float) -> tuple[float, float, float] | None:
    xi = x + math.sin(phi)
    eta = y - 1.0 - math.cos(phi)
    rho = math.hypot(xi, eta)
    if rho < 2.0:
        return None
    u = 4.0 - math.sqrt(max(0.0, rho * rho - 4.0))
    if u > _EPS:
        return None
    t = _mod2pi(math.atan2((4.0 - u) * xi - 2.0 * eta, -2.0 * xi + (u - 4.0) * eta))
    v = _mod2pi(t - phi)
    return (t, u, v) if t >= -_EPS and v >= -_EPS else None


def _all_candidates(x: float, y: float, phi: float) -> list[ReedsSheppPath]:
    paths: list[ReedsSheppPath] = []

    def add(index: int, values, transform=lambda values: values) -> None:
        if values is not None:
            paths.append(_candidate(index, *transform(values)))

    # CSC
    for args, index, transform in (
        ((x, y, phi), 14, lambda q: q),
        ((-x, y, -phi), 14, lambda q: tuple(-v for v in q)),
        ((x, -y, -phi), 15, lambda q: q),
        ((-x, -y, phi), 15, lambda q: tuple(-v for v in q)),
    ):
        add(index, _lp_sp_lp(*args), transform)
    for args, index, transform in (
        ((x, y, phi), 12, lambda q: q),
        ((-x, y, -phi), 12, lambda q: tuple(-v for v in q)),
        ((x, -y, -phi), 13, lambda q: q),
        ((-x, -y, phi), 13, lambda q: tuple(-v for v in q)),
    ):
        add(index, _lp_sp_rp(*args), transform)

    # CCC, including the backwards symmetry.
    for args, index, transform in (
        ((x, y, phi), 0, lambda q: q),
        ((-x, y, -phi), 0, lambda q: tuple(-v for v in q)),
        ((x, -y, -phi), 1, lambda q: q),
        ((-x, -y, phi), 1, lambda q: tuple(-v for v in q)),
    ):
        add(index, _lp_rm_l(*args), transform)
    xb = x * math.cos(phi) + y * math.sin(phi)
    yb = x * math.sin(phi) - y * math.cos(phi)
    for args, index, negate in (
        ((xb, yb, phi), 0, False),
        ((-xb, yb, -phi), 0, True),
        ((xb, -yb, -phi), 1, False),
        ((-xb, -yb, phi), 1, True),
    ):
        values = _lp_rm_l(*args)
        if values is not None:
            t, u, v = values
            result = (v, u, t)
            add(index, result, (lambda q: tuple(-z for z in q)) if negate else (lambda q: q))

    # CCCC
    variants = (
        ((x, y, phi), 2, 1.0), ((-x, y, -phi), 2, -1.0),
        ((x, -y, -phi), 3, 1.0), ((-x, -y, phi), 3, -1.0),
    )
    for function, same_middle in ((_lp_rup_lum_rm, False), (_lp_rum_lum_rp, True)):
        for args, index, sign in variants:
            values = function(*args)
            if values is None:
                continue
            t, u, v = values
            middle = u if same_middle else -u
            add(index, (sign * t, sign * u, sign * middle, sign * v))

    # CCSC and its backwards symmetry.
    def add_ccsc(function, variants, backwards: bool = False) -> None:
        for args, index, sign in variants:
            values = function(*args)
            if values is None:
                continue
            t, u, v = values
            if backwards:
                add(index, (sign * v, sign * u, sign * -0.5 * math.pi, sign * t))
            else:
                add(index, (sign * t, sign * -0.5 * math.pi, sign * u, sign * v))

    base_variants = (
        ((x, y, phi), 4, 1.0), ((-x, y, -phi), 4, -1.0),
        ((x, -y, -phi), 5, 1.0), ((-x, -y, phi), 5, -1.0),
    )
    add_ccsc(_lp_rm_sm_lm, base_variants)
    add_ccsc(_lp_rm_sm_rm, tuple((a, i + 4, s) for a, i, s in base_variants))
    back_variants = (
        ((xb, yb, phi), 6, 1.0), ((-xb, yb, -phi), 6, -1.0),
        ((xb, -yb, -phi), 7, 1.0), ((-xb, -yb, phi), 7, -1.0),
    )
    add_ccsc(_lp_rm_sm_lm, back_variants, True)
    add_ccsc(_lp_rm_sm_rm, tuple((a, i + 4, s) for a, i, s in back_variants), True)

    # CCSCC
    for args, index, sign in (
        ((x, y, phi), 16, 1.0), ((-x, y, -phi), 16, -1.0),
        ((x, -y, -phi), 17, 1.0), ((-x, -y, phi), 17, -1.0),
    ):
        values = _lp_rm_slm_rp(*args)
        if values is not None:
            t, u, v = values
            add(index, (sign * t, sign * -0.5 * math.pi, sign * u, sign * -0.5 * math.pi, sign * v))
    return paths


class ReedsSheppStateSpace:
    """Shortest paths for a car with bounded curvature and forward/reverse motion."""

    def __init__(self, turning_radius: float):
        if not math.isfinite(turning_radius) or turning_radius <= 0.0:
            raise ValueError("turning_radius must be finite and positive")
        self.turning_radius = float(turning_radius)

    @staticmethod
    def _state(value: ReedsSheppState | Sequence[float]) -> ReedsSheppState:
        if isinstance(value, ReedsSheppState):
            state = value
        else:
            if len(value) != 3:
                raise ValueError("a Reeds-Shepp state must contain x, y, and yaw")
            state = ReedsSheppState(float(value[0]), float(value[1]), float(value[2]))
        if not all(math.isfinite(item) for item in (state.x, state.y, state.yaw)):
            raise ValueError("Reeds-Shepp state values must be finite")
        return state

    def shortest_path(
        self, start: ReedsSheppState | Sequence[float], goal: ReedsSheppState | Sequence[float]
    ) -> ReedsSheppPath:
        start = self._state(start)
        goal = self._state(goal)
        dx, dy = goal.x - start.x, goal.y - start.y
        cosine, sine = math.cos(start.yaw), math.sin(start.yaw)
        x = (cosine * dx + sine * dy) / self.turning_radius
        y = (-sine * dx + cosine * dy) / self.turning_radius
        phi = _mod2pi(goal.yaw - start.yaw)
        candidates = _all_candidates(x, y, phi)
        if not candidates:
            # The complete family always has a solution; this is a deterministic
            # guard against numerical corruption at an unexpected singularity.
            raise RuntimeError("no finite Reeds-Shepp path candidate was generated")
        best = min(candidates, key=lambda path: path.normalized_length)
        return ReedsSheppPath(best.segment_types, best.segment_lengths, self.turning_radius)

    def candidate_paths(
        self,
        start: ReedsSheppState | Sequence[float],
        goal: ReedsSheppState | Sequence[float],
    ) -> tuple[ReedsSheppPath, ...]:
        """Return all distinct feasible RS candidates in deterministic order.

        Candidates that differ only through numerically insignificant segment
        lengths at a family singularity are collapsed.  The retained paths
        remain exact signed Reeds-Shepp proposals; no articulated-vehicle or
        collision assumptions are applied here.
        """

        start = self._state(start)
        goal = self._state(goal)
        dx, dy = goal.x - start.x, goal.y - start.y
        cosine, sine = math.cos(start.yaw), math.sin(start.yaw)
        x = (cosine * dx + sine * dy) / self.turning_radius
        y = (-sine * dx + cosine * dy) / self.turning_radius
        phi = _mod2pi(goal.yaw - start.yaw)
        generated = _all_candidates(x, y, phi)
        if not generated:
            raise RuntimeError("no finite Reeds-Shepp path candidate was generated")

        unique: dict[tuple[tuple[str, float], ...], ReedsSheppPath] = {}
        for path in generated:
            signature = tuple(
                (kind, round(length, 12))
                for kind, length in zip(path.segment_types, path.segment_lengths)
                if kind != _NOP and abs(length) > 1.0e-12
            )
            unique.setdefault(
                signature,
                ReedsSheppPath(
                    path.segment_types,
                    path.segment_lengths,
                    self.turning_radius,
                ),
            )
        return tuple(
            sorted(
                unique.values(),
                # Sorting is stable, so equal-length ties retain the same
                # generator order used by shortest_path's min() selection.
                key=lambda path: path.normalized_length,
            )
        )

    def distance(
        self, start: ReedsSheppState | Sequence[float], goal: ReedsSheppState | Sequence[float]
    ) -> float:
        return self.shortest_path(start, goal).length

    def interpolate(
        self,
        start: ReedsSheppState | Sequence[float],
        path: ReedsSheppPath,
        distance: float,
    ) -> ReedsSheppState:
        """Interpolate at physical arc length from ``start`` along ``path``."""

        start = self._state(start)
        if not math.isfinite(distance):
            raise ValueError("interpolation distance must be finite")
        remaining = min(max(float(distance), 0.0), path.length) / self.turning_radius
        x = y = 0.0
        yaw = start.yaw
        for segment_type, segment_length in zip(path.segment_types, path.segment_lengths):
            if remaining <= 0.0:
                break
            travel = min(remaining, abs(segment_length))
            value = math.copysign(travel, segment_length)
            remaining -= travel
            if segment_type == "L":
                x += math.sin(yaw + value) - math.sin(yaw)
                y += -math.cos(yaw + value) + math.cos(yaw)
                yaw += value
            elif segment_type == "R":
                x += -math.sin(yaw - value) + math.sin(yaw)
                y += math.cos(yaw - value) - math.cos(yaw)
                yaw -= value
            elif segment_type == "S":
                x += value * math.cos(yaw)
                y += value * math.sin(yaw)
        return ReedsSheppState(
            start.x + x * self.turning_radius,
            start.y + y * self.turning_radius,
            _mod2pi(yaw),
        )
