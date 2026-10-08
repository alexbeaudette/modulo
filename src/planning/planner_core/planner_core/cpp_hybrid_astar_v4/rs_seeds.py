"""Reeds-Shepp prefix seeds for V4 manoeuvres.

A multi-leg manoeuvre is a prefix (candidate -> exit start pose) followed by
the exit leg reversed into the bay. The truck's Reeds-Shepp path from the
candidate to the exit start pose gives the prefix's gear pattern and, after
fitting its segments into the variant's sections, a structurally correct seed
(the trailer is ignored; the solver corrects it). The gear pattern also picks
the variant: F -> FR, R-F -> RFR, F-R-F -> FRFR. Paths whose last segment is
reverse would merge into the final reverse leg and are not used.
"""

from __future__ import annotations

import math

from planner_core.hybrid_astar.reeds_shepp import ReedsSheppStateSpace

PATTERN_TO_VARIANT = {
    (1,): "fr_3x3",
    (-1, 1): "rfr_2x2x3",
    (1, -1, 1): "frfr_2x2x2x3",
}


def _legs(path):
    """Group a Reeds-Shepp path into gear legs of (steering sign, metres)."""
    legs: list[tuple[int, list[tuple[int, float]]]] = []
    for kind, length in zip(path.segment_types, path.segment_lengths):
        if kind == "N" or abs(length) <= 1.0e-9:
            continue
        gear = 1 if length > 0.0 else -1
        turn = {"L": 1, "R": -1, "S": 0}[kind]
        metres = abs(length) * path.turning_radius
        if not legs or legs[-1][0] != gear:
            legs.append((gear, []))
        legs[-1][1].append((turn, metres))
    return legs


def _fit_sections(segments, count, steering, minimum):
    """Merge/split (turn sign, metres) segments into ``count`` sections."""
    sections = [[metres, turn * steering] for turn, metres in segments]
    while len(sections) > count:
        # Merge the shortest section into its shorter neighbour.
        index = min(range(len(sections)), key=lambda i: sections[i][0])
        neighbours = [j for j in (index - 1, index + 1) if 0 <= j < len(sections)]
        other = min(neighbours, key=lambda j: sections[j][0])
        a, b = sections[index], sections[other]
        total = a[0] + b[0]
        merged = [total, (a[0] * a[1] + b[0] * b[1]) / max(total, 1.0e-9)]
        low, high = sorted((index, other))
        sections[low:high + 1] = [merged]
    while len(sections) < count:
        index = max(range(len(sections)), key=lambda i: sections[i][0])
        length, value = sections[index]
        sections[index:index + 1] = [[0.5 * length, value], [0.5 * length, value]]
    return [max(minimum, length) for length, _ in sections], [value for _, value in sections]


def rs_prefix_options(state, target, variants, geometry, *, steering_rad, minimum_section_m,
                      maximum_options=3):
    """RS-derived prefix options from ``state`` to ``target`` (truck poses).

    Returns ``(variant_id, prefix_lengths, prefix_steering, rs_length_m)``
    tuples, shortest first, for variants whose leg structure is in
    ``variants`` (a mapping variant_id -> ManeuverVariant).
    """

    radius = geometry.truck_wheelbase / math.tan(steering_rad)
    space = ReedsSheppStateSpace(radius)
    options = []
    for path in space.candidate_paths(
        (state.x1, state.y1, state.psi1), (target.x1, target.y1, target.psi1)
    ):
        legs = _legs(path)
        pattern = tuple(gear for gear, _ in legs)
        variant_id = PATTERN_TO_VARIANT.get(pattern)
        if variant_id is None or variant_id not in variants:
            continue
        variant = variants[variant_id]
        lengths, steering = [], []
        for (gear, segments), count in zip(legs, variant.sections_per_leg[:-1]):
            fitted_lengths, fitted_steering = _fit_sections(
                segments, count, steering_rad, minimum_section_m
            )
            lengths.extend(fitted_lengths)
            steering.extend(fitted_steering)
        options.append((variant_id, lengths, steering, path.length))
        if len(options) >= maximum_options:
            break
    return options


__all__ = ["PATTERN_TO_VARIANT", "rs_prefix_options"]
