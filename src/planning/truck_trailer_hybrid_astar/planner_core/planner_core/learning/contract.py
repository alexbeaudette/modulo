"""Versioned inputs and demonstrated-action vocabulary shared by both policies.

Lengths are metres and angles are radians. Coordinates are relative to the
current trailer rear axle, with x forward and y left. No search outcomes,
chosen actions, world coordinates, or identifiers enter the observation.
"""

import math

import numpy as np

CONTRACT_SCHEMA = "planner_imitation/v1"
CROP_SHAPE = (3, 160, 160)
CHANNEL_NAMES = ("hard_occupancy", "known", "out_of_map")
# Integer quarter-degrees make the fixed union exact before conversion.
STEERING_RADIANS = tuple(math.radians(v / 4) for v in sorted(
    set(range(-120, 121, 15)) | set(range(-120, 121, 20))))
ACTIONS = tuple((direction, steering) for direction in (-1, 1) for steering in STEERING_RADIANS)
ACTION_COUNT = len(ACTIONS)
GEOMETRY_NAMES = (
    "truck_wheelbase", "hitch_offset", "trailer_wheelbase", "truck_width",
    "truck_front_overhang", "truck_rear_overhang", "trailer_width",
    "trailer_front_overhang", "trailer_rear_overhang", "collision_margin",
)
ENVELOPE_NAMES = (
    "minimum_longitudinal", "maximum_longitudinal", "minimum_lateral", "maximum_lateral",
)
MARGIN_NAMES = ("front", "rear", "left", "right")
TOLERANCE_NAMES = (
    "maximum_abs_articulation", "maximum_abs_steering",
    "maximum_abs_trailer_yaw_error", "containment_tolerance",
)
SCALAR_NAMES = (
    "articulation_sin", "articulation_cos", "steering_rad", "current_direction",
    "distance_since_last_direction_switch_m", "goal_relative_x_m", "goal_relative_y_m",
    "goal_heading_sin", "goal_heading_cos", "required_arrival_direction",
    *GEOMETRY_NAMES,
    *("goal_envelope_" + n for n in ENVELOPE_NAMES),
    *("goal_margin_" + n for n in MARGIN_NAMES),
    *("goal_" + n for n in TOLERANCE_NAMES),
    "native_goal_direction", "native_trailer_yaw_either_polarity",
)
MAP_FEATURE_NAMES = tuple(
    f"{channel}_mean_y{y}_x{x}"
    for channel in CHANNEL_NAMES for y in range(4) for x in range(4)
)


def contract_manifest():
    """Return the exact, JSON-compatible feature/action contract for checkpoints."""
    return {
        "schema": CONTRACT_SCHEMA,
        "scalar_names": list(SCALAR_NAMES),
        "actions": [[direction, steering] for direction, steering in ACTIONS],
        "crop_shape": list(CROP_SHAPE),
        "channel_names": list(CHANNEL_NAMES),
        "crop_resolution_m": 0.25,
        "crop_half_extent_m": 20.0,
        "crop_axis_order": "record,channel,local_y,local_x",
        "map_feature_names": list(MAP_FEATURE_NAMES),
    }


def encode_action(direction, steering):
    """Encode an exact teacher target; unsupported steering is never rounded."""
    if direction not in (-1, 1) or not math.isfinite(steering):
        raise ValueError("action direction must be -1/+1 and steering finite")
    hits = [i for i, value in enumerate(STEERING_RADIANS) if abs(value - steering) <= 1e-6]
    if len(hits) != 1:
        raise ValueError("steering is outside the fixed teacher action vocabulary")
    return hits[0] + (len(STEERING_RADIANS) if direction == 1 else 0)


def observation_vector(record):
    """Select only the documented input fields, in SCALAR_NAMES order."""
    features, geometry, goal = record["features"], record["geometry"], record["effective_goal"]
    articulation = float(features["signed_articulation_rad"])
    heading = float(features["goal_relative_trailer_heading_rad"])
    if not math.isfinite(articulation) or not math.isfinite(heading):
        raise ValueError("input angles must be finite")
    if features["current_direction"] not in (-1, 1):
        raise ValueError("current_direction must be -1/+1")
    if features["required_arrival_direction"] not in (-1, 1):
        raise ValueError("required_arrival_direction must be -1/+1")
    if goal["native_goal_direction"] not in (-1, 0, 1):
        raise ValueError("native_goal_direction must be -1/0/+1")
    if not isinstance(goal["native_trailer_yaw_either_polarity"], bool):
        raise ValueError("native_trailer_yaw_either_polarity must be boolean")
    if float(features["distance_since_last_direction_switch_m"]) < 0:
        raise ValueError("switch history distance must be nonnegative")
    result = np.asarray([
        math.sin(articulation), math.cos(articulation), features["steering_rad"],
        features["current_direction"], features["distance_since_last_direction_switch_m"],
        features["goal_relative_x_m"], features["goal_relative_y_m"],
        math.sin(heading), math.cos(heading), features["required_arrival_direction"],
        *(geometry[n] for n in GEOMETRY_NAMES),
        *(goal["envelope"][n] for n in ENVELOPE_NAMES),
        *(goal["margins"][n] for n in MARGIN_NAMES),
        *(goal[n] for n in TOLERANCE_NAMES),
        goal["native_goal_direction"], goal["native_trailer_yaw_either_polarity"],
    ], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("all scalar features must be finite")
    return result


def validate_crops(crops):
    """Require conservative binary occupancy and explicit known/outside masks."""
    array = np.asarray(crops)
    if array.ndim != 4 or array.shape[1:] != CROP_SHAPE:
        raise ValueError(f"crops must have shape [N,{CROP_SHAPE}]")
    # Bound temporary allocations when validating a full campaign.
    for start in range(0, len(array), 128):
        chunk = array[start:start + 128]
        if not np.all((chunk == 0) | (chunk == 1)):
            raise ValueError("crop channels must be binary and finite")
        occupancy, known, outside = (chunk[:, i] for i in range(3))
        if np.any((outside == 1) & (known == 1)):
            raise ValueError("out-of-map cells cannot be known")
        if np.any((known == 0) & (occupancy == 0)):
            raise ValueError("unknown and out-of-map cells must be occupied")
    return array


def map_summary(crops):
    """Return 48 fixed spatial means: channel-major, then local y, then x."""
    array = validate_crops(crops)
    return array.reshape(len(array), 3, 4, 40, 4, 40).mean(axis=(3, 5), dtype=np.float32).reshape(-1, 48)
