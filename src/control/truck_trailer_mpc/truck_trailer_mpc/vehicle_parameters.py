"""Apply physical vehicle parameters at the ROS boundary, preserving tuning."""
from dataclasses import replace
from math import isfinite


VEHICLE_PARAMETERS = dict.fromkeys((
    "wheel_base", "hitch_offset_m", "trailer_length_m", "max_articulation_rad",
    "max_speed_mps", "max_reverse_speed_mps", "max_steer_rad",
    "max_steer_rate_rad_s", "max_acceleration_mps2",
), -1.0)


def apply_vehicle_parameters(config, parameters):
    """A -1 sentinel leaves standalone controller YAML values in effect."""
    values = {}
    for key in VEHICLE_PARAMETERS:
        value = float(parameters.get(key, -1.0))
        if value == -1.0:
            continue
        if not isfinite(value) or value < 0 or value == 0 and key != "hitch_offset_m":
            raise ValueError(f"Invalid vehicle parameter {key}")
        values[key] = value
    geometry = {target: values[key] for key, target in (
        ("wheel_base", "L1"), ("hitch_offset_m", "L1c"), ("trailer_length_m", "L2"),
    ) if key in values}
    changes = {target: values[key] for key, target in (
        ("max_articulation_rad", "gamma_max_rad"), ("max_speed_mps", "V1_max_mps"),
        ("max_steer_rate_rad_s", "max_steer_rate_radps"), ("max_acceleration_mps2", "max_V1_rate_mps2"),
    ) if key in values}
    if geometry:
        changes["geom"] = replace(config.geom, **geometry)
    if "max_reverse_speed_mps" in values:
        changes["V1_min_mps"] = -values["max_reverse_speed_mps"]
    if "max_steer_rad" in values:
        changes.update(umin=-values["max_steer_rad"], umax=values["max_steer_rad"])
    return replace(config, **changes)
