"""Adapters for the app's autonomous speed limit and each planner's parameters."""
from math import copysign, isfinite
from pathlib import Path

import yaml

DEFAULT_MAX_SPEED_MPS = 0.3
MIN_MAX_SPEED_MPS = 0.05
MAX_MAX_SPEED_MPS = 0.5


def validate_max_speed(speed):
    if not isfinite(speed) or not MIN_MAX_SPEED_MPS <= speed <= MAX_MAX_SPEED_MPS:
        raise ValueError("Max speed must be between 0.05 and 0.50 m/s")
    return speed


def planner_speed_parameters(planner, speed, parameter_file):
    """Set forward speed, retaining lower reverse limits and compatible floors."""
    validate_max_speed(speed)
    data = yaml.safe_load(Path(parameter_file).read_text()) or {}
    values = {}

    def flatten(mapping, prefix=""):
        for key, value in mapping.items():
            name = prefix + key
            if isinstance(value, dict):
                flatten(value, name + ".")
            else:
                values[name] = value

    for section in ("/**", "/**/planner", "planner", "/planner"):
        if section in data:
            flatten(data[section].get("ros__parameters", {}))
    if planner in ("v5_planner", "cpp_v5_planner"):
        reverse = min(float(values.get("maximum_reverse_speed_mps", .3)), speed)
        return {"maximum_forward_speed_mps": speed, "maximum_reverse_speed_mps": reverse,
                "minimum_reference_speed_mps": min(float(values.get("minimum_reference_speed_mps", .1)), speed, reverse)}
    if planner == "truck_hybrid_astar":
        reverse = min(float(values.get("speed.max_speed_reverse", .25)), speed)
        return {"speed.max_speed_forward": speed, "speed.max_speed_reverse": reverse,
                "speed.min_speed": min(float(values.get("speed.min_speed", .08)), speed, reverse),
                "speed.slow_speed": min(float(values.get("speed.slow_speed", .15)), speed, reverse)}
    if planner == "straight_line_planner":
        return {"velocity_mps": copysign(speed, float(values.get("velocity_mps", .3)))}
    return {}
