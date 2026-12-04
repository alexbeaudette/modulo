"""The measured Hunter operating envelope must agree across robot profiles."""
import math
from pathlib import Path
import struct

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
LIMIT = math.radians(21.0)


def parameters(path):
    return yaml.safe_load((ROOT / path).read_text())["/**"]["ros__parameters"]


@pytest.mark.parametrize("package", ["truck_lqr", "truck_trailer_lqr", "truck_mpc", "thesis_controllers"])
def test_controller_robot_profiles_share_measured_limit(package):
    filename = "thesis_controllers" if package == "thesis_controllers" else package
    assert parameters(f"src/control/{package}/config/{filename}.param.yaml")["max_steer_rad"] == pytest.approx(LIMIT)


def test_trailer_mpc_default_and_yaml_use_measured_envelope():
    from truck_trailer_mpc.core import TruckTrailerMpcConfig, load_controller_config
    for config in (TruckTrailerMpcConfig(), load_controller_config()):
        assert config.umin == pytest.approx(-LIMIT)
        assert config.umax == pytest.approx(LIMIT)


@pytest.mark.parametrize("path", [
    "src/planning/cpp_v5_planner/config/cpp_v5_planner.param.yaml",
    "src/planning/truck_trailer_hybrid_astar/planner/config/v5_planner.param.yaml",
])
def test_v5_profiles_keep_search_seeds_within_operating_envelope(path):
    config = parameters(path)
    assert config["maximum_steering_deg"] == 21.0
    assert max(map(abs, config["direct_seed_steering_deg"])) <= 21.0


def test_truck_planner_and_simulator_share_operating_envelope():
    from agilex_sim.model import ModelParams
    assert parameters("src/planning/truck_hybrid_astar/config/truck_hybrid_astar.param.yaml")["vehicle"]["max_steer"] == pytest.approx(LIMIT)
    assert parameters("src/sim/agilex_sim/config/sim.param.yaml")["max_steer"] == pytest.approx(LIMIT)
    assert ModelParams().max_steer == pytest.approx(LIMIT)


def test_can_cap_is_rounded_down_and_feedback_is_not_clipped():
    from agilex_vehicle import hunter_protocol as hp
    settings = parameters("src/vehicle/agilex_vehicle/config/hunter_can.param.yaml")
    calibration = hp.Calibration(**{k: settings[k] for k in (
        "steer_scale", "wheel_base", "steering_reference_wheelbase", "max_steer_raw",
    )})
    assert calibration.max_steer_raw == hp.Calibration().max_steer_raw == 557
    assert calibration.max_steer_rad <= LIMIT
    assert LIMIT - calibration.max_steer_rad < calibration.steer_scale / 1000.0
    for sign in (-1, 1):
        command = hp.encode_motion_command(0.0, sign * math.radians(25), calibration)
        assert struct.unpack(">h", command[6:])[0] == sign * 557
        # A manually steered wheel can exceed the command cap. Report it truthfully.
        feedback = struct.pack(">hhhh", 0, 0, 0, sign * 575)
        assert abs(hp.decode_motion_state(feedback, calibration)[1]) > LIMIT


def test_thesis_rate_remains_twenty_degrees_per_second():
    config = parameters("src/control/thesis_controllers/config/thesis_controllers.param.yaml")
    assert config["max_steer_rate_rad_s"] == pytest.approx(math.radians(20))
