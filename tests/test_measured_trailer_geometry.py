"""December 2 tape measurements must agree across deployed rig profiles."""
from pathlib import Path
import xml.etree.ElementTree as ET
import json
import math

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
AXLE = 2.82
REAR = 0.46


def params(path):
    return yaml.safe_load((ROOT / path).read_text())["/**"]["ros__parameters"]


@pytest.mark.parametrize("name", ["planner", "straight_line_planner", "v5_planner"])
def test_python_planner_deployment_geometry(name):
    p = params(f"src/planning/truck_trailer_hybrid_astar/planner/config/{name}.param.yaml")
    assert p["l2"] == AXLE
    if name == "v5_planner":
        assert p["trailer_rear_overhang"] == REAR


def test_cpp_and_python_v5_deployment_geometry_match():
    p = params("src/planning/cpp_v5_planner/config/cpp_v5_planner.param.yaml")
    assert p["l2"] == AXLE
    assert p["trailer_rear_overhang"] == REAR
    assert p["l2"] + p["trailer_rear_overhang"] == pytest.approx(3.28)


@pytest.mark.parametrize("package", ["thesis_controllers", "truck_trailer_lqr"])
def test_trailer_controller_profiles_match_measured_axle(package):
    p = params(f"src/control/{package}/config/{package}.param.yaml")
    assert p["trailer_length_m"] == AXLE


def test_trailer_mpc_and_simulator_deployment_geometry():
    p = yaml.safe_load((ROOT / "src/control/truck_trailer_mpc/config/core/vehicle.yaml").read_text())
    assert p["geom"]["L2"] == AXLE
    assert params("src/sim/agilex_sim/config/sim.param.yaml")["trailer_wheelbase"] == AXLE


def test_perception_and_display_share_the_measured_rear_outline():
    from lidar_obstacles.obstacles import RigGeometry
    assert RigGeometry().trailer_wheelbase == AXLE
    assert RigGeometry().trailer_rear_overhang == REAR
    p = params("src/perception/lidar_obstacles/config/lidar_obstacles.param.yaml")
    assert p["trailer_wheelbase"] == AXLE
    assert p["trailer_rear_overhang"] == REAR
    for name in ("lidar_hitch_angle", "trailer_self_filter"):
        p = params(f"src/perception/lidar_hitch_angle/config/{name}.param.yaml")
        assert p["trailer_wheel_base"] == AXLE
        assert p["trailer_rear_oh"] == REAR
    model = ET.parse(ROOT / "src/vehicle/agilex_description/urdf/agilex.urdf.xacro").getroot()
    props = {e.get("name"): e.get("value") for e in model if e.tag.endswith("property")}
    assert float(props["trailer_wheelbase"]) == AXLE
    assert float(props["trailer_rear_overhang"]) == REAR


def test_measured_geometry_reduces_recorded_rear_returns_without_widening_mask():
    from lidar_obstacles.obstacles import RigGeometry, ObstacleFilter, obstacle_points
    sample = json.loads((ROOT / "tests/fixtures/trailer_rear_points_dec2.json").read_text())
    old = RigGeometry(trailer_wheelbase=2.75, trailer_rear_overhang=0.51)
    new = RigGeometry(trailer_wheelbase=AXLE, trailer_rear_overhang=REAR)
    counts = []
    for geometry in (old, new):
        counts.append(sum(len(obstacle_points(np.array([p["xyz"]]), geometry,
                                             ObstacleFilter(), math.radians(p["hitch_deg"])))
                          for p in sample["points"]))
    assert len(sample["points"]) == 47
    # Re-pairing each recorded return to the nearest received hitch sample
    # also removes one point on the old outline. Geometry still leaves 7.
    assert counts == [46, 7]
    assert ObstacleFilter().self_margin_m == 0.05


@pytest.mark.parametrize("hitch_deg", [-50.0, 0.0, 50.0])
def test_external_obstacles_beside_and_behind_corrected_trailer_remain(hitch_deg):
    from lidar_obstacles.obstacles import RigGeometry, ObstacleFilter, obstacle_points
    g = math.radians(hitch_deg)
    c, s = math.cos(g), math.sin(g)
    # Box 0.5 m from the side, and an object 0.25 m behind the actual rear.
    local = np.array([[-1.5, 0.81], [-1.5, -0.81], [-3.53, 0.0]])
    points = np.column_stack((local[:, 0]*c+local[:, 1]*s-0.28,
                              -local[:, 0]*s+local[:, 1]*c, np.full(3, 0.5)))
    assert len(obstacle_points(points, RigGeometry(), ObstacleFilter(), g)) == 3
