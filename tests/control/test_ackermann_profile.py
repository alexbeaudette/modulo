"""Saved custom vehicle -> native Hybrid A* -> MPC/LQR -> simulated actuator."""
import math
from pathlib import Path
import subprocess
import time

import pytest
import yaml

pytest.importorskip("rclpy")
import rclpy
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

from agilex_bringup.vehicle_profiles import load_profile, new_profile, parameter_overrides, save_profile
from agilex_sim.sim_node import SimNode
from truck_lqr.node import TruckLqrNode
from truck_mpc.node import TruckMpcNode


@pytest.mark.parametrize("forward,reverse", [(.8, .2), (.2, .8)])
@pytest.mark.parametrize("kind", ["mpc", "lqr"])
def test_followers_validate_each_direction_independently(kind, forward, reverse):
    from truck_lqr.core import Limits, TruckLQR
    from truck_lqr.execution import PathFollower as LQRPathFollower
    from truck_lqr.reference import truck_rows
    from truck_mpc.controller import MPCConfig
    from truck_mpc.follower import PathFollower as MPCPathFollower

    if kind == "mpc":
        follower = MPCPathFollower(MPCConfig(wheelbase=1.2, max_speed=forward, min_speed=-reverse))
        convert = lambda points: points
    else:
        limits = Limits(wheelbase=1.2, max_speed=forward, max_reverse_speed=reverse)
        follower = LQRPathFollower(TruckLQR(limits))
        convert = lambda points: truck_rows(points, limits)
    for direction, limit in ((1, forward), (-1, reverse)):
        follower.set_path(convert([[0., 0., 0., direction * limit], [direction, 0., 0., 0.]]))
        assert follower.segments
        with pytest.raises(ValueError, match="reference speed"):
            follower.set_path(convert([[0., 0., 0., direction * (limit + .01)], [direction, 0., 0., 0.]]))
        assert not follower.segments  # an invalid replacement must cancel the old reference


@pytest.mark.parametrize("controller_type", [TruckMpcNode, TruckLqrNode])
@pytest.mark.parametrize("direction", [1, -1])
def test_custom_profile_plans_tracks_and_stops(tmp_path, monkeypatch, controller_type, direction):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    profile = new_profile()
    profile["name"] = "Workshop rover"
    profile["geometry"].update(wheelbase=1.2, length=2., rear_overhang=.3, width=.9)
    profile["limits"].update(forward_speed=.6, reverse_speed=.25, steering_angle_deg=30,
                             steering_rate_deg_s=45, acceleration=.35, steering_delay=.12)
    params = parameter_overrides(load_profile(save_profile(profile)))
    package = "truck_mpc" if controller_type is TruckMpcNode else "truck_lqr"
    params["control"].update(reference_format="hybrid_astar",
                              reference_trajectory_topic="/planning/hybrid_astar/trajectory")
    if package == "truck_mpc":
        params["control"]["min_acceleration_mps2"] = -.35
    params["sim"]["trailer_enabled"] = False
    files = {}
    for component in ("planning", "control", "sim"):
        files[component] = tmp_path / f"{component}.yaml"
        files[component].write_text(yaml.safe_dump({"/**": {"ros__parameters": params[component]}}))

    (tmp_path / "free.pgm").write_bytes(b"P5\n200 200\n255\n" + bytes([254]) * 40000)
    map_file = tmp_path / "free.yaml"
    map_file.write_text("image: free.pgm\nresolution: 0.05\norigin: [-5., -5., 0.]\n"
                        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.2\n")
    executable = Path(get_package_prefix("truck_hybrid_astar")) / "lib/truck_hybrid_astar/truck_hybrid_astar_node"
    planner_config = Path(get_package_share_directory("truck_hybrid_astar")) / "config/truck_hybrid_astar.param.yaml"
    control_config = Path(get_package_share_directory(package)) / f"config/{package}.param.yaml"
    rclpy.init(args=["--ros-args", "--params-file", str(files["sim"])])
    executor = SingleThreadedExecutor()
    nodes = []
    with (tmp_path / "planner.log").open("w+") as log:
        process = subprocess.Popen([str(executable), "--ros-args", "--params-file", str(planner_config),
                                    "--params-file", str(files["planning"]), "-p", f"map_file:={map_file}"],
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            # Use the same YAML ordering as launch: tuning first, profile last.
            model = SimNode()
            nodes.append(model)
            controller = controller_type(cli_args=["--ros-args", "--params-file", str(control_config),
                                                   "--params-file", str(files["control"])])
            nodes.append(controller)
            sender = Node("test_custom_vehicle_goal")
            nodes.append(sender)
            config = controller.follower.config
            assert config.wheelbase == model.model.params.wheel_base == 1.2
            assert config.max_speed == .6
            assert (config.min_speed if package == "truck_mpc" else -config.max_reverse_speed) == -.25
            for node in nodes:
                executor.add_node(node)
            publisher = sender.create_publisher(PoseStamped, "/planning/mission_planning/goal", 1)
            deadline = time.monotonic() + 5
            while publisher.get_subscription_count() == 0 and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.02)
            assert publisher.get_subscription_count() > 0
            goal = PoseStamped()
            goal.header.frame_id = "map"
            # A curved goal exercises wheelbase-dependent steering conversion.
            goal.pose.position.x = direction * 4 * math.sin(.3)
            goal.pose.position.y = 4 * (1 - math.cos(.3))
            goal.pose.orientation.z = math.sin(direction * .3 / 2)
            goal.pose.orientation.w = math.cos(.3 / 2)
            publisher.publish(goal)
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline and not controller.follower.finished:
                executor.spin_once(timeout_sec=.01)
                assert process.poll() is None
                assert -.25 - 1e-6 <= model.model.state.velocity <= .6 + 1e-6
            assert controller.follower.finished, controller._last_reason
            state = model.model.state
            assert math.hypot(state.x - goal.pose.position.x, state.y - goal.pose.position.y) < .07
            assert abs(state.velocity) < .03
            trajectory = controller.trajectory
            assert trajectory.points
            for point in trajectory.points:
                assert point.steering == pytest.approx(math.atan(1.2 * point.curvature))
                assert -.25 - 1e-6 <= point.velocity <= .6 + 1e-6
            assert controller._last_reason is None
        finally:
            process.terminate()
            process.wait(timeout=5)
            executor.shutdown()
            for node in nodes:
                node.destroy_node()
            rclpy.shutdown()
