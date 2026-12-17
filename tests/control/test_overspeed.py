"""Exercise measured speed excursions through the deployed ROS command paths."""
from pathlib import Path
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip("rclpy")
from agilex_msgs.msg import SteeringReport, TrailerState
from nav_msgs.msg import Odometry
from planner.reference_publisher import ReferencePoint, build_pair
from thesis_controllers.node import ThesisControllerNode
from truck_hybrid_astar.msg import Trajectory, TrajectoryPoint
from truck_lqr.node import TruckLqrNode
from truck_mpc.node import TruckMpcNode
from truck_trailer_lqr.node import TruckTrailerLqrNode
from truck_trailer_mpc.node import TruckTrailerMpcNode


CONTROLLERS = {
    "truck_lqr": TruckLqrNode,
    "truck_mpc": TruckMpcNode,
    "truck_trailer_lqr": TruckTrailerLqrNode,
    "truck_trailer_mpc": TruckTrailerMpcNode,
    "thesis_lqr": ThesisControllerNode,
    "thesis_baseline_mpc": ThesisControllerNode,
    "thesis_new_mpc": ThesisControllerNode,
}


def send_reference(node, name, direction, cap):
    positions = [direction * i * .1 for i in range(81)]
    if name in ("truck_mpc", "truck_lqr"):
        path = Trajectory()
        path.header.frame_id = "map"
        path.points = [TrajectoryPoint(x=x, velocity=direction * cap, direction=direction)
                       for x in positions]
        node._on_trajectory(path)
    else:
        rows = [ReferencePoint(x, 0., 0., x-3.10, 0., 0., direction * cap)
                for x in positions]
        ros_node = node._node if name == "truck_trailer_mpc" else node
        truck, trailer = build_pair(rows, "map", ros_node.get_clock().now().to_msg())
        if name == "truck_trailer_mpc":
            node._on_reference_trajectory(truck)
            node._on_reference_trailer_path(trailer)
        else:
            node._on_trajectory(truck)
            node._on_trailer_path(trailer)


@pytest.mark.parametrize("name", CONTROLLERS)
@pytest.mark.parametrize("direction,cap", [(1, .30), (-1, .30), (1, .05), (-1, .05)])
def test_tracking_corrects_excursions_and_waits_for_rest_after_a_stop(name, direction, cap):
    package = "thesis_controllers" if name.startswith("thesis") else name
    config = Path(__file__).resolve().parents[2] / "src/control" / package / "config"
    args = ["--ros-args", "--params-file", str(config / f"{package}.param.yaml"),
            "-p", f"max_speed_mps:={cap}"]
    truck_only = name in ("truck_mpc", "truck_lqr")
    if truck_only:
        args += ["-p", "reference_format:=hybrid_astar"]
    rclpy.init(args=args)
    node = None
    try:
        node = CONTROLLERS[name](name) if name.startswith("thesis") else CONTROLLERS[name]()
        commands = []
        node._control_pub = SimpleNamespace(publish=lambda msg: commands.append(
            direction * msg.longitudinal.velocity))
        now = 1.
        node._now_s = lambda: now
        period = .1 if name == "thesis_new_mpc" else .05
        send_reference(node, name, direction, cap)
        x = 0.

        def cycle(speed):
            nonlocal x, now
            now += period
            x += direction * speed * period
            odom = Odometry()
            odom.header.frame_id, odom.child_frame_id = "map", "base_link"
            odom.pose.pose.position.x = x
            odom.pose.pose.orientation.w = 1.
            odom.twist.twist.linear.x = direction * speed
            if name == "truck_trailer_mpc":
                node._cache(node._latest_odometry, odom)
                node._cache(node._latest_steering, SteeringReport())
                node._cache(node._latest_trailer_state, TrailerState())
            else:
                node._on_odometry(odom)
                node._on_steering(SteeringReport())
                if not truck_only:
                    node._on_trailer_state(TrailerState())
            count = len(commands)
            node._on_timer()
            assert len(commands) == count + 1
            assert 0 <= commands[-1] <= cap + 1e-6
            return commands[-1]

        speed = 0.
        for _ in range(round(cap / (.2 * period)) + 4):
            speed = cycle(speed)
            assert speed > 0.
        # Include the brief spikes from the December 15 recordings.
        for excess in ([.005] * 6 if cap == .05 else [.022916, .031936, .004876] + [.012] * 6):
            previous = speed
            speed = cycle(cap + excess)
            assert 0 < speed <= min(previous, max(cap - excess, previous - .2 * period)) + 2e-6
            if name == "truck_mpc":
                assert node.follower.prediction[0, 3] == pytest.approx(direction * (cap + excess))
                assert node.follower.controller.config is node.follower.config
        assert cycle(cap) > 0.
        if cap == .30:
            for _ in range(round(.20 / period)):
                assert cycle(.325) > 0.
            assert cycle(.325) == 0.
        else:
            assert cycle(.06) == 0.
        guard = node.overspeed if name == "truck_trailer_mpc" else node.follower.overspeed
        assert guard.holding
        assert cycle(.04) == 0.
        assert cycle(0.) > 0.
        assert not guard.holding
    finally:
        if node is not None:
            if name == "truck_trailer_mpc":
                node.destroy()
            else:
                node.destroy_node()
        rclpy.shutdown()
