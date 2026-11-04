"""Exercise live speed changes through owned simulated sessions, without hardware."""
import json
import os
from pathlib import Path
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("differential", [False, True])
def test_simulator_live_speed_parameters_change_model_without_resetting_pose(differential):
    rclpy = pytest.importorskip("rclpy")
    from rclpy.parameter import Parameter
    rclpy.init(args=["--ros-args", "-p", "simulation:=true"])
    node = None
    try:
        if differential:
            from differential_drive.state_node import StateNode
            node = StateNode()
            node.model.reset((2., 3., .2))
        else:
            from agilex_sim.sim_node import SimNode
            node = SimNode()
            node.model.reset(2., 3., .2)
        result = node.set_parameters_atomically([Parameter("max_speed", value=.2)])
        assert result.successful
        limit = node.model.max_speed if differential else node.model.params.max_speed
        assert limit == .2
        node.model.command(1., 0.)
        if differential:
            assert node.model.pose == (2., 3., .2)
            assert node.model.target[0] == pytest.approx(.2)
        else:
            assert (node.model.state.x, node.model.state.y, node.model.state.yaw) == (2., 3., .2)
            assert node.model._speed_target == .2
        result = node.set_parameters_atomically([Parameter("max_speed", value=float("nan"))])
        assert not result.successful
        assert node.get_parameter("max_speed").value == .2
        assert (node.model.max_speed if differential else node.model.params.max_speed) == .2
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


@pytest.mark.skipif(os.environ.get("RUN_ROS_INTEGRATION") != "1", reason="Requires local DDS sockets")
@pytest.mark.parametrize("vehicle", ["agilex_hunter_2", "diff_drive_robot"])
def test_live_speed_restarts_motion_replans_and_changes_actual_simulated_commands(tmp_path, vehicle):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped, TwistStamped
    from agilex_msgs.msg import Control
    from agilex_msgs.srv import SessionCommand
    from agilex_bringup.session import Session, SessionConfig
    from agilex_bringup.session_node import SessionManager

    map_dir = tmp_path / "map"
    map_dir.mkdir()
    corners = [(-10., -10.), (10., -10.), (10., 10.), (-10., 10.)]
    (map_dir / "lanelet2_map.osm").write_text(
        '<osm>' + ''.join(f'<node id="{i}"><tag k="local_x" v="{x}"/>'
                         f'<tag k="local_y" v="{y}"/></node>' for i, (x, y) in enumerate(corners))
        + '<way id="10">' + ''.join(f'<nd ref="{i}"/>' for i in (0, 1, 2, 3, 0))
        + '<tag k="type" v="parking_lot"/></way></osm>')
    (map_dir / "pointcloud_map.pcd").write_text(
        'VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
        'WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n-10 -10 1\n10 10 1\n')

    rclpy.init()
    executor = SingleThreadedExecutor()
    session = Session(ROOT)
    manager = SessionManager(ROOT, session)
    manager.config = SessionConfig(vehicle_profile=str(ROOT / f"config/vehicles/{vehicle}.json"),
                                   mode="simulation", map_name=str(map_dir), max_speed_mps=.3)
    observer = Node("live_speed_test")
    commands = []
    observer.create_subscription(Control, "/control/command/control_cmd",
                                 lambda msg: commands.append(msg.longitudinal.velocity), 10)
    observer.create_subscription(TwistStamped, "/control/differential/cmd_vel",
                                 lambda msg: commands.append(msg.twist.linear.x), 10)
    executor.add_node(manager)
    executor.add_node(observer)

    def pump_until(condition, timeout=25.):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.02)
            if condition():
                return
        raise AssertionError((manager.message, session.processes.keys(), commands[-5:]))

    def command(name, **fields):
        manager.execute(SessionCommand.Request(command=getattr(SessionCommand.Request, name), **fields))

    try:
        command("START")
        pump_until(lambda: not manager.busy and session.processes and manager.ready())
        goal = PoseStamped()
        goal.header.frame_id, goal.pose.orientation.w = "map", 1.
        goal.pose.position.x = 5.
        manager._goal(goal)
        command("ENGAGE")
        pump_until(lambda: commands and max(commands[-10:]) > .2)
        for speed in (.15, .5):
            command("SET_MAX_SPEED", max_speed_mps=speed)
            pump_until(lambda: not manager.busy and session.motion and session.config.max_speed_mps == speed)
            commands.clear()
            pump_until(lambda: len(commands) > 10 and max(commands[-10:]) > speed * .75)
            assert max(commands) <= speed + 1e-6
            snapshot = json.loads(Path(session.profile_snapshot).read_text())
            assert snapshot["limits"]["forward_speed"] == speed
            assert manager._saved_goal == goal
    finally:
        manager.shutdown()
        executor.remove_node(manager)
        executor.remove_node(observer)
        manager.destroy_node()
        observer.destroy_node()
        executor.shutdown()
        rclpy.shutdown()
