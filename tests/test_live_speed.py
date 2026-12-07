"""Speed adapters and real ROS nodes, with no hardware or driving session."""
import os
from pathlib import Path
import time

import pytest

from agilex_bringup.speed_limits import planner_speed_parameters


@pytest.mark.parametrize('planner', ['v5_planner', 'cpp_v5_planner', 'truck_hybrid_astar'])
def test_lower_reverse_limits_survive_speed_changes(tmp_path, planner):
    path = tmp_path / 'planner.yaml'
    truck = planner == 'truck_hybrid_astar'
    reverse = 'speed.max_speed_reverse' if truck else 'maximum_reverse_speed_mps'
    floor = 'speed.min_speed' if truck else 'minimum_reference_speed_mps'
    path.write_text(f'/**:\n  ros__parameters:\n    {reverse}: 0.12\n    {floor}: 0.1\n'
                    f'/planner:\n  ros__parameters:\n    {reverse}: 0.08\n')
    limits = planner_speed_parameters(planner, .5, path)
    assert limits[reverse] == limits[floor] == .08


def test_truck_nested_speed_settings_and_reverse_smoke_test_are_preserved(tmp_path):
    path = tmp_path / 'planner.yaml'
    path.write_text('/**:\n  ros__parameters:\n    speed:\n      max_speed_reverse: 0.07\n      min_speed: 0.06\n')
    assert planner_speed_parameters('truck_hybrid_astar', .05, path)['speed.min_speed'] == .05
    path.write_text('/**:\n  ros__parameters:\n    velocity_mps: -0.3\n')
    assert planner_speed_parameters('straight_line_planner', .2, path) == {'velocity_mps': -.2}


def test_simulator_applies_speed_without_resetting_pose_and_rejects_invalid_atomic_updates():
    rclpy = pytest.importorskip('rclpy')
    from rclpy.parameter import Parameter
    from agilex_sim.sim_node import SimNode

    rclpy.init()
    node = None
    try:
        node = SimNode()
        node.model.reset(2., 3., .2)
        node.model.command(.5, 0.)
        result = node.set_parameters_atomically([Parameter('max_speed', value=.15)])
        assert result.successful
        assert node.model.params.max_speed == .15 and node.model._speed_target == .15
        assert (node.model.state.x, node.model.state.y, node.model.state.yaw) == (2., 3., .2)
        # An invalid sibling parameter must reject the entire update.
        result = node.set_parameters_atomically([
            Parameter('max_speed', value=.2), Parameter('steer_delay_s', value=-1.)])
        assert not result.successful and node.model.params.max_speed == .15
        result = node.set_parameters_atomically([Parameter('max_speed', value=float('nan'))])
        assert not result.successful and node.get_parameter('max_speed').value == .15
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


def test_trailer_mpc_uses_the_selected_speed_in_its_optimization_bounds():
    rclpy = pytest.importorskip('rclpy')
    from truck_trailer_mpc.node import TruckTrailerMpcNode

    rclpy.init(args=['--ros-args', '-p', 'max_speed_mps:=0.05'])
    node = None
    try:
        node = TruckTrailerMpcNode()
        assert node._controller.config.V1_max_mps == .05
        assert node._controller.config.V1_min_mps == -.05
    finally:
        if node is not None:
            node.destroy()
        rclpy.shutdown()


@pytest.mark.skipif(os.environ.get('RUN_ROS_INTEGRATION') != '1', reason='Requires local DDS sockets and built planners')
@pytest.mark.parametrize('trailer,controller', [(False, 'truck_mpc'), (True, 'thesis_new_mpc')])
def test_managed_simulation_replans_saved_goal_and_drives_at_each_new_speed(tmp_path, trailer, controller):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped
    from agilex_msgs.msg import Control
    from agilex_msgs.srv import SessionCommand
    from agilex_bringup.session import Session, SessionConfig
    from agilex_bringup.session_node import SessionManager

    directory = tmp_path / 'map'
    directory.mkdir()
    corners = [(-15., -15.), (15., -15.), (15., 15.), (-15., 15.)]
    (directory / 'lanelet2_map.osm').write_text('<osm>' + ''.join(
        f'<node id="{i}"><tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/></node>'
        for i, (x, y) in enumerate(corners)) + '<way id="10">' + ''.join(
        f'<nd ref="{i}"/>' for i in (0, 1, 2, 3, 0)) + '<tag k="type" v="parking_lot"/></way></osm>')
    (directory / 'pointcloud_map.pcd').write_text(
        'VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
        'WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n-15 -15 1\n15 15 1\n')
    root = Path(__file__).resolve().parents[1]
    rclpy.init()
    executor = SingleThreadedExecutor()
    session = Session(root)
    manager = SessionManager(root, session)
    manager.config = SessionConfig(trailer=trailer, controller=controller,
        planner='cpp_v5_planner' if trailer else 'truck_hybrid_astar', map_name=str(directory))
    observer = Node('live_speed_test')
    commands = []
    observer.create_subscription(Control, '/control/command/control_cmd',
        lambda msg: commands.append(msg.longitudinal.velocity), 10)
    executor.add_node(manager)
    executor.add_node(observer)

    def pump_until(condition, timeout=35.):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.02)
            if condition():
                return
        raise AssertionError((manager.message, list(session.processes), commands[-10:]))

    def command(name, **fields):
        manager.execute(SessionCommand.Request(command=getattr(SessionCommand.Request, name), **fields))

    try:
        command('START')
        pump_until(lambda: not manager.busy and session.processes and manager.ready())
        simulator = session.processes['sim']
        goal = PoseStamped()
        goal.header.frame_id, goal.pose.position.x, goal.pose.orientation.w = 'map', 8., 1.
        manager._goal(goal)
        command('ENGAGE')
        pump_until(lambda: len(commands) > 10 and max(commands[-10:]) > .2)
        for speed in (.15, .45):
            command('SET_MAX_SPEED', max_speed_mps=speed)
            pump_until(lambda: not manager.busy and session.motion and session.config.max_speed_mps == speed)
            commands.clear()
            pump_until(lambda: len(commands) > 10 and min(commands[-5:]) > speed * .75)
            assert max(commands) <= speed + 1e-4
            assert manager._saved_goal == goal
            assert session.processes['sim'] is simulator
    finally:
        manager.shutdown()
        executor.remove_node(manager)
        executor.remove_node(observer)
        manager.destroy_node()
        observer.destroy_node()
        executor.shutdown()
        rclpy.shutdown()
