"""Planner -> controller -> differential simulator through real ROS topics."""
import os
from math import hypot, pi
import time

import pytest


def test_bumper_release_and_stale_mode_reset_acceleration_ramp():
    rclpy = pytest.importorskip("rclpy")
    import numpy as np
    from agilex_msgs.msg import ControlModeReport
    from differential_controller.node import ControllerNode
    from differential_planner.grid import Grid

    rclpy.init()
    controller = None
    try:
        controller = ControllerNode()
        controller.pose = (0., 0., 0.)
        controller.grid = Grid(np.zeros((100, 100), dtype=bool), .1, (-5., -5., 0.))
        controller.follower.set_path([(0., 0., 0.), (4., 0., 0.)])

        def tick(mode, age=0.):
            controller.control_mode(ControlModeReport(mode=mode))
            now = time.monotonic()
            controller.pose_at = controller.inhibit_at = now
            controller.mode_at = now - age
            controller.inhibited = False
            controller.last = now - .05
            controller.tick()
            return controller.follower.last_command

        for _ in range(20):
            assert tick(ControlModeReport.DISENGAGED) == (0., 0.)
        for _ in range(10):
            tick(ControlModeReport.AUTONOMOUS)
        assert controller.follower.last_command[0] > .2
        assert tick(ControlModeReport.DISENGAGED) == (0., 0.)
        assert tick(ControlModeReport.AUTONOMOUS)[0] <= .026
        assert tick(ControlModeReport.AUTONOMOUS, age=1.) == (0., 0.)
        assert tick(ControlModeReport.AUTONOMOUS)[0] <= .026
    finally:
        if controller is not None:
            controller.destroy_node()
        rclpy.shutdown()


@pytest.mark.skipif(os.environ.get("RUN_ROS_INTEGRATION") != "1", reason="Requires local DDS sockets")
@pytest.mark.parametrize("goal_x", [1., -1.])
def test_ros_goal_tracking_feedback_loss_and_cancellation(tmp_path, goal_x):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path
    from agilex_msgs.msg import WheelRpm
    from visualization_msgs.msg import MarkerArray
    from differential_drive.state_node import StateNode
    from differential_planner.node import PlannerNode
    from differential_controller.node import ControllerNode

    path = tmp_path / "room.osm"
    points = [(-4., -4.), (4., -4.), (4., 4.), (-4., 4.)]
    path.write_text('<osm>' + ''.join(f'<node id="{i}"><tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/></node>'
                                      for i, (x, y) in enumerate(points)) +
                    '<way id="10">' + ''.join(f'<nd ref="{i}"/>' for i in (0, 1, 2, 3, 0)) +
                    '<tag k="type" v="parking_lot"/></way></osm>')
    rclpy.init(args=["--ros-args", "-p", "simulation:=true", "-p", "require_session:=false", "-p", f"map_file:={path}"])
    nodes = []
    executor = SingleThreadedExecutor()
    try:
        state, planner, controller, observer = StateNode(), PlannerNode(), ControllerNode(), Node("differential_test")
        nodes = [state, planner, controller, observer]
        for node in nodes:
            executor.add_node(node)
        goal_pub = observer.create_publisher(PoseStamped, "/planning/mission_planning/goal", 1)
        path_pub = observer.create_publisher(Path, "/planning/differential/path",
                                            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        commands = []
        markers, previews = [], []
        observer.create_subscription(WheelRpm, "/vehicle/rpm_command", lambda msg: commands.append((msg.left_rpm, msg.right_rpm)), 10)
        observer.create_subscription(MarkerArray, "/planning/differential/markers", markers.append,
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        observer.create_subscription(Path, "/control/predicted_path", previews.append, 10)

        def pump_until(condition, timeout):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.01)
                if condition():
                    return
            raise AssertionError((controller.last_status, state.model.pose, controller.follower.phase))

        pump_until(lambda: controller.pose is not None and controller.grid is not None, 3.)
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.pose.position.x = goal_x
        goal.pose.orientation.z = goal.pose.orientation.w = 2 ** -.5
        goal_pub.publish(goal)
        pump_until(lambda: goal_x * state.model.pose[0] > .15, 8.)
        pump_until(lambda: markers and any(p.poses for p in previews), 2.)
        reference = next(marker for marker in markers[-1].markers if marker.ns == "reference")
        boxes = next(marker for marker in markers[-1].markers if marker.ns == "footprints")
        assert reference.color.g > reference.color.r and reference.color.g > reference.color.b
        assert boxes.color.b > boxes.color.r and len(boxes.points) >= 8
        # Stale feedback must stop RPM output, even without a session manager.
        timers = list(state.timers)
        for timer in timers:
            timer.cancel()
        pump_until(lambda: controller.last_status == "Waiting for fresh differential odometry", 2.)
        pump_until(lambda: commands[-1] == (0., 0.), 1.)
        for timer in timers:
            timer.reset()
        pump_until(lambda: controller.follower.phase == "done", 15.)
        assert hypot(state.model.pose[0] - goal_x, state.model.pose[1]) < .06
        assert abs(state.model.pose[2] - pi / 2) < .06
        cancel = Path()
        cancel.header.frame_id = "map"
        path_pub.publish(cancel)
        pump_until(lambda: not controller.follower.path, 2.)
        assert commands[-1] == (0., 0.)
    finally:
        for node in nodes:
            executor.remove_node(node)
            node.destroy_node()
        executor.shutdown()
        rclpy.shutdown()
