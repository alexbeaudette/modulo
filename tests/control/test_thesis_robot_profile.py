"""Load the deployed YAML through ROS, including namespaced controller nodes."""
from pathlib import Path
import math

import pytest

rclpy = pytest.importorskip("rclpy")
from thesis_controllers.node import ThesisControllerNode

CONFIG = Path(__file__).resolve().parents[2] / "src/control/thesis_controllers/config/thesis_controllers.param.yaml"


@pytest.mark.parametrize("selection", ["thesis_lqr", "thesis_baseline_mpc", "thesis_new_mpc"])
@pytest.mark.parametrize("namespaced", [False, True])
def test_deployed_controller_timer_and_prediction_model_use_same_period(selection, namespaced):
    rclpy.init(args=["--ros-args", "--params-file", str(CONFIG)])
    node = None
    try:
        node = ThesisControllerNode(selection, namespace=selection if namespaced else "")
        expected = .1 if selection == "thesis_new_mpc" else .05
        assert node.control_period_s == expected
        assert node.follower.backend.config.dt == expected
        assert node.max_steer_rad == pytest.approx(math.radians(21))
        assert node.follower.backend.config.max_steering == pytest.approx(math.radians(21))
        assert node.follower.backend.trailer_length == pytest.approx(2.82)
        assert node.follower.backend.max_articulation_rad == pytest.approx(math.radians(80))
        from agilex_msgs.msg import TrailerState
        node._on_trailer_state(TrailerState(hitch_angle=math.radians(74.5)))
        assert node.extra_missing_input(node._now_s()) is None
        node._on_trailer_state(TrailerState(hitch_angle=math.radians(81)))
        assert "articulation" in node.extra_missing_input(node._now_s())
        if selection != "thesis_lqr":
            assert node.follower.backend.mpc_config.Ts == expected
            assert node.follower.backend.mpc_config.umax == pytest.approx(math.radians(21))
            assert node.follower.backend.mpc_config.geom.L2 == pytest.approx(2.82)
        if selection == "thesis_baseline_mpc":
            backend = node.follower.backend
            assert backend.provenance()["baseline_use_planned_references"] is True
            assert backend.mpc_config.gamma_reference_source == "rolling_plan"
        if selection == "thesis_new_mpc":
            controller = node.follower.backend.controller
            assert controller.fast_assembly
            assert controller.qp_formulation == "condensed"
            assert controller.solver.backend == "quadprog"
            assert controller.terminal_cost == "dare_steering_increment"
            assert controller.longitudinal_weight == 400.
            assert controller.config.V1_min_abs_mps == .1
            assert controller.config.R_v1[0, 0] == 120.
            assert controller.config.P_v1[0, 0] == 12800.
            assert controller.config.Q_rev[2, 2] == 150.
            assert controller.config.R == controller.config.R_v1[0, 0]
            assert controller.config.P == controller.config.P_v1[0, 0]
            provenance = node.follower.backend.provenance()
            assert provenance["solver_backend"] == "quadprog"
            assert provenance["effective_constructor"]["terminal_cost"] == controller.terminal_cost
            assert provenance["effective_constructor"]["longitudinal_weight"] == 400.
            assert provenance["effective_controller_config"]["R_v1"][0, 0] == 120.
            assert provenance["effective_controller_config"]["P_v1"][0, 0] == 12800.
        assert any(timer.timer_period_ns == round(expected*1e9) for timer in node.timers)
        # A deployed controller must accept references built with the measured
        # 2.82 m axle distance, rather than reject them as inconsistent geometry.
        from agilex_msgs.msg import Trajectory, TrajectoryPoint
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Path as RosPath
        truck, trailer = Trajectory(), RosPath()
        truck.header.frame_id = trailer.header.frame_id = "map"
        truck.header.stamp = trailer.header.stamp = node.get_clock().now().to_msg()
        for x in (0.0, 1.0, 2.0):
            point = TrajectoryPoint()
            point.pose.position.x = x
            point.pose.orientation.w = 1.0
            point.longitudinal_velocity_mps = 0.3 if x < 2.0 else 0.0
            truck.points.append(point)
            pose = PoseStamped()
            pose.header = trailer.header
            pose.pose.position.x = x - 0.28 - 2.82
            pose.pose.orientation.w = 1.0
            trailer.poses.append(pose)
        node._on_trajectory(truck)
        node._on_trailer_path(trailer)
        assert node._reference_error is None
        assert len(node.follower.segments) == 1
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize('direction', [1, -1])
def test_robot_profile_publishes_certified_first_input_with_real_ros_messages(direction):
    import json
    from types import SimpleNamespace
    from agilex_msgs.msg import SteeringReport, TrailerState, Trajectory, TrajectoryPoint
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, Path as RosPath
    rclpy.init(args=['--ros-args', '--params-file', str(CONFIG)])
    node = None
    try:
        node = ThesisControllerNode('thesis_new_mpc', namespace='thesis_new_mpc')
        truck, trailer = Trajectory(), RosPath()
        truck.header.frame_id = trailer.header.frame_id = 'map'
        truck.header.stamp = trailer.header.stamp = node.get_clock().now().to_msg()
        for distance in [0., 1., 2.]:
            point = TrajectoryPoint()
            point.pose.position.x = direction*distance
            point.pose.orientation.w = 1.
            point.longitudinal_velocity_mps = direction*.3 if distance < 2. else 0.
            truck.points.append(point)
            pose = PoseStamped()
            pose.header = trailer.header
            pose.pose.position.x = direction*distance-3.10
            pose.pose.orientation.w = 1.
            trailer.poses.append(pose)
        odometry = Odometry()
        odometry.header.frame_id, odometry.child_frame_id = 'map', 'base_link'
        odometry.pose.pose.orientation.w = 1.
        node._on_odometry(odometry)
        node._on_steering(SteeringReport())
        node._on_trailer_state(TrailerState())
        node._on_trajectory(truck)
        node._on_trailer_path(trailer)
        commands, diagnostics = [], []
        node._control_pub = SimpleNamespace(publish=commands.append)
        node._diagnostics = SimpleNamespace(publish=lambda m: diagnostics.append(json.loads(m.data)))
        node._on_timer()
        assert 0 < direction*commands[-1].longitudinal.velocity <= .05+2e-6
        report = diagnostics[-1]
        assert report['status'] == 'tracking'
        assert report['cycle_error'] is None
        core = report['debug']['shared_core']
        assert core['solver_backend'] == 'quadprog'
        assert core['max_constraint_residual'] <= 2e-6
        assert commands[-1].longitudinal.velocity == pytest.approx(core['u_plan'][1][0], abs=2e-6)
        assert commands[-1].lateral.steering_tire_angle == pytest.approx(core['u_plan'][0][0], abs=2e-6)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
