"""Local HTTP -> articulated supervisor -> every command owner -> delayed sim.

These tests launch no CAN, physical sensors or hardware processes.
"""
import json
import time

import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from agilex_msgs.msg import Control
from agilex_bringup.pedestrian_node import create_node_class
from agilex_sim.sim_node import SimNode
from planner.reference_publisher import ReferencePoint, build_pair
from test_pedestrian_ros_chain import lab_source, experiment_files


CONTROLLERS = ('truck_mpc', 'truck_lqr', 'truck_trailer_mpc', 'truck_trailer_lqr',
               'thesis_lqr', 'thesis_baseline_mpc', 'thesis_new_mpc')


def create_controller(selection):
    if selection == 'truck_mpc':
        from truck_mpc.node import TruckMpcNode
        return TruckMpcNode(), None
    if selection == 'truck_lqr':
        from truck_lqr.node import TruckLqrNode
        return TruckLqrNode(), None
    if selection == 'truck_trailer_mpc':
        from truck_trailer_mpc.node import TruckTrailerMpcNode
        adapter = TruckTrailerMpcNode()
        return adapter._node, adapter
    if selection == 'truck_trailer_lqr':
        from truck_trailer_lqr.node import TruckTrailerLqrNode
        return TruckTrailerLqrNode(), None
    from thesis_controllers.node import ThesisControllerNode
    return ThesisControllerNode(selection), None


@pytest.mark.parametrize('selection', CONTROLLERS)
@pytest.mark.parametrize('direction', [1, -1])
def test_all_controller_holds_reach_applied_sim_target(tmp_path, selection, direction):
    trailer = selection not in ('truck_mpc', 'truck_lqr')
    with lab_source() as (url, update):
        map_file, configuration = experiment_files(tmp_path, url)
        args = ['--ros-args', '-p', f'agilex_sim:trailer_enabled:={str(trailer).lower()}',
                '-p', f'{selection}:pedestrian_safety_enabled:=true',
                '-p', f'pedestrian_supervisor:configuration_file:={configuration}',
                '-p', 'pedestrian_supervisor:map_id:=synthetic_ros',
                '-p', f'pedestrian_supervisor:map_file:={map_file}',
                '-p', 'pedestrian_supervisor:reference_format:=agilex',
                '-p', f'pedestrian_supervisor:trailer:={str(trailer).lower()}']
        rclpy.init(args=args)
        executor = SingleThreadedExecutor()
        nodes = []
        supervisor = None
        try:
            sim = SimNode()
            controller_node, adapter = create_controller(selection)
            controller = adapter or controller_node
            harness = Node('pedestrian_controller_matrix')
            supervisor = create_node_class()()
            nodes = [sim, controller_node, harness, supervisor]
            for node in nodes:
                executor.add_node(node)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            inhibit = harness.create_publisher(Bool, '/vehicle/auto_inhibit', latched)
            harness.create_timer(.05, lambda: inhibit.publish(Bool(data=False)))
            from agilex_msgs.msg import Trajectory
            from nav_msgs.msg import Path
            truck_pub = harness.create_publisher(Trajectory, '/planning/planner/trajectory', latched)
            trailer_pub = harness.create_publisher(Path, '/planning/planner/trailer_path', latched)
            commands = []
            harness.create_subscription(Control, '/control/command/control_cmd',
                lambda msg: commands.append(msg.longitudinal.velocity), 10)
            release = harness.create_client(Trigger, '/safety/pedestrian/release')

            def spin_until(predicate, timeout=8.):
                deadline = time.monotonic()+timeout
                while not predicate() and time.monotonic() < deadline:
                    executor.spin_once(timeout_sec=.005)
                assert predicate(), f'{selection}, {direction}: {supervisor.last_report}; command={commands[-4:]}'

            def spin_for(seconds):
                deadline = time.monotonic()+seconds
                while time.monotonic() < deadline:
                    executor.spin_once(timeout_sec=.005)

            def clear_at_rest():
                spin_until(lambda: supervisor.last_report is not None and supervisor.last_report['source_fresh']
                           and not supervisor.latest_boxes and abs(sim.model.state.velocity) <= .02)
                spin_until(release.service_is_ready)
                future = release.call_async(Trigger.Request())
                spin_until(future.done)
                assert future.result().success, future.result().message

            rows = [ReferencePoint(direction*x, 0., 0., direction*x-3.03, 0., 0.,
                                   direction*.3 if x < 4. else 0.) for x in np.linspace(0., 4., 81)]
            truck, trailer_path = build_pair(rows, 'map', harness.get_clock().now().to_msg())
            truck_pub.publish(truck)
            trailer_pub.publish(trailer_path)
            spin_until(lambda: bool(supervisor.runtime.route) and supervisor.last_report is not None)
            spin_for(.4)
            assert commands and commands[-1] == 0. and sim.model._speed_target == 0.
            clear_at_rest()
            spin_until(lambda: direction*sim.model.state.velocity > .04)
            # The person touches only the trailer when attached.
            x = sim.model.state.x-3.03 if trailer else sim.model.state.x
            update(people=[(x, 0.)])
            spin_until(lambda: supervisor.last_report['stop_requested'] and sim.model._speed_target == 0.
                       and abs(sim.model.state.velocity) <= .02)
            if trailer:
                assert supervisor.runtime.body.truck.bounds((sim.model.state.x, 0., 0.)).xmin > x+.2
            follower = getattr(controller, 'follower', None)
            progress = (follower.index, follower.station) if follower else controller._search_start_idx
            if follower is not None:
                # A simultaneous feedback timeout must not reset progress or
                # cusp state while the pedestrian stop is retaining the route.
                odometry_stamp = controller._odometry_s
                controller._odometry_s -= 1.
                controller._on_timer()
                assert (follower.index, follower.station) == progress
                controller._odometry_s = odometry_stamp
            update(people=[])
            spin_for(.65)
            assert supervisor.last_report['operator_release_required']
            assert commands[-1] == 0. and sim.model._speed_target == 0.
            after = (follower.index, follower.station) if follower else controller._search_start_idx
            assert after == progress
            clear_at_rest()
            spin_until(lambda: direction*sim.model.state.velocity > .04)
            # Source dropout and recovery cannot authorize automatic movement.
            update(connected=False)
            spin_until(lambda: not supervisor.last_report['source_fresh'] and sim.model._speed_target == 0.
                       and abs(sim.model.state.velocity) <= .02)
            update(connected=True)
            spin_until(lambda: supervisor.last_report['source_fresh'])
            spin_for(.4)
            assert commands[-1] == 0. and sim.model._speed_target == 0.
            clear_at_rest()
            spin_until(lambda: direction*sim.model.state.velocity > .04)
            # Loss of the actual supervisor reaches the applied actuator target.
            supervisor.source.close()
            executor.remove_node(supervisor)
            # Exercise a partial cap through each real controller solve and
            # final publisher, rather than only its emergency-stop branch.
            decision_pub = harness.create_publisher(String, '/safety/pedestrian/decision', 1)
            payload = json.dumps(dict(schema='agilex.pedestrian_decision.v1', state='SLOWING',
                                      speed_limit_mps=.08, stop_requested=False))
            cap_timer = harness.create_timer(.05, lambda: decision_pub.publish(String(data=payload)))
            spin_until(lambda: controller._pedestrian_decision.current().speed_limit_mps == .08)
            spin_for(.2)
            start = len(commands)
            spin_for(.4)
            assert commands[start:] and all(abs(v) <= .08+1e-9 for v in commands[start:])
            assert any(v*direction > .01 for v in commands[start:]), 'partial cap must preserve tracking'
            assert abs(sim.model._speed_target) <= .08+1e-9
            assert all(v*direction >= -1e-9 for v in commands[start:])
            cap_timer.cancel()
            spin_until(lambda: controller._pedestrian_decision.current().stop_requested
                       and sim.model._speed_target == 0. and abs(sim.model.state.velocity) <= .02)
            spin_for(.4)
            assert commands[-1] == 0.
        finally:
            if supervisor is not None:
                supervisor.source.close()
            executor.shutdown()
            for node in reversed(nodes):
                node.destroy_node()
            rclpy.shutdown()
