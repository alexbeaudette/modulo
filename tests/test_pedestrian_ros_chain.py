"""Target ROS gate: local HTTP -> supervisor -> native planner/MPC -> simulator.

No CAN, sensor driver, session process or physical robot is started. The policy
numbers below are synthetic test settings, not a qualified Hunter profile.
"""
# Optional ROS dependencies must be checked before their imports.
# ruff: noqa: E402
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy", reason="target ROS installation is required")
pytest.importorskip("truck_hybrid_astar.msg", reason="build the local ROS interfaces first")

from ament_index_python.packages import get_package_prefix
from agilex_msgs.msg import Control
from agilex_bringup.pedestrian_node import create_node_class
from agilex_sim.sim_node import SimNode
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from truck_mpc.node import TruckMpcNode


@contextmanager
def lab_source():
    """The existing nonce/session/sequence node 3 protocol on localhost only."""
    state = {"people": [], "sequence": 0, "connected": True}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonce = parse_qs(urlsplit(self.path).query)["request_id"][0]
            with lock:
                state["sequence"] += 1
                people = list(state["people"])
                connected, sequence = state["connected"], state["sequence"]
            if not connected:
                self.send_error(503, "synthetic source disconnect")
                return
            body = json.dumps(dict(schema="agilex.human_presence.v1", request_id=nonce,
                source="node3", session_id="ros-test-session", sequence=sequence,
                scope="full_scene", frame_id="ground_aligned_3", human_present=bool(people),
                pedestrians=[dict(x=x, y=y) for x, y in people], pedestrian_count=len(people),
                batch_age_s=0., source_age_s=0., source_stamp_s=time.monotonic(),
                acquisition_age_s=None, coverage_verified=False)).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
    worker.start()

    def update(**values):
        with lock:
            state.update(values)

    try:
        yield f"http://127.0.0.1:{server.server_port}/human-presence", update
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=1.)


def experiment_files(tmp_path, source_url):
    # The native planner and runtime hash the same synthetic map, in map metres.
    map_file = tmp_path / "lanelet2_map.osm"
    nodes = "".join(f'<node id="{i}"><tag k="local_x" v="{x}"/>'
                    f'<tag k="local_y" v="{y}"/></node>'
                    for i, (x, y) in enumerate(((-6, -4), (6, -4), (6, 4), (-6, 4)), 1))
    map_file.write_text('<osm version="0.6">'+nodes+
        '<way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/>'
        '<nd ref="1"/><tag k="type" v="parking_lot"/></way></osm>')
    alignment = tmp_path / "alignment.json"
    alignment.write_text(json.dumps(dict(schema="agilex.pedestrian_alignment.v1",
        target_frame="map", map_name="synthetic_ros", source_frame="ground_aligned_3",
        x=0., y=0., yaw=0., rmse_m=0., max_error_m=.01,
        physical_validation="verified")))  # synthetic registration, never hardware provenance
    configuration = tmp_path / "pedestrian.json"
    configuration.write_text(json.dumps(dict(schema="agilex.pedestrian_runtime.v1",
        map_id="synthetic_ros", deployment="simulation",
        map_sha256=hashlib.sha256(map_file.read_bytes()).hexdigest(),
        alignment_path=str(alignment), alignment_sha256=hashlib.sha256(alignment.read_bytes()).hexdigest(),
        source_url=source_url,
        policy=dict(max_deceleration_mps2=.5, reaction_time_s=.1, stopping_margin_m=.15,
            clear_hold_s=.15, stopped_speed_mps=.02, forecast_horizon_s=2.,
            tracking_margin_m=.03, fallback_radius_m=.2, position_uncertainty_m=.02,
            person_speed_bound_mps=.1, acquisition_age_bound_s=.1, approach_fraction=.5,
            replan_delay_s=2., replan_cooldown_s=2., replan_timeout_s=5., max_replans=0),
        cloud=dict(association_radius_m=.6, padding_m=.05, minimum_points=2,
                   min_z_m=.2, max_z_m=2., max_age_s=.3))))
    return map_file, configuration


def test_initial_collision_stays_visible_and_clearance_allows_held_goal_retry(tmp_path):
    """An empty detection frame cannot release the start-collision dead end."""
    executable = Path(get_package_prefix("truck_hybrid_astar")) / "lib/truck_hybrid_astar/truck_hybrid_astar_node"
    if not executable.is_file():
        pytest.skip("build the native truck planner before running the ROS gate")
    with lab_source() as (source_url, update_source):
        map_file, configuration = experiment_files(tmp_path, source_url)
        update_source(people=[(.4, 0.)])
        rclpy.init(args=["--ros-args", "-p", "agilex_sim:trailer_enabled:=false",
            "-p", f"pedestrian_supervisor:configuration_file:={configuration}",
            "-p", "pedestrian_supervisor:map_id:=synthetic_ros",
            "-p", f"pedestrian_supervisor:map_file:={map_file}"])
        executor = SingleThreadedExecutor()
        nodes = []
        process = None
        with (tmp_path / "native_planner.log").open("w+") as planner_log:
            try:
                process = subprocess.Popen([str(executable), "--ros-args", "-p", f"map_file:={map_file}",
                    "-p", "pedestrian_safety_enabled:=true"], stdout=planner_log, stderr=subprocess.STDOUT)
                model = SimNode()
                supervisor = create_node_class()()
                harness = Node("initial_collision_harness")
                nodes.extend((model, supervisor, harness))
                for node in nodes:
                    executor.add_node(node)
                latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                inhibit_pub = harness.create_publisher(Bool, "/vehicle/auto_inhibit", latched)
                harness.create_timer(.05, lambda: inhibit_pub.publish(Bool(data=False)))
                goal_pub = harness.create_publisher(PoseStamped, "/planning/mission_planning/goal", 1)
                release_client = harness.create_client(Trigger, "/safety/pedestrian/release")
                statuses = []
                harness.create_subscription(String, "/planning/hybrid_astar/status",
                    lambda msg: statuses.append(msg.data), latched)

                def spin_until(predicate, timeout=6.):
                    deadline = time.monotonic()+timeout
                    while not predicate() and time.monotonic() < deadline:
                        executor.spin_once(timeout_sec=.01)
                        assert process.poll() is None
                    assert predicate(), f"last decision={supervisor.last_report}; status={statuses[-3:]}"

                def release():
                    spin_until(release_client.service_is_ready)
                    future = release_client.call_async(Trigger.Request())
                    spin_until(future.done)
                    assert future.result().success, future.result().message
                    return future.result().message

                spin_until(lambda: goal_pub.get_subscription_count() >= 2 and
                    supervisor.last_report is not None and supervisor.last_report['source_fresh'] and
                    supervisor.last_report['enabled'] and bool(supervisor.runtime.retained))
                goal = PoseStamped()
                goal.header.frame_id = 'map'
                goal.pose.position.x = 3.
                goal.pose.orientation.w = 1.
                goal_pub.publish(goal)
                spin_until(lambda: bool(statuses) and 'start pose is in collision' in statuses[-1]
                    and 'pedestrian hold' in statuses[-1])
                assert not supervisor.runtime.route
                # Current detections survive an explicit route check too.
                assert 'resend the goal' in release()
                assert supervisor.runtime.retained and not supervisor.runtime.authorized
                update_source(people=[])
                spin_until(lambda: supervisor.source.snapshot().fresh and not supervisor.source.snapshot().xy)
                assert supervisor.runtime.retained and 'start pose is in collision' in statuses[-1]
                assert 'resend the goal' in release()
                assert not supervisor.runtime.retained and not supervisor.runtime.authorized
                # Clearance is carried by the supervisor's periodic overlay.
                # Let it reach the native node before submitting the next goal.
                deadline = time.monotonic()+.25
                while time.monotonic() < deadline:
                    executor.spin_once(timeout_sec=.01)
                goal_pub.publish(goal)
                spin_until(lambda: bool(supervisor.runtime.route))
                spin_until(lambda: 'retaining goal and current reference' in statuses[-1])
                assert 'planning failed' not in statuses[-1]
                assert supervisor.last_report['stop_requested']
                assert supervisor.last_report['operator_release_required']
                assert model.model._speed_target == 0.
            finally:
                if process is not None:
                    process.terminate()
                    process.wait(timeout=5.)
                for node in reversed(nodes):
                    executor.remove_node(node)
                    node.destroy_node()
                executor.shutdown()
                rclpy.shutdown()


@pytest.mark.parametrize("direction", [1, -1])
def test_http_person_yield_reaches_simulated_applied_command(tmp_path, direction):
    """A held path survives a stall interval and an empty, unqualified source."""
    executable = Path(get_package_prefix("truck_hybrid_astar")) / "lib/truck_hybrid_astar/truck_hybrid_astar_node"
    if not executable.is_file():
        pytest.skip("build the native truck planner before running the ROS gate")
    with lab_source() as (source_url, update_source):
        map_file, configuration = experiment_files(tmp_path, source_url)
        rclpy.init(args=["--ros-args", "-p", "agilex_sim:trailer_enabled:=false",
            "-p", f"pedestrian_supervisor:configuration_file:={configuration}",
            "-p", "pedestrian_supervisor:map_id:=synthetic_ros",
            "-p", f"pedestrian_supervisor:map_file:={map_file}"])
        executor = SingleThreadedExecutor()
        nodes = []
        supervisor = process = None
        with (tmp_path / "native_planner.log").open("w+") as planner_log:
            try:
                process = subprocess.Popen([str(executable), "--ros-args", "-p", f"map_file:={map_file}",
                    "-p", "pedestrian_safety_enabled:=true", "-p", "stall_replan_s:=0.6"],
                    stdout=planner_log, stderr=subprocess.STDOUT)
                model = SimNode()
                nodes.append(model)
                controller = TruckMpcNode(parameter_overrides=[
                    Parameter("reference_format", value="hybrid_astar"),
                    Parameter("reference_trajectory_topic", value="/planning/hybrid_astar/trajectory"),
                    Parameter("pedestrian_safety_enabled", value=True)])
                nodes.append(controller)
                supervisor = create_node_class()()
                nodes.append(supervisor)
                harness = Node("synthetic_session_for_pedestrian_test")
                nodes.append(harness)
                for node in nodes:
                    executor.add_node(node)
                latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                inhibit_pub = harness.create_publisher(Bool, "/vehicle/auto_inhibit", latched)
                harness.create_timer(.05, lambda: inhibit_pub.publish(Bool(data=False)))
                goal_pub = harness.create_publisher(PoseStamped, "/planning/mission_planning/goal", 1)
                release_client = harness.create_client(Trigger, "/safety/pedestrian/release")
                commands, statuses = [], []
                harness.create_subscription(Control, "/control/command/control_cmd",
                    lambda msg: commands.append(float(msg.longitudinal.velocity)), 10)
                harness.create_subscription(String, "/planning/hybrid_astar/status",
                    lambda msg: statuses.append(msg.data), latched)

                def spin_until(predicate, timeout=5.):
                    deadline = time.monotonic()+timeout
                    while not predicate() and time.monotonic() < deadline:
                        executor.spin_once(timeout_sec=.01)
                        assert process.poll() is None, "native planner exited; inspect native_planner.log"
                    assert predicate(), f"timed out; last decision={supervisor.last_report}; status={statuses[-3:]}"

                def spin_for(seconds):
                    deadline = time.monotonic()+seconds
                    while time.monotonic() < deadline:
                        executor.spin_once(timeout_sec=.01)
                        assert process.poll() is None

                def release():
                    spin_until(lambda: release_client.service_is_ready())
                    future = release_client.call_async(Trigger.Request())
                    spin_until(future.done)
                    assert future.result().success, future.result().message

                spin_until(lambda: goal_pub.get_subscription_count() >= 2)
                goal = PoseStamped()
                goal.header.frame_id = "map"
                goal.header.stamp = harness.get_clock().now().to_msg()
                goal.pose.position.x = direction*3.
                goal.pose.orientation.w = 1.
                goal_pub.publish(goal)
                spin_until(lambda: bool(supervisor.runtime.route) and supervisor.source.snapshot().fresh,
                           timeout=8.)
                assert model.model._speed_target == 0.  # startup operator gate reaches the actuator model
                release()
                spin_until(lambda: direction*model.model.state.x > .2 and
                           direction*model.model.state.velocity > .08, timeout=8.)
                retained_reference = controller.follower.path.copy()
                update_source(people=[(model.model.state.x+direction*1.4, 0.)])
                spin_until(lambda: supervisor.last_report is not None and
                           supervisor.last_report["stop_requested"] and
                           abs(model.model.state.velocity) <= .02 and model.model._speed_target == 0.,
                           timeout=9.)
                held_x, held_station = model.model.state.x, controller.follower.station
                command_start = len(commands)
                spin_for(1.5)  # exceeds native stall_replan_s=0.6 while intentionally yielded
                assert commands[command_start:] and all(v == 0. for v in commands[command_start:])
                assert model.model.state.x == pytest.approx(held_x, abs=.01)
                assert controller.follower.station == held_station
                assert not any("stalled" in status for status in statuses)
                assert supervisor.runtime.generation == 0
                np.testing.assert_array_equal(controller.follower.path, retained_reference)

                update_source(people=[])
                spin_until(lambda: supervisor.source.snapshot().fresh and not supervisor.source.snapshot().xy)
                spin_for(.7)
                assert model.model._speed_target == 0.
                assert model.model.state.x == pytest.approx(held_x, abs=.01)
                assert supervisor.last_report["operator_release_required"]
                release()
                spin_until(lambda: direction*(model.model.state.x-held_x) > .1 and
                           direction*model.model.state.velocity > .08, timeout=6.)
                np.testing.assert_array_equal(controller.follower.path, retained_reference)
                assert not any("stalled" in status for status in statuses)

                # An intrusion beside the leading body requires an immediate
                # stop in either gear, unlike the farther slowdown above.
                observation_changed_at = time.monotonic()
                update_source(people=[(model.model.state.x+direction*.4, 0.)])
                spin_until(lambda: supervisor.source.snapshot().fresh and bool(supervisor.source.snapshot().xy)
                           and supervisor.last_report['stop_requested'] and model.model._speed_target == 0., timeout=1.)
                (tmp_path / 'response_timing.json').write_text(json.dumps(dict(
                    direction=direction, case='near_body_intrusion',
                    http_change_to_zero_applied_target_s=time.monotonic()-observation_changed_at)))
                spin_until(lambda: abs(model.model.state.velocity) <= .02)
                near_hold_x = model.model.state.x
                update_source(people=[])
                spin_until(lambda: supervisor.source.snapshot().fresh and not supervisor.source.snapshot().xy)
                assert model.model._speed_target == 0.
                release()
                spin_until(lambda: direction*(model.model.state.x-near_hold_x) > .1 and
                           direction*model.model.state.velocity > .08)

                # Losing the actual HTTP source stops the applied simulated target.
                update_source(connected=False)
                spin_until(lambda: not supervisor.source.snapshot().fresh and
                           abs(model.model.state.velocity) <= .02 and model.model._speed_target == 0.)
                update_source(connected=True)
                spin_until(lambda: supervisor.source.snapshot().fresh)
                spin_for(.5)
                assert model.model._speed_target == 0., "source recovery must not restart motion"
                assert supervisor.last_report["operator_release_required"]
                release()
                recovered_x = model.model.state.x
                spin_until(lambda: direction*(model.model.state.x-recovered_x) > .1 and
                           direction*model.model.state.velocity > .08)

                # Kill the supervisor itself while the MPC is requesting motion.
                # Observe the published command AND the simulator's applied target.
                # Other feedback and the HTTP server continue to run normally.
                supervisor.source.close()
                executor.remove_node(supervisor)
                nodes.remove(supervisor)
                supervisor.destroy_node()
                lost_supervisor = supervisor
                spin_until(lambda: controller._pedestrian_decision.current().stop_requested and
                           model.model._speed_target == 0. and abs(model.model.state.velocity) <= .02)
                lost_station = controller.follower.station
                command_start = len(commands)
                spin_for(.7)
                assert commands[command_start:] and all(v == 0. for v in commands[command_start:])
                assert controller.follower.station == lost_station
                np.testing.assert_array_equal(controller.follower.path, retained_reference)

                # A new supervisor/heartbeat alone cannot release the stopped truck.
                supervisor = create_node_class()()
                nodes.append(supervisor)
                executor.add_node(supervisor)
                assert supervisor is not lost_supervisor
                spin_until(lambda: bool(supervisor.runtime.route) and supervisor.source.snapshot().fresh
                           and supervisor.last_report is not None)
                spin_for(.5)
                assert supervisor.last_report["operator_release_required"]
                assert model.model._speed_target == 0.
                release()
                restart_x = model.model.state.x
                spin_until(lambda: direction*(model.model.state.x-restart_x) > .1 and
                           direction*model.model.state.velocity > .08)
            finally:
                if supervisor is not None:
                    supervisor.source.close()
                executor.shutdown()
                for node in nodes:
                    node.destroy_node()
                if process is not None:
                    process.terminate()
                    try:
                        process.wait(timeout=5.)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=2.)
                rclpy.shutdown()


@pytest.mark.parametrize('direction', [1, -1])
@pytest.mark.parametrize('protection', [True, False])
def test_normal_app_session_launch_enables_protection_and_release(tmp_path, monkeypatch, direction, protection):
    """App service -> real managed launch files -> native planner/MPC/simulator.

    Unlike the lower-level chain, the real session manager owns the inhibit
    heartbeat here; omission of its simulation heartbeat must fail this gate.
    """
    from agilex_bringup.session_node import SessionManager
    from agilex_msgs.srv import SessionCommand
    from nav_msgs.msg import Odometry

    root = Path(__file__).resolve().parents[1]
    with lab_source() as (source_url, update_source):
        map_file, configuration = experiment_files(tmp_path, source_url)
        (tmp_path / 'pointcloud_map.pcd').write_text(
            'VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
            'WIDTH 4\nHEIGHT 1\nPOINTS 4\nDATA ascii\n-6 -4 0\n6 -4 0\n6 4 0\n-6 4 0\n')
        # Absolute map names are supported by the normal app/launch contract.
        settings = json.loads(configuration.read_text())
        alignment = Path(settings['alignment_path'])
        registration = json.loads(alignment.read_text())
        registration['map_name'] = str(tmp_path)
        alignment.write_text(json.dumps(registration))
        settings.update(map_id=str(tmp_path), alignment_sha256=hashlib.sha256(alignment.read_bytes()).hexdigest())
        configuration.write_text(json.dumps(settings))
        monkeypatch.delenv('AGILEX_PEDESTRIAN_CONFIG', raising=False)
        rclpy.init()
        executor = SingleThreadedExecutor()
        manager = SessionManager(root)
        harness = Node('normal_app_pedestrian_test')
        executor.add_node(manager)
        executor.add_node(harness)
        latest = dict(pose=None, command=None, decision=None)
        harness.create_subscription(Odometry, '/localization/kinematic_state',
            lambda msg: latest.update(pose=(msg.pose.pose.position.x, msg.twist.twist.linear.x)), 10)
        harness.create_subscription(Control, '/control/command/control_cmd',
            lambda msg: latest.update(command=msg.longitudinal.velocity), 10)
        harness.create_subscription(String, '/safety/pedestrian/decision',
            lambda msg: latest.update(decision=json.loads(msg.data)), 10)
        client = harness.create_client(SessionCommand, '/agilex/session/command')
        release_client = harness.create_client(Trigger, '/safety/pedestrian/release')
        goal_pub = harness.create_publisher(PoseStamped, '/planning/mission_planning/goal', 1)

        def spin_until(predicate, timeout=12.):
            deadline = time.monotonic()+timeout
            while not predicate() and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.01)
            assert predicate(), f'{manager.message}; last={latest}; logs={manager.session.log_dir}'

        def spin_for(seconds):
            until = time.monotonic()+seconds
            while time.monotonic() < until:
                executor.spin_once(timeout_sec=.01)

        def command(name, **fields):
            spin_until(client.service_is_ready)
            result = client.call_async(SessionCommand.Request(command=getattr(SessionCommand.Request, name), **fields))
            spin_until(result.done)
            assert result.result().accepted, result.result().message
            spin_until(lambda: not manager.busy)

        def release():
            spin_until(release_client.service_is_ready)
            result = release_client.call_async(Trigger.Request())
            spin_until(result.done)
            assert result.result().success, result.result().message

        try:
            command('CONFIGURE', mode='simulation', trailer=False, map=str(tmp_path),
                    planner='truck_hybrid_astar', controller='truck_mpc')
            command('SET_PEDESTRIAN_CONFIG', pedestrian_config=str(configuration) if protection else '')
            if not protection:
                # An OFF toggle must override the old activation mechanism too.
                monkeypatch.setenv('AGILEX_PEDESTRIAN_CONFIG', '/must-not-be-loaded.json')
            command('START')
            spin_until(lambda: manager.ready() and latest['pose'] is not None)
            start_x = latest['pose'][0]
            command('ENGAGE')
            if protection:
                spin_until(lambda: latest['decision'] is not None and latest['decision']['enabled'])
            # The session and visualization also subscribe to goals. Wait for
            # the actual native planner, rather than counting those endpoints.
            spin_until(lambda: any(info.node_name == 'planner' for info in
                harness.get_subscriptions_info_by_topic('/planning/mission_planning/goal')))
            if protection:
                spin_until(lambda: any(info.node_name == 'pedestrian_supervisor' for info in
                    harness.get_subscriptions_info_by_topic('/planning/mission_planning/goal')))
            goal = PoseStamped()
            goal.header.frame_id = 'map'
            goal.pose.position.x = start_x+direction*1.5
            goal.pose.position.y = -.3
            goal.pose.orientation.w = 1.
            goal_pub.publish(goal)
            if not protection:
                spin_until(lambda: direction*(latest['pose'][0]-start_x) > .1 and direction*latest['pose'][1] > .05)
                assert latest['decision'] is None
                assert direction*latest['command'] > 0.
                command('STOP')
                assert not manager.session.processes
                return
            spin_until(lambda: latest['decision']['requested_speed_mps'] > 0.)
            assert latest['command'] == 0.
            release()
            spin_until(lambda: direction*(latest['pose'][0]-start_x) > .1 and direction*latest['pose'][1] > .05)
            update_source(people=[(latest['pose'][0]+direction*.6, -.3)])
            spin_until(lambda: latest['decision']['stop_requested'] and latest['command'] == 0.
                       and abs(latest['pose'][1]) <= .02)
            update_source(people=[])
            held_x = latest['pose'][0]
            spin_for(.7)
            assert latest['decision']['enabled'], 'managed simulation must keep publishing session permission'
            assert latest['decision']['operator_release_required'] and latest['command'] == 0.
            assert latest['pose'][0] == pytest.approx(held_x, abs=.01)
            release()
            spin_until(lambda: direction*(latest['pose'][0]-held_x) > .1 and direction*latest['pose'][1] > .05)
            command('STOP')
            assert not manager.session.processes
        finally:
            manager.shutdown()
            executor.shutdown()
            harness.destroy_node()
            manager.destroy_node()
            rclpy.shutdown()
