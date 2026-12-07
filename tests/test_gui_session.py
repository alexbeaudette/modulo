"""Shared GUI configuration and observation/motion lifecycle without hardware."""
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/bringup/agilex_bringup"))
import agilex_bringup.session as session_module
from agilex_bringup.session import RECORD_TOPICS, MapMaker, RuntimeSensorCheck, Session, SessionConfig, bring_up_can, \
    controller_options, mapping_bags, planner_options


from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SupervisorConfig(SessionConfig):
    """Explicit saved-profile fixture plus a synthetic trailer/mapping adapter.

    Lifecycle/watchdog tests exercise supervisor capabilities independently of
    the hardware adapters packaged in this branch. Production starts unselected.
    """
    vehicle_profile: str = str(ROOT / "config/vehicles/agilex_hunter_2.json")
    trailer: bool = True
    planner: str = "v5_planner"

    def __post_init__(self):
        if not self.trailer and self.planner == "planner":
            object.__setattr__(self, "planner", "truck_hybrid_astar")
        super().__post_init__()

    def runtime_for_profile(self, profile):
        return replace(super().runtime_for_profile(profile), problem="", mapping_problem="")


@pytest.fixture(autouse=True)
def no_physical_devices(monkeypatch):
    monkeypatch.setattr(session_module, "bring_up_can", lambda *_: None)
    monkeypatch.setattr(session_module.os, "access", lambda *_: True)


class Process:
    def poll(self):
        return None


class FakeSession(Session):
    def __init__(self, root):
        super().__init__(root)
        self.events = []

    def _preflight(self, components, active_can=False):
        self.events.append(("check", tuple(components), active_can))

    def _launch(self, component, active_can=False):
        self.events.append(("start", component, active_can))
        self.processes[component] = Process()

    def _stop_component(self, component):
        if component in self.processes:
            self.events.append(("stop", component))
            self.processes.pop(component)


@pytest.mark.parametrize("trailer,planner,controller", [
    (True, "v5_planner", "truck_trailer_mpc"), (False, "planner", "truck_mpc")])
def test_configuration_switches_controller_and_rejects_incompatible_planner(trailer, planner, controller):
    config = SupervisorConfig(trailer=trailer, planner=planner)
    assert config.controller == controller
    assert f"controller:={controller}" in config.arguments("control")
    with pytest.raises(ValueError, match="trailer"):
        SupervisorConfig(trailer=False)
    with pytest.raises(ValueError, match="simulation-only"):
        SupervisorConfig(mode="robot", planner="straight_line_planner")


def test_simulation_observes_before_running_and_stops_controller_first(tmp_path):
    session = FakeSession(tmp_path)
    session.start(SupervisorConfig())
    assert set(session.processes) == {"tf", "sim", "visualization"}
    assert not session.motion
    session.run()
    assert set(session.processes) == {"tf", "sim", "visualization", "planning", "control"}
    with pytest.raises(RuntimeError, match="Stop"):
        session.start(SupervisorConfig(trailer=False, planner="planner"))
    session.events.clear()
    session.stop_motion()
    assert session.events[:2] == [("stop", "control"), ("stop", "planning")]
    assert not session.motion
    session.stop()
    assert not session.processes


@pytest.mark.parametrize("stream", ["stderr", "stdout"])
def test_failed_preflight_preserves_full_error_in_session_log(tmp_path, monkeypatch, stream):
    error = ("Launch preflight failed: /maps/generated/old_map uses Airy projection legacy_airy_horizontal; "
             "this robot uses sdk_horizontal_0.01deg.\nSelect the rebuilt map.")
    results = iter([SimpleNamespace(returncode=0, stdout="", stderr=""),
                    SimpleNamespace(returncode=1, **{stream: error + "\n",
                                                    "stdout" if stream == "stderr" else "stderr": ""})])
    monkeypatch.setattr(session_module.subprocess, "run", lambda *a, **kw: next(results))
    session = Session(tmp_path)
    session.config = SupervisorConfig()
    session.log_dir = tmp_path
    with pytest.raises(RuntimeError) as failure:
        session._preflight(("tf", "localization", "visualization"))
    assert str(failure.value) == "localization: " + error
    assert (tmp_path / "preflight.log").read_text() == (
        "[tf] exit code 0\n[localization] exit code 1\n" + error + "\n")
    assert not session.processes


def test_robot_observation_is_receive_only_and_stop_restores_passive_can(tmp_path):
    session = FakeSession(tmp_path)
    # Avoid hardware checks; exercise the mode transition itself.
    session.config = SupervisorConfig(mode="robot")
    session.log_dir = tmp_path
    for name in session.config.observation_components:
        session._launch(name)
    assert "receive_only:=true" in session.config.arguments("can")
    session.run()
    assert ("stop", "can") in session.events
    assert ("start", "can", True) in session.events
    assert "receive_only:=false" in session.config.arguments("can", True)
    session.stop_motion()
    assert session.events[-1] == ("start", "can", False)
    assert not session.motion


def test_robot_waits_for_restarted_can_before_launching_motion(tmp_path):
    session = FakeSession(tmp_path)
    session.config = SupervisorConfig(mode="robot")
    session._launch("can")

    def ready():
        assert session.events[-2:] == [("stop", "can"), ("start", "can", True)]
        assert "control" not in session.processes and "planning" not in session.processes
        assert not session.motion
        session.events.append(("feedback",))

    session.run(wait_for_feedback=ready)
    assert session.events[-3:] == [("feedback",), ("start", "control", False),
                                   ("start", "planning", False)]
    assert session.motion


def test_robot_feedback_startup_failure_never_launches_motion(tmp_path):
    session = FakeSession(tmp_path)
    session.config = SupervisorConfig(mode="robot")
    session._launch("can")

    def timeout():
        raise RuntimeError("feedback timeout")

    with pytest.raises(RuntimeError, match="feedback timeout"):
        session.run(wait_for_feedback=timeout)
    assert not session.motion and not session.processes
    assert not any(event[0] == "start" and event[1] in ("control", "planning")
                   for event in session.events)


def test_launch_failure_cleans_up_all_started_components(tmp_path, monkeypatch):
    session = FakeSession(tmp_path)
    launch = session._launch
    def fail(component, active_can=False):
        if component == "visualization":
            raise RuntimeError("injected launch failure")
        launch(component, active_can)
    monkeypatch.setattr(session, "_launch", fail)
    with pytest.raises(RuntimeError, match="injected"):
        session.start(SupervisorConfig())
    assert not session.processes


def test_choices_follow_the_mode_and_trailer():
    assert planner_options("robot", True) == ["v5_planner", "planner"]
    assert planner_options("simulation", False) == ["truck_hybrid_astar", "planner", "straight_line_planner"]
    assert planner_options("simulation", True) == ["v5_planner", "planner", "straight_line_planner"]
    assert controller_options(True) == ["truck_trailer_mpc", "truck_trailer_lqr"]
    assert controller_options(False) == ["truck_mpc", "truck_lqr"]


@pytest.mark.parametrize("trailer,controller", [(False, "truck_lqr"), (True, "truck_trailer_lqr")])
def test_lqr_selection_is_retained_until_trailer_setting_changes(trailer, controller):
    config = SupervisorConfig(trailer=trailer, planner="planner", controller=controller)
    assert f"controller:={controller}" in config.arguments("control")
    assert config.updated(mode="robot").controller == controller
    assert config.updated(map_name="another_map").controller == controller
    switched = config.updated(trailer=not trailer)
    assert switched.controller == ("truck_mpc" if trailer else "truck_trailer_mpc")
    with pytest.raises(ValueError, match="trailer"):
        SupervisorConfig(trailer=not trailer, planner="planner", controller=controller)


def test_updated_configuration_swaps_in_choices_that_fit():
    config = SupervisorConfig()
    truck = config.updated(trailer=False)
    assert (truck.planner, truck.controller) == ("truck_hybrid_astar", "truck_mpc")
    smoke = truck.updated(planner="straight_line_planner")
    assert smoke.planner == "straight_line_planner"
    assert smoke.updated(mode="robot").planner == "truck_hybrid_astar"
    assert config.updated(map_name="", planner="") == config  # blank fields keep their value
    with pytest.raises(ValueError, match="trailer"):
        SupervisorConfig(trailer=False, planner="planner", controller="truck_trailer_mpc")


def test_recording_is_saved_under_bag_root_and_flushed_before_components_stop(tmp_path, monkeypatch):
    session = FakeSession(tmp_path)
    commands = []
    monkeypatch.setattr(session_module.subprocess, "Popen",
                        lambda args, **kwargs: commands.append(args) or SimpleNamespace(pid=1, poll=lambda: None))
    monkeypatch.setattr(session_module, "terminate", lambda process, *_: session.events.append(("stop", "recorder")))
    monkeypatch.setenv("BAG_ROOT", str(tmp_path / "bags"))
    monkeypatch.setenv("ROS_DISTRO", "lyrical")
    with pytest.raises(RuntimeError, match="Start a session"):
        session.start_recording()
    session.start(SupervisorConfig())
    session.start_recording()
    assert commands[0][:6] == ["ros2", "bag", "record", "-s", "mcap", "-o"]
    assert Path(commands[0][6]).parent == tmp_path / "bags" and commands[0][7] == "--topics"
    assert "/control/predicted_path" in commands[0] and "/rslidar_points" not in commands[0]
    session.events.clear()
    session.stop()
    assert session.events[0] == ("stop", "recorder") and session.recorder is None
    monkeypatch.setenv("ROS_DISTRO", "humble")  # Humble only takes the topics as plain arguments
    session.start(SupervisorConfig())
    session.start_recording()
    assert commands[1][7] == RECORD_TOPICS[0]


@pytest.fixture
def manager(tmp_path):
    rclpy = pytest.importorskip("rclpy")
    from agilex_bringup.session_node import SessionManager

    (tmp_path / "maps/lab").mkdir(parents=True)
    (tmp_path / "maps/lab/pointcloud_map.pcd").touch()
    rclpy.init()
    node = SessionManager(tmp_path, FakeSession(tmp_path))
    node.config = SupervisorConfig(map_name="lab")
    node.get_node_names = lambda: []  # ignore sessions elsewhere on this ROS domain
    stops = []
    node.control_pub = SimpleNamespace(publish=stops.append)
    try:
        yield node, stops
    finally:
        node.destroy_node()
        rclpy.shutdown()


def command(node, name, **fields):
    from agilex_msgs.srv import SessionCommand

    fields.setdefault("vehicle_profile", node.config.vehicle_profile)
    request = SessionCommand.Request(command=getattr(SessionCommand.Request, name), **fields)
    response = node._on_command(request, SessionCommand.Response())
    if node._worker is not None:
        node._worker.join()
    return response


def feedback(node, *names):
    for name in names:
        node.seen[name] = time.monotonic()


def test_manual_vehicle_readiness_and_loss_gate_without_restarting_base(manager, tmp_path, monkeypatch):
    from agilex_bringup.vehicle_profiles import load_profile, save_profile
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    monkeypatch.setattr(session_module.os, "access", lambda *_: True)
    monkeypatch.setattr(session_module, "bring_up_can", lambda *_: pytest.fail("Serial robot checked CAN"))
    profile = load_profile(ROOT / "config/vehicles/diff_drive_robot.json")
    path = save_profile(profile)
    node, _ = manager
    assert command(node, "CONFIGURE", vehicle_profile=path, mode="robot", map="no_map_needed").accepted
    assert node.config.operation == "manual"
    assert command(node, "START").accepted
    assert set(node.session.processes) == {"base", "joy", "visualization"}
    assert node.required_feedback(node.session.config) == ["Base", "Gamepad"]
    manual, auto = [], []
    node.manual_inhibit_pub = SimpleNamespace(publish=lambda msg: manual.append(msg.data))
    node.inhibit_pub = SimpleNamespace(publish=lambda msg: auto.append(msg.data))
    feedback(node, "Base", "Gamepad")
    node._tick()
    assert node.ready() and manual[-1] is False and auto[-1] is True
    assert not command(node, "ENGAGE").accepted
    node.session.events.clear()
    node.seen["Base"] -= 1.
    node._tick()
    assert manual[-1] is True
    assert not node.session.events  # bridge stays connected; selector stops motion
    assert command(node, "STOP").accepted
    assert not node.session.processes


def test_registered_driver_check_keeps_motion_inhibited(manager, tmp_path, monkeypatch):
    from agilex_bringup.vehicle_profiles import load_profile, save_profile
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    monkeypatch.setattr(session_module.os, "access", lambda *_: True)
    monkeypatch.setattr(session_module, "Session", FakeSession)
    path = save_profile(load_profile(ROOT / "config/vehicles/diff_drive_robot.json"))
    node, _ = manager
    command(node, "CONFIGURE", vehicle_profile=path, mode="robot")
    gates = []
    node.manual_inhibit_pub = SimpleNamespace(publish=lambda msg: gates.append(msg.data))
    assert command(node, "CHECK_SENSORS").accepted
    feedback(node, "Base", "Gamepad", "LiDAR", "IMU")
    node._tick()
    assert gates[-1] is True
    node._tasker.join(timeout=3.)
    assert not node._tasker.is_alive()
    assert node.check.results == {"Base": "ok", "Gamepad": "ok", "LiDAR": "ok", "IMU": "ok"}
    assert not node.check.session.processes


def test_differential_mapping_allows_only_supervised_manual_motion(manager, tmp_path, monkeypatch):
    from agilex_bringup.vehicle_profiles import load_profile, save_profile, sensor_connection
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    profile = load_profile(ROOT / "config/vehicles/diff_drive_robot.json")
    profile["sensors"] = [dict(name=kind, type=kind, connection=sensor_connection(kind),
                                x=0., y=0., z=.5, roll=0., pitch=0., yaw=0.)
                          for kind in ("airy", "imu")]
    path = save_profile(profile)
    node, _ = manager
    monkeypatch.setattr(node.session, "start_recording", lambda name:
                        setattr(node.session, "recording_path", tmp_path / "rosbags" / "sensor_test"))
    assert command(node, "CONFIGURE", vehicle_profile=path, mode="robot", operation="autonomy").accepted
    assert command(node, "RECORD_SENSORS").accepted
    assert node.session.sensor_recording and node.session.config.operation == "manual"
    assert not set(node.session.processes) & {"localization", "planning", "control"}
    manual, auto = [], []
    node.manual_inhibit_pub = SimpleNamespace(publish=lambda msg: manual.append(msg.data))
    node.inhibit_pub = SimpleNamespace(publish=lambda msg: auto.append(msg.data))
    feedback(node, "Base", "Gamepad", "LiDAR", "IMU")
    node._tick()
    assert manual[-1] is False and auto[-1] is True
    assert not command(node, "ENGAGE").accepted
    node.seen["Gamepad"] -= 1.
    node._tick()
    assert manual[-1] is True and auto[-1] is True
    assert command(node, "STOP").accepted


def test_manual_session_explains_feedback_timeout_and_recovers(manager, tmp_path, monkeypatch):
    from agilex_bringup.vehicle_profiles import load_profile, save_profile
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    monkeypatch.setattr(session_module.os, "access", lambda *_: True)
    path = save_profile(load_profile(ROOT / "config/vehicles/diff_drive_robot.json"))
    node, _ = manager
    command(node, "CONFIGURE", vehicle_profile=path, mode="robot")
    command(node, "START")
    feedback(node, "Gamepad")
    fault = "USB connected; ESP32 feedback timed out."
    node._diagnostics["Base"] = (time.monotonic(), fault)
    node._tick()
    assert node.message == "Base: " + fault
    assert not node.ready()
    feedback(node, "Base")
    node._tick()
    assert node.ready() and "Manual driving" in node.message


def test_runtime_check_reports_link_diagnostic_instead_of_no_feedback(tmp_path, monkeypatch):
    from agilex_bringup.session import RuntimeSensorCheck
    from agilex_bringup.vehicle_profiles import load_profile, save_profile
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    monkeypatch.setattr(session_module.os, "access", lambda *_: True)
    monkeypatch.setattr(session_module, "Session", FakeSession)
    path = save_profile(load_profile(ROOT / "config/vehicles/diff_drive_robot.json"))
    config = SupervisorConfig().updated(vehicle_profile=path, mode="robot")
    check = RuntimeSensorCheck(tmp_path, config, lambda name: name != "Base", timeout=0.,
                               detail=lambda name: "Base: USB connected; ESP32 feedback timed out.")
    assert check.run() == "Base: USB connected; ESP32 feedback timed out."
    assert check.results == {"Base": "failed", "Gamepad": "ok", "LiDAR": "ok", "IMU": "ok"}
    assert not check.session.processes


def test_lidar_timing_records_interruption_and_keeps_watchdog_freshness(manager, monkeypatch):
    import json
    from types import SimpleNamespace
    from sensor_msgs.msg import PointCloud2
    import agilex_bringup.supervisor_feedback as node_module

    node, _ = manager
    published, warnings = [], []
    node.lidar_timing_pub = SimpleNamespace(publish=published.append)
    monkeypatch.setattr(node, "get_logger", lambda: SimpleNamespace(warning=warnings.append))
    now = [10.0]
    monkeypatch.setattr(node_module.time, "monotonic", lambda: now[0])
    cloud = PointCloud2(width=100, height=1)
    cloud.header.stamp.sec = 10
    node._lidar(cloud)
    assert json.loads(published[-1].data)["arrival_gap_s"] is None
    assert not warnings

    now[0] += 0.716
    cloud.header.stamp.nanosec = 701_000_000
    node._lidar(cloud)
    timing = json.loads(published[-1].data)
    assert timing["arrival_gap_s"] == pytest.approx(0.716)
    assert timing["stamp_gap_s"] == pytest.approx(0.701)
    assert timing["points"] == 100
    assert "receive gap 0.716 s" in warnings[-1]
    assert node.fresh("LiDAR")

    now[0] += 0.501
    assert not node.fresh("LiDAR")
    cloud.width = 0
    node._lidar(cloud)
    assert not node.fresh("LiDAR")


def test_lidar_timing_detects_source_gap_even_with_regular_delivery(manager, monkeypatch):
    from types import SimpleNamespace
    from sensor_msgs.msg import PointCloud2
    import agilex_bringup.supervisor_feedback as node_module

    node, _ = manager
    warnings = []
    node.lidar_timing_pub = SimpleNamespace(publish=lambda msg: None)
    monkeypatch.setattr(node, "get_logger", lambda: SimpleNamespace(warning=warnings.append))
    now = [10.0]
    monkeypatch.setattr(node_module.time, "monotonic", lambda: now[0])
    cloud = PointCloud2(width=100, height=1)
    cloud.header.stamp.sec = 10
    node._lidar(cloud)
    now[0] += 0.1
    cloud.header.stamp.sec = 11
    node._lidar(cloud)
    assert "scan stamp gap 1.000 s" in warnings[-1]


def test_manager_configures_only_while_idle_and_publishes_the_choices(manager):
    node, _ = manager
    assert node.config.map_name == "lab"  # the default map is absent: first available
    assert command(node, "CONFIGURE", mode="simulation", trailer=False, map="lab").accepted
    assert node.config.planner == "truck_hybrid_astar"
    published = []
    node.status_pub = SimpleNamespace(publish=published.append)
    node.publish_status(force=True)
    status = published[-1]
    assert status.planners == ["truck_hybrid_astar", "planner", "straight_line_planner"]
    assert status.controllers == ["truck_mpc", "truck_lqr"] and status.feedback == ["Pose", "Steering"]
    assert command(node, "START").accepted and node.state() == status.OBSERVING
    rejected = command(node, "CONFIGURE", mode="robot", trailer=False)
    assert not rejected.accepted and "Stop the session" in rejected.message


def test_engage_waits_for_feedback_and_stale_feedback_stops_motion(manager):
    node, stops = manager
    command(node, "START")
    refused = command(node, "ENGAGE")
    assert not refused.accepted and "Hitch angle" in refused.message
    feedback(node, "Pose", "Steering", "Hitch angle")
    assert command(node, "ENGAGE").accepted and node.session.motion
    node._tick()
    assert node.session.motion  # fresh feedback keeps moving
    node.seen.clear()
    node.session.motion_since -= 5.0
    node._tick()
    node._worker.join()
    assert not node.session.motion and stops
    assert "stale feedback" in node.message and ("stop", "control") in node.session.events


def test_can_startup_wait_requires_new_feedback_and_holds_stop(manager, monkeypatch):
    import agilex_bringup.supervisor_feedback as node_module

    node, stops = manager
    node.session.config = SupervisorConfig(mode="robot")
    now = [10.0]
    monkeypatch.setattr(node_module.time, "monotonic", lambda: now[0])
    feedback(node, "CAN", "Steering", "Pose", "Hitch angle", "LiDAR", "IMU")
    waits = []

    def deliver_feedback(period):
        waits.append(period)
        now[0] += period
        feedback(node, "CAN", "Pose", "Hitch angle")
        if len(waits) == 2:
            feedback(node, "Steering")

    monkeypatch.setattr(node_module.time, "sleep", deliver_feedback)
    node._wait_for_can_feedback()
    assert len(waits) == 2  # pre-restart feedback cannot satisfy the gate
    assert stops and all(msg.longitudinal.velocity == 0.0 for msg in stops)


def test_can_startup_wait_times_out_when_feedback_never_returns(manager, monkeypatch):
    import agilex_bringup.supervisor_feedback as node_module

    node, stops = manager
    node.session.config = SupervisorConfig(mode="robot")
    now = [10.0]
    monkeypatch.setattr(node_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(node_module, "CAN_START_TIMEOUT_S", 0.1)
    monkeypatch.setattr(node_module.time, "sleep", lambda period: now.__setitem__(0, now[0] + period))
    with pytest.raises(RuntimeError, match="Engage failed:.*CAN.*Steering"):
        node._wait_for_can_feedback()
    assert stops and not node.session.motion


def test_a_component_that_exits_stops_the_session(manager):
    node, stops = manager
    command(node, "START")
    feedback(node, "Pose", "Steering", "Hitch angle")
    command(node, "ENGAGE")
    node.session.processes["sim"] = SimpleNamespace(poll=lambda: 1)
    node._tick()
    node._worker.join()
    assert not node.session.processes and stops
    assert "Component exited: sim" in node.message


@pytest.mark.parametrize("sensor", ["LiDAR", "Hitch angle"])
def test_robot_sensor_gap_pauses_without_restarting_and_recovers(manager, monkeypatch, sensor):
    import agilex_bringup.supervisor_feedback as node_module

    node, stops = manager
    command(node, "START")
    feedback(node, "Pose", "Steering", "Hitch angle")
    command(node, "ENGAGE")
    node.session.config = SupervisorConfig(mode="robot")
    now = [time.monotonic()]
    monkeypatch.setattr(node_module.time, "monotonic", lambda: now[0])
    node.session.motion_since = now[0] - 5.0
    names = node.required_feedback(node.session.config)
    feedback(node, *names)
    node.seen[sensor] = now[0] - 0.55
    gates = []
    node.inhibit_pub = SimpleNamespace(publish=lambda msg: gates.append(msg.data))
    node.session.events.clear()
    node._tick()
    assert gates[-1] and stops
    assert node.session.motion and not node.busy
    assert "Motion paused" in node.message
    node._planner_status(SimpleNamespace(data="planning"))
    assert "Motion paused" in node.message

    now[0] += 0.1
    feedback(node, *names)
    node._tick()
    assert not gates[-1] and node.session.motion
    assert "Feedback recovered" in node.message
    assert not node.session.events  # no process restarts, no goal replay


@pytest.mark.parametrize("sensor", ["LiDAR", "Hitch angle", "Pose", "Steering", "IMU"])
def test_robot_persistent_gap_disengages_and_other_feedback_stops_immediately(manager, monkeypatch, sensor):
    import agilex_bringup.supervisor_feedback as node_module

    node, _ = manager
    command(node, "START")
    feedback(node, "Pose", "Steering", "Hitch angle")
    command(node, "ENGAGE")
    node.session.config = SupervisorConfig(mode="robot")
    now = [time.monotonic()]
    monkeypatch.setattr(node_module.time, "monotonic", lambda: now[0])
    node.session.motion_since = now[0] - 5.0
    names = node.required_feedback(node.session.config)
    feedback(node, *names)
    node.seen[sensor] = now[0] - 0.55
    node._tick()
    if sensor in ("LiDAR", "Hitch angle"):
        assert node.session.motion and not node.busy
        now[0] += node_module.FEEDBACK_RECOVERY_S + 0.01
        feedback(node, *(name for name in names if name != sensor))
        node._tick()
    node._worker.join()
    assert not node.session.motion
    assert "stale feedback (" + sensor + ")" in node.message


def test_saving_a_recording_never_blocks_disengage(manager, monkeypatch):
    import threading

    node, _ = manager
    command(node, "START")
    feedback(node, "Pose", "Steering", "Hitch angle")
    command(node, "ENGAGE")
    node.session.recorder = SimpleNamespace(poll=lambda: None)
    node.session.recording_path = node.root / "rosbags/run"
    flushed = threading.Event()
    monkeypatch.setattr(node.session, "stop_recording",
                        lambda: flushed.wait(5) and setattr(node.session, "recorder", None))
    assert command(node, "STOP_RECORDING").accepted
    assert command(node, "DISENGAGE").accepted and not node.session.motion
    flushed.set()
    node._saver.join()
    assert node.message == "Saved rosbags/run" and node.session.recorder is None


def robot_config(tmp_path):
    port = tmp_path / "imu"
    port.touch()
    import json
    from agilex_bringup.vehicle_profiles import load_profile
    profile = load_profile(ROOT / "config/vehicles/agilex_hunter_2.json")
    profile["sensors"][1]["connection"]["endpoint"] = str(port)
    path = tmp_path / "test_vehicle.json"
    path.write_text(json.dumps(profile))
    return SupervisorConfig(mode="robot", vehicle_profile=str(path), imu_port=str(port))


def test_can_is_brought_up_without_a_terminal_only_when_down(monkeypatch):
    calls, up = [], []

    def run(command, **kwargs):
        calls.append(command[:2])
        if command[1] == "-details":
            return SimpleNamespace(returncode=0, stdout="can0: <NOARP,UP,LOWER_UP>" if up else "can0: <NOARP>")
        if command[0] == "pkexec":
            up.append(True)
        return SimpleNamespace(returncode=0 if up else 1)
    monkeypatch.setattr(session_module.subprocess, "run", run)
    monkeypatch.setattr(session_module.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("DISPLAY", ":0")
    bring_up_can("can0")
    assert calls == [["ip", "-details"], ["sudo", "-n"], ["pkexec", "/usr/bin/ip"], ["ip", "-details"]]
    calls.clear()
    bring_up_can("can0")
    assert calls == [["ip", "-details"]]  # already up: no password
    with pytest.raises(RuntimeError, match="Invalid"):
        bring_up_can("-x")


def test_runtime_sensor_check_reports_configured_inputs_and_stops_its_session(tmp_path, monkeypatch):
    config = robot_config(tmp_path)
    check = RuntimeSensorCheck(tmp_path, config, lambda name: name == "IMU", timeout=0.)
    check.session = FakeSession(tmp_path)
    monkeypatch.setattr(session_module, "bring_up_can", lambda *_: None)
    summary = check.run()
    assert check.results == {"LiDAR": "failed", "IMU": "ok", "CAN": "failed"}
    assert "LiDAR" in summary and "CAN" in summary
    assert not check.session.processes


def test_sensor_recording_runs_only_the_sensors_and_record_bag(tmp_path, monkeypatch):
    session = FakeSession(tmp_path)
    commands = []
    monkeypatch.setattr(session_module, "bring_up_can", lambda interface: None)
    monkeypatch.setattr(session_module.subprocess, "Popen",
                        lambda args, **kwargs: commands.append(args) or SimpleNamespace(pid=1, poll=lambda: None))
    monkeypatch.setattr(session_module, "terminate", lambda process, *_: session.events.append(("stop", "recorder")))
    monkeypatch.setenv("BAG_ROOT", str(tmp_path / "bags"))
    with pytest.raises(RuntimeError, match="Robot"):
        session.record_sensors(SupervisorConfig())
    session.record_sensors(robot_config(tmp_path))
    assert set(session.processes) == {"tf", "can", "lidar", "imu", "hitch"}
    assert all(not event[2] for event in session.events if event[0] == "start")  # CAN receive-only
    assert commands[0][0] == str(tmp_path / "scripts/record_bag.sh")
    assert Path(commands[0][1]).parent == tmp_path / "bags" and Path(commands[0][1]).name.startswith("mapping_")
    assert not session.recording and not session.poll_recording()  # waiting for every sensor
    (session.log_dir / "record.log").write_text("Waiting for /rslidar_points...\nRecording to x. Ctrl+C ...\n")
    assert session.poll_recording() and session.recording and not session.poll_recording()
    session.stop()
    assert ("stop", "recorder") in session.events and not session.processes and not session.sensor_recording


def test_custom_recording_names_and_collisions(tmp_path, monkeypatch):
    monkeypatch.delenv("BAG_ROOT", raising=False)
    monkeypatch.setattr(session_module, "bring_up_can", lambda interface: None)
    commands = []
    monkeypatch.setattr(session_module.subprocess, "Popen",
                        lambda args, **kwargs: commands.append(args) or SimpleNamespace(pid=1, poll=lambda: None))
    monkeypatch.setattr(session_module, "terminate", lambda *args: None)
    session = FakeSession(tmp_path)
    session.record_sensors(robot_config(tmp_path), "  lab_drive_2  ")
    assert session.recording_path == tmp_path / "rosbags/lab_drive_2"
    assert commands[-1][1] == str(session.recording_path)
    session.recording_path.mkdir(parents=True)
    session.stop()
    with pytest.raises(RuntimeError, match="already exists"):
        session.record_sensors(robot_config(tmp_path), "lab_drive_2")
    assert not session.processes  # collision is caught before starting sensors
    for invalid in ("../escape", "/tmp/bag", "two words", ".", "a/b"):
        with pytest.raises(ValueError):
            session.record_sensors(robot_config(tmp_path), invalid)
        assert not session.processes
    session.start(SupervisorConfig())
    session.start_recording("controller_run")
    assert session.recording_path == tmp_path / "rosbags/controller_run"
    assert commands[-1][6] == str(session.recording_path)
    session.stop_recording()
    monkeypatch.setattr(session_module.time, "strftime", lambda *args: "fixed")
    (tmp_path / "rosbags/run_fixed_simulation_v5_planner").mkdir()
    session.start_recording()
    assert session.recording_path.name == "run_fixed_simulation_v5_planner_2"


class BlockingCheck:
    def __init__(self, root, config, *args, **kwargs):
        import threading
        self.results, self.log_dir = {"LiDAR": "waiting", "IMU": "ok", "CAN": "waiting"}, root / "log/check"
        self.stopped = threading.Event()

    def run(self):
        self.stopped.wait(5)
        return "Sensor check stopped."

    def stop(self):
        self.stopped.set()


def test_manager_checks_sensors_only_on_an_idle_robot_and_stop_cancels(manager, monkeypatch):
    import agilex_bringup.supervisor_commands as node_module

    node, _ = manager
    monkeypatch.setattr(node_module, "RuntimeSensorCheck", BlockingCheck)
    refused = command(node, "CHECK_SENSORS")
    assert not refused.accepted and "Robot" in refused.message
    command(node, "CONFIGURE", mode="robot", trailer=False, vehicle_profile=node.config.vehicle_profile)
    assert command(node, "CHECK_SENSORS").accepted and node.state() == node.Status.CHECKING
    S = node.Status
    assert node.sensor_states() == [S.SENSOR_WAITING, S.SENSOR_OK, S.SENSOR_WAITING]
    assert "Checking" in command(node, "START").message
    assert command(node, "STOP").accepted
    node._tasker.join()
    assert node.state() == S.IDLE and node.message == "Sensor check stopped."


def test_manager_records_sensors_until_stop_or_the_recorder_exits(manager, tmp_path, monkeypatch):
    node, _ = manager
    S = node.Status
    recorder = SimpleNamespace(pid=1, poll=lambda: None)
    monkeypatch.setattr(session_module, "bring_up_can", lambda interface: None)
    monkeypatch.setattr(session_module.subprocess, "Popen", lambda args, **kwargs: recorder)
    monkeypatch.setattr(session_module, "terminate", lambda process, *_: None)
    monkeypatch.delenv("BAG_ROOT", raising=False)
    command(node, "CONFIGURE", mode="robot", trailer=False, imu_port=robot_config(tmp_path).imu_port)
    assert command(node, "RECORD_SENSORS").accepted and node.state() == S.RECORDING
    assert not command(node, "ENGAGE").accepted
    feedback(node, "LiDAR", "IMU")
    assert node.sensor_states() == [S.SENSOR_OK, S.SENSOR_OK, S.SENSOR_WAITING]
    (node.session.log_dir / "record.log").write_text("Recording to bag\n")
    node._tick()
    assert node.session.recording and node.message.startswith("Recording to rosbags/mapping_")
    bag = node.session.recording_path
    bag.mkdir(parents=True)
    (bag / "metadata.yaml").touch()
    assert command(node, "STOP_RECORDING").accepted
    assert node.state() == S.IDLE and node.message.startswith(f"Saved rosbags/{bag.name}")

    command(node, "RECORD_SENSORS")
    (node.session.log_dir / "record.log").write_text(
        "No sample on /rslidar_points.\nFlushing recording; please wait...\n")
    recorder.poll = lambda: 1
    node._tick()
    node._worker.join()
    assert node.state() == S.IDLE and node.message == "Recording stopped: No sample on /rslidar_points."


def fake_map_script(root, lines):
    script = root / "scripts/map.sh"
    script.parent.mkdir(exist_ok=True)
    script.write_text("#!/usr/bin/env bash\n" + lines)
    script.chmod(0o755)


def recording(root, name, lidar=True):
    bag = root / "rosbags" / name
    bag.mkdir(parents=True)
    (bag / "metadata.yaml").write_text("type: sensor_msgs/msg/PointCloud2\n" if lidar else "type: sensor_msgs/msg/Imu\n")
    return bag


def test_maps_are_made_from_recordings_with_lidar(tmp_path, monkeypatch):
    import os

    monkeypatch.delenv("BAG_ROOT", raising=False)
    old, new = recording(tmp_path, "mapping_old"), recording(tmp_path, "mapping_new")
    recording(tmp_path, "run_1_simulation_planner", lidar=False)
    os.utime(old / "metadata.yaml", (1, 1))
    assert mapping_bags(tmp_path) == ["mapping_new", "mapping_old"]
    fake_map_script(tmp_path, 'echo "$@" > "$0.args"\necho "LiDAR registration: 3 scans"\n'
                              'mkdir -p "$(dirname "$0")/../maps/generated/$3"\n'
                              'touch "$(dirname "$0")/../maps/generated/$3/pointcloud_map.pcd"\n')
    maker = MapMaker(tmp_path, "mapping_new", trailer=True)
    assert maker.run().startswith("Map ready: generated/mapping_new") and maker.created
    assert (tmp_path / "scripts/map.sh.args").read_text().split() == ["create", str(new), "mapping_new", "--trailer"]
    fake_map_script(tmp_path, 'echo "Mapping failed: missing IMU or wheel topic"\nexit 1\n')
    maker = MapMaker(tmp_path, "mapping_old", trailer=False)
    assert maker.run() == "Mapping failed: missing IMU or wheel topic" and not maker.created


def test_manager_makes_a_map_and_selects_it(manager, tmp_path, monkeypatch):
    node, _ = manager
    monkeypatch.delenv("BAG_ROOT", raising=False)
    recording(tmp_path, "mapping_1")
    fake_map_script(tmp_path, 'sleep 0.3\nmkdir -p "$(dirname "$0")/../maps/generated/$3"\n'
                              'touch "$(dirname "$0")/../maps/generated/$3/pointcloud_map.pcd"\n')
    assert "No recording" in command(node, "MAKE_MAP", bag="mapping_2").message
    assert command(node, "MAKE_MAP", bag="mapping_1").accepted and node.state() == node.Status.MAPPING
    assert "Making a map" in command(node, "START").message
    node._tasker.join()
    assert node.state() == node.Status.IDLE and node.config.map_name == "generated/mapping_1"
    assert "generated/mapping_1" in node.maps and node.message.startswith("Map ready")
    assert "already exists" in command(node, "MAKE_MAP", bag="mapping_1").message
    assert command(node, "MAKE_MAP", bag="mapping_1", map="parking_north").accepted
    node._tasker.join()
    assert node.config.map_name == "generated/parking_north"
    assert "generated/parking_north" in node.maps
    assert "already exists" in command(node, "MAKE_MAP", bag="mapping_1", map="parking_north").message
    assert not command(node, "MAKE_MAP", bag="mapping_1", map="../escape").accepted


def test_manager_reports_goals_and_planner_progress(manager):
    node, _ = manager
    goal = SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=3.24, y=-1.0)))
    node._goal(goal)
    assert node.message == "Select a saved vehicle profile, then Start."  # nothing running: ignored
    command(node, "START")
    node._goal(goal)
    assert "saved. Engage to plan" in node.message
    node._planner_status(SimpleNamespace(data="idle: waiting for a goal"))
    assert node.message.startswith("Goal")  # no planner runs before Engage
    feedback(node, "Pose", "Steering", "Hitch angle")
    command(node, "ENGAGE")
    node._goal(goal)
    assert node.message == "Goal (3.2, -1.0) received: planning…"
    node._planner_status(SimpleNamespace(data="segment 1/2 published"))
    assert node.message == "Planner: segment 1/2 published"


def test_differential_controller_idle_does_not_overwrite_planning_failure(manager):
    node, _ = manager
    node.config = SessionConfig(vehicle_profile=str(ROOT / "config/vehicles/diff_drive_robot.json"),
                                mode="robot", operation="autonomy", map_name="lab")
    command(node, "START")
    feedback(node, *node.required_feedback(node.config))
    command(node, "ENGAGE")
    node._planner_status(SimpleNamespace(data="Planning stopped: Goal lacks footprint clearance"))
    node._controller_status(SimpleNamespace(data="Idle · segment 0/0"))
    assert node.message == ("Planner: Planning stopped: Goal lacks footprint clearance\n"
                            "Controller: Idle · segment 0/0")
    node._planner_status(SimpleNamespace(data="Path ready · 22 poses"))
    node._controller_status(SimpleNamespace(data="Track · segment 1/22"))
    assert node.message == "Planner: Path ready · 22 poses\nController: Track · segment 1/22"


def test_feedback_stop_keeps_goal_and_reengage_replans_once_planner_is_ready(manager):
    from geometry_msgs.msg import PoseStamped
    from std_srvs.srv import Trigger
    node, _ = manager
    published = []
    node.goal_pub = SimpleNamespace(publish=published.append)
    endpoints = []
    node.get_subscriptions_info_by_topic = lambda topic: endpoints
    command(node, 'START')
    goal = PoseStamped()
    goal.header.frame_id = 'map'
    goal.pose.position.x, goal.pose.position.y = 3., -2.
    goal.pose.orientation.w = 1.
    node._goal(goal)
    feedback(node, 'Pose', 'Steering', 'Hitch angle')
    command(node, 'ENGAGE')
    node._tick()
    assert not published  # process launched, subscription not discovered yet
    endpoints.append(SimpleNamespace(node_name='planner'))
    node._tick()
    assert len(published) == 1 and published[-1].pose == goal.pose
    node._tick()
    assert len(published) == 1
    node.seen.clear()
    node.session.motion_since -= 5.
    node._tick()
    node._worker.join()
    assert not node.session.motion and node._saved_goal.pose == goal.pose
    feedback(node, 'Pose', 'Steering', 'Hitch angle')
    command(node, 'ENGAGE')
    node._tick()
    assert len(published) == 2 and published[-1].pose == goal.pose
    assert published[-1].header.stamp != goal.header.stamp
    command(node, 'DISENGAGE')
    assert node._clear_goal(Trigger.Request(), Trigger.Response()).success
    node._goal(published[-1])  # delayed delivery of the manager's own replay
    assert node._saved_goal is None
    command(node, 'ENGAGE')
    node._tick()
    assert len(published) == 2 and node._saved_goal is None


def test_nodes_just_stopped_get_time_to_leave_the_graph(manager, monkeypatch):
    import agilex_bringup.supervisor_jobs as node_module

    node, _ = manager
    monkeypatch.setattr(node_module, "GRAPH_SETTLE_S", 1.0)
    graph = [["hunter_can"], []]
    node.get_node_names = lambda: graph.pop(0) if len(graph) > 1 else graph[0]
    assert command(node, "START").accepted and node.state() == node.Status.OBSERVING
    command(node, "STOP")
    node.get_node_names = lambda: ["hunter_can"]  # another session's driver
    command(node, "START")
    assert node.state() == node.Status.IDLE and node.message == "Stop the other session first: hunter_can"


@pytest.mark.parametrize("vehicle", ["agilex_hunter_2", "diff_drive_robot"])
@pytest.mark.parametrize("mode", ["robot", "simulation"])
def test_max_speed_changes_running_session_snapshot_and_replans_goal(manager, monkeypatch, vehicle, mode):
    from concurrent.futures import Future
    from geometry_msgs.msg import PoseStamped
    from rcl_interfaces.msg import SetParametersResult
    from rcl_interfaces.srv import SetParametersAtomically
    from agilex_bringup.vehicle_profiles import load_profile
    node, _ = manager
    path = ROOT / f"config/vehicles/{vehicle}.json"
    original = path.read_text()
    node.config = SessionConfig(vehicle_profile=str(path), mode=mode, operation="autonomy", map_name="lab")
    monkeypatch.setattr(node, "_wait_for_can_feedback", lambda: None)
    calls = []
    future = Future()
    future.set_result(SetParametersAtomically.Response(result=SetParametersResult(successful=True)))
    client = SimpleNamespace(service_is_ready=lambda: True, call_async=lambda request: calls.append(request) or future)
    node._sim_parameters = node._differential_parameters = client
    assert command(node, "SET_MAX_SPEED", max_speed_mps=.4).accepted
    assert command(node, "START").accepted
    feedback(node, *node.required_feedback(node.config))
    assert command(node, "ENGAGE").accepted
    goal = PoseStamped()
    goal.header.frame_id, goal.pose.orientation.w = "map", 1.
    goal.pose.position.x = 2.
    node._goal(goal)
    node._motion_feedback = (time.monotonic(), 0., 0.)
    monkeypatch.setattr(node, "stop_command", lambda: setattr(node, "_motion_feedback", (time.monotonic(), 0., 0.)))
    node.session.events.clear()
    assert command(node, "SET_MAX_SPEED", max_speed_mps=.25).accepted
    assert node.session.motion and node.config.max_speed_mps == node.session.config.max_speed_mps == .25
    snapshot = load_profile(node.session.profile_snapshot)
    assert snapshot["limits"]["forward_speed"] == snapshot["limits"]["reverse_speed"] == .25
    assert node._saved_goal == goal and node._goal_pending
    events = node.session.events
    assert events.index(("stop", "control")) < events.index(("start", "control", False))
    if mode == "simulation":
        values = {p.name: p.value.double_value for p in calls[-1].parameters}
        assert values["max_speed"] == .25
    elif vehicle == "agilex_hunter_2":
        can = next(spec for spec in node.session.runtime.nodes if spec.component == "can")
        assert can.parameters["max_speed_mps"] == .25
        assert ("start", "can", True) in events
    assert path.read_text() == original
    node.publish_status(force=True)
    assert node._last_status.max_speed_mps == .25
    assert (node.session.log_dir / "speed_limits.jsonl").is_file()


@pytest.mark.parametrize("speed", [0., -.1, float("nan"), float("inf")])
def test_max_speed_rejects_invalid_values_before_stopping_motion(manager, speed):
    node, _ = manager
    before = node.config
    result = command(node, "SET_MAX_SPEED", max_speed_mps=speed)
    assert not result.accepted and "finite and positive" in result.message
    assert node.config is before and not node.session.events


@pytest.mark.parametrize("vehicle", ["agilex_hunter_2", "diff_drive_robot"])
def test_live_speed_preserves_frozen_geometry_and_restores_original_reverse_limit(tmp_path, vehicle):
    import json
    from agilex_bringup.vehicle_profiles import load_profile, save_profile
    profile = load_profile(ROOT / f"config/vehicles/{vehicle}.json")
    path = save_profile(profile, tmp_path / "source.json")
    config = SessionConfig(vehicle_profile=path, mode="simulation", max_speed_mps=.2)
    session = FakeSession(tmp_path)
    session.start(config)
    profile["geometry"]["width"] += .1
    save_profile(profile, path)
    session.set_max_speed(.1)
    session.set_max_speed(.8)
    snapshot = load_profile(session.profile_snapshot)
    assert snapshot["geometry"]["width"] == pytest.approx(profile["geometry"]["width"] - .1)
    assert snapshot["limits"]["forward_speed"] == .8
    assert snapshot["limits"]["reverse_speed"] == min(profile["limits"]["reverse_speed"], .8)
    history = [json.loads(line) for line in (session.log_dir / "speed_limits.jsonl").read_text().splitlines()]
    assert [change["max_speed_mps"] for change in history] == [.1, .8]
    assert [change["previous_max_speed_mps"] for change in history] == [.2, .1]
    assert session.config.updated(vehicle_profile=str(ROOT / "config/vehicles/agilex_hunter_2.json")).max_speed_mps == .5


def test_rejected_live_sim_speed_leaves_motion_stopped_and_preserves_limit(manager, monkeypatch):
    from concurrent.futures import Future
    from rcl_interfaces.msg import SetParametersResult
    from rcl_interfaces.srv import SetParametersAtomically
    node, _ = manager
    command(node, "START")
    feedback(node, *node.required_feedback(node.config))
    command(node, "ENGAGE")
    previous = node.config.max_speed_mps
    node._motion_feedback = (time.monotonic(), 0., 0.)
    monkeypatch.setattr(node, "stop_command", lambda: setattr(node, "_motion_feedback", (time.monotonic(), 0., 0.)))
    future = Future()
    future.set_result(SetParametersAtomically.Response(result=SetParametersResult(successful=False, reason="rejected")))
    node._sim_parameters = SimpleNamespace(service_is_ready=lambda: True, call_async=lambda _: future)
    command(node, "SET_MAX_SPEED", max_speed_mps=.2)
    assert not node.session.motion and node.config.max_speed_mps == previous
    assert "rejected" in node.message


def test_live_speed_waits_for_new_stationary_feedback_after_stop(manager, monkeypatch):
    node, _ = manager
    clock = [1.]
    stops, sleeps = [], []
    node._motion_feedback = (.9, 0., 0.)
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(node, "stop_command", lambda: stops.append(clock[0]))

    def sleep(dt):
        clock[0] += dt
        sleeps.append(dt)
        node._motion_feedback = (clock[0], .1 if len(sleeps) == 1 else 0., 0.)

    monkeypatch.setattr(time, "sleep", sleep)
    node._wait_for_standstill()
    assert len(sleeps) == 2 and len(stops) == 3


def test_sim_delay_is_passed_at_start_and_updated_live_only_after_ack(manager):
    from concurrent.futures import Future
    from rcl_interfaces.msg import SetParametersResult
    from rcl_interfaces.srv import SetParametersAtomically

    node, _ = manager
    assert command(node, 'SET_SIM_STEERING_DELAY', steer_delay_s=0.2).accepted
    assert 'steer_delay_s:=0.2' in node.config.arguments('sim')
    assert command(node, 'START').accepted
    calls = []
    future = Future()
    node._sim_parameters = SimpleNamespace(service_is_ready=lambda: True,
        call_async=lambda request: calls.append(request) or future)
    assert command(node, 'SET_SIM_STEERING_DELAY', steer_delay_s=0.35).accepted
    assert node.config.steer_delay_s == 0.2
    parameter = calls[0].parameters[0]
    assert parameter.name == 'steer_delay_s' and parameter.value.double_value == 0.35
    future.set_result(SetParametersAtomically.Response(result=SetParametersResult(successful=True)))
    assert node.config.steer_delay_s == node.session.config.steer_delay_s == 0.35
    assert not command(node, 'SET_SIM_STEERING_DELAY', steer_delay_s=-0.1).accepted

    # Rejection must keep the last acknowledged value in the app and next run.
    rejected = Future()
    node._sim_parameters.call_async = lambda request: rejected
    assert command(node, 'SET_SIM_STEERING_DELAY', steer_delay_s=0.4).accepted
    rejected.set_result(SetParametersAtomically.Response(result=SetParametersResult(successful=False,
                                                                                   reason='rejected')))
    assert node.config.steer_delay_s == 0.35
    assert 'rejected' in node.message


def test_robot_does_not_accept_or_launch_sim_delay(manager):
    node, _ = manager
    assert command(node, 'CONFIGURE', mode='robot').accepted
    assert not command(node, 'SET_SIM_STEERING_DELAY', steer_delay_s=0.3).accepted
    assert not any(arg.startswith('steer_delay_s:=') for arg in node.config.arguments('can'))


def test_slam_mapping_uses_manual_permission_and_rejects_autonomous_engage(manager):
    node, stops = manager
    node.config = SessionConfig(vehicle_profile=str(ROOT / 'config/vehicles/diff_drive_robot.json'),
                                mode='robot', operation='mapping', map_name='missing')
    assert command(node, 'START').accepted
    assert 'slam' in node.session.processes
    manual, auto = [], []
    node.manual_inhibit_pub = SimpleNamespace(publish=lambda msg: manual.append(msg.data))
    node.inhibit_pub = SimpleNamespace(publish=lambda msg: auto.append(msg.data))
    feedback(node, 'Base', 'Gamepad', 'LiDAR', 'Pose')
    node._tick()
    assert manual[-1] is False and auto[-1] is True
    assert not command(node, 'ENGAGE').accepted
    assert not {'control', 'planning'} & node.session.processes.keys()
    node.seen['Pose'] = -float('inf')
    node._tick()
    assert manual[-1] is True
    assert command(node, 'STOP').accepted
