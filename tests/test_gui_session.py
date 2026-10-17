"""Shared GUI configuration and observation/motion lifecycle without hardware."""
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/bringup/agilex_bringup"))
import agilex_bringup.session as session_module
from agilex_bringup.session import Session, SessionConfig, controller_options, planner_options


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
    config = SessionConfig(trailer=trailer, planner=planner)
    assert config.controller == controller
    assert f"controller:={controller}" in config.arguments("control")
    with pytest.raises(ValueError, match="trailer"):
        SessionConfig(trailer=False)
    with pytest.raises(ValueError, match="simulation-only"):
        SessionConfig(mode="robot", planner="straight_line_planner")


def test_simulation_observes_before_running_and_stops_controller_first(tmp_path):
    session = FakeSession(tmp_path)
    session.start(SessionConfig())
    assert set(session.processes) == {"tf", "sim", "visualization"}
    assert not session.motion
    session.run()
    assert set(session.processes) == {"tf", "sim", "visualization", "planning", "control"}
    with pytest.raises(RuntimeError, match="Stop"):
        session.start(SessionConfig(trailer=False, planner="planner"))
    session.events.clear()
    session.stop_motion()
    assert session.events[:2] == [("stop", "control"), ("stop", "planning")]
    assert not session.motion
    session.stop()
    assert not session.processes


def test_robot_observation_is_receive_only_and_stop_restores_passive_can(tmp_path):
    session = FakeSession(tmp_path)
    # Avoid hardware checks; exercise the mode transition itself.
    session.config = SessionConfig(mode="robot")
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


def test_launch_failure_cleans_up_all_started_components(tmp_path, monkeypatch):
    session = FakeSession(tmp_path)
    launch = session._launch
    def fail(component, active_can=False):
        if component == "visualization":
            raise RuntimeError("injected launch failure")
        launch(component, active_can)
    monkeypatch.setattr(session, "_launch", fail)
    with pytest.raises(RuntimeError, match="injected"):
        session.start(SessionConfig())
    assert not session.processes


def test_choices_follow_the_mode_and_trailer():
    assert planner_options("robot", True) == ["v5_planner", "planner"]
    assert planner_options("simulation", False) == ["truck_hybrid_astar", "planner", "straight_line_planner"]
    assert controller_options(True) == ["truck_trailer_mpc"]
    assert controller_options(False) == ["truck_mpc"]


def test_updated_configuration_swaps_in_choices_that_fit():
    config = SessionConfig()
    truck = config.updated(trailer=False)
    assert (truck.planner, truck.controller) == ("truck_hybrid_astar", "truck_mpc")
    smoke = truck.updated(planner="straight_line_planner")
    assert smoke.planner == "straight_line_planner"
    assert smoke.updated(mode="robot").planner == "truck_hybrid_astar"
    assert config.updated(map_name="", planner="") == config  # blank fields keep their value
    with pytest.raises(ValueError, match="trailer"):
        SessionConfig(trailer=False, planner="planner", controller="truck_trailer_mpc")


def test_recording_is_saved_under_bag_root_and_flushed_before_components_stop(tmp_path, monkeypatch):
    session = FakeSession(tmp_path)
    commands = []
    monkeypatch.setattr(session_module.subprocess, "Popen",
                        lambda args, **kwargs: commands.append(args) or SimpleNamespace(pid=1, poll=lambda: None))
    monkeypatch.setattr(session_module, "terminate", lambda process, *_: session.events.append(("stop", "recorder")))
    monkeypatch.setenv("BAG_ROOT", str(tmp_path / "bags"))
    with pytest.raises(RuntimeError, match="Start a session"):
        session.start_recording()
    session.start(SessionConfig())
    session.start_recording()
    assert commands[0][:6] == ["ros2", "bag", "record", "-s", "mcap", "-o"]
    assert Path(commands[0][6]).parent == tmp_path / "bags"
    assert "/control/predicted_path" in commands[0] and "/rslidar_points" not in commands[0]
    session.events.clear()
    session.stop()
    assert session.events[0] == ("stop", "recorder") and session.recorder is None


@pytest.fixture
def manager(tmp_path):
    rclpy = pytest.importorskip("rclpy")
    from agilex_bringup.session_node import SessionManager

    (tmp_path / "maps/lab").mkdir(parents=True)
    (tmp_path / "maps/lab/pointcloud_map.pcd").touch()
    rclpy.init()
    node = SessionManager(tmp_path, FakeSession(tmp_path))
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

    request = SessionCommand.Request(command=getattr(SessionCommand.Request, name), **fields)
    response = node._on_command(request, SessionCommand.Response())
    if node._worker is not None:
        node._worker.join()
    return response


def feedback(node, *names):
    for name in names:
        node.seen[name] = time.monotonic()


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
    assert status.controllers == ["truck_mpc"] and status.feedback == ["Pose", "Steering"]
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
