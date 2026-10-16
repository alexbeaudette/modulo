"""Shared GUI configuration and observation/motion lifecycle without hardware."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/bringup/agilex_bringup"))
from agilex_bringup.session import Session, SessionConfig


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
