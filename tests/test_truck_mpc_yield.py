"""Safety decisions constrain truck MPC without consuming the stopped route."""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "src/control/truck_mpc/truck_mpc"
# Explicitly exercise this source package in offline checks; ROS installation
# and DDS transport remain covered by tests/control/truck_mpc/test_node.py.
if "truck_mpc" not in sys.modules:
    spec = importlib.util.spec_from_file_location("truck_mpc", SOURCE / "__init__.py",
                                               submodule_search_locations=[str(SOURCE)])
    package = importlib.util.module_from_spec(spec)
    sys.modules["truck_mpc"] = package
    spec.loader.exec_module(package)

from truck_mpc import MPCConfig
from truck_mpc.follower import PathFollower
from truck_mpc.pedestrian_decision import PedestrianDecisionInput


def config():
    return MPCConfig(wheelbase=.65, dt=.05, horizon=20, min_speed=-.5, max_speed=.5,
                     min_acceleration=-.5, max_acceleration=.5, max_steering_rate=1.18)


def payload(**changes):
    value = dict(schema="agilex.pedestrian_decision.v1", state="CRUISE",
                 speed_limit_mps=.5, stop_requested=False)
    value.update(changes)
    return json.dumps(value)


@pytest.mark.parametrize('state', ['BRAKING', 'HOLD', 'REPLANNING', 'BLOCKED', 'STOPPING', 'STOPPED', 'DISABLED'])
def test_hold_state_cannot_be_overridden_by_a_nonzero_limit_or_false_stop_flag(state):
    source = PedestrianDecisionInput()
    source.receive(payload(state=state, speed_limit_mps=.5, stop_requested=False))
    assert source.current().stop_requested and source.current().speed_limit_mps == 0.


@pytest.mark.parametrize('timeout', [.31, float('inf'), 0., True])
def test_watchdog_cannot_exceed_the_command_freshness_budget(timeout):
    with pytest.raises(ValueError):
        PedestrianDecisionInput(timeout=timeout)


def test_missing_invalid_and_stale_decision_revoke_permission_immediately():
    now = [12.]
    source = PedestrianDecisionInput(clock=lambda: now[0])
    assert source.current().stop_requested
    source.receive(payload(speed_limit_mps=.12))
    assert source.current().speed_limit_mps == .12
    now[0] += .31
    assert source.current().stop_requested
    source.receive(payload())
    assert not source.current().stop_requested
    source.receive("not json")
    assert source.current().stop_requested


@pytest.mark.parametrize("changes", [dict(schema="other"), dict(state="UNKNOWN"),
    dict(speed_limit_mps=True), dict(speed_limit_mps=-.1), dict(speed_limit_mps=".1"),
    dict(speed_limit_mps=float("nan")), dict(speed_limit_mps=float("inf")),
    dict(stop_requested="false"), dict(state=[]), dict(speed_limit_mps=None)])
def test_malformed_decision_fails_closed(changes):
    source = PedestrianDecisionInput()
    source.receive(payload())
    source.receive(payload(**changes))
    assert source.current().stop_requested and source.current().speed_limit_mps == 0


@pytest.mark.parametrize("direction", [1, -1])
def test_cap_enters_time_reference_optimizer_and_compensated_command(direction, monkeypatch):
    follower = PathFollower(config())
    follower.set_path([[0, 0, 0, direction*.3], [direction*3, 0, 0, direction*.3]])
    original = follower.controller.step
    observed = []

    def solve(state, reference, previous):
        observed.append((follower.controller.config, reference.copy(), previous))
        return original(state, reference, previous)

    monkeypatch.setattr(follower.controller, "step", solve)
    speed, _ = follower.step([0, 0, 0, direction*.1], .02, direction*.1, speed_limit_mps=.12)
    assert 0 < speed*direction <= .12
    active, reference, previous = observed[0]
    assert active.min_speed == -.12 and active.max_speed == .12
    assert np.max(np.abs(reference[:, 3])) <= .12
    assert reference[-1, 0]*direction < .3  # geometry is retimed at reduced speed
    assert previous == pytest.approx([.02, direction*.1])
    assert follower.controller.config is follower.config
    # A cap below current measured speed permits physically bounded deceleration,
    # while the command cannot exceed the new safety cap.
    speed, _ = follower.step([direction*.01, 0, 0, direction*.25], .02, speed_limit_mps=.08)
    assert 0 <= speed*direction <= .08
    active, reference, _ = observed[-1]
    assert active.min_speed <= direction*.25 <= active.max_speed
    assert np.max(np.abs(np.diff(reference[:, 3]))) <= .5*.05 + 1e-9


def test_stop_freezes_progress_cusp_and_presteer_then_original_path_resumes():
    follower = PathFollower(config())
    points = np.array([[0, 0, 0, .3], [1, 0, 0, 0], [0, 0, 0, -.3]])
    follower.set_path(points)
    follower.step([.4, 0, 0, .1], .1)
    before = follower.station, follower.index, follower._presteer
    for stop, cap in ((True, .5), (False, 0.)):
        assert follower.step([1, 0, 0, 0], .17, stop_requested=stop, speed_limit_mps=cap) == (0., .17)
        assert (follower.station, follower.index, follower._presteer) == before
        assert not follower.finished and follower.prediction is None
        assert follower.controller._plan is None
    np.testing.assert_array_equal(follower.path, points)
    follower.set_path(points.copy())  # identical periodic publication cannot reset
    assert (follower.station, follower.index, follower._presteer) == before
    assert follower.step([1, 0, 0, 0], .17)[0] == 0
    assert follower.index == 1
    assert follower.step([1, 0, 0, 0], .17)[0] < 0


@pytest.fixture
def node_type(monkeypatch):
    rclpy = ModuleType("rclpy")
    node = ModuleType("rclpy.node")
    node.Node = object
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.node", node)
    spec = importlib.util.spec_from_file_location("truck_mpc._yield_node_test", SOURCE / "node.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TruckMpcNode


def test_adapter_final_publish_clamps_subclass_commands_and_stops_with_measured_angle(node_type):
    node = node_type.__new__(node_type)
    node.follower = PathFollower(config())
    node.pedestrian_safety_enabled = True
    node._pedestrian_decision = PedestrianDecisionInput()
    node.max_speed_mps, node.max_steer_rad = .5, .4
    node.steering = SimpleNamespace(steering_tire_angle=.17)
    node._control_type = lambda: SimpleNamespace(lateral=SimpleNamespace(), longitudinal=SimpleNamespace())
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: 123))
    published = []
    node._control_pub = SimpleNamespace(publish=published.append)
    node._on_pedestrian_decision(SimpleNamespace(data=payload(speed_limit_mps=.1)))
    node._publish((-.9, -.9))
    assert published[-1].longitudinal.velocity == -.1
    assert node.follower.previous_speed == -.1
    node._on_pedestrian_decision(SimpleNamespace(data=payload(stop_requested=True)))
    node._publish((.4, -.3))
    assert published[-1].longitudinal.velocity == 0
    assert published[-1].lateral.steering_tire_angle == .17
    node._on_pedestrian_decision(SimpleNamespace(data="{}"))
    node._publish((.4, -.3))
    assert published[-1].longitudinal.velocity == 0
    node.pedestrian_safety_enabled = False
    node._publish((.4, -.3))
    assert published[-1].longitudinal.velocity == .4


def test_adapter_compute_passes_stale_stop_without_resetting_route(node_type):
    node = node_type.__new__(node_type)
    node._now_s = lambda: 1.0
    node.pedestrian_safety_enabled = True
    node._pedestrian_decision = PedestrianDecisionInput()
    node._localization_jumped = False
    node.current_pose = lambda: (.2, 0., 0.)
    node.odometry = SimpleNamespace(twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=.1))))
    node.steering = SimpleNamespace(steering_tire_angle=.12)
    node._measured_acceleration = -.1
    node.follower = PathFollower(config())
    node.follower.set_path([[0, 0, 0, .3], [3, 0, 0, .3]])
    node.follower.station = .2
    assert node.compute() == (0., .12)
    assert node.follower.station == .2 and node.follower.index == 0


@pytest.mark.parametrize("direction", [1, -1])
def test_supervisor_loss_during_compute_forces_final_applied_command_to_zero(node_type, direction):
    node = node_type.__new__(node_type)
    node.follower = PathFollower(config())
    node.follower.previous_speed = direction*.4
    clock = [10.]
    node.pedestrian_safety_enabled = True
    node._pedestrian_decision = PedestrianDecisionInput(clock=lambda: clock[0])
    node._pedestrian_decision.receive(payload())
    assert not node._pedestrian_decision.current().stop_requested
    node.max_speed_mps, node.max_steer_rad = .5, .4
    node.steering = SimpleNamespace(steering_tire_angle=.17)
    node._control_type = lambda: SimpleNamespace(lateral=SimpleNamespace(), longitudinal=SimpleNamespace())
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: 123))
    published = []
    node._control_pub = SimpleNamespace(publish=published.append)
    clock[0] += .31  # heartbeat expires after compute, before command publication
    node._publish((direction*.4, -.3))
    assert node.follower.previous_speed == 0.
    assert published[-1].longitudinal.velocity == 0.
    assert published[-1].lateral.steering_tire_angle == .17
