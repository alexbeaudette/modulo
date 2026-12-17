"""Stopping at the end of the reference instead of creeping around it."""

from types import SimpleNamespace

import numpy as np
import pytest

from truck_trailer_mpc.node import TruckTrailerMpcNode
from truck_trailer_mpc.path_conversion import (
    TrajectoryPoint2D,
    build_path_reference,
    remaining_distance_to_path_end,
)

pytest.importorskip("truck_trailer_mpc.core")


def line(length=2.0, step=0.05, direction=1.0, y=0.0):
    count = int(round(length / step)) + 1
    return build_path_reference([
        TrajectoryPoint2D(direction * k * step, y, 0.0, 0.0 if k == count - 1 else 0.2 * direction)
        for k in range(count)
    ])


def test_remaining_distance_is_along_the_path_and_signed():
    path = line()
    last = path.length - 1
    assert remaining_distance_to_path_end(path, 1.9, 0.3, last - 2) == pytest.approx(0.1)
    assert remaining_distance_to_path_end(path, 2.05, -0.2, last) == pytest.approx(-0.05)
    assert remaining_distance_to_path_end(path, 0.5, 0.0, 10) is None          # not near the end yet
    reverse = line(direction=-1.0)
    assert remaining_distance_to_path_end(reverse, -1.8, 0.0, reverse.length - 5) == pytest.approx(0.2)


def test_loop_back_path_start_is_not_its_end():
    # Forward U-turn: starts at (0, 0) heading +x and ends at (0, 2) heading -x,
    # so the start already lies "past" the end along the end direction.
    angles = np.linspace(-np.pi / 2, np.pi / 2, 60)
    points = [TrajectoryPoint2D(np.cos(a), 1.0 + np.sin(a), a + np.pi / 2, 0.2) for a in angles]
    points = [TrajectoryPoint2D(-1.0 + 0.05 * k, 0.0, 0.0, 0.2) for k in range(20)] + points
    points += [TrajectoryPoint2D(-0.05 * k, 2.0, np.pi, 0.2) for k in range(1, 21)]
    points[-1] = TrajectoryPoint2D(points[-1].x, points[-1].y, points[-1].yaw, 0.0)
    path = build_path_reference(points)
    assert remaining_distance_to_path_end(path, -1.0, 0.0, 0) is None


class StubNode:
    """The node's per-reference state plus a parameter table."""

    def __init__(self, **parameters):
        self.parameters = {"stop_at_path_end": True, "path_end_stop_distance_m": 0.03, **parameters}
        self.logged = []
        self._node = SimpleNamespace(
            get_parameter=lambda name: SimpleNamespace(value=self.parameters[name]),
            get_logger=lambda: SimpleNamespace(info=self.logged.append),
        )
        self._reference_key = None
        self._holding_path_end = False
        self._search_start_idx = 0

    _track_reference_identity = TruckTrailerMpcNode._track_reference_identity
    _at_path_end = TruckTrailerMpcNode._at_path_end
    _approach_limit = TruckTrailerMpcNode._approach_limit


@pytest.mark.parametrize("direction", [-1., 1.])
def test_approach_limit_tapers_without_an_infeasible_command_step(direction):
    node = StubNode()
    config = SimpleNamespace(V1_min_mps=-.30, V1_max_mps=.30, max_V1_rate_mps2=.20, Ts=.05)
    node._controller = SimpleNamespace(config=config)
    path = line(direction=direction)
    assert node._approach_limit(path, [0., 0.], 0, 0.) == pytest.approx(.30)
    near = [direction * 1.92, 0.]
    assert node._approach_limit(path, near, path.length-3, direction*.30) == pytest.approx(.29)
    assert .04 < node._approach_limit(path, near, path.length-3, direction*.10) < .12


def test_hold_latches_at_the_end_until_the_reference_changes():
    node = StubNode()
    path = line()
    last = path.length - 1
    node._track_reference_identity(path)
    assert not node._at_path_end(path, np.array([1.5, 0.3, 0.0, 0.0]), last - 10)
    assert node._at_path_end(path, np.array([1.98, 0.3, 0.0, 0.0]), last)     # level with the end, beside it
    # Latched: rolling back a little does not release it.
    assert node._at_path_end(path, np.array([1.9, 0.3, 0.0, 0.0]), last - 2)
    node._search_start_idx = last
    node._track_reference_identity(path)                                        # same reference again
    assert node._holding_path_end and node._search_start_idx == last
    node._track_reference_identity(line(length=3.0))                            # a new segment
    assert not node._holding_path_end and node._search_start_idx == 0


def test_hold_can_be_switched_off():
    node = StubNode(stop_at_path_end=False)
    path = line()
    assert not node._at_path_end(path, np.array([2.0, 0.0, 0.0, 0.0]), path.length - 1)
