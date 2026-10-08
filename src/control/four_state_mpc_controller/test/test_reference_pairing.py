"""Tests for atomic commit of the truck/trailer reference pair.

The two references arrive as separate messages, so the node must never mix a new
truck reference with a stale trailer reference: that combination fails the
pairing checks and would emit a safe-stop command mid-drive.
"""

from types import SimpleNamespace

from four_state_mpc_controller.node import (
    CachedMessage,
    FourStateMpcControllerNode,
)


def stamp(sec, nanosec=0):
    return SimpleNamespace(sec=sec, nanosec=nanosec)


def truck_msg(stamp_value, points, frame_id="map"):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=stamp_value, frame_id=frame_id),
        points=[SimpleNamespace() for _ in range(points)],
    )


def trailer_msg(stamp_value, poses, frame_id="map"):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=stamp_value, frame_id=frame_id),
        poses=[SimpleNamespace() for _ in range(poses)],
    )


class StubNode:
    """Minimal stand-in exposing only what the pairing code touches."""

    def __init__(self):
        self._latest_trajectory = CachedMessage()
        self._latest_trailer_path = CachedMessage()
        self._pending_trajectory = None
        self._pending_trailer_path = None
        self._last_pair_reject_log_s = None
        self._now = 0.0
        self.warnings = []
        self._node = SimpleNamespace(
            get_logger=lambda: SimpleNamespace(warning=self.warnings.append)
        )

    def _now_s(self):
        return self._now

    # Exercise the real implementations against the stub state.
    def on_truck(self, msg):
        FourStateMpcControllerNode._on_reference_trajectory(self, msg)

    def on_trailer(self, msg):
        FourStateMpcControllerNode._on_reference_trailer_path(self, msg)

    _try_commit_reference_pair = FourStateMpcControllerNode._try_commit_reference_pair
    _log_pair_reject = FourStateMpcControllerNode._log_pair_reject


def test_pair_commits_only_once_both_halves_are_present():
    node = StubNode()

    node.on_truck(truck_msg(stamp(10), 5))
    assert not node._latest_trajectory.received()
    assert not node._latest_trailer_path.received()

    node.on_trailer(trailer_msg(stamp(10), 5))
    assert node._latest_trajectory.received()
    assert node._latest_trailer_path.received()


def test_new_truck_reference_alone_does_not_replace_committed_pair():
    node = StubNode()
    node.on_truck(truck_msg(stamp(10), 5))
    node.on_trailer(trailer_msg(stamp(10), 5))
    committed_truck = node._latest_trajectory.message

    # A new plan's truck half arrives first; its trailer half is still in flight.
    node.on_truck(truck_msg(stamp(11), 8))

    assert node._latest_trajectory.message is committed_truck
    assert node._latest_trajectory.message.header.stamp.sec == 10
    assert len(node._latest_trailer_path.message.poses) == 5


def test_pair_commits_when_the_matching_partner_arrives():
    node = StubNode()
    node.on_truck(truck_msg(stamp(10), 5))
    node.on_trailer(trailer_msg(stamp(10), 5))

    node.on_truck(truck_msg(stamp(11), 8))
    node.on_trailer(trailer_msg(stamp(11), 8))

    assert node._latest_trajectory.message.header.stamp.sec == 11
    assert len(node._latest_trajectory.message.points) == 8
    assert len(node._latest_trailer_path.message.poses) == 8


def test_committed_pair_always_agrees_on_stamp_frame_and_length():
    node = StubNode()
    node.on_truck(truck_msg(stamp(10), 5))
    node.on_trailer(trailer_msg(stamp(10), 5))

    # None of these may ever be adopted.
    node.on_trailer(trailer_msg(stamp(10), 4))  # length mismatch
    node.on_trailer(trailer_msg(stamp(12), 5))  # stamp mismatch
    node.on_trailer(trailer_msg(stamp(10), 5, frame_id="odom"))  # frame mismatch

    truck = node._latest_trajectory.message
    trailer = node._latest_trailer_path.message
    assert truck.header.stamp == trailer.header.stamp
    assert truck.header.frame_id == trailer.header.frame_id
    assert len(truck.points) == len(trailer.poses)


def test_mismatch_warning_is_throttled():
    node = StubNode()
    for _ in range(5):
        node.on_truck(truck_msg(stamp(10), 5))
        node.on_trailer(trailer_msg(stamp(11), 5))
    assert len(node.warnings) == 1

    node._now += 2.5
    node.on_trailer(trailer_msg(stamp(11), 5))
    assert len(node.warnings) == 2


def test_stale_committed_pair_is_kept_when_only_mismatches_arrive():
    node = StubNode()
    node.on_truck(truck_msg(stamp(10), 5))
    node.on_trailer(trailer_msg(stamp(10), 5))

    for sec in range(11, 20):
        node.on_truck(truck_msg(stamp(sec), 5))
        node.on_trailer(trailer_msg(stamp(sec + 100), 5))

    # Never left without a usable reference, so the timer keeps controlling.
    assert node._latest_trajectory.received()
    assert node._latest_trajectory.message.header.stamp.sec == 10
