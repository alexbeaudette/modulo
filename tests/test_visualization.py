"""Vehicle display follows incoming odometry without an independent display clock."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip('rclpy')
from agilex_bringup.viz_node import VizNode
from nav_msgs.msg import Odometry


def test_vehicle_markers_follow_each_odometry_sample_with_its_timestamp():
    rclpy.init()
    node = VizNode()
    published = []
    node._marker_pub = SimpleNamespace(publish=published.append)
    try:
        sample = Odometry()
        sample.header.frame_id = 'map'
        sample.header.stamp.sec = 123
        sample.header.stamp.nanosec = 40_000_000
        sample.pose.pose.orientation.w = 1.
        node._on_odometry(sample)
        sample = deepcopy(sample)
        sample.pose.pose.position.x = 1.
        sample.header.stamp.nanosec = 60_000_000
        node._on_odometry(sample)
        assert len(published) == 2
        assert published[0].markers[0].header.stamp.nanosec == 40_000_000
        assert all(m.header.stamp == sample.header.stamp for m in published[1].markers)
        assert published[1].markers[0].pose.position.x - published[0].markers[0].pose.position.x == pytest.approx(1.)
        assert not list(node.timers)
    finally:
        node.destroy_node()
        rclpy.shutdown()
