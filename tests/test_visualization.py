"""Vehicle model joints, goal preview and trailer warning follow each odometry sample."""
import math
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip('rclpy')
from agilex_bringup.viz_node import VizNode, ackermann_angles, wheel_speeds
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker


@pytest.fixture
def viz():
    rclpy.init()
    node = VizNode()
    sent = {'joints': [], 'markers': [], 'tf': []}
    node._joint_pub = SimpleNamespace(publish=sent['joints'].append)
    node._marker_pub = SimpleNamespace(publish=sent['markers'].append)
    node._tf = SimpleNamespace(sendTransform=sent['tf'].append)
    try:
        yield node, sent
    finally:
        node.destroy_node()
        rclpy.shutdown()


def odometry(sec, nanosec, speed=0.0):
    msg = Odometry()
    msg.header.frame_id = 'map'
    msg.header.stamp.sec, msg.header.stamp.nanosec = sec, nanosec
    msg.pose.pose.orientation.w = 1.0
    msg.twist.twist.linear.x = speed
    return msg


def joints(message):
    return dict(zip(message.name, message.position))


def test_ackermann_wheels_point_at_one_turn_centre():
    left, right = ackermann_angles(math.radians(20), 0.65, 0.585)
    assert left > math.radians(20) > right > 0
    radius = 0.65 / math.tan(math.radians(20))
    assert 0.65 / math.tan(left) == pytest.approx(radius - 0.585 / 2)
    assert 0.65 / math.tan(right) == pytest.approx(radius + 0.585 / 2)
    assert ackermann_angles(-math.radians(20), 0.65, 0.585) == pytest.approx((-right, -left))
    assert wheel_speeds(0.5, 0.0, 0.65, 0.585) == pytest.approx((0.5,) * 4)


def test_wheels_roll_by_the_odometry_stamps_without_a_display_clock(viz):
    node, sent = viz
    node._on_odometry(odometry(10, 0, speed=0.5))
    node._on_odometry(odometry(10, 200_000_000, speed=0.5))
    assert [m.header.stamp.nanosec for m in sent['joints']] == [0, 200_000_000]
    assert joints(sent['joints'][-1])['rear_left_wheel_spin'] == pytest.approx(0.5 * 0.2 / 0.164)
    assert not list(node.timers)


def test_stale_hitch_angle_straightens_the_trailer_and_marks_it_red(viz):
    node, sent = viz
    node._on_odometry(odometry(1, 0))
    assert joints(sent['joints'][-1])['hitch'] == 0.0
    assert sent['markers'][-1].markers[0].action == Marker.ADD
    node._on_trailer(SimpleNamespace(hitch_angle=0.3))
    node._on_odometry(odometry(1, 50_000_000))
    assert joints(sent['joints'][-1])['hitch'] == pytest.approx(0.3)
    assert sent['markers'][-1].markers[0].action == Marker.DELETE


def test_trailer_goal_preview_puts_the_truck_ahead_of_the_trailer_axle(viz):
    node, sent = viz
    goal = PoseStamped()
    goal.header.frame_id = 'map'
    goal.pose.position.x = 1.0
    goal.pose.orientation.z, goal.pose.orientation.w = math.sin(math.pi / 4), math.cos(math.pi / 4)
    node._on_odometry(odometry(2, 0))
    assert not sent['tf']  # no preview before a goal
    node._on_goal(goal)
    node._on_odometry(odometry(2, 50_000_000))
    transform = sent['tf'][-1]
    assert (transform.header.frame_id, transform.child_frame_id) == ('map', 'goal/base_link')
    assert transform.header.stamp.nanosec == 50_000_000
    # Facing +y: the truck rear axle is trailer wheelbase + hitch offset ahead.
    assert transform.transform.translation.x == pytest.approx(1.0)
    assert transform.transform.translation.y == pytest.approx(2.75 + 0.28)
