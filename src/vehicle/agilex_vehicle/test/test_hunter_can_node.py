"""Node-level test with a fake CAN bus: no hardware, no vcan."""

import struct
import time

import pytest

rclpy = pytest.importorskip("rclpy")

from agilex_vehicle import hunter_protocol as hp  # noqa: E402
from agilex_vehicle.hunter_can_node import HunterCanNode  # noqa: E402


class FakeBus:
    def __init__(self, interface):
        self.interface = interface
        self.sent = []

    def send(self, can_id, data):
        self.sent.append((can_id, bytes(data)))

    def recv(self):
        time.sleep(0.01)
        return None

    def close(self):
        pass


@pytest.fixture
def node(request):
    options = getattr(request, "param", False)
    parameters = options if isinstance(options, dict) else {"receive_only": options}
    args = ["--ros-args"]
    for name, value in parameters.items():
        args.extend(["-p", f"{name}:={str(value).lower()}"])
    rclpy.init(args=args)
    buses = []

    def factory(interface):
        bus = FakeBus(interface)
        buses.append(bus)
        return bus

    n = HunterCanNode(bus_factory=factory)
    n.bus = buses[0]
    yield n
    n.shutdown()
    n.destroy_node()
    rclpy.shutdown()


def spin_for(node, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.01)


def motion_frames(bus):
    return [struct.unpack(">hhhh", data) for can_id, data in bus.sent if can_id == hp.ID_MOTION_COMMAND]


def test_startup_requests_can_mode_and_sends_stops(node):
    spin_for(node, 0.2)
    ids = [can_id for can_id, _ in node.bus.sent]
    assert ids[:3] == [hp.ID_CLEAR_ERRORS, hp.ID_CONTROL_MODE, hp.ID_BRAKE]
    assert motion_frames(node.bus) and all(f[0] == 0 for f in motion_frames(node.bus))


def test_command_then_timeout(node):
    from agilex_msgs.msg import Control

    msg = Control()
    msg.longitudinal.velocity = 0.3
    msg.lateral.steering_tire_angle = 0.1
    node._on_control(msg)
    spin_for(node, 0.1)
    assert motion_frames(node.bus)[-1][0] == int(0.3 * 1000 / 1.804)
    spin_for(node, 0.4)
    last = motion_frames(node.bus)[-1]
    assert last[0] == 0 and last[3] == node.cal.steering_to_raw(0.1)


def test_session_feedback_inhibit_reaches_can_and_requires_new_command_after_recovery(node):
    from agilex_msgs.msg import Control
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import Bool

    gate = node.create_publisher(
        Bool, "/vehicle/auto_inhibit",
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    command = Control()
    command.longitudinal.velocity = 0.3
    node._on_control(command)
    spin_for(node, 0.08)
    assert motion_frames(node.bus)[-1][0] > 0

    gate.publish(Bool(data=True))
    spin_for(node, 0.08)
    node._on_control(command)  # MPC keeps publishing while feedback is missing
    spin_for(node, 0.08)
    assert motion_frames(node.bus)[-1][0] == 0

    gate.publish(Bool(data=False))
    spin_for(node, 0.08)
    assert motion_frames(node.bus)[-1][0] == 0  # old command discarded
    node._on_control(command)
    spin_for(node, 0.08)
    assert motion_frames(node.bus)[-1][0] > 0

    spin_for(node, 0.3)  # supervisor heartbeat disappears
    node._on_control(command)
    spin_for(node, 0.08)
    assert motion_frames(node.bus)[-1][0] == 0


@pytest.mark.parametrize("node", [{"manual_only": True}], indirect=True)
def test_manual_only_ignores_auto_and_stops_on_deadman_release_and_timeout(node):
    from agilex_msgs.msg import Control
    from sensor_msgs.msg import Joy

    publisher = node.create_publisher(Control, "/control/command/control_cmd", 10)
    assert publisher.get_subscription_count() == 0
    assert any(topic == "/joy" for topic, _ in node.get_topic_names_and_types())

    joy = Joy()
    joy.axes = [0.0, 1.0, 0.0, 0.2]
    joy.buttons = [0] * 8
    joy.buttons[4] = 1
    node._on_joy(joy)
    spin_for(node, 0.1)
    assert motion_frames(node.bus)[-1][0] > 0
    joy.buttons[4] = 0
    node._on_joy(joy)
    spin_for(node, 0.1)
    assert motion_frames(node.bus)[-1][0] == 0
    joy.buttons[4] = 1
    node._on_joy(joy)
    spin_for(node, 0.1)
    assert motion_frames(node.bus)[-1][0] > 0
    spin_for(node, 0.5)
    assert motion_frames(node.bus)[-1][0] == 0


def test_feedback_publishes_reports(node):
    received = {}
    from agilex_msgs.msg import SteeringReport, VelocityReport

    node.create_subscription(VelocityReport, "/vehicle/status/velocity_status", lambda m: received.setdefault("v", m), 10)
    node.create_subscription(SteeringReport, "/vehicle/status/steering_status", lambda m: received.setdefault("s", m), 10)
    node.handle_frame(hp.ID_MOTION_STATE, hp.encode_motion_command(-0.2, 0.3, node.cal))
    spin_for(node, 0.2)
    assert abs(received["v"].longitudinal_velocity + 0.2) < 0.005
    assert abs(received["s"].steering_tire_angle - 0.3) < 0.002


@pytest.mark.parametrize("node", [True], indirect=True)
def test_receive_only_never_transmits_even_at_shutdown(node):
    from agilex_msgs.msg import Control
    from agilex_msgs.msg import VelocityReport

    received = []
    node.create_subscription(VelocityReport, "/vehicle/status/velocity_status", received.append, 10)
    command = Control()
    command.longitudinal.velocity = 0.3
    node._on_control(command)
    node.modes.request_engage()
    node._send(*hp.ENTER_CAN_MODE)
    node.handle_frame(hp.ID_MOTION_STATE, hp.encode_motion_command(0.2, 0.0, node.cal))
    spin_for(node, 0.2)
    assert received and received[0].longitudinal_velocity > 0
    assert "/vehicle/engage" not in dict(node.get_service_names_and_types())
    node.shutdown()
    assert node.bus.sent == []
