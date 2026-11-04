"""Gamepad/ROS command selector; the only publisher feeding the serial bridge."""
import time

import rclpy
from rclpy.clock import Clock
from rclpy.clock_type import ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, String
from agilex_msgs.msg import ControlModeReport, WheelRpm

from .control import Command, CommandSelector, physical_to_wire


class VehicleJoyNode(Node):
    def __init__(self):
        super().__init__("vehicle_control")
        defaults = dict(max_rpm=150., deadzone=.08, throttle_axis=1, steering_axis=0,
                        invert_throttle_axis=True, invert_steering_axis=False,
                        up_button=3, down_button=0, gamepad_enable_button=4,
                        ros_enable_button=5, joy_timeout=.25, rpm_command_timeout=.3,
                        require_session=True)
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.mapping = {}
        for key, value in dict(swap_wheels=True, left_command_sign=1., right_command_sign=1.).items():
            self.declare_parameter(key, value)
            self.mapping[key] = self.get_parameter(key).value
        if any(self.mapping[key] not in (-1., 1.) for key in ("left_command_sign", "right_command_sign")):
            raise ValueError("Wheel command signs must be +1 or -1")
        self.selector = CommandSelector(**{key: self.get_parameter(key).value for key in defaults})
        self.publisher = self.create_publisher(String, "/vehicle/command_json", 1)
        self.mode_pub = self.create_publisher(ControlModeReport, "/vehicle/status/control_mode", 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Joy, "/joy", self._on_joy, qos_profile_sensor_data)
        self.create_subscription(WheelRpm, "/vehicle/rpm_command", self._on_rpm_command, 1)
        self.create_subscription(Bool, "/vehicle/status/base_ready",
                                 lambda msg: self.selector.base(msg.data, time.monotonic()), 1)
        for source in ("manual", "auto"):
            self.create_subscription(Bool, f"/vehicle/{source}_inhibit",
                                     lambda msg, source=source: self.selector.inhibit(source, msg.data, time.monotonic()),
                                     latched)
        self.command_timer = self.create_timer(.05, self._publish_command, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _on_joy(self, msg):
        self.selector.joy(msg.axes, msg.buttons, time.monotonic())

    def _on_rpm_command(self, msg):
        self.selector.rpm(*physical_to_wire(msg.left_rpm, msg.right_rpm, **self.mapping), time.monotonic())

    def _publish_command(self):
        command, source = self.selector.select(time.monotonic())
        self.publisher.publish(String(data=command.json()))
        codes = dict(manual=ControlModeReport.MANUAL, auto=ControlModeReport.AUTONOMOUS,
                     disengaged=ControlModeReport.DISENGAGED, not_ready=ControlModeReport.NOT_READY)
        self.mode_pub.publish(ControlModeReport(stamp=self.get_clock().now().to_msg(), mode=codes[source]))

    def shutdown(self):
        self.command_timer.cancel()
        self.publisher.publish(String(data=Command().json()))


def main(args=None):
    rclpy.init(args=args)
    node = VehicleJoyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
