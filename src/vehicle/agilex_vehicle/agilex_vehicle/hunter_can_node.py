"""Vehicle interface for the AgileX Hunter 2.0 over SocketCAN.

  /control/command/control_cmd  (agilex_msgs/Control)  -> CAN 0x111
  /joy                          (sensor_msgs/Joy, optional)       -> CAN 0x111 while the deadman is held
  CAN 0x221 -> /vehicle/status/velocity_status, /vehicle/status/steering_status
  CAN 0x211 -> /vehicle/status/control_mode
  /vehicle/engage               (std_srvs/Trigger)                -> re-request CAN control

Same calibration and command encoding as the calibrated canbridge from the
Electrans stacks (see hunter_protocol.py). The differences are safety
features and talking to the kernel CAN interface directly:

- a command older than ``cmd_timeout_s`` becomes a stop;
- CAN control is re-requested until the chassis accepts it (an e-stop at
  startup no longer needs a restart), and after an e-stop only on an explicit
  engage (see command_logic.py);
- an optional joystick deadman for manual driving.
"""

from __future__ import annotations

import threading
import time

import rclpy
from rclpy.node import Node

from . import hunter_protocol as hp
from .command_logic import CommandArbiter, ModeSupervisor


class HunterCanNode(Node):
    def __init__(self, bus_factory=None) -> None:
        super().__init__("hunter_can")

        self.declare_parameter("can_interface", "can0")
        self.declare_parameter("receive_only", False)
        self.declare_parameter("manual_only", False)
        self.declare_parameter("send_rate_hz", 50.0)
        self.declare_parameter("cmd_timeout_s", 0.3)
        self.declare_parameter("mode_request_period_s", 1.0)
        self.declare_parameter("auto_reengage", False)
        # Raw steering calibration is expressed at its measured reference
        # wheelbase, then converted to the planner/controller bicycle model.
        self.declare_parameter("speed_scale", 1.804)
        self.declare_parameter("steer_scale", 0.657)
        self.declare_parameter("wheel_base", 0.65)
        self.declare_parameter("steering_reference_wheelbase", 0.65)
        self.declare_parameter("max_speed_mps", 0.5)
        self.declare_parameter("max_reverse_speed_mps", self.get_parameter("max_speed_mps").value)
        self.declare_parameter("max_steer_raw", 640)
        # Joystick (sensor_msgs/Joy from joy_node). Indices follow the Xbox
        # layout that joy_node reports for most USB pads.
        self.declare_parameter("joy_enabled", True)
        self.declare_parameter("joy_timeout_s", 0.5)
        self.declare_parameter("joy_deadman_button", 4)  # LB: hold to drive manually
        self.declare_parameter("joy_engage_button", 7)  # START: request CAN control
        self.declare_parameter("joy_speed_axis", 1)  # left stick vertical
        self.declare_parameter("joy_steer_axis", 3)  # right stick horizontal
        self.declare_parameter("joy_max_speed_mps", 0.3)
        # Optional: only pass controller commands while this button is held.
        self.declare_parameter("require_deadman_for_auto", False)
        self.declare_parameter("joy_auto_enable_button", 5)  # RB

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.cal = hp.Calibration(
            speed_scale=float(p("speed_scale")),
            steer_scale=float(p("steer_scale")),
            wheel_base=float(p("wheel_base")),
            steering_reference_wheelbase=float(p("steering_reference_wheelbase")),
            max_speed_mps=float(p("max_speed_mps")),
            max_reverse_speed_mps=float(p("max_reverse_speed_mps")),
            max_steer_raw=int(p("max_steer_raw")),
        )
        self.interface = str(p("can_interface"))
        self.receive_only = bool(p("receive_only"))
        self.arbiter = CommandArbiter(
            cmd_timeout_s=float(p("cmd_timeout_s")),
            joy_timeout_s=float(p("joy_timeout_s")),
            require_deadman_for_auto=bool(p("require_deadman_for_auto")),
        )
        self.modes = ModeSupervisor(
            request_period_s=float(p("mode_request_period_s")),
            auto_reengage=bool(p("auto_reengage")),
        )
        self._joy_buttons = {
            "deadman": int(p("joy_deadman_button")),
            "engage": int(p("joy_engage_button")),
            "auto_enable": int(p("joy_auto_enable_button")),
        }
        self._joy_axes = (int(p("joy_speed_axis")), int(p("joy_steer_axis")))
        self._joy_max_speed = float(p("joy_max_speed_mps"))
        self._engage_was_pressed = False

        if bus_factory is None:
            from .socketcan import SocketCanBus

            bus_factory = SocketCanBus
        self._bus_factory = bus_factory
        self._bus = None
        self._bus_lock = threading.Lock()
        self._last_open_attempt_s = 0.0
        self._last_source = None
        self._running = True

        self._setup_ros()
        self._try_open_bus()
        self._rx_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._rx_thread.start()
        self.create_timer(1.0 / float(p("send_rate_hz")), self._on_send_timer)
        self.get_logger().info(
            f"hunter_can up on {self.interface} ({'receive-only' if self.receive_only else 'command mode'}): "
            f"max speed {self.cal.max_speed_mps} m/s, "
            f"max steer {self.cal.max_steer_rad:.3f} rad, command timeout "
            f"{self.arbiter.cmd_timeout_s} s"
        )

    # ------------------------------------------------------------------ ROS

    def _setup_ros(self) -> None:
        from agilex_msgs.msg import Control
        from agilex_msgs.msg import ControlModeReport, SteeringReport, VelocityReport
        from std_srvs.srv import Trigger
        from std_msgs.msg import Bool
        from rclpy.qos import DurabilityPolicy, QoSProfile

        self._msg = {
            "ControlModeReport": ControlModeReport,
            "SteeringReport": SteeringReport,
            "VelocityReport": VelocityReport,
        }
        if not self.receive_only and not bool(self.get_parameter("manual_only").value):
            self.create_subscription(Control, "/control/command/control_cmd", self._on_control, 10)
            self.create_subscription(
                Bool, "/vehicle/auto_inhibit",
                lambda msg: self.arbiter.update_inhibit(msg.data, self._now_s()),
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        if not self.receive_only and bool(self.get_parameter("joy_enabled").value):
            from sensor_msgs.msg import Joy

            self.create_subscription(Joy, "/joy", self._on_joy, 10)
        self._velocity_pub = self.create_publisher(VelocityReport, "/vehicle/status/velocity_status", 10)
        self._steering_pub = self.create_publisher(SteeringReport, "/vehicle/status/steering_status", 10)
        self._mode_pub = self.create_publisher(ControlModeReport, "/vehicle/status/control_mode", 10)
        if not self.receive_only:
            self.create_service(Trigger, "/vehicle/engage", self._on_engage)

    def _now_s(self) -> float:
        # Monotonic: command freshness must not jump with wall-clock changes.
        return time.monotonic()

    def _on_control(self, msg) -> None:
        self.arbiter.update_auto(
            float(msg.longitudinal.velocity), float(msg.lateral.steering_tire_angle), self._now_s()
        )

    def _on_joy(self, msg) -> None:
        def button(key: str) -> bool:
            index = self._joy_buttons[key]
            return 0 <= index < len(msg.buttons) and bool(msg.buttons[index])

        def axis(index: int) -> float:
            return float(msg.axes[index]) if 0 <= index < len(msg.axes) else 0.0

        speed_axis, steer_axis = self._joy_axes
        self.arbiter.update_joy(
            deadman=button("deadman"),
            auto_enable=button("auto_enable"),
            speed=axis(speed_axis) * self._joy_max_speed,
            steer=axis(steer_axis) * self.cal.max_steer_rad,
            now_s=self._now_s(),
        )
        pressed = button("engage")
        if pressed and not self._engage_was_pressed:
            self.get_logger().info("engage requested from joystick")
            self.modes.request_engage()
        self._engage_was_pressed = pressed

    def _on_engage(self, request, response):
        del request
        self.modes.request_engage()
        response.success = True
        response.message = (
            f"requesting CAN control (chassis mode: {hp.MODE_NAMES.get(self.modes.mode, 'unknown')})"
        )
        self.get_logger().info("engage requested via /vehicle/engage")
        return response

    # ------------------------------------------------------------------ CAN

    def _try_open_bus(self) -> None:
        self._last_open_attempt_s = self._now_s()
        try:
            bus = self._bus_factory(self.interface)
        except OSError as error:
            self.get_logger().error(
                f"cannot open CAN interface '{self.interface}': {error}. Is it up? "
                f"(scripts/can_up.sh {self.interface})",
                throttle_duration_sec=10.0,
            )
            return
        with self._bus_lock:
            self._bus = bus
        self.get_logger().info(f"CAN interface {self.interface} open")

    def _drop_bus(self, error: Exception) -> None:
        self.get_logger().error(f"CAN error on {self.interface}: {error}", throttle_duration_sec=5.0)
        with self._bus_lock:
            bus, self._bus = self._bus, None
        if bus is not None:
            bus.close()

    def _send(self, can_id: int, data: bytes) -> None:
        # Also covers shutdown and future send paths: recording must never
        # request CAN control, release brakes, or send motion commands.
        if self.receive_only:
            return
        with self._bus_lock:
            bus = self._bus
        if bus is None:
            return
        try:
            bus.send(can_id, data)
        except OSError as error:
            self._drop_bus(error)

    def _on_send_timer(self) -> None:
        now = self._now_s()
        if self._bus is None:
            if now - self._last_open_attempt_s > 2.0:
                self._try_open_bus()
            return
        if self.receive_only:
            return
        if self.modes.should_request(now):
            self._send(*hp.CLEAR_ERRORS)
            self._send(*hp.ENTER_CAN_MODE)
            self._send(*hp.RELEASE_BRAKE)
        speed, steer, source = self.arbiter.select(now)
        if source != self._last_source:
            # rclpy pins a severity per call site, so warn and info are separate calls.
            if source == "command_timeout":
                self.get_logger().warning("command source: command_timeout (stopping)")
            else:
                self.get_logger().info(f"command source: {source}")
            self._last_source = source
        self._send(hp.ID_MOTION_COMMAND, hp.encode_motion_command(speed, steer, self.cal))

    def _receive_loop(self) -> None:
        while self._running and rclpy.ok():
            with self._bus_lock:
                bus = self._bus
            if bus is None:
                time.sleep(0.2)
                continue
            try:
                frame = bus.recv()
            except OSError as error:
                self._drop_bus(error)
                continue
            if frame is not None:
                self.handle_frame(*frame)

    def handle_frame(self, can_id: int, data: bytes) -> None:
        stamp = self.get_clock().now().to_msg()
        if can_id == hp.ID_SYSTEM_STATE and len(data) >= 2:
            mode = hp.decode_system_state(data)
            message = self.modes.on_mode(mode)
            if message and mode == hp.MODE_CAN:
                self.get_logger().info(message)
            elif message:
                self.get_logger().warning(message)
            report = self._msg["ControlModeReport"]()
            report.stamp = stamp
            if mode == hp.MODE_CAN:
                report.mode = report.AUTONOMOUS
            elif mode == hp.MODE_REMOTE:
                report.mode = report.MANUAL
            else:
                report.mode = report.DISENGAGED
            self._mode_pub.publish(report)
        elif can_id == hp.ID_MOTION_STATE and len(data) >= 8:
            speed, steer = hp.decode_motion_state(data, self.cal)
            velocity = self._msg["VelocityReport"]()
            velocity.header.stamp = stamp
            velocity.header.frame_id = "base_link"
            velocity.longitudinal_velocity = speed
            velocity.heading_rate = hp.heading_rate(speed, steer, self.cal)
            steering = self._msg["SteeringReport"]()
            steering.stamp = stamp
            steering.steering_tire_angle = steer
            self._velocity_pub.publish(velocity)
            self._steering_pub.publish(steering)

    def shutdown(self) -> None:
        self._running = False
        # Leave the chassis stopped rather than on its last command.
        self._send(hp.ID_MOTION_COMMAND, hp.encode_motion_command(0.0, 0.0, self.cal))
        with self._bus_lock:
            bus, self._bus = self._bus, None
        if bus is not None:
            bus.close()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HunterCanNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
