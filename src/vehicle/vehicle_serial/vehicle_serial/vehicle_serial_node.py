"""ESP32 newline-JSON transport, with link freshness and a final stop boundary.

Imported from the working diff_drive_robot bridge. Wire fields, sequence and
10 Hz cadence are retained; desktop UI belongs to agilex_app.
"""
from collections import deque
import json
import threading
import time

import rclpy
from rclpy.clock import Clock
from rclpy.clock_type import ClockType
from rclpy.node import Node
from std_msgs.msg import Bool, String

from .control import Command, base_diagnostic, parse_command, valid_feedback
from .reset import hard_reset


class VehicleSerialNode(Node):
    def __init__(self):
        super().__init__("vehicle_serial")
        defaults = dict(port="/dev/ttyACM0", baud=115200, command_timeout=.3,
                        feedback_timeout=.5, command_rate=10., max_rpm=150., reset_on_start=True)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.port = str(self.get_parameter("port").value)
        self.baud = int(self.get_parameter("baud").value)
        self.command_timeout = float(self.get_parameter("command_timeout").value)
        self.feedback_timeout = float(self.get_parameter("feedback_timeout").value)
        self.limit = float(self.get_parameter("max_rpm").value)
        self._reset_pending = bool(self.get_parameter("reset_on_start").value)
        rate = float(self.get_parameter("command_rate").value)
        if not all(value > 0 for value in (self.command_timeout, self.feedback_timeout, rate)):
            raise ValueError("Command/feedback timeouts and command rate must be positive")
        if not 0 < self.limit <= 250:
            raise ValueError("max_rpm must be in (0, 250]")
        self.status_pub = self.create_publisher(String, "/vehicle/status_json", 10)
        self.sent_pub = self.create_publisher(String, "/vehicle/status/command_sent", 10)
        self.ready_pub = self.create_publisher(Bool, "/vehicle/status/base_ready", 1)
        self.diagnostic_pub = self.create_publisher(String, "/vehicle/status/base_diagnostic", 1)
        self._lock = threading.Lock()
        self._serial_lock = threading.Lock()
        self._serial = None
        self._sequence = 0
        self._sent = deque(maxlen=32)
        self._last_feedback_sequence = None
        self._feedback_at = self._command_at = -float("inf")
        self._feedback_valid = False
        self._feedback = None
        self._last_diagnostic = None
        self._desired = Command()
        self._running = True
        self.create_subscription(String, "/vehicle/command_json", self._on_command, 1)
        self.create_timer(1. / rate, self._send_current_command,
                          clock=Clock(clock_type=ClockType.STEADY_TIME))
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _on_command(self, msg):
        try:
            command = parse_command(msg.data, self.limit)
        except (TypeError, ValueError) as error:
            with self._lock:
                self._desired, self._command_at = Command(), -float("inf")
            self.get_logger().warning(f"Invalid vehicle command: {error}", throttle_duration_sec=5.)
            return
        with self._lock:
            self._desired, self._command_at = command, time.monotonic()

    def _ready(self, now):
        return self._feedback_valid and 0 <= now - self._feedback_at <= self.feedback_timeout

    def _send_current_command(self):
        now = time.monotonic()
        with self._serial_lock:
            connected = self._serial is not None and self._serial.is_open
        with self._lock:
            ready = connected and self._ready(now)
            fresh = 0 <= now - self._command_at <= self.command_timeout
            command = self._desired if ready and fresh else Command()
            diagnostic = base_diagnostic(connected=connected, feedback_age=now - self._feedback_at,
                                         feedback=self._feedback, command_fresh=fresh,
                                         feedback_timeout=self.feedback_timeout)
            reported_ok = self._feedback is not None and all(
                self._feedback[key] for key in ("motor_ok", "position_ok"))
        # A stalled command selector must also lose its release/enable latch.
        # It always publishes zero while disarmed, so startup has no circular
        # dependency between fresh commands and fresh base readiness.
        self.ready_pub.publish(Bool(data=ready and fresh))
        self.diagnostic_pub.publish(String(data=diagnostic))
        if diagnostic != self._last_diagnostic:
            self._last_diagnostic = diagnostic
            if ready and reported_ok:
                self.get_logger().info(diagnostic)
            else:
                self.get_logger().warning(diagnostic)
        self._send_wire(command)

    def _send_wire(self, command):
        with self._serial_lock:
            device = self._serial
            if device is None or not device.is_open:
                return
            self._sequence = (self._sequence + 1) & 0xFFFFFFFF
            value = json.loads(command.json())
            value["sequence"] = self._sequence
            payload = (json.dumps(value, separators=(",", ":")) + "\n").encode()
            try:
                with self._lock:
                    self._sent.append(self._sequence)
                if device.write(payload) != len(payload):
                    raise OSError("Incomplete serial write")
            except Exception as error:
                with self._lock:
                    self._feedback_valid = False
                self.get_logger().error(f"Vehicle serial write failed: {error}", throttle_duration_sec=5.)
                device.close()
                return
        # Echo only complete writes, including the exact sequence on USB.
        # A requested RPM alone doesn't prove it passed the transport gate.
        if rclpy.ok():
            self.sent_pub.publish(String(data=payload.decode().strip()))

    def _read_loop(self):
        import serial
        while self._running and rclpy.ok():
            try:
                if self._reset_pending:
                    self.get_logger().info(f"Resetting ESP32 application on {self.port}")
                    # Do not expose the port to the writer until reset and
                    # startup finish. Reopen afterward for USB re-enumeration.
                    with serial.Serial(self.port, self.baud, timeout=.1, write_timeout=.1,
                                       exclusive=True) as reset_device:
                        hard_reset(reset_device)
                    self._reset_pending = False
                    time.sleep(1.)
                    if not self._running or not rclpy.ok():
                        break
                with serial.Serial(self.port, self.baud, timeout=.1, write_timeout=.1, exclusive=True) as device:
                    with self._lock:
                        self._feedback_valid = False
                        self._feedback = None
                        self._feedback_at = self._command_at = -float("inf")
                        self._sent.clear()
                        self._last_feedback_sequence = None
                    with self._serial_lock:
                        self._serial = device
                    self.get_logger().info(f"Opened ESP32 base {self.port} @ {self.baud}")
                    while self._running and rclpy.ok() and device.is_open:
                        raw = device.readline(4096)
                        if raw and self._running and rclpy.ok():
                            self._handle_line(raw)
            except (serial.SerialException, OSError, TypeError) as error:
                if self._running:
                    self.get_logger().error(f"Vehicle serial disconnected: {error}", throttle_duration_sec=5.)
                    time.sleep(.5)
            finally:
                with self._serial_lock:
                    self._serial = None
                with self._lock:
                    self._feedback_valid = False
                    self._command_at = -float("inf")

    def _handle_line(self, raw):
        try:
            value = json.loads(raw.decode().strip())
            if not valid_feedback(value):
                raise ValueError("Missing or invalid wheel/health/sequence fields")
        except (UnicodeDecodeError, TypeError, ValueError) as error:
            self.get_logger().warning(f"Discarded vehicle feedback: {error}", throttle_duration_sec=5.)
            return
        sequence = value["sequence"]
        with self._lock:
            previous = self._last_feedback_sequence
            if sequence not in self._sent or (previous is not None and
                    not 0 < (sequence - previous) % 0x100000000 < 0x80000000):
                return
            self._last_feedback_sequence = sequence
            self._feedback_at = time.monotonic()
            # The working manual stack reports these flags without using them
            # as command interlocks. Their firmware semantics are undocumented;
            # don't invent a startup prerequisite that blocks all commands.
            # Link readiness still requires a valid, progressing reply.
            self._feedback_valid = True
            self._feedback = value
        self.status_pub.publish(String(data=json.dumps(value, allow_nan=False)))

    def shutdown(self):
        self._running = False
        # Explicit stop before closing USB, independently of ROS/DDS shutdown.
        self._send_wire(Command())
        with self._serial_lock:
            if self._serial is not None:
                self._serial.close()
        self._reader.join(timeout=1.)


def main(args=None):
    rclpy.init(args=args)
    node = VehicleSerialNode()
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
