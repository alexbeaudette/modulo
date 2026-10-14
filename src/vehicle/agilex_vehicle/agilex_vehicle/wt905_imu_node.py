"""WT905 IMU over USB serial -> /sensing/imu/imu_data (sensor_msgs/Imu).

The device must already be in continuous-output mode at ``baud`` (set once with
the WitMotion config tool). A silent device opens cleanly but publishes
nothing; this node warns when no valid packet has arrived for 2 s.

On the Jetson the CH340 adapter showed up as /dev/ttyCH341USB0 (vendor
driver); with the mainline ch341 driver on a laptop it is /dev/ttyUSB0. Prefer
a /dev/serial/by-id/... path if you have several USB serial devices.
"""

from __future__ import annotations

import threading
import time

import rclpy
from rclpy.node import Node

from . import wt905_protocol as wt


class Wt905ImuNode(Node):
    def __init__(self) -> None:
        super().__init__("wt905_imu")
        self.declare_parameter("port", "/dev/ttyUSB0")
        self.declare_parameter("baud", 115200)
        self.declare_parameter("frame_id", "imu_link")
        self.declare_parameter("topic", "/sensing/imu/imu_data")
        self.declare_parameter("orientation_stddev_rad", 0.01)
        self.declare_parameter("angular_velocity_stddev", 0.002)
        self.declare_parameter("linear_acceleration_stddev", 0.05)

        from sensor_msgs.msg import Imu

        self._imu_type = Imu
        self.port = str(self.get_parameter("port").value)
        self.baud = int(self.get_parameter("baud").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        p = lambda name: float(self.get_parameter(name).value)  # noqa: E731
        self._cov = {
            "orientation": p("orientation_stddev_rad") ** 2,
            "angular_velocity": p("angular_velocity_stddev") ** 2,
            "linear_acceleration": p("linear_acceleration_stddev") ** 2,
        }
        self._pub = self.create_publisher(Imu, str(self.get_parameter("topic").value), 50)
        self._sample = wt.ImuSample()
        self._parser = wt.PacketParser()
        self._last_packet_s = time.monotonic()
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        self.create_timer(2.0, self._watchdog)

    def _watchdog(self) -> None:
        if time.monotonic() - self._last_packet_s > 2.0:
            self.get_logger().warning(
                f"no valid IMU packets on {self.port} @ {self.baud} baud. Check the port, the baud "
                "rate, and that the WT905 is in continuous-output mode.",
                throttle_duration_sec=10.0,
            )

    def _read_loop(self) -> None:
        import serial  # python3-serial

        while self._running and rclpy.ok():
            try:
                with serial.Serial(self.port, self.baud, timeout=0.1) as device:
                    self.get_logger().info(f"opened {self.port} @ {self.baud} baud")
                    while self._running and rclpy.ok():
                        data = device.read(256)
                        for packet in self._parser.feed(data):
                            self._handle_packet(packet)
            except (serial.SerialException, OSError) as error:
                self.get_logger().error(f"IMU serial error on {self.port}: {error}", throttle_duration_sec=10.0)
                time.sleep(1.0)

    def _handle_packet(self, packet: bytes) -> None:
        kind = wt.apply_packet(packet, self._sample)
        if kind is None:
            return
        self._last_packet_s = time.monotonic()
        # The WT905 sends accel, gyro, angle (then optional extras) each cycle;
        # the angle packet closes a cycle, so publish on it.
        if kind == wt.TYPE_ANGLE and self._sample.gyro is not None:
            self._publish()

    def _publish(self) -> None:
        s = self._sample
        msg = self._imu_type()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        if s.quaternion is not None:
            qx, qy, qz, qw = s.quaternion
        else:
            qx, qy, qz, qw = wt.euler_to_quaternion(*s.euler)
        msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = qx, qy, qz, qw
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = s.gyro
        if s.accel is not None:
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = s.accel
        for name, field in (
            ("orientation", msg.orientation_covariance),
            ("angular_velocity", msg.angular_velocity_covariance),
            ("linear_acceleration", msg.linear_acceleration_covariance),
        ):
            field[0] = field[4] = field[8] = self._cov[name]
        self._pub.publish(msg)

    def shutdown(self) -> None:
        self._running = False


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Wt905ImuNode()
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
