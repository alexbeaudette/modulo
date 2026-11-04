"""Standalone Python UDP receiver and ROS 2 publisher for RoboSense Airy."""

from __future__ import annotations

import select
import socket
import threading
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField

from .airy_decoder import AiryDecoder, DIFOP_ID, MSOP_ID, PACKET_SIZE


class AiryLidarNode(Node):
    def __init__(self) -> None:
        super().__init__("airy_lidar")
        self.declare_parameter("sensor_ip", "192.168.1.200")
        self.declare_parameter("bind_address", "0.0.0.0")
        self.declare_parameter("msop_port", 6699)
        self.declare_parameter("difop_port", 7788)
        self.declare_parameter("frame_id", "airy_link")
        self.declare_parameter("topic", "/rslidar_points")
        self.declare_parameter("min_distance", 0.2)
        self.declare_parameter("max_distance", 150.0)

        self.sensor_ip = str(self.get_parameter("sensor_ip").value)
        self.bind_address = str(self.get_parameter("bind_address").value)
        self.msop_port = int(self.get_parameter("msop_port").value)
        self.difop_port = int(self.get_parameter("difop_port").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.topic = str(self.get_parameter("topic").value)
        self.decoder = AiryDecoder(
            float(self.get_parameter("min_distance").value),
            float(self.get_parameter("max_distance").value),
        )
        self._publisher = self.create_publisher(PointCloud2, self.topic, 10)
        self._fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        self._lock = threading.Lock()
        self._stats = {
            "msop_packets": 0,
            "difop_packets": 0,
            "calibrated": False,
            "last_msop": None,
            "last_difop": None,
            "last_cloud": None,
            "cloud_rate": None,
            "cloud_points": 0,
            "clouds": 0,
            "max_cloud_gap_s": 0.0,
            "mode": "unknown",
        }
        self._cloud_times: list[float] = []
        self._cloud_chunks: list[bytes] = []
        self._cloud_point_count = 0
        self._previous_azimuth = None
        self._running = True
        self._receiver = threading.Thread(target=self._receive_loop, daemon=True)
        self._receiver.start()
        self._diagnostic_timer = self.create_timer(5.0, self._log_stream)

    def _log_stream(self) -> None:
        """Distinguish source/assembly gaps from downstream cloud delivery loss."""
        stats = self.snapshot()
        rate = stats["cloud_rate"]
        self.get_logger().info(
            f"Airy stream: packets={stats['msop_packets']}, clouds={stats['clouds']}, "
            f"rate={rate:.1f} Hz, points={stats['cloud_points']}, "
            f"max publish gap={stats['max_cloud_gap_s']:.3f} s, "
            f"packet age={stats['msop_age']}, cloud age={stats['cloud_age']}"
            if rate is not None else
            f"Airy stream: waiting for complete scans; packets={stats['msop_packets']}, "
            f"calibrated={stats['calibrated']}, mode={stats['mode']}"
        )

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            result = dict(self._stats)
        for key in ("last_msop", "last_difop", "last_cloud"):
            stamp = result[key]
            result[key.replace("last_", "") + "_age"] = None if stamp is None else now - stamp
        return result

    def _receive_loop(self) -> None:
        sockets = []
        try:
            for port in (self.msop_port, self.difop_port):
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
                sock.bind((self.bind_address, port))
                sockets.append(sock)
            self.get_logger().info(
                f"listening for Airy UDP packets from {self.sensor_ip} on "
                f"{self.bind_address}:{self.msop_port} (MSOP) and :{self.difop_port} (DIFOP); "
                f"publishing {self.topic}"
            )
            while self._running and rclpy.ok():
                readable, _, _ = select.select(sockets, [], [], 0.5)
                for sock in readable:
                    packet, address = sock.recvfrom(65535)
                    if address[0] != self.sensor_ip or len(packet) != PACKET_SIZE:
                        continue
                    now = time.monotonic()
                    if packet.startswith(DIFOP_ID):
                        with self._lock:
                            self._stats["difop_packets"] += 1
                            self._stats["last_difop"] = now
                        if self.decoder.process_difop(packet):
                            with self._lock:
                                self._stats["calibrated"] = True
                    elif packet.startswith(MSOP_ID):
                        with self._lock:
                            self._stats["msop_packets"] += 1
                            self._stats["last_msop"] = now
                        mode = packet[32]
                        with self._lock:
                            self._stats["mode"] = {1: "48 channels", 2: "96 channels", 3: "192 channels"}.get(mode, "unknown")
                        self._handle_msop(packet)
        except OSError as error:
            if self._running:
                self.get_logger().error(f"Airy UDP socket error: {error}")
        finally:
            for sock in sockets:
                sock.close()

    def _handle_msop(self, packet: bytes) -> None:
        if not self.decoder.calibrated:
            return
        for azimuth, points in self.decoder.decode_msop(packet):
            if self._previous_azimuth is not None and azimuth < self._previous_azimuth:
                self._publish_cloud()
            if points.size:
                self._cloud_chunks.append(points.tobytes())
                self._cloud_point_count += int(points.size)
            self._previous_azimuth = azimuth

    def _publish_cloud(self) -> None:
        if not self._cloud_point_count:
            self._cloud_chunks.clear()
            return
        msg = PointCloud2()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.height = 1
        msg.width = self._cloud_point_count
        msg.fields = self._fields
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True
        msg.data = b"".join(self._cloud_chunks)
        self._publisher.publish(msg)
        now = time.monotonic()
        with self._lock:
            if self._stats["last_cloud"] is not None:
                self._stats["max_cloud_gap_s"] = max(self._stats["max_cloud_gap_s"], now - self._stats["last_cloud"])
            self._stats["clouds"] += 1
            self._cloud_times.append(now)
            self._cloud_times = self._cloud_times[-12:]
            rate = None
            if len(self._cloud_times) > 1:
                duration = self._cloud_times[-1] - self._cloud_times[0]
                rate = (len(self._cloud_times) - 1) / duration if duration > 0 else None
            self._stats["last_cloud"] = now
            self._stats["cloud_rate"] = rate
            self._stats["cloud_points"] = self._cloud_point_count
        self._cloud_chunks.clear()
        self._cloud_point_count = 0

    def shutdown(self) -> None:
        self._running = False
        if self._receiver.is_alive():
            self._receiver.join(timeout=1.0)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AiryLidarNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
        node.destroy_node()


if __name__ == "__main__":
    main()
