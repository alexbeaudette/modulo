"""RViz helpers: truck/trailer footprints and the truck reference as a Path.

  /localization/kinematic_state + /vehicle/trailer_state -> /viz/vehicle (MarkerArray)
  /planning/planner/trajectory                           -> /viz/truck_reference (nav_msgs/Path)

RViz can't draw autoware_planning_msgs/Trajectory without Autoware's plugins,
so the truck reference is re-published as a plain Path. The trailer is drawn
from the hitch angle; it turns red when the hitch angle is missing or stale,
which is also when the four-state MPC safe-stops.
"""

from __future__ import annotations

import math

import rclpy
from rclpy.node import Node


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _quaternion(yaw: float):
    from geometry_msgs.msg import Quaternion

    return Quaternion(z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0))


class VizNode(Node):
    def __init__(self) -> None:
        super().__init__("agilex_viz")
        defaults = {
            "trailer": True,
            "trailer_state_timeout_s": 1.0,
            # Truck body around base_link (rear axle centre).
            "truck_length": 1.15,  # 0.70 wheelbase + 0.30 front + 0.15 rear
            "truck_width": 0.74,
            "truck_rear_overhang": 0.15,
            # Trailer: hitch behind the rear axle, then the body measured from the hitch.
            "hitch_offset": 0.20,
            "trailer_front_overhang": 0.39,
            "trailer_wheelbase": 2.75,
            "trailer_rear_overhang": 0.51,
            "trailer_width": 0.62,
            "rate_hz": 20.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.p = {name: self.get_parameter(name).value for name in defaults}

        from autoware_planning_msgs.msg import Trajectory
        from autoware_vehicle_msgs.msg import TrailerState
        from nav_msgs.msg import Odometry, Path
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from visualization_msgs.msg import Marker, MarkerArray

        self._Marker, self._MarkerArray, self._Path = Marker, MarkerArray, Path
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Odometry, "/localization/kinematic_state", self._on_odometry, 1)
        self.create_subscription(TrailerState, "/vehicle/trailer_state", self._on_trailer, 1)
        self.create_subscription(Trajectory, "/planning/planner/trajectory", self._on_trajectory, latched)
        self._marker_pub = self.create_publisher(MarkerArray, "/viz/vehicle", 1)
        self._path_pub = self.create_publisher(Path, "/viz/truck_reference", latched)
        self._odometry = None
        self._hitch: float | None = None
        self._hitch_s: float | None = None
        self.create_timer(1.0 / float(self.p["rate_hz"]), self._publish_markers)

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1.0e-9

    def _on_odometry(self, msg) -> None:
        self._odometry = msg

    def _on_trailer(self, msg) -> None:
        self._hitch = float(msg.hitch_angle)
        self._hitch_s = self._now_s()

    def _on_trajectory(self, msg) -> None:
        from geometry_msgs.msg import PoseStamped

        path = self._Path()
        path.header = msg.header
        for point in msg.points:
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose = point.pose
            path.poses.append(pose)
        self._path_pub.publish(path)

    def _box(self, marker_id: int, frame: str, x: float, y: float, yaw: float,
             length: float, width: float, rgba: tuple[float, float, float, float]):
        m = self._Marker()
        m.header.frame_id = frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = "agilex", marker_id, self._Marker.CUBE, self._Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, 0.25
        m.pose.orientation = _quaternion(yaw)
        m.scale.x, m.scale.y, m.scale.z = length, width, 0.5
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        return m

    def _publish_markers(self) -> None:
        if self._odometry is None:
            return
        p = self.p
        pose = self._odometry.pose.pose
        x, y, yaw = pose.position.x, pose.position.y, _yaw(pose.orientation)
        frame = self._odometry.header.frame_id or "map"
        markers = self._MarkerArray()
        centre = (float(p["truck_length"]) / 2.0) - float(p["truck_rear_overhang"])
        markers.markers.append(self._box(
            0, frame, x + centre * math.cos(yaw), y + centre * math.sin(yaw), yaw,
            float(p["truck_length"]), float(p["truck_width"]), (0.1, 0.4, 0.9, 0.8),
        ))
        if bool(p["trailer"]):
            fresh = self._hitch_s is not None and self._now_s() - self._hitch_s <= float(
                p["trailer_state_timeout_s"]
            )
            hitch = self._hitch if fresh else 0.0
            yaw2 = yaw - hitch
            hx = x - float(p["hitch_offset"]) * math.cos(yaw)
            hy = y - float(p["hitch_offset"]) * math.sin(yaw)
            length = float(p["trailer_front_overhang"]) + float(p["trailer_wheelbase"]) + float(
                p["trailer_rear_overhang"]
            )
            back = length / 2.0 - float(p["trailer_front_overhang"])
            colour = (0.9, 0.6, 0.1, 0.6) if fresh else (0.9, 0.1, 0.1, 0.5)
            markers.markers.append(self._box(
                1, frame, hx - back * math.cos(yaw2), hy - back * math.sin(yaw2), yaw2,
                length, float(p["trailer_width"]), colour,
            ))
        self._marker_pub.publish(markers)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VizNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
