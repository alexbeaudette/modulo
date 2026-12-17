"""Stationary pose capture and named parking bays for the Hunter and trailer."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import yaml

from .ros import yaw_of


def spots_path(map_name):
    maps = Path(os.environ.get("AGILEX_MAPS") or Path(os.environ.get("AGILEX_STACK_ROOT", ".")) / "maps")
    return maps / map_name / "parking_spots.json"


def map_label(map_name):
    """Keep the map ID visible alongside any description of its parking layout."""
    try:
        label = load_spots(spots_path(map_name), map_name).get("label")
    except (OSError, ValueError):
        return map_name
    return f"{label} · {map_name}" if isinstance(label, str) and label.strip() else map_name


@dataclass(frozen=True)
class ParkingBay:
    corners: tuple
    reference_yaw: float
    heading_only: bool = False

    def __post_init__(self):
        if len(self.corners) != 4 or not np.isfinite(self.corners).all() or not math.isfinite(self.reference_yaw):
            raise ValueError("Expected four finite bay corners and a reference heading")

    @property
    def center(self):
        return np.mean(self.corners, axis=0)

    @property
    def finish_labels(self):
        if not self.heading_only:
            return "Forward in", "Reverse in"
        dx, dy = math.cos(self.reference_yaw), math.sin(self.reference_yaw)
        if abs(dx) >= abs(dy):
            return ("Face left", "Face right") if dx < 0 else ("Face right", "Face left")
        return ("Face down", "Face up") if dy < 0 else ("Face up", "Face down")

    def goal(self, spot, forward):
        """Rotate the whole aligned rig around the bay center, including its axle offset."""
        x, y, yaw = spot["x"], spot["y"], spot["yaw"]
        recorded_forward = math.cos(yaw - self.reference_yaw) > 0
        if forward != recorded_forward:
            x, y = 2 * self.center - (x, y)
            yaw = math.remainder(yaw + math.pi, math.tau)
        return float(x), float(y), yaw


def load_spots(path, map_name):
    data = json.loads(path.read_text())
    if (not isinstance(data, dict) or data.get("map") != map_name or data.get("frame") != "map"
            or not isinstance(data.get("spots"), dict)):
        raise ValueError("Parking spots do not match the selected map")
    for spot in data["spots"].values():
        if spot is None:
            continue
        if (not isinstance(spot, dict) or any(type(spot.get(k)) not in (float, int)
                or not math.isfinite(spot[k]) for k in ("x", "y", "yaw", "front", "rear", "width"))
                or min(spot["front"], spot["rear"], spot["width"]) <= 0):
            raise ValueError("Invalid saved trailer pose or dimensions")
    return data


def store_spot(path, map_name, name, spot):
    # Lock a stable inode across the atomic rename, including simultaneous CLI/GUI captures.
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        data = load_spots(path, map_name)
        if name not in data["spots"] or data["spots"][name] is not None:
            raise ValueError(f"{name} is not an empty spot")
        data["spots"][name] = spot
        contents = json.dumps(data, allow_nan=False, indent=2) + "\n"
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(contents)
        try:
            load_spots(tmp, map_name)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    finally:
        os.close(directory)


def mean_pose(x, y, yaw):
    angle = math.atan2(np.mean(np.sin(yaw)), np.mean(np.cos(yaw)))
    cx, cy = float(np.mean(x)), float(np.mean(y))
    radius = float(np.max(np.hypot(x - cx, y - cy)))
    spread = float(np.max(np.abs(np.arctan2(np.sin(yaw - angle), np.cos(yaw - angle)))))
    if radius > 0.04 or spread > math.radians(1):
        raise ValueError("Pose is drifting. Check localization and hitch feedback, then try again.")
    return cx, cy, angle, radius, spread


def estimate(samples, geometry):
    """Each row is truck rear x, y, heading and measured truck minus trailer heading."""
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite pose or hitch angle")
    x, y, yaw, beta = np.asarray(samples).T
    tx, ty, heading, _, _ = mean_pose(x, y, yaw)
    offset, wheelbase = geometry["l1c"], geometry["l2"]
    angle = yaw - beta
    ax = x - offset * np.cos(yaw) - wheelbase * np.cos(angle)
    ay = y - offset * np.sin(yaw) - wheelbase * np.sin(angle)
    x, y, yaw, radius, spread = mean_pose(ax, ay, angle)
    return dict(x=x, y=y, yaw=yaw, truck=dict(x=tx, y=ty, yaw=heading),
                hitch_rad=float(np.mean(beta)), front=wheelbase + geometry["trailer_front_overhang"],
                rear=geometry["trailer_rear_overhang"], width=geometry["trailer_width"],
                samples=len(samples), max_deviation_m=radius, max_deviation_rad=spread,
                captured_utc=datetime.now(timezone.utc).isoformat())


def timestamp(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def check_session(status, map_name):
    if (status.map != map_name or status.mode != "robot" or not status.trailer
            or status.state != status.OBSERVING or not status.ready):
        raise ValueError(f"Select {map_name}, Robot and Trailer. Stay in Observing with fresh feedback.")


def check_odometry(msg):
    p, twist = msg.pose.pose, msg.twist.twist
    if msg.header.frame_id != "map" or msg.child_frame_id != "base_link":
        raise ValueError("Expected map-frame truck odometry")
    if not (abs(twist.linear.x) < 0.02 and abs(twist.angular.z) < 0.02):
        raise ValueError("Truck moving. Stop and try again.")
    # The localizer inflates this covariance when scan matching is lost.
    if not 0 < msg.pose.covariance[0] <= 0.06**2:
        raise ValueError("Waiting for reliable scan matching. Check localization and retry.")
    q = p.orientation
    if not 0.99 < math.hypot(q.x, q.y, q.z, q.w) < 1.01:
        raise ValueError("Invalid truck orientation")
    return p.position.x, p.position.y, yaw_of(q)


def capture(node, map_name):
    import rclpy
    from agilex_msgs.msg import SessionStatus, TrailerState
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data

    latest = {}
    samples = []
    last_hitch = None
    start = None
    for key, kind, topic in (("session", SessionStatus, "/agilex/session/status"),
                             ("truck", Odometry, "/localization/kinematic_state"),
                             ("hitch", TrailerState, "/vehicle/trailer_state")):
        node.create_subscription(kind, topic, lambda msg, k=key: latest.update({k: msg}),
                                 qos_profile_sensor_data)
    deadline = time.monotonic() + 8
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if len(latest) < 3:
            continue
        status, odom, hitch = latest["session"], latest["truck"], latest["hitch"]
        check_session(status, map_name)
        now = node.get_clock().now().nanoseconds * 1e-9
        t, h = timestamp(odom.header.stamp), timestamp(hitch.stamp)
        if any(not -0.05 <= now - stamp < 0.5 for stamp in (t, h, timestamp(status.stamp))):
            raise ValueError("Stale session, localization or hitch measurement")
        truck = check_odometry(odom)
        if h == last_hitch or abs(t - h) > 0.20:
            continue
        if last_hitch is not None and not 0 < h - last_hitch < 0.5:
            raise ValueError("Hitch timestamps jumped during capture")
        last_hitch = h
        if start is None:
            start = h
        samples.append((*truck, hitch.hitch_angle))
        if h - start >= 2 and len(samples) >= 12:
            return samples
    raise ValueError("No steady 2 s sample. Check the session, localization and hitch feedback.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map")
    parser.add_argument("name")
    args = parser.parse_args()
    import rclpy
    from ament_index_python.packages import get_package_share_directory

    path = spots_path(args.map)
    try:
        if load_spots(path, args.map)["spots"][args.name] is not None:
            raise ValueError(f"{args.name} is already marked")
        config = Path(get_package_share_directory("cpp_v5_planner")) / "config/cpp_v5_planner.param.yaml"
        geometry = yaml.safe_load(config.read_text())["/**"]["ros__parameters"]
        rclpy.init(args=[])
        try:
            node = rclpy.create_node("mark_parking_spot")
            try:
                spot = estimate(capture(node, args.map), geometry)
            finally:
                node.destroy_node()
        finally:
            rclpy.shutdown()
        store_spot(path, args.map, args.name, spot)
    except (ValueError, KeyError, OSError, yaml.YAMLError) as error:
        parser.exit(1, f"Could not mark {args.name}: {error}\n")
    print(f"{args.name} saved at ({spot['x']:.3f}, {spot['y']:.3f}) m, "
          f"{math.degrees(spot['yaw']):.2f}°, hitch {math.degrees(spot['hitch_rad']):.2f}°")


if __name__ == "__main__":
    main()
