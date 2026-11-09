#!/usr/bin/env python3
"""Read local ROS 2 bags directly; no replay, CAN access, or ROS node graph.

KISS-ICP supplies LiDAR motion measurements. Wheel speed and IMU yaw rate
are fused with those measurements before rebuilding the cloud. Observed free
floor becomes a green V5 parking region with wall outlines and a metre scale.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import math
from pathlib import Path
import tempfile
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def message_stamp(message, received, source):
    """Use host-clock acquisition stamps without confusing recorder queue delays with gaps."""
    if source == "receive":
        return received
    if source != "header":
        raise ValueError(f"Unknown timestamp source: {source}")
    stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
    if stamp <= 0 or abs(stamp - received) > 2_000_000_000:
        raise ValueError("Sensor header timestamp is not on the recorder clock (within 2 s). "
                         "Use timestamp_source: receive for legacy/device-clock bags.")
    return stamp


def read_motion(bag, config):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu
    from mapping_fusion import decode_legacy_frame

    reader = open_bag(bag)
    types = {item.name: item.type for item in reader.get_all_topics_and_types()}
    imu_topic = next((topic for topic in config["imu_topics"] if types.get(topic) == "sensor_msgs/msg/Imu"), None)
    wheel_topic = next((topic for topic in config["wheel_topics"] if types.get(topic) in
                        ("agilex_msgs/msg/VelocityReport", "can_msgs/msg/Frame")), None)
    if not imu_topic or not wheel_topic:
        raise ValueError("Mapping requires LiDAR, IMU and wheel-speed coverage. Missing IMU or wheel topic; run inspect.")
    raw_can = types[wheel_topic] == "can_msgs/msg/Frame"
    source = config.get("timestamp_source", "auto")
    if source == "auto":
        source = "receive" if raw_can else "header"
    if source not in ("receive", "header") or (raw_can and source == "header"):
        raise ValueError("timestamp_source must be auto, receive, or header (header requires VelocityReport)")
    if raw_can:
        expected = ["std_msgs/Header header", "uint32 id", "uint8 dlc", "uint8[8] data", "uint8 err", "uint8 rtr", "uint8 eff"]
        definitions = reader.get_all_message_definitions() if hasattr(reader, "get_all_message_definitions") else []
        definition = next((item.encoded_message_definition for item in definitions if item.topic_type == "can_msgs/msg/Frame"), None)
        lines = [line.split("#", 1)[0].strip() for line in (definition or "").splitlines()]
        lines = [line for line in lines if line]
        if lines[:7] != expected:
            raise ValueError("Raw CAN bag schema is unknown; this adapter supports the old AgileX Frame layout only")
        sys.path.insert(0, str(ROOT / "src/vehicle/agilex_vehicle"))
        from agilex_vehicle.hunter_protocol import Calibration, decode_motion_state, ID_MOTION_STATE
        calibration = Calibration()
    else:
        from agilex_msgs.msg import VelocityReport
    import rosbag2_py
    reader.set_filter(rosbag2_py.StorageFilter(topics=[imu_topic, wheel_topic]))
    imu_rotation = extrinsic(dict(lidar_xyz_m=[0, 0, 0], lidar_rpy_rad=config["imu_rpy_rad"]))[:3, :3]
    wheel, gyro, wheel_yaw = [], [], []
    while reader.has_next():
        topic, raw, stamp = read_next(reader)
        if topic == imu_topic:
            message = deserialize_message(raw, Imu)
            vector = [message.angular_velocity.x, message.angular_velocity.y, message.angular_velocity.z]
            gyro.append((message_stamp(message, stamp, source), float((imu_rotation @ vector)[2])))
        elif raw_can:
            frame = decode_legacy_frame(raw)
            if frame is not None and frame[0] == ID_MOTION_STATE and len(frame[1]) == 8:
                speed, _ = decode_motion_state(frame[1], calibration)
                wheel.append((stamp, speed))
        else:
            message = deserialize_message(raw, VelocityReport)
            wheel.append((message_stamp(message, stamp, source), float(message.longitudinal_velocity)))
            wheel_yaw.append((message_stamp(message, stamp, source), float(message.heading_rate)))
    correction = config.get("wheel_velocity_remap")
    if correction:
        if raw_can:
            raise ValueError("Differential encoder correction requires recorded VelocityReport messages")
        from mapping_fusion import remap_differential_velocity
        corrected_wheel, corrected_yaw = [], []
        for (stamp, speed), (yaw_stamp, yaw_rate) in zip(wheel, wheel_yaw):
            if stamp != yaw_stamp:
                raise ValueError("Encoder speed and yaw timestamps do not match")
            speed, yaw_rate = remap_differential_velocity(speed, yaw_rate, **correction)
            corrected_wheel.append((stamp, speed))
            corrected_yaw.append((stamp, yaw_rate))
        wheel, wheel_yaw = corrected_wheel, corrected_yaw
    return wheel, gyro, dict(imu_topic=imu_topic, wheel_topic=wheel_topic, timestamp_source=source,
                             wheel_source="Hunter motion-state encoder speed" if raw_can else "VelocityReport encoder speed",
                             wheel_calibration_corrected=bool(correction)), wheel_yaw


def open_bag(path, topics=None):
    import rosbag2_py

    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise ValueError(f"Bag does not exist: {path}")
    metadata = path / "metadata.yaml" if path.is_dir() else None
    storage = path.suffix.lstrip(".") if path.is_file() else ""
    if metadata and metadata.is_file():
        storage = yaml.safe_load(metadata.read_text())["rosbag2_bagfile_information"]["storage_identifier"]
    if storage == "db3":
        storage = "sqlite3"
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id=storage),
                rosbag2_py.ConverterOptions("", ""))
    if topics:
        reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    return reader


def read_next(reader):
    if hasattr(reader, "read_next_ext"):
        topic, data, received, _sent = reader.read_next_ext()
        return topic, data, received
    return reader.read_next()


def inspect_bag(path):
    reader = open_bag(path)
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    stats = {}
    while reader.has_next():
        topic, data, stamp = read_next(reader)
        item = stats.setdefault(topic, {"count": 0, "first": stamp, "last": stamp, "gaps": []})
        if item["count"]:
            item["gaps"].append((stamp - item["last"]) / 1e9)
        item["last"] = stamp
        item["count"] += 1
        if item["count"] == 1 and types[topic] == "sensor_msgs/msg/PointCloud2":
            from rclpy.serialization import deserialize_message
            from sensor_msgs.msg import PointCloud2
            msg = deserialize_message(data, PointCloud2)
            item["frame"] = msg.header.frame_id
            item["fields"] = [f.name for f in msg.fields]
    print("Actual message coverage (receive timestamps):")
    for topic, item in sorted(stats.items()):
        span = (item["last"] - item["first"]) / 1e9
        gap = max(item["gaps"], default=0)
        rate = (item["count"] - 1) / span if span else 0
        print(f"{topic}: {item['count']} messages, {span:.2f} s, {rate:.2f} Hz, max gap {gap:.3f} s")
        if "frame" in item:
            print(f"  frame={item['frame']!r}, fields={item['fields']}")
    return stats


def extrinsic(config):
    roll, pitch, yaw = config["lidar_rpy_rad"]
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    transform = np.eye(4)
    transform[:3, :3] = rz @ ry @ rx
    transform[:3, 3] = config["lidar_xyz_m"]
    return transform


def transform_points(pose, points):
    return points @ pose[:3, :3].T + pose[:3, 3]


def filter_cloud(points, config, trailer=False):
    points = points[np.isfinite(points).all(axis=1)]
    distance = np.linalg.norm(points, axis=1)
    points = points[(distance >= config["min_range_m"]) & (distance <= config["max_range_m"])]
    points = transform_points(extrinsic(config), points)
    x0, x1, y0, y1, z0, z1 = config["truck_box_m"]
    inside = ((points[:, 0] >= x0) & (points[:, 0] <= x1)
              & (points[:, 1] >= y0) & (points[:, 1] <= y1)
              & (points[:, 2] >= z0) & (points[:, 2] <= z1))
    if trailer:
        inside |= ((points[:, 0] < 0) & (np.linalg.norm(points[:, :2], axis=1)
                                        < config["trailer_exclusion_radius_m"]))
    return np.ascontiguousarray(points[~inside], dtype=np.float64)


def filter_operator_returns(points, config, elapsed_s, remaining_s):
    """Exclude the laptop operator near the truck during recording start/stop."""
    radius = config.get("operator_exclusion_radius_m", 0.0)
    window = config.get("operator_window_s", 0.0)
    if not all(np.isfinite(value) and value >= 0 for value in (radius, window)):
        raise ValueError("Operator exclusion radius and window must be finite and nonnegative")
    if radius > 0 and window > 0 and min(elapsed_s, remaining_s) <= window:
        points = points[np.linalg.norm(points[:, :2], axis=1) > radius]
    return points


class VoxelCloud:
    """One representative per map voxel; memory scales with mapped area."""
    def __init__(self, resolution):
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("map_voxel_m must be positive")
        self.resolution = resolution
        self.cells = {}

    def add(self, points):
        keys = np.floor(points / self.resolution).astype(np.int64)
        _, indexes = np.unique(keys, axis=0, return_index=True)
        for index in indexes:
            self.cells.setdefault(tuple(keys[index]), points[index].astype(np.float32))

    def points(self):
        return np.asarray(list(self.cells.values()), dtype=np.float32).reshape(-1, 3)


def write_pcd(path, points):
    points = np.asarray(points, dtype="<f4")
    header = ("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
              f"COUNT 1 1 1\nWIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
              f"POINTS {len(points)}\nDATA binary\n")
    with Path(path).open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(points.tobytes())


def mapping_config(config_path, bag, vehicle_profile=None):
    """Use recorded calibration, or an explicit correction without editing a bag."""
    config = yaml.safe_load(Path(config_path).read_text())
    bag = Path(bag).expanduser().resolve()
    snapshot = (bag if bag.is_dir() else bag.parent) / "vehicle_profile.json"
    calibration = Path(vehicle_profile).expanduser().resolve() if vehicle_profile else snapshot
    if vehicle_profile or snapshot.is_file():
        sys.path.insert(0, str(ROOT / "src/bringup/agilex_bringup"))
        from agilex_bringup.vehicle_profiles import load_profile, mapping_parameters
        from agilex_bringup.vehicle_runtime import driver_settings
        profile = load_profile(calibration)
        for key, value in mapping_parameters(profile).items():
            if isinstance(value, dict):
                config.setdefault(key, {}).update(value)
            else:
                config[key] = value
        config["vehicle_profile_path"] = str(calibration)
        # Store the applied snapshot in map metadata too, so later edits to a
        # profile path cannot change the provenance of an exported map.
        config["vehicle_profile"] = profile
        lidar = next((sensor for sensor in profile["sensors"] if sensor["type"] == "airy"), None)
        if lidar is not None:
            config["lidar_projection_version"] = lidar.get("lidar_projection_version", "legacy_airy_horizontal")
        if vehicle_profile:
            config["recorded_vehicle_profile_path"] = str(snapshot) if snapshot.is_file() else None
            if profile["kinematics"] == "differential":
                if not snapshot.is_file():
                    raise ValueError("Differential calibration correction needs the recording's vehicle_profile.json")
                recorded = load_profile(snapshot)
                if recorded["kinematics"] != "differential":
                    raise ValueError("Cannot apply a differential calibration to a different vehicle kinematics model")
                def motion_settings(p):
                    settings = driver_settings(p["hardware"])
                    return {"track_width": p["geometry"]["track_width"], **{key: settings[key] for key in
                        ("swap_wheels", "left_feedback_sign", "right_feedback_sign")}}
                previous, current = motion_settings(recorded), motion_settings(profile)
                if previous != current:
                    config["wheel_velocity_remap"] = {"recorded": previous, "corrected": current}
                old_lidar = next((sensor for sensor in recorded["sensors"] if sensor["type"] == "airy"), None)
                if lidar and old_lidar and (config["lidar_projection_version"] !=
                                            old_lidar.get("lidar_projection_version", "legacy_airy_horizontal")):
                    if config["lidar_projection_version"] != "sdk_horizontal_0.01deg":
                        raise ValueError("Unsupported Airy point-cloud projection correction")
                    config["lidar_reprojection_calibration_file"] = str(
                        ROOT / "config/calibrations/airy_horizontal_2026-11-04.json")
    return config


def create_map(args):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    try:
        from kiss_icp.config import KISSConfig
        from kiss_icp.kiss_icp import KissICP
    except ImportError as error:
        raise ValueError("Install the optional backend: ./scripts/install_mapping_deps.sh") from error
    config = mapping_config(args.config, args.bag, getattr(args, "vehicle_profile", None))
    from airy_reprojection import AiryLegacyReprojection
    reproject = (AiryLegacyReprojection(config["lidar_reprojection_calibration_file"])
                 if config.get("lidar_reprojection_calibration_file") else None)
    topic = args.topic or config["topic"]
    name = Path(args.name)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Use a relative name under maps/generated (no '..')")
    output = ROOT / "maps" / "generated" / name
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    wheel, gyro, sensor_report, wheel_yaw = read_motion(args.bag, config)
    reader = open_bag(args.bag, [topic])
    topics = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topics.get(topic) != "sensor_msgs/msg/PointCloud2":
        raise ValueError(f"No PointCloud2 on {topic}; run map.sh inspect first")
    kiss_config = KISSConfig()
    kiss_config.data.min_range = config["min_range_m"]
    kiss_config.data.max_range = config["max_range_m"]
    kiss_config.data.deskew = False  # old XYZI bags have no per-point acquisition times
    kiss_config.mapping.voxel_size = config["registration_voxel_m"]
    kiss_config.registration.max_num_threads = 4
    odometry = KissICP(kiss_config)
    poses, frames = [], set()
    first_stamp = last_stamp = None
    distance = 0.0
    while reader.has_next() and (args.max_scans is None or len(poses) < args.max_scans):
        _, data, stamp = read_next(reader)
        msg = deserialize_message(data, PointCloud2)
        stamp = message_stamp(msg, stamp, sensor_report["timestamp_source"])
        if last_stamp is not None:
            gap = (stamp - last_stamp) / 1e9
            if gap <= 0 or gap > config["max_scan_gap_s"]:
                raise ValueError(f"Scan timestamp discontinuity ({gap:.3f} s). Split the bag into continuous runs.")
        frames.add(msg.header.frame_id)
        if len(frames) > 1:
            raise ValueError(f"Sensor frame changed during recording: {frames}")
        records = point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True).reshape(-1)
        points = np.column_stack([records[field] for field in ("x", "y", "z")])
        if reproject is not None:
            points = reproject(points)
        points = filter_cloud(points, config, args.trailer)
        if len(points) < 100:
            raise ValueError(f"Scan {len(poses)} has only {len(points)} usable points")
        corrected, _ = odometry.register_frame(points, np.empty(0))
        pose = np.asarray(odometry.last_pose).copy()
        if not np.isfinite(pose).all():
            raise ValueError("Non-finite registration pose")
        if poses:
            previous = poses[-1][1]
            step = np.linalg.norm(pose[:3, 3] - previous[:3, 3])
            rotation = previous[:3, :3].T @ pose[:3, :3]
            angle = math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
            if step > config["max_pose_step_m"] or angle > config["max_pose_step_rad"]:
                raise ValueError(f"Registration jump at scan {len(poses)}: {step:.2f} m / {angle:.2f} rad")
            distance += float(step)
        poses.append((stamp, pose))
        first_stamp = stamp if first_stamp is None else first_stamp
        last_stamp = stamp
        if len(poses) % 50 == 0:
            print(f"LiDAR registration: {len(poses)} scans, {distance:.1f} m estimated travel", flush=True)
    if len(poses) < 2:
        raise ValueError("Need at least two usable scans")
    from mapping_fusion import fuse_trajectory
    from parking_map import make_floor_map, export_parking_map
    fused, fusion_report = fuse_trajectory([stamp for stamp, _ in poses], [pose for _, pose in poses],
                                           wheel, gyro, config["fusion"], wheel_yaw=wheel_yaw or None)
    fusion_report.update(sensor_report)
    lidar_poses = poses
    poses = [(stamp, pose) for (stamp, _), pose in zip(poses, fused)]
    print(f"Fused all three sensors: {fusion_report['fused_distance_m']:.2f} m, "
          f"gyro bias {fusion_report['gyro_bias_radps']:.5f} rad/s", flush=True)

    def scans():
        reader = open_bag(args.bag, [topic])
        index = 0
        while reader.has_next() and index < len(poses):
            _, raw, stamp = read_next(reader)
            message = deserialize_message(raw, PointCloud2)
            stamp = message_stamp(message, stamp, sensor_report["timestamp_source"])
            if stamp != poses[index][0]:
                raise ValueError("Bag ordering changed between mapping passes")
            records = point_cloud2.read_points(message, field_names=("x", "y", "z"), skip_nans=True).reshape(-1)
            points = np.column_stack([records[name] for name in ("x", "y", "z")])
            if reproject is not None:
                points = reproject(points)
            points = filter_cloud(points, config, args.trailer)
            points = filter_operator_returns(points, config, (stamp - first_stamp) / 1e9,
                                             (last_stamp - stamp) / 1e9)
            yield poses[index][1], transform_points(poses[index][1], points)
            index += 1

    cloud = VoxelCloud(config["map_voxel_m"])
    for _, points in scans():
        cloud.add(points)
    floor = make_floor_map(cloud.points(), config["parking"])
    print("Creating observed free-floor boundary and V5 map...", flush=True)
    for pose, points in scans():
        sensor = transform_points(pose, extrinsic(config)[None, :3, 3])[0]
        floor.observe(sensor[:2], points)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Commit only complete artifacts. Failed runs never become selectable maps.
    with tempfile.TemporaryDirectory(prefix=".mapping_", dir=output.parent) as temporary:
        staging = Path(temporary)
        points = cloud.points()
        write_pcd(staging / "pointcloud_full.pcd", points)
        with (staging / "trajectory.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([f"{sensor_report['timestamp_source']}_stamp_ns", "x", "y", "z"]
                            + [f"T{r}{c}" for r in range(4) for c in range(4)])
            for stamp, pose in poses:
                writer.writerow([stamp, *pose[:3, 3], *pose.ravel()])
        np.savez_compressed(staging / "fusion_diagnostics.npz", timestamps_ns=[stamp for stamp, _ in poses],
                            lidar_poses=[pose for _, pose in lidar_poses], fused_poses=fused)
        parking_report = export_parking_map(staging, floor, [pose[:3, 3] for _, pose in poses])
        write_pcd(staging / "pointcloud_map.pcd", floor.walls)
        write_pcd(staging / "walls.pcd", floor.walls)
        report = dict(localization_mode="2d", status="draft_unreviewed", backend="kiss-icp",
                      lidar_projection_version=config.get("lidar_projection_version"),
                      backend_version=importlib.metadata.version("kiss-icp"), source_bag=str(Path(args.bag).resolve()),
                      lidar_topic=topic, recorded_frame=next(iter(frames)), scans=len(poses), points=len(floor.walls),
                      full_cloud_points=len(points),
                      duration_s=(last_stamp-first_stamp)/1e9, estimated_distance_m=fusion_report["fused_distance_m"],
                      origin="first base_link pose, using configured sensor mounting",
                      recording_start=dict(frame="map", x=float(poses[0][1][0, 3]),
                                           y=float(poses[0][1][1, 3]),
                                           yaw=math.atan2(poses[0][1][1, 0], poses[0][1][0, 0])),
                      trailer_filter=args.trailer, deskew=False, loop_closure=False, mapping_config=config,
                      fusion=fusion_report, parking=parking_report)
        (staging / "map_metadata.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
        (staging / "README.md").write_text(
            "# Fused draft parking map\n\nInspect preview.png and trajectory.csv before use. "
            "Verify the recorded sensor mounting against mapping_config in map_metadata.yaml.\n\n"
            "Planar LiDAR/IMU/wheel-speed fusion; no loop closure or per-point deskew. "
            "Green floor is observed free space with wall clearance. Unobserved floor is excluded. "
            "Review lanelet2_map.osm boundaries and obstacles before robot planning.\n")
        staging.rename(output)
    print(f"Created {output}\nPreview: {output / 'preview.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("bag")
    create = commands.add_parser("create")
    create.add_argument("bag")
    create.add_argument("name")
    create.add_argument("--topic")
    create.add_argument("--config", default=str(ROOT / "scripts" / "mapping.yaml"))
    create.add_argument("--vehicle-profile", help="Explicit corrected calibration; preserves the recording's profile")
    create.add_argument("--trailer", action="store_true")
    create.add_argument("--max-scans", type=int)
    args = parser.parse_args()
    if getattr(args, "max_scans", None) is not None and args.max_scans < 2:
        parser.error("--max-scans must be at least 2")
    try:
        inspect_bag(args.bag) if args.command == "inspect" else create_map(args)
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        parser.exit(1, f"Mapping failed: {error}\n")


if __name__ == "__main__":
    main()
