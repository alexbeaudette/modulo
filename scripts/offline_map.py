#!/usr/bin/env python3
"""Read local ROS 2 bags directly; no replay, CAN access, or ROS node graph.

KISS-ICP supplies LiDAR odometry. This wrapper filters the robot, retains a
bounded-resolution global cloud, and writes a map compatible with localization.
It deliberately never infers drivable space or generates a Lanelet map.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import math
from pathlib import Path
import tempfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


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


def make_preview(path, points, positions):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    sample = points[::max(1, len(points) // 80000)]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(sample[:, 0], sample[:, 1], s=0.5, c=sample[:, 2], cmap="viridis", vmin=-0.5, vmax=3)
    positions = np.asarray(positions)
    ax.plot(positions[:, 0], positions[:, 1], color="red", linewidth=1, label="estimated truck path")
    ax.scatter([0], [0], c="black", marker="x", label="initial rear axle")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Draft LiDAR map — inspect drift and duplicated walls")
    ax.axis("equal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def create_map(args):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    try:
        from kiss_icp.config import KISSConfig
        from kiss_icp.kiss_icp import KissICP
    except ImportError as error:
        raise ValueError("Install the optional backend: ./scripts/install_mapping_deps.sh") from error
    config = yaml.safe_load(Path(args.config).read_text())
    topic = args.topic or config["topic"]
    name = Path(args.name)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Use a relative name under maps/generated (no '..')")
    output = ROOT / "maps" / "generated" / name
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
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
    cloud = VoxelCloud(config["map_voxel_m"])
    poses, frames = [], set()
    first_stamp = last_stamp = None
    distance = 0.0
    while reader.has_next() and (args.max_scans is None or len(poses) < args.max_scans):
        _, data, stamp = read_next(reader)
        if last_stamp is not None:
            gap = (stamp - last_stamp) / 1e9
            if gap <= 0 or gap > config["max_scan_gap_s"]:
                raise ValueError(f"Scan timestamp discontinuity ({gap:.3f} s). Split the bag into continuous runs.")
        msg = deserialize_message(data, PointCloud2)
        frames.add(msg.header.frame_id)
        if len(frames) > 1:
            raise ValueError(f"Sensor frame changed during recording: {frames}")
        records = point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True).reshape(-1)
        points = np.column_stack([records[field] for field in ("x", "y", "z")])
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
        cloud.add(transform_points(pose, corrected))
        poses.append((stamp, pose))
        first_stamp = stamp if first_stamp is None else first_stamp
        last_stamp = stamp
        if len(poses) % 50 == 0:
            print(f"{len(poses)} scans, {len(cloud.cells)} map voxels, {distance:.1f} m estimated travel", flush=True)
    if len(poses) < 2:
        raise ValueError("Need at least two usable scans")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Commit only complete artifacts. Failed runs never become selectable maps.
    with tempfile.TemporaryDirectory(prefix=".mapping_", dir=output.parent) as temporary:
        staging = Path(temporary)
        points = cloud.points()
        write_pcd(staging / "pointcloud_map.pcd", points)
        with (staging / "trajectory.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["receive_stamp_ns", "x", "y", "z"] + [f"T{r}{c}" for r in range(4) for c in range(4)])
            for stamp, pose in poses:
                writer.writerow([stamp, *pose[:3, 3], *pose.ravel()])
        report = dict(localization_mode="3d", status="draft_unreviewed", backend="kiss-icp",
                      backend_version=importlib.metadata.version("kiss-icp"), source_bag=str(Path(args.bag).resolve()),
                      lidar_topic=topic, recorded_frame=next(iter(frames)), scans=len(poses), points=len(points),
                      duration_s=(last_stamp-first_stamp)/1e9, estimated_distance_m=distance,
                      origin="first truck rear axle, assuming configured sensor mounting",
                      trailer_filter=args.trailer, deskew=False, loop_closure=False, mapping_config=config)
        (staging / "map_metadata.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
        make_preview(staging / "preview.png", points, [pose[:3, 3] for _, pose in poses])
        (staging / "README.md").write_text(
            "# Draft point-cloud map\n\nInspect preview.png and trajectory.csv before use. "
            "Verify the recorded sensor mounting against mapping_config in map_metadata.yaml.\n\n"
            "LiDAR-only odometry: no loop closure, no IMU/wheel fusion, no per-point deskew. "
            "This map provides localization geometry. V5 also needs separately reviewed lanelet2_map.osm "
            "drivable boundaries; none are inferred here.\n")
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
