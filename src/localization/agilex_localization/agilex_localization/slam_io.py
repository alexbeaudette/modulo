"""ROS-independent scan projection and atomic SLAM occupancy export."""
from pathlib import Path
import re
import tempfile

import numpy as np
import yaml


def project_scan(points, origin, body_box, return_boxes=(), *, min_z=.25, max_z=1.5,
                 range_min=.15, range_max=20., bins=720):
    """Nearest return per angle; empty bins stay unknown (infinity).

    Input points and height/body crops are in base_link. Rays start at the
    LiDAR's x/y mounting position, in a level virtual scanner frame.
    """
    points = np.asarray(points).reshape(-1, 3)
    keep = np.isfinite(points).all(axis=1) & (points[:, 2] >= min_z) & (points[:, 2] <= max_z)
    x0, x1, y0, y1 = body_box
    keep &= ~((points[:, 0] >= x0) & (points[:, 0] <= x1) &
              (points[:, 1] >= y0) & (points[:, 1] <= y1))
    for x0, x1, y0, y1, z0, z1 in return_boxes:
        keep &= ~((points[:, 0] >= x0) & (points[:, 0] <= x1) &
                  (points[:, 1] >= y0) & (points[:, 1] <= y1) &
                  (points[:, 2] >= z0) & (points[:, 2] <= z1))
    xy = points[keep, :2] - np.asarray(origin)
    distances = np.linalg.norm(xy, axis=1)
    valid = (distances >= range_min) & (distances <= range_max)
    angles = np.arctan2(xy[valid, 1], xy[valid, 0])
    indices = np.floor((angles + np.pi) * bins / (2 * np.pi)).astype(int) % bins
    ranges = np.full(bins, np.inf, dtype=np.float32)
    np.minimum.at(ranges, indices, distances[valid])
    return ranges


def occupied_points(data, resolution, origin, z=.5):
    rows, cols = np.nonzero(np.asarray(data) >= 65)
    xy = np.column_stack((cols + .5, rows + .5)) * resolution
    x, y, yaw = origin
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = xy @ rotation.T + [x, y]
    return np.column_stack((xy, np.full(len(xy), z))).astype(np.float32)


def save_map(root, name, data, resolution, origin, profile, *, wall_band=(.25, 1.5)):
    """Write standard map YAML/PGM plus the app's planar wall reference.

    Unknown stays unknown, and occupancy is physical (no baked-in footprint
    inflation). No existing artifact is overwritten, including on failure.
    """
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
        raise ValueError('Use letters, digits, underscores or hyphens for the map name')
    data = np.asarray(data, dtype=np.int16)
    if data.ndim != 2 or not np.isfinite(resolution) or resolution <= 0:
        raise ValueError('Invalid occupancy grid')
    if not np.isfinite(origin).all() or np.any((data < -1) | (data > 100)):
        raise ValueError('Invalid map origin or occupancy values')
    points = occupied_points(data, resolution, origin)
    if len(points) < 20 or not np.any(data == 0):
        raise ValueError('Map needs observed free space and at least 20 occupied cells before saving')
    output = Path(root) / name
    if output.exists():
        raise ValueError(f'Map {name} already exists; choose a new name')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.slam_', dir=output.parent) as temporary:
        staging = Path(temporary)
        image = np.full(data.shape, 205, dtype=np.uint8)
        image[(data >= 0) & (data <= 25)] = 254
        image[data >= 65] = 0
        height, width = data.shape
        (staging / 'map.pgm').write_bytes(f'P5\n{width} {height}\n255\n'.encode() + image[::-1].tobytes())
        metadata = dict(image='map.pgm', resolution=float(resolution), origin=list(map(float, origin)),
                        negate=0, occupied_thresh=.65, free_thresh=.196, mode='trinary')
        for filename in ('map.yaml', 'planning_occupancy.yaml'):
            (staging / filename).write_text(yaml.safe_dump(metadata))
        # The existing planar localizer projects z away; walls need only XY.
        heights = np.arange(wall_band[0], wall_band[1] + resolution / 2, resolution)
        points = np.repeat(points, len(heights), axis=0)
        points[:, 2] = np.tile(heights, len(points) // len(heights))
        header = (f'VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
                  f'WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA binary\n')
        (staging / 'pointcloud_map.pcd').write_bytes(header.encode() + points.astype('<f4').tobytes())
        lidar = next(s for s in profile['sensors'] if s['type'] in ('airy', 'helios') and s.get('connection', {}).get('transport', 'none') != 'none')
        report = dict(backend='slam_toolbox', localization_mode='2d', loop_closure=True,
                      status='draft_unreviewed', parking=dict(wall_band_m=list(wall_band)),
                      lidar_projection_version=lidar.get('lidar_projection_version', 'legacy_airy_horizontal'),
                      points=len(points), resolution_m=float(resolution),
                      note='Occupancy snapshot; continuing the SLAM pose graph is not supported by this export.')
        (staging / 'map_metadata.yaml').write_text(yaml.safe_dump(report))
        import json
        (staging / 'vehicle_profile.json').write_text(json.dumps(profile, indent=2))
        staging.rename(output)
    return output
