"""ROS-free atomic paired-reference validation and conversion."""

import numpy as np
from truck_lqr.reference import truck_rows


def matching_pair(truck, trailer):
    return (
        truck.header.frame_id == trailer.header.frame_id
        and truck.header.stamp == trailer.header.stamp
        and len(truck.points) == len(trailer.poses)
    )


def paired_rows(truck, trailer, backend, yaw_from_quaternion):
    if not matching_pair(truck, trailer):
        raise ValueError(
            "truck/trailer references require identical frame, stamp and point count"
        )
    if not truck.header.frame_id:
        raise ValueError("paired reference requires an explicit world frame")
    data = np.asarray(
        [
            (
                p.pose.position.x,
                p.pose.position.y,
                yaw_from_quaternion(p.pose.orientation),
                p.longitudinal_velocity_mps,
            )
            for p in truck.points
        ],
        dtype=float,
    ).reshape(-1, 4)
    rows = truck_rows(data, backend.config)
    for i, pose in enumerate(trailer.poses):
        if pose.header.frame_id and pose.header.frame_id != trailer.header.frame_id:
            raise ValueError("trailer pose frame differs from paired reference frame")
        rows[i, 3:6] = (
            pose.pose.position.x,
            pose.pose.position.y,
            yaw_from_quaternion(pose.pose.orientation),
        )
    if not np.isfinite(rows).all():
        raise ValueError("paired reference contains nonfinite values")
    gamma = np.arctan2(np.sin(rows[:, 2] - rows[:, 5]), np.cos(rows[:, 2] - rows[:, 5]))
    if np.any(np.abs(gamma) > backend.max_articulation_rad):
        raise ValueError("planned articulation exceeds the physical limit")
    # The pose pair must represent the robot whose gains are being used.
    expected = (
        rows[:, :2]
        - backend.hitch_offset
        * np.column_stack([np.cos(rows[:, 2]), np.sin(rows[:, 2])])
        - backend.trailer_length
        * np.column_stack([np.cos(rows[:, 5]), np.sin(rows[:, 5])])
    )
    if not np.allclose(expected, rows[:, 3:5], rtol=0.0, atol=1e-3):
        raise ValueError(
            "paired axle poses disagree with configured rearward-hitch geometry"
        )
    return rows
