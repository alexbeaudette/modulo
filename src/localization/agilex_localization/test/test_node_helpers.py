"""Pure helpers in localization_node (needs a sourced ROS environment)."""

from __future__ import annotations

from math import radians

import numpy as np
import pytest

pytest.importorskip("sensor_msgs.msg")

from sensor_msgs.msg import PointCloud2, PointField  # noqa: E402

from agilex_localization.localization_node import _quaternion_from_matrix, xyz_from_cloud  # noqa: E402
from agilex_localization.scan_matcher import pose_from_xyz_yaw  # noqa: E402


def test_xyz_from_mixed_type_cloud():
    """Nebula-style layout: float32 xyz, uint8 intensity, uint16 channel, NaN rows."""
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1"), ("pad", "u1"), ("channel", "<u2")])
    records = np.zeros(4, dtype=dtype)
    records["x"] = [1.0, 2.0, np.nan, 4.0]
    records["y"] = [0.5, 0.5, 0.5, 0.5]
    records["z"] = [0.1, 0.2, 0.3, 0.4]
    records["intensity"] = 7
    msg = PointCloud2()
    msg.height, msg.width = 1, 4
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.UINT8, count=1),
        PointField(name="channel", offset=14, datatype=PointField.UINT16, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = dtype.itemsize
    msg.row_step = dtype.itemsize * 4
    msg.data = records.tobytes()
    xyz = xyz_from_cloud(msg)
    np.testing.assert_allclose(xyz, [[1.0, 0.5, 0.1], [2.0, 0.5, 0.2], [4.0, 0.5, 0.4]], atol=1e-6)


def test_quaternion_from_matrix_matches_yaw():
    for yaw in (0.0, radians(30.0), radians(179.0), radians(-120.0)):
        x, y, z, w = _quaternion_from_matrix(pose_from_xyz_yaw(0.0, 0.0, 0.0, yaw)[:3, :3])
        assert x == pytest.approx(0.0, abs=1e-12) and y == pytest.approx(0.0, abs=1e-12)
        assert abs(z) == pytest.approx(abs(np.sin(yaw / 2.0)))
        assert np.arctan2(2.0 * w * z, 1.0 - 2.0 * z * z) == pytest.approx(yaw)
