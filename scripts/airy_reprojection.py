"""Recover SDK-calibrated Airy coordinates from legacy point-cloud recordings.

The original Python driver applied DIFOP horizontal corrections in degrees to
azimuths stored in hundredths of a degree. The raw packet's channel ID is not
in PointCloud2, but each Airy channel has a unique vertical angle. Infer the
channel from vertical angle, then invert the lens-offset projection exactly.
The map builder uses this only for explicitly identified old recordings.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class AiryLegacyReprojection:
    def __init__(self, calibration_file):
        data = json.loads(Path(calibration_file).read_text())
        self.vertical_deg = np.asarray(data["vertical_angle_deg"], dtype=np.float64)
        self.horizontal_deg = np.asarray(data["horizontal_angle_deg"], dtype=np.float64)
        if (self.vertical_deg.shape != (96,) or self.horizontal_deg.shape != (96,)
                or not np.isfinite(self.vertical_deg).all() or not np.isfinite(self.horizontal_deg).all()
                or np.min(np.diff(np.sort(self.vertical_deg))) < .5):
            raise ValueError("Airy calibration needs 96 distinct finite vertical and horizontal angles")
        self.legacy_scale = float(data["legacy_horizontal_scale"])
        self.corrected_scale = float(data["corrected_horizontal_scale"])
        if self.legacy_scale != .01 or self.corrected_scale != 1.:
            raise ValueError("Unexpected Airy horizontal calibration version")

    def __call__(self, points):
        source = np.asarray(points, dtype=np.float64)
        if source.ndim != 2 or source.shape[1] != 3:
            raise ValueError("Expected Nx3 Airy points")
        if not len(source):
            return source.copy()
        lens = np.hypot(.0108, .00375)
        radial = np.hypot(source[:, 0], source[:, 1])
        up = source[:, 2] - .06056
        vertical_guess = np.rad2deg(np.arctan2(up, np.maximum(0., radial - lens)))
        channel = np.argmin(np.abs(vertical_guess[:, None] - self.vertical_deg[None, :]), axis=1)
        correction = self.horizontal_deg[channel]
        old_angle = np.deg2rad(correction * self.legacy_scale)
        new_angle = np.deg2rad(correction * self.corrected_scale)
        longitudinal = -lens * np.cos(old_angle) + np.sqrt(
            np.maximum(0., radial * radial - (lens * np.sin(old_angle)) ** 2))
        old_vector = longitudinal * np.exp(1j * old_angle) + lens
        azimuth = np.arctan2(-source[:, 1], source[:, 0]) - np.angle(old_vector)
        new_vector = np.exp(1j * azimuth) * (longitudinal * np.exp(1j * new_angle) + lens)
        return np.column_stack((new_vector.real, -new_vector.imag, source[:, 2]))
