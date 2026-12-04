"""Planar map <- ground-aligned sensor registration for pedestrian display.

Coordinates are metres. A rigid fit estimates yaw and translation, never scale
or reflection. It assumes both frames have parallel vertical axes.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

SCHEMA = "agilex.pedestrian_alignment.v1"


@dataclass(frozen=True)
class Alignment:
    map_name: str
    source_frame: str
    x: float
    y: float
    yaw: float
    rmse_m: float
    max_error_m: float
    method: str = "point_pairs"
    physical_validation: str = "not_performed"

    def apply(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return points @ np.array([[c, s], [-s, c]]) + [self.x, self.y]

    def matches(self, map_name, source_frame):
        return self.map_name == map_name and self.source_frame == source_frame

    def as_dict(self):
        return dict(schema=SCHEMA, target_frame="map", **vars(self))


def load_alignment(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA or data.get("target_frame") != "map":
        raise ValueError("Expected a pedestrian map alignment file")
    for name in ("map_name", "source_frame"):
        if not isinstance(data.get(name), str) or not data[name].strip():
            raise ValueError("Alignment needs a map name and source frame")
    for name in ("x", "y", "yaw", "rmse_m", "max_error_m"):
        value = data.get(name)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Alignment values must be finite numbers")
    if data["rmse_m"] < 0 or data["max_error_m"] < data["rmse_m"]:
        raise ValueError("Invalid alignment error measurements")
    method = data.get("method", "point_pairs")
    validation = data.get("physical_validation", "not_performed")
    if not isinstance(method, str) or validation not in ("not_performed", "verified"):
        raise ValueError("Invalid alignment method or physical validation status")
    required = ("map_name", "source_frame", "x", "y", "yaw", "rmse_m", "max_error_m")
    return Alignment(**{name: data[name] for name in required}, method=method, physical_validation=validation)


def store_map_alignment(source, destination, map_name):
    """Keep the original registration bytes/validation metadata beside the map."""
    alignment = load_alignment(source)
    if alignment.map_name != map_name:
        raise ValueError(f"Alignment is for {alignment.map_name}, not {map_name}")
    destination = Path(destination)
    if Path(source).resolve() == destination.resolve():
        return destination
    raw = Path(source).read_bytes()
    _write_alignment(destination, raw)
    return destination


def verify_map_alignment(source, destination, map_name, map_file):
    """Record the operator's physical check without changing fit or provenance."""
    alignment = load_alignment(source)
    if alignment.map_name != map_name:
        raise ValueError("Loaded alignment does not match the selected map")
    data = json.loads(Path(source).read_text())
    data['physical_validation'] = 'verified'
    data['physical_validation_record'] = dict(
        basis='operator_confirmation', recorded_at=datetime.now(timezone.utc).isoformat(),
        statement='Operator confirmed in the app that mapped person positions were checked against physical positions in the lab.',
        independently_measured_error_bound_m=None,
        map_sha256=hashlib.sha256(Path(map_file).read_bytes()).hexdigest())
    destination = Path(destination)
    _write_alignment(destination, (json.dumps(data, indent=2, allow_nan=False) + '\n').encode('utf-8'))
    return destination


def _write_alignment(destination, raw):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.pedestrian_alignment-', delete=False) as out:
            temporary = Path(out.name)
            out.write(raw)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def fit_alignment(pairs, map_name, source_frame="ground_aligned_3", max_error_m=0.25):
    """Fit rows [sensor_x, sensor_y, map_x, map_y] using measured correspondences.

    Require three spread-out, noncollinear points to help catch bad pairings.
    The residual limit is a display calibration check, not a control guarantee.
    """
    pairs = np.asarray(pairs, dtype=float)
    if pairs.ndim != 2 or pairs.shape[0] < 3 or pairs.shape[1] != 4 or not np.isfinite(pairs).all():
        raise ValueError("Supply at least three finite rows: sensor_x,sensor_y,map_x,map_y")
    if not map_name.strip() or not source_frame.strip():
        raise ValueError("Specify the selected map name and sensor frame")
    if not math.isfinite(max_error_m) or max_error_m <= 0:
        raise ValueError("Maximum error must be positive and finite")
    source, target = pairs[:, :2], pairs[:, 2:]
    a, b = source - source.mean(axis=0), target - target.mean(axis=0)
    for points in (a, b):
        if np.linalg.svd(points, compute_uv=False)[-1] < 0.1:
            raise ValueError("Choose points spread over the scene, away from a single line")
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.diag([1., np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt  # row-vector rotation, constrained to det +1
    translation = target.mean(axis=0) - source.mean(axis=0) @ rotation
    errors = np.linalg.norm(source @ rotation + translation - target, axis=1)
    if errors.max() > max_error_m:
        raise ValueError(f"Point mismatch: maximum error {errors.max():.3f} m exceeds {max_error_m:.3f} m")
    return Alignment(map_name, source_frame, float(translation[0]), float(translation[1]),
                     math.atan2(rotation[0, 1], rotation[0, 0]),
                     float(np.sqrt(np.mean(errors ** 2))), float(errors.max()))
