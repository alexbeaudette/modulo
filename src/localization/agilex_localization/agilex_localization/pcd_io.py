"""Minimal PCD reader and voxel downsampling, numpy only.

The maps in ``maps/`` are plain ``FIELDS x y z`` clouds written as
``DATA binary``. This reads those (and ``DATA ascii``) without PCL or Open3D,
so the stack has no native point-cloud dependency. ``binary_compressed``
(LZF) is rejected with a clear message rather than half-supported: re-save
such a map uncompressed (CloudCompare, ``pcl_convert_pcd_ascii_binary``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# PCD TYPE/SIZE -> numpy dtype character.
_PCD_DTYPES = {
    ("F", 4): "f4",
    ("F", 8): "f8",
    ("I", 1): "i1",
    ("I", 2): "i2",
    ("I", 4): "i4",
    ("I", 8): "i8",
    ("U", 1): "u1",
    ("U", 2): "u2",
    ("U", 4): "u4",
    ("U", 8): "u8",
}


def load_pcd_xyz(path: str | Path) -> np.ndarray:
    """Return the x, y, z columns of a PCD file as an (N, 3) float64 array.

    Points with a non-finite coordinate are dropped.
    """
    path = Path(path)
    header: dict[str, list[str]] = {}
    with path.open("rb") as stream:
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError(f"{path}: PCD header ended before the DATA line")
            line = raw.decode("ascii", errors="replace").strip()
            if not line or line.startswith("#"):
                continue
            key, *values = line.split()
            header[key.upper()] = values
            if key.upper() == "DATA":
                break
        data_offset = stream.tell()

    fields = header.get("FIELDS")
    if not fields or not {"x", "y", "z"}.issubset(fields):
        raise ValueError(f"{path}: PCD must have x, y and z fields (has {fields})")
    count = int(header["POINTS"][0]) if "POINTS" in header else (
        int(header["WIDTH"][0]) * int(header.get("HEIGHT", ["1"])[0])
    )
    data_kind = header["DATA"][0].lower()

    if data_kind == "ascii":
        table = np.loadtxt(path, skiprows=_count_header_lines(path), ndmin=2)
        columns = _ascii_columns(fields, header)
        xyz = table[:, [columns[name] for name in ("x", "y", "z")]].astype(np.float64)
    elif data_kind == "binary":
        dtype = _binary_dtype(fields, header, path)
        records = np.fromfile(path, dtype=dtype, count=count, offset=data_offset)
        if records.shape[0] != count:
            raise ValueError(f"{path}: expected {count} points, file holds {records.shape[0]}")
        xyz = np.stack([records[name].astype(np.float64) for name in ("x", "y", "z")], axis=1)
    elif data_kind == "binary_compressed":
        raise ValueError(
            f"{path}: DATA binary_compressed is not supported. Re-save the map as "
            "binary or ascii (e.g. CloudCompare, or pcl_convert_pcd_ascii_binary)."
        )
    else:
        raise ValueError(f"{path}: unknown PCD DATA type '{data_kind}'")

    return xyz[np.all(np.isfinite(xyz), axis=1)]


def _binary_dtype(fields: list[str], header: dict[str, list[str]], path: Path) -> np.dtype:
    sizes = [int(s) for s in header["SIZE"]]
    types = header["TYPE"]
    counts = [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
    entries = []
    for index, (name, size, kind, n) in enumerate(zip(fields, sizes, types, counts)):
        char = _PCD_DTYPES.get((kind.upper(), size))
        if char is None:
            raise ValueError(f"{path}: unsupported PCD field type {kind}{size} for '{name}'")
        # Padding fields are often all named "_"; numpy needs unique names.
        unique = name if name != "_" else f"_pad{index}"
        entries.append((unique, "<" + char) if n == 1 else (unique, "<" + char, (n,)))
    return np.dtype(entries)


def _ascii_columns(fields: list[str], header: dict[str, list[str]]) -> dict[str, int]:
    counts = [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
    columns: dict[str, int] = {}
    column = 0
    for name, n in zip(fields, counts):
        columns.setdefault(name, column)
        column += n
    return columns


def _count_header_lines(path: Path) -> int:
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, start=1):
            if raw.decode("ascii", errors="replace").strip().upper().startswith("DATA"):
                return number
    raise ValueError(f"{path}: PCD header has no DATA line")


def voxel_downsample(points: np.ndarray, voxel_m: float) -> np.ndarray:
    """Replace the points in each ``voxel_m`` cube by their centroid.

    Centroids rather than first-point-per-voxel keep the result independent of
    point order and pull wall samples onto the wall's mid-plane, which is what
    the normal estimation and point-to-plane residuals want.
    """
    if voxel_m <= 0.0 or points.shape[0] == 0:
        return points
    keys = np.floor(points / voxel_m).astype(np.int64)
    keys -= keys.min(axis=0)
    extent = keys.max(axis=0) + 1
    linear = (keys[:, 0] * extent[1] + keys[:, 1]) * extent[2] + keys[:, 2]
    _, inverse, counts = np.unique(linear, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((counts.shape[0], 3))
    for axis in range(3):
        sums[:, axis] = np.bincount(inverse, weights=points[:, axis], minlength=counts.shape[0])
    return sums / counts[:, None]
