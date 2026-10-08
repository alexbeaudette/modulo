"""Lanelet-free lab map: one parking_lot polygon over the real free floor.

Free floor = cells at least CLEARANCE from any point-cloud wall point, inside a
region of interest (the existing lanelet grown by ROI_GROW metres, so unscanned
space beyond openings is not taken as floor), connected to the start pose.
Its outer boundary becomes a parking_lot polygon; enclosed obstacles become
obstacle polygons. Coordinates are written as local_x/local_y (Local projector).
"""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt, label
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from planner.lanelet2_map import load_lanelet2_map, rasterize

src_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
CLEARANCE, ROI_GROW = float(sys.argv[3]), float(sys.argv[4])
RES = 0.05

with open(src_dir / "pointcloud_map.pcd", "rb") as f:
    head = b""
    while not head.endswith(b"DATA binary\n"):
        head += f.readline()
    pts = np.frombuffer(f.read(), dtype=np.float32).reshape(-1, 3)
walls = pts[pts[:, 2] > np.percentile(pts[:, 2], 2) + 0.05]

lanes = load_lanelet2_map(src_dir / "lanelet2_map.osm")
grid = rasterize(lanes, RES, padding=ROI_GROW + 1.0)
x0, y0, H, W = grid.origin_x, grid.origin_y, grid.height, grid.width
lane_mask = grid.data == 0
roi = binary_dilation(lane_mask, structure=np.ones((3, 3)), iterations=int(round(ROI_GROW / RES)))

occ = np.zeros((H, W), bool)
ix = ((walls[:, 0] - x0) / RES).astype(int)
iy = ((walls[:, 1] - y0) / RES).astype(int)
ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
occ[iy[ok], ix[ok]] = True
occ = binary_closing(occ, structure=np.ones((3, 3)), iterations=2)   # pinholes between sparse points
free = (distance_transform_edt(~occ) * RES >= CLEARANCE) & roi
labels, _ = label(free)
start = labels[int((0.0 - y0) / RES), int((0.0 - x0) / RES)]
if start == 0:
    raise SystemExit("start pose (0, 0) is not on the free floor")
region = labels == start
print(f"free floor {region.sum() * RES * RES:.1f} m2 (lanelet {lane_mask.sum() * RES * RES:.1f} m2)")


def simplify(points, tolerance):
    """Douglas-Peucker on a closed ring."""
    pts_ = np.asarray(points)
    if len(pts_) < 4:
        return pts_
    keep = np.zeros(len(pts_), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts_) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg = pts_[b] - pts_[a]
        rel = pts_[a + 1:b] - pts_[a]
        norm = np.hypot(*seg)
        d = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / norm if norm > 0 else np.hypot(rel[:, 0], rel[:, 1])
        i = int(np.argmax(d))
        if d[i] > tolerance:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return pts_[keep]


def area(ring):
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


padded = np.pad(region.astype(float), 1)
fig = plt.figure()
cs = plt.contour((np.arange(W + 2) - 1 + 0.5) * RES + x0, (np.arange(H + 2) - 1 + 0.5) * RES + y0, padded, levels=[0.5])
rings = [seg for seg in cs.allsegs[0] if len(seg) >= 4]
plt.close(fig)
rings.sort(key=lambda r: -abs(area(r)))
outer = simplify(rings[0], 0.05)
holes = [simplify(r, 0.05) for r in rings[1:] if abs(area(r)) >= 0.05]
print(f"outer polygon {len(outer)} vertices, {len(holes)} enclosed obstacle(s)")

osm = ET.Element("osm", version="0.6", generator="make_parking_map")
ET.SubElement(osm, "MetaInfo", format_version="1", map_version="1")
next_id = [1]


def node(x, y):
    nid = str(next_id[0]); next_id[0] += 1
    n = ET.SubElement(osm, "node", id=nid, lat="0", lon="0")
    for k, v in (("local_x", f"{x:.4f}"), ("local_y", f"{y:.4f}"), ("ele", "-0.5")):
        ET.SubElement(n, "tag", k=k, v=v)
    return nid


def polygon(ring, kind):
    ring = ring[:-1] if np.allclose(ring[0], ring[-1]) else ring
    refs = [node(x, y) for x, y in ring]
    w = ET.SubElement(osm, "way", id=str(100000 + next_id[0])); next_id[0] += 1
    for r in refs + refs[:1]:
        ET.SubElement(w, "nd", ref=r)
    for k, v in (("type", kind), ("area", "yes")):
        ET.SubElement(w, "tag", k=k, v=v)


polygon(outer, "parking_lot")
for hole in holes:
    polygon(hole, "obstacle")
out_dir.mkdir(parents=True, exist_ok=True)
ET.ElementTree(osm).write(out_dir / "lanelet2_map.osm", encoding="UTF-8", xml_declaration=True)

fig, ax = plt.subplots(figsize=(8, 10), dpi=90)
ax.scatter(walls[::4, 0], walls[::4, 1], s=0.15, c="k", alpha=0.45, label="point-cloud walls")
lr = np.vstack([lanes.drivable[0], lanes.drivable[0][:1]])
ax.plot(lr[:, 0], lr[:, 1], "--", color="tab:blue", lw=1, label="old lanelet")
o = np.vstack([outer, outer[:1]])
ax.fill(o[:, 0], o[:, 1], color="tab:green", alpha=0.25, label="new parking_lot")
ax.plot(o[:, 0], o[:, 1], "-", color="tab:green", lw=1.2)
for h in holes:
    ax.fill(h[:, 0], h[:, 1], color="tab:red", alpha=0.5)
ax.plot(0, 0, "ro", label="start (map origin)")
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=8)
ax.set_xlim(o[:, 0].min() - 1.5, o[:, 0].max() + 1.5); ax.set_ylim(o[:, 1].min() - 1.5, o[:, 1].max() + 1.5)
ax.set_title(f"lab as one parking region: >= {CLEARANCE} m from walls")
fig.savefig(out_dir / "preview.png", bbox_inches="tight")
