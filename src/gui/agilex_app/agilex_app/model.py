"""The vehicle model seen from above: agilex_description's URDF as filled outlines.

Every visual becomes a convex outline in its link frame: boxes and cylinders
from their dimensions, meshes from the convex hull of their vertices (so the
Hunter keeps its real shape). Placed with each link's TF, the outlines follow
the same steering, wheel and hitch joints as the model in RViz.
"""
from functools import lru_cache
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from urllib.parse import unquote

import numpy as np

COLLADA = "{http://www.collada.org/2005/11/COLLADASchema}"
DEFAULT_COLOR = (0.8, 0.8, 0.8, 1.0)


def origin_matrix(element):
    """4x4 transform of a URDF <origin> (identity when absent)."""
    result = np.eye(4)
    if element is None:
        return result
    roll, pitch, yaw = (float(v) for v in element.get("rpy", "0 0 0").split())
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    result[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                      [-sp, cp * sr, cp * cr]]
    result[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
    return result


def resolve(uri):
    """Filesystem path of a package:// or file:// URI."""
    if uri.startswith("package://"):
        from ament_index_python.packages import get_package_share_directory

        package, _, rest = uri[len("package://"):].partition("/")
        return Path(get_package_share_directory(package)) / unquote(rest)
    return Path(unquote(uri[len("file://"):]) if uri.startswith("file://") else uri)


@lru_cache(maxsize=None)
def mesh_hull(path):
    """Vertices of the 3D convex hull of a COLLADA mesh (enough for its outline from any angle)."""
    from scipy.spatial import ConvexHull

    root = ET.parse(path).getroot()
    chunks = []
    for mesh in root.iter(COLLADA + "mesh"):
        source = mesh.find(f"{COLLADA}vertices/{COLLADA}input[@semantic='POSITION']").get("source")[1:]
        for element in mesh.findall(COLLADA + "source"):
            if element.get("id") == source:
                chunks.append(np.array(element.find(COLLADA + "float_array").text.split(), float).reshape(-1, 3))
    points = np.vstack(chunks)
    return points[ConvexHull(points).vertices]


def shape_points(geometry):
    """Points spanning a URDF <geometry>, in its visual frame."""
    box, cylinder, sphere, mesh = (geometry.find(tag) for tag in ("box", "cylinder", "sphere", "mesh"))
    if box is not None:
        half = np.array([float(v) for v in box.get("size").split()]) / 2.0
        return np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    if cylinder is not None:
        radius, half = float(cylinder.get("radius")), float(cylinder.get("length")) / 2.0
        ring = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
        return np.vstack([np.column_stack([ring, np.full(len(ring), z)]) for z in (-half, half)])
    if sphere is not None:
        radius = float(sphere.get("radius"))
        return np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros(len(angles))])
    if mesh is not None:
        scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
        return mesh_hull(str(resolve(mesh.get("filename")))) * scale
    return np.zeros((0, 3))


def hull2d(points):
    """Convex hull of 2D points, counter-clockwise."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        return points[ConvexHull(points).vertices]
    except (QhullError, ValueError):  # degenerate (flat) outline
        return points


class VehicleModel:
    """Outlines of every visual in a URDF, placed by link transforms."""

    def __init__(self, urdf):
        root = ET.fromstring(urdf)
        materials = {}
        for material in root.findall("material"):
            rgba = material.find("color")
            if rgba is not None:
                materials[material.get("name")] = tuple(float(v) for v in rgba.get("rgba").split())
        self.visuals = []  # (link, 4xN homogeneous points in the link frame, rgba)
        for link in root.findall("link"):
            for visual in link.findall("visual"):
                points = shape_points(visual.find("geometry"))
                if not len(points):
                    continue
                homogeneous = np.vstack([points.T, np.ones(len(points))])
                material = visual.find("material")
                color = DEFAULT_COLOR
                if material is not None:
                    rgba = material.find("color")
                    color = tuple(float(v) for v in rgba.get("rgba").split()) if rgba is not None else \
                        materials.get(material.get("name"), DEFAULT_COLOR)
                self.visuals.append((link.get("name"), origin_matrix(visual.find("origin")) @ homogeneous, color))
        self.links = sorted({link for link, _, _ in self.visuals})

    def outlines(self, transforms):
        """[(link, Nx2 outline in the target frame, rgba)] lowest first, for links with a transform."""
        result = []
        for link, points, color in self.visuals:
            transform = transforms.get(link)
            if transform is None:
                continue
            placed = transform @ points
            result.append((float(placed[2].max()), link, hull2d(placed[:2].T), color))
        result.sort(key=lambda item: item[0])
        return [(link, outline, color) for _, link, outline, color in result]
