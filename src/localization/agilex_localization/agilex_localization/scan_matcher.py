"""Point-to-plane ICP against a static point-cloud map. numpy/scipy only.

This replaces AgileX's NDT scan matcher for this stack. NDT and ICP solve
the same problem here: given a good prior from dead reckoning, find the pose at
which a lidar scan lies on the map's surfaces. Point-to-plane ICP needs only a
KD-tree and per-point normals, both cheap to precompute once for a static map,
so it fits in a few hundred lines of numpy with no native dependency.

Conventions: poses are 4x4 homogeneous transforms ``T_map_base``; scan points
are given in ``base_link``. Updates use a small-angle left perturbation,
``T <- Exp(delta) @ T`` with ``delta = [tx, ty, tz, wx, wy, wz]`` in the map
frame, so the residual Jacobian for a map-frame point ``p`` with
correspondence normal ``n`` is ``[n, p x n]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np
from scipy.spatial import cKDTree

from .pcd_io import voxel_downsample

# Columns of the 6-DoF delta kept in planar (x, y, yaw) mode.
_PLANAR_COLUMNS = np.array([0, 1, 5])


@dataclass(frozen=True)
class MatchResult:
    """Outcome of one alignment.

    ``inlier_ratio`` is the fraction of scan points that ended within
    ``inlier_distance_m`` of a map point *and* within ``inlier_plane_m`` of
    that point's plane: the quantity to gate on. ``rmse`` is the
    point-to-plane RMS over those inliers.
    """

    pose: np.ndarray
    inlier_ratio: float
    rmse: float
    iterations: int
    converged: bool


def pose_from_xyz_yaw(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = _rot_z(yaw)
    pose[:3, 3] = (x, y, z)
    return pose


def yaw_of(pose: np.ndarray) -> float:
    return float(np.arctan2(pose[1, 0], pose[0, 0]))


def transform_points(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ pose[:3, :3].T + pose[:3, 3]


def _rot_z(yaw: float) -> np.ndarray:
    c, s = cos(yaw), sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _exp_se3_left(delta: np.ndarray) -> np.ndarray:
    """Exp of a small twist, as used by the left perturbation.

    Translation is applied as-is rather than through the SE(3) V matrix: the
    increments are millimetres to centimetres, where the difference is far
    below the map resolution.
    """
    rotvec = delta[3:]
    angle = float(np.linalg.norm(rotvec))
    if angle < 1.0e-12:
        rotation = np.eye(3)
    else:
        axis = rotvec / angle
        k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        rotation = np.eye(3) + sin(angle) * k + (1.0 - cos(angle)) * (k @ k)
    step = np.eye(4)
    step[:3, :3] = rotation
    step[:3, 3] = delta[:3]
    return step


def blend_toward(start: np.ndarray, target: np.ndarray, gain: float) -> np.ndarray:
    """Move ``start`` a fraction ``gain`` of the way to ``target`` (both 4x4).

    The correction ``E = target @ inv(start)`` is scaled in its axis-angle
    form, so ``gain=1`` returns ``target`` and ``gain=0`` returns ``start``.
    """
    if gain >= 1.0:
        return target.copy()
    error = target @ np.linalg.inv(start)
    rotation = error[:3, :3]
    angle = float(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1.0e-9:
        rotvec = np.zeros(3)
    else:
        axis = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
        rotvec = axis / (2.0 * sin(angle)) * angle
    partial = _exp_se3_left(np.concatenate([gain * error[:3, 3], gain * rotvec]))
    return _orthonormalize(partial @ start)


def _orthonormalize(pose: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(pose[:3, :3])
    fixed = pose.copy()
    fixed[:3, :3] = u @ vt
    return fixed


class ScanMatcher:
    """A downsampled map with normals, and ICP against it.

    Parameters are physical, not iteration counts, wherever possible:
    ``map_voxel_m`` sets the map density, ``normal_k``/``normal_max_radius_m``
    how normals are estimated (a point whose k-th neighbour is farther than the
    radius sits on a sparse edge and has no trustworthy plane, so it is left
    out of the correspondence tree).
    """

    def __init__(
        self,
        map_points: np.ndarray,
        map_voxel_m: float = 0.2,
        normal_k: int = 12,
        normal_max_radius_m: float = 1.0,
        max_correspondence_schedule_m: tuple[float, ...] = (1.5, 0.8, 0.4),
        max_iterations_per_stage: int = 10,
        huber_delta_m: float = 0.1,
        inlier_distance_m: float = 0.4,
        inlier_plane_m: float = 0.1,
        convergence_translation_m: float = 1.0e-3,
        convergence_rotation_rad: float = 1.0e-3,
    ) -> None:
        dense = voxel_downsample(np.asarray(map_points, dtype=np.float64), map_voxel_m)
        normals, valid = _estimate_normals(dense, normal_k, normal_max_radius_m)
        self.points = dense[valid]
        self.normals = normals[valid]
        self.tree = cKDTree(self.points)
        # Ground lookup uses every map point, including the edge points without
        # a usable normal.
        self._xy_tree = cKDTree(dense[:, :2])
        self._z = dense[:, 2]

        self.schedule = tuple(float(d) for d in max_correspondence_schedule_m)
        self.max_iterations_per_stage = int(max_iterations_per_stage)
        self.huber_delta_m = float(huber_delta_m)
        self.inlier_distance_m = float(inlier_distance_m)
        self.inlier_plane_m = float(inlier_plane_m)
        self.convergence_translation_m = float(convergence_translation_m)
        self.convergence_rotation_rad = float(convergence_rotation_rad)

    def ground_height(self, x: float, y: float, radius_m: float = 1.0, percentile: float = 5.0) -> float | None:
        """Low percentile of map z within ``radius_m`` of (x, y), or None if empty.

        A low percentile rather than the minimum ignores the odd stray point
        below the floor; for maps with the floor removed it lands on the
        bottom of the walls, which is close enough for a starting guess.
        """
        neighbours = self._xy_tree.query_ball_point([x, y], r=radius_m)
        if not neighbours:
            return None
        return float(np.percentile(self._z[neighbours], percentile))

    def align(
        self,
        scan_base: np.ndarray,
        initial_pose: np.ndarray,
        planar: bool = False,
        schedule: tuple[float, ...] | None = None,
        max_iterations_per_stage: int | None = None,
    ) -> MatchResult:
        """Refine ``initial_pose`` so ``scan_base`` (points in base_link) lies on the map.

        ``planar`` restricts the update to x, y and yaw. Use it for the
        walls-only slab maps, whose vertical walls constrain nothing else.
        """
        stages = self.schedule if schedule is None else tuple(schedule)
        per_stage = self.max_iterations_per_stage if max_iterations_per_stage is None else max_iterations_per_stage
        pose = np.array(initial_pose, dtype=np.float64)
        iterations = 0
        converged = False
        for max_distance in stages:
            converged = False
            for _ in range(per_stage):
                iterations += 1
                delta = self._gauss_newton_step(scan_base, pose, max_distance, planar)
                if delta is None:
                    break
                pose = _exp_se3_left(delta) @ pose
                if (
                    np.linalg.norm(delta[:3]) < self.convergence_translation_m
                    and np.linalg.norm(delta[3:]) < self.convergence_rotation_rad
                ):
                    converged = True
                    break
        pose = _orthonormalize(pose)
        inlier_ratio, rmse = self.score(scan_base, pose)
        return MatchResult(pose=pose, inlier_ratio=inlier_ratio, rmse=rmse, iterations=iterations, converged=converged)

    def initial_alignment(
        self,
        scan_base: np.ndarray,
        guess: np.ndarray,
        yaw_offsets_deg: tuple[float, ...] = (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0),
        planar: bool = False,
    ) -> MatchResult:
        """Align from a rough guess (an RViz click) by trying several headings.

        Tracking ICP only converges within a few degrees of the truth, and a
        clicked heading is often off by more. Each candidate heading gets a
        short coarse alignment; the best-scoring one is then refined with the
        full schedule.
        """
        coarse = tuple(d * 1.5 for d in self.schedule[:2]) or (2.0,)
        best: MatchResult | None = None
        for offset in yaw_offsets_deg:
            candidate = guess.copy()
            candidate[:3, :3] = _rot_z(radians(offset)) @ guess[:3, :3]
            result = self.align(scan_base, candidate, planar=planar, schedule=coarse, max_iterations_per_stage=8)
            if best is None or result.inlier_ratio > best.inlier_ratio:
                best = result
        assert best is not None
        refined = self.align(scan_base, best.pose, planar=planar)
        return MatchResult(
            pose=refined.pose,
            inlier_ratio=refined.inlier_ratio,
            rmse=refined.rmse,
            iterations=refined.iterations + best.iterations * len(yaw_offsets_deg),
            converged=refined.converged,
        )

    def score(self, scan_base: np.ndarray, pose: np.ndarray) -> tuple[float, float]:
        """(inlier ratio, point-to-plane RMSE over inliers) of ``scan_base`` at ``pose``."""
        if scan_base.shape[0] == 0:
            return 0.0, float("inf")
        points = transform_points(pose, scan_base)
        distance, index = self.tree.query(points, distance_upper_bound=self.inlier_distance_m, workers=1)
        near = np.isfinite(distance)
        if not np.any(near):
            return 0.0, float("inf")
        residual = np.einsum("ij,ij->i", points[near] - self.points[index[near]], self.normals[index[near]])
        inlier = np.abs(residual) < self.inlier_plane_m
        if not np.any(inlier):
            return 0.0, float("inf")
        return float(np.count_nonzero(inlier)) / scan_base.shape[0], float(np.sqrt(np.mean(residual[inlier] ** 2)))

    def _gauss_newton_step(
        self, scan_base: np.ndarray, pose: np.ndarray, max_distance: float, planar: bool
    ) -> np.ndarray | None:
        points = transform_points(pose, scan_base)
        # A scan has only a few thousand points. Spawning workers on every CPU
        # for every ICP iteration competes with pose output and sensor input.
        distance, index = self.tree.query(points, distance_upper_bound=max_distance, workers=1)
        found = np.isfinite(distance)
        if np.count_nonzero(found) < 6:
            return None
        p = points[found]
        n = self.normals[index[found]]
        residual = np.einsum("ij,ij->i", p - self.points[index[found]], n)
        jacobian = np.hstack([n, np.cross(p, n)])
        # Huber weights: quadratic near the plane, linear beyond, so clutter that
        # is not in the map (people, the trailer, parked carts) pulls weakly.
        magnitude = np.abs(residual)
        weight = np.where(magnitude <= self.huber_delta_m, 1.0, self.huber_delta_m / np.maximum(magnitude, 1.0e-12))
        if planar:
            jacobian = jacobian[:, _PLANAR_COLUMNS]
        hessian = jacobian.T @ (weight[:, None] * jacobian)
        gradient = jacobian.T @ (weight * residual)
        # Light damping keeps a direction the scene does not constrain (a long
        # featureless corridor) at its prior instead of letting noise move it.
        damping = 1.0e-6 * max(float(np.trace(hessian)), 1.0e-9)
        try:
            step = np.linalg.solve(hessian + damping * np.eye(hessian.shape[0]), -gradient)
        except np.linalg.LinAlgError:
            return None
        if planar:
            full = np.zeros(6)
            full[_PLANAR_COLUMNS] = step
            return full
        return step


def _estimate_normals(points: np.ndarray, k: int, max_radius_m: float, chunk: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    """PCA normals over the k nearest neighbours, vectorized in chunks.

    Returns (normals, valid). A point is invalid when it has fewer than k
    neighbours within ``max_radius_m``: its "plane" would be fit to points from
    different surfaces.
    """
    count = points.shape[0]
    normals = np.zeros((count, 3))
    valid = np.zeros(count, dtype=bool)
    if count < k:
        return normals, valid
    tree = cKDTree(points)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        distance, index = tree.query(points[start:stop], k=k, workers=1)
        neighbours = points[index]
        centred = neighbours - neighbours.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", centred, centred) / k
        _, eigenvectors = np.linalg.eigh(covariance)
        normals[start:stop] = eigenvectors[:, :, 0]
        valid[start:stop] = distance[:, -1] <= max_radius_m
    return normals, valid
