"""Offline planar registration of a stationary room cloud to a wall map.

Search all headings/translations by raster correlation, refine several distinct
matches, then compare point-to-plane fits. Scores describe geometric overlap;
they do not certify a correct physical correspondence or localization accuracy.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from .pcd_io import voxel_downsample
from .scan_matcher import ScanMatcher, pose_from_xyz_yaw, yaw_of


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def validate_transform(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-6, rtol=0)):
        raise ValueError("Expected a finite proper rigid 4x4 transform")
    return matrix


def xyz_points(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 30 or not np.isfinite(points).all():
        raise ValueError("Need at least 30 finite XYZ points")
    return points


def _distinct(rows, x_index, yaw_index, limit):
    chosen = []
    for row in rows:
        if not any(np.linalg.norm(row[x_index:x_index+2] - old[x_index:x_index+2]) < .5
                   and abs(math.atan2(math.sin(row[yaw_index]-old[yaw_index]),
                                      math.cos(row[yaw_index]-old[yaw_index]))) < .1 for old in chosen):
            chosen.append(row)
            if len(chosen) == limit:
                break
    return chosen


def coarse_search(source_xy, target_xy, resolution=.15, yaw_step_degrees=3.):
    if not 0 < yaw_step_degrees <= 30 or resolution <= 0:
        raise ValueError("Invalid search resolution or heading step")
    map_origin = np.floor(target_xy.min(axis=0)/resolution)*resolution-resolution
    index = np.floor((target_xy-map_origin)/resolution).astype(int)
    shape = index.max(axis=0)+2
    if np.prod(shape.astype(float)) > 4_000_000:
        raise ValueError("Map extent is too large for this offline raster search")
    mask = np.zeros(tuple(shape), dtype=bool)
    mask[index[:, 0], index[:, 1]] = True
    field = np.exp(-.5*(distance_transform_edt(~mask)*resolution/.2)**2)
    candidates = []
    for degree in np.arange(-180., 180., yaw_step_degrees):
        yaw = math.radians(degree)
        points = source_xy @ rotation(yaw).T
        origin = np.floor(points.min(axis=0)/resolution)*resolution
        index = np.floor((points-origin)/resolution).astype(int)
        shape = index.max(axis=0)+1
        if np.prod(shape.astype(float)) > 4_000_000:
            raise ValueError("Source extent is too large for this offline raster search")
        grid = np.zeros(tuple(shape))
        grid[index[:, 0], index[:, 1]] = 1.
        correlation = fftconvolve(field, grid[::-1, ::-1], mode="full")
        peaks = correlation == maximum_filter(correlation, size=11)
        locations = np.argwhere(peaks)
        values = correlation[peaks]
        for i in np.argsort(values)[-3:]:
            translation = (locations[i]-np.array(grid.shape)+1)*resolution+map_origin-origin
            candidates.append(np.array([values[i]/grid.sum(), *translation, yaw]))
    return sorted(candidates, key=lambda row: -row[0])


def _refine_xy(source, target, tree, candidate):
    _, x, y, yaw = candidate
    rot, translation = rotation(yaw), np.array([x, y])
    for threshold in (.75, .4, .25):
        for _ in range(40):
            points = source @ rot.T + translation
            distance, index = tree.query(points)
            keep = distance < threshold
            if keep.sum() < 30:
                break
            a, b = points[keep], target[index[keep]]
            weight = np.minimum(1., .08/np.maximum(distance[keep], 1e-8))
            ac, bc = np.average(a, axis=0, weights=weight), np.average(b, axis=0, weights=weight)
            u, _, vt = np.linalg.svd((a-ac).T @ (weight[:, None]*(b-bc)))
            delta = vt.T @ np.diag([1., np.linalg.det(vt.T @ u.T)]) @ u.T
            shift = bc - ac @ delta.T
            rot, translation = delta @ rot, delta @ translation + shift
            if np.linalg.norm(shift) < 1e-5 and abs(math.atan2(delta[1, 0], delta[0, 0])) < 1e-6:
                break
    distance, _ = tree.query(source @ rot.T + translation)
    score = np.mean(np.exp(-.5*(distance/.15)**2))
    return np.array([score, *translation, math.atan2(rot[1, 0], rot[0, 0])])


@dataclass(frozen=True)
class CloudRegistration:
    pose: np.ndarray  # map <- ground-aligned source, z fixed from map floor metadata
    report: dict


def register_cloud(source_ground, map_points, map_ground_z, candidate_count=100, yaw_step_degrees=3.):
    source_ground, map_points = xyz_points(source_ground), xyz_points(map_points)
    if not math.isfinite(map_ground_z) or candidate_count < 1:
        raise ValueError("Need a finite map floor height and a positive candidate count")
    band = (.3, 1.5)
    selected = source_ground[(source_ground[:, 2] > band[0]) & (source_ground[:, 2] < band[1])]
    xyz_points(selected)
    source_xy = np.unique(np.floor(selected[:, :2]/.1), axis=0)*.1+.05
    target_xy = np.unique(np.floor(map_points[:, :2]/.1), axis=0)*.1+.05
    if len(source_xy) < 30 or np.linalg.eigvalsh(np.cov(source_xy.T))[0] < .01:
        raise ValueError("Source wall band has insufficient spatial extent")
    tree = cKDTree(target_xy)
    coarse = coarse_search(selected[:, :2], map_points[:, :2], yaw_step_degrees=yaw_step_degrees)
    refined = sorted((_refine_xy(source_xy, target_xy, tree, c) for c in coarse[:candidate_count]),
                     key=lambda row: -row[0])
    distinct = _distinct(refined, 1, 3, 20)
    matcher = ScanMatcher(map_points, map_voxel_m=.15, normal_k=12, normal_max_radius_m=.5,
                          max_correspondence_schedule_m=(.6, .3, .15), max_iterations_per_stage=30,
                          inlier_distance_m=.2, inlier_plane_m=.08)
    if len(matcher.points) < 30:
        raise ValueError("Map has insufficient surfaces for point-to-plane refinement")
    scan = voxel_downsample(selected, .15)
    matches = []
    for candidate in distinct:
        guess = pose_from_xyz_yaw(candidate[1], candidate[2], map_ground_z, candidate[3])
        match = matcher.align(scan, guess, planar=True)
        if math.isfinite(match.rmse):
            matches.append(match)
    if not matches:
        raise ValueError("No candidate has point-to-plane inliers")
    matches.sort(key=lambda match: -match.inlier_ratio)
    # Several coarse starts may converge to the same solution; merge them before
    # estimating how far the best result is ahead of its strongest alternative.
    rows = [np.array([m.inlier_ratio, m.rmse, *m.pose[:2, 3], yaw_of(m.pose)]) for m in matches]
    rows = _distinct(rows, 2, 4, 20)
    best = matches[0]
    bands = []
    for low, high in ((.25, .7), (.7, 1.1), (1.1, 1.5)):
        part = voxel_downsample(source_ground[(source_ground[:, 2] >= low) & (source_ground[:, 2] < high)], .15)
        if len(part) < 30:
            continue
        result = matcher.align(part, best.pose, planar=True)
        bands.append(dict(height_range_m=[low, high], points=len(part),
                          x=float(result.pose[0, 3]), y=float(result.pose[1, 3]), yaw=float(yaw_of(result.pose)),
                          inlier_fraction=result.inlier_ratio,
                          inlier_rmse_m=result.rmse if math.isfinite(result.rmse) else None,
                          shift_from_combined_m=float(np.linalg.norm(result.pose[:2, 3]-best.pose[:2, 3])),
                          converged=bool(result.converged)))
    distances, _ = tree.query(source_xy @ best.pose[:2, :2].T + best.pose[:2, 3])
    transformed = scan @ best.pose[:3, :3].T + best.pose[:3, 3]
    distance3, index3 = matcher.tree.query(transformed, distance_upper_bound=.2)
    near = np.isfinite(distance3)
    residuals = np.abs(np.einsum("ij,ij->i", transformed[near]-matcher.points[index3[near]],
                                matcher.normals[index3[near]]))
    residuals = residuals[residuals < .08]
    report = dict(method="global_raster_search_then_robust_planar_icp", physical_validation="not_performed",
                  all_heading_search_step_degrees=yaw_step_degrees, refined_candidates=min(candidate_count, len(coarse)),
                  source_height_band_m=list(band), source_points=len(scan), map_surface_points=len(matcher.points),
                  source_xy_cells=len(source_xy), xy_fraction_within_20cm=float(np.mean(distances < .2)),
                  xy_inlier_rmse_m=float(np.sqrt(np.mean(distances[distances < .2]**2))),
                  point_plane_inlier_fraction=best.inlier_ratio, point_plane_inlier_rmse_m=best.rmse,
                  point_plane_inlier_max_error_m=float(residuals.max()),
                  inlier_distance_limit_m=.2, inlier_plane_limit_m=.08, converged=bool(best.converged),
                  fixed_map_ground_z_m=map_ground_z, height_band_refits=bands,
                  alternatives=[dict(inlier_fraction=float(row[0]), inlier_rmse_m=float(row[1]),
                                     x=float(row[2]), y=float(row[3]), yaw=float(row[4])) for row in rows],
                  limitations=["Recorded ground alignment and map floor height are assumed.",
                               "Inlier residuals exclude mismatched geometry and are not total position accuracy.",
                               "Height bands reuse one capture and are not an independent physical validation.",
                               "Candidate only; verify the cloud overlay and live person positions in the lab."])
    return CloudRegistration(best.pose, report)
