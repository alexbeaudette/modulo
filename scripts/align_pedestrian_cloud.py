#!/usr/bin/env python3
"""Create a candidate node 3 pedestrian alignment from a recorded raw room cloud.

No ROS runtime is required. Requires NumPy, SciPy, PyYAML and Matplotlib.
The NPZ and JSON must be the verified node3_geometry export. The result is for
display and still needs inspection against the physical lab.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/localization/agilex_localization"), str(ROOT / "src/gui/agilex_app")]
from agilex_localization.cloud_registration import register_cloud, validate_transform, xyz_points
from agilex_localization.pcd_io import load_pcd_xyz
from agilex_app.pedestrian_alignment import Alignment


def read_export(cloud_path, metadata_path):
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("schema") != "indoorperception.node3_geometry_export.v1":
        raise ValueError("Expected the verified node3_geometry export metadata")
    digest = hashlib.sha256(cloud_path.read_bytes()).hexdigest()
    if digest != metadata["export_file"]["sha256"]:
        raise ValueError("Cloud checksum does not match its metadata")
    transform = metadata["transform"]
    if (transform["source_frame"] != metadata["cloud"]["export_frame"]
            or transform["target_frame"] != "ground_aligned_3"
            or metadata["cloud"]["coordinate_units"] != "metres"
            or transform["coordinate_and_translation_units"] != "metres"
            or transform.get("constant_over_recorded_tf_and_selected_scans") is not True
            or transform.get("missing_required_edges") != []
            or transform.get("changing_or_inconsistent_transforms") != []):
        raise ValueError("Export frame, units or constant TF verification is inconsistent")
    matrix = validate_transform(transform["matrix_target_from_source"])
    with np.load(cloud_path, allow_pickle=False) as archive:
        raw = xyz_points(archive["points_xyz"])
    if list(raw.shape) != metadata["cloud"]["shape"]:
        raise ValueError("Cloud shape does not match its metadata")
    return raw @ matrix[:3, :3].T + matrix[:3, 3], matrix, metadata


def plot_overlay(source, target, pose, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import cKDTree

    selected = source[(source[:, 2] > .3) & (source[:, 2] < 1.5)]
    points = selected @ pose[:3, :3].T + pose[:3, 3]
    distances, _ = cKDTree(target[:, :2]).query(points[:, :2])
    near = distances < .2
    fig, axes = plt.subplots(1, 2, figsize=(13, 10), constrained_layout=True)
    for ax in axes:
        ax.scatter(target[::3, 0], target[::3, 1], s=.6, c="#8b929c", label="Robot map")
        ax.scatter(points[~near, 0], points[~near, 1], s=3, c="#d36c2d", label="Node 3: farther than 20 cm in XY")
        ax.scatter(points[near, 0], points[near, 1], s=2, c="#087d8a", label="Node 3: within 20 cm in XY")
        ax.plot(pose[0, 3], pose[1, 3], "*", c="#a11a55", ms=12, label="Node 3 ground-frame origin")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("map x (m)")
        ax.set_ylabel("map y (m)")
        ax.grid(alpha=.2)
    axes[0].set_title("Full geometry comparison")
    axes[0].legend(loc="lower left", fontsize=8)
    axes[1].set_xlim(pose[0, 3]-7, pose[0, 3]+7)
    axes[1].set_ylim(pose[1, 3]-7, pose[1, 3]+7)
    axes[1].set_title("Sensor neighbourhood (14 m across)")
    fig.suptitle("Node 3 → modulo map: candidate alignment\n"
                 f"x={pose[0, 3]:.3f} m, y={pose[1, 3]:.3f} m, "
                 f"yaw={math.degrees(math.atan2(pose[1, 0], pose[0, 0])):.3f}°\n"
                 "Physical validation pending; matching-point residuals are not total accuracy", fontsize=12)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cloud", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path, help="New output directory; never overwritten")
    parser.add_argument("--map", type=Path, required=True,
                        help="Directory of the exact map selected in the app; no default map")
    parser.add_argument("--map-name", help="Exact selected Map name; defaults to path relative to maps/")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; choose a new name")
    try:
        source, raw_to_ground, metadata = read_export(args.cloud, args.metadata)
        map_path = args.map / "pointcloud_map.pcd"
        map_points = load_pcd_xyz(map_path)
        map_metadata = yaml.safe_load((args.map / "map_metadata.yaml").read_text())
        ground_z = map_metadata["parking"]["ground_z_m"]
        if type(ground_z) not in (int, float) or not math.isfinite(ground_z):
            raise ValueError("Map metadata needs a finite measured parking.ground_z_m")
        if args.map_name:
            map_name = args.map_name
        else:
            try:
                map_name = str(args.map.resolve().relative_to((ROOT / "maps").resolve()))
            except ValueError:
                map_name = str(args.map.resolve())
        print("Searching all headings/translations, then refining room surfaces…", flush=True)
        result = register_cloud(source, map_points, ground_z)
        pose, report = result.pose, result.report
        # Weak or ambiguous geometry remains diagnostic output, without an app
        # alignment file that could be mistaken for an acceptable candidate.
        gap = (report["alternatives"][0]["inlier_fraction"] - report["alternatives"][1]["inlier_fraction"]
               if len(report["alternatives"]) > 1 else 0.)
        shifts = [band["shift_from_combined_m"] for band in report["height_band_refits"]]
        candidate_ok = (report["converged"] and report["point_plane_inlier_fraction"] >= .45 and gap >= .04
                        and len(shifts) == 3 and max(shifts) <= .5)
        report.update(candidate_checks_passed=bool(candidate_ok), competing_fit_inlier_fraction_gap=gap,
                      max_height_band_position_shift_m=max(shifts) if shifts else None,
                      candidate_check_limits=dict(min_inlier_fraction=.45, min_alternative_gap=.04,
                                                  max_band_shift_m=.5, required_height_bands=3),
                      source_cloud_sha256=metadata["export_file"]["sha256"],
                      source_metadata_sha256=hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
                      map_name=map_name, map_cloud_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
                      matrix_map_from_ground_aligned_3=pose.tolist(),
                      matrix_map_from_raw=(pose @ raw_to_ground).tolist())
        args.output.mkdir(parents=True, exist_ok=False)
        shutil.copy2(args.cloud, args.output / args.cloud.name)
        shutil.copy2(args.metadata, args.output / args.metadata.name)
        (args.output / "registration_report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        plot_overlay(source, map_points, pose, args.output / "alignment_overlay.png")
        if candidate_ok:
            alignment = Alignment(map_name, "ground_aligned_3", float(pose[0, 3]), float(pose[1, 3]),
                                  float(math.atan2(pose[1, 0], pose[0, 0])),
                                  report["point_plane_inlier_rmse_m"], report["point_plane_inlier_max_error_m"])
            payload = alignment.as_dict()
            payload.update(method=report["method"], physical_validation="not_performed",
                           error_metric="Point-to-plane residuals among accepted cloud correspondences only",
                           source_cloud_sha256=report["source_cloud_sha256"], map_cloud_sha256=report["map_cloud_sha256"])
            (args.output / "node3_alignment_candidate.json").write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
        print(f"Candidate: x={pose[0, 3]:.3f} m, y={pose[1, 3]:.3f} m, "
              f"yaw={math.degrees(math.atan2(pose[1, 0], pose[0, 0])):.3f} degrees")
        print(f"Surface inliers {report['point_plane_inlier_fraction']:.1%}, "
              f"inlier RMS {report['point_plane_inlier_rmse_m']:.3f} m; not total position accuracy.")
        print(f"Saved diagnostics in {args.output}. Physical validation pending.")
        if not candidate_ok:
            parser.exit(2, "Candidate checks failed; no app alignment file written. Inspect diagnostics.\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Alignment failed: {error}\n")


if __name__ == "__main__":
    main()
