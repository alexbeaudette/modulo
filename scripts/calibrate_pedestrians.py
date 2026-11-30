#!/usr/bin/env python3
"""Fit map <- node 3 yaw/translation from matching, ground-plane XY points.

CSV rows (no header): sensor_x,sensor_y,map_x,map_y, all in metres.
Use three or more noncollinear points, then verify at independent positions.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/gui/agilex_app"))
from agilex_app.pedestrian_alignment import fit_alignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path, help="CSV of measured point correspondences")
    parser.add_argument("output", type=Path, help="New JSON alignment file (never overwritten)")
    parser.add_argument("--map-name", required=True, help="Exact Map selection in the app")
    parser.add_argument("--source-frame", default="ground_aligned_3")
    parser.add_argument("--max-error", type=float, default=0.25, help="Reject any point residual above this many metres")
    args = parser.parse_args()
    try:
        pairs = np.loadtxt(args.points, delimiter=",", ndmin=2)
        alignment = fit_alignment(pairs, args.map_name, args.source_frame, args.max_error)
        with args.output.open("x") as output:
            json.dump(alignment.as_dict(), output, indent=2, allow_nan=False)
            output.write("\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Calibration failed: {error}\n")
    print(f"Saved {args.output}: x={alignment.x:.3f} m, y={alignment.y:.3f} m, "
          f"yaw={np.degrees(alignment.yaw):.2f} degrees")
    print(f"Fit RMS {alignment.rmse_m:.3f} m; maximum error {alignment.max_error_m:.3f} m. "
          "Check independent positions before using this alignment.")


if __name__ == "__main__":
    main()
