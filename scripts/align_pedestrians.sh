#!/usr/bin/env bash
# Offline alignment with the versioned node 3 capture; no ROS processes started.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

usage() {
  cat <<'HELP'
Usage: ./scripts/align_pedestrians.sh --map MAP_NAME [--output DIRECTORY]
                                    [--cloud NPZ --metadata JSON]

MAP_NAME must be the exact Map selection in the AgileX app, for example
generated/my_current_map. Relative names are resolved under AGILEX_MAPS
(the checkout's maps/ directory by default). An absolute map directory is
also accepted when that is the app's map name.

Uses the tracked November 30 node 3 cloud and recorded TF by default.
Outputs go to a new config/pedestrian_alignments/ directory. Existing output
directories are never overwritten. Load the resulting candidate JSON using
Lab pedestrians -> Load map alignment in the running app.

Set ALIGNMENT_PYTHON to select a Python interpreter. Otherwise uses the
mapping virtual environment when present, then python3. Requires numpy,
scipy, yaml and matplotlib; no ROS runtime, Open3D or KISS-ICP is required.
HELP
}

map_selection=""
output_directory=""
capture_directory="$STACK_ROOT/maps/calibration/node3_20261130T205448Z"
cloud="$capture_directory/node3_geometry_raw_xyz_0p10m.npz"
metadata="$capture_directory/node3_geometry_metadata.json"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --map|--output|--cloud|--metadata)
      [[ $# -ge 2 && -n $2 && $2 != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
      case "$1" in
        --map) map_selection=$2 ;;
        --output) output_directory=$2 ;;
        --cloud) cloud=$2 ;;
        --metadata) metadata=$2 ;;
      esac
      shift 2 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ -n $map_selection ]] || { echo "Specify --map using the app's current Map selection." >&2; usage >&2; exit 2; }
if [[ $map_selection == /* ]]; then
  map_directory=$map_selection
else
  map_directory="$AGILEX_MAPS/$map_selection"
fi
for path in "$map_directory/pointcloud_map.pcd" "$map_directory/map_metadata.yaml" "$cloud" "$metadata"; do
  [[ -f $path ]] || { echo "Missing alignment input: $path" >&2; exit 1; }
done
if [[ -z $output_directory ]]; then
  map_label=${map_selection##*/}
  map_label=${map_label:-map}
  output_directory="$STACK_ROOT/config/pedestrian_alignments/${map_label}_$(date -u +%Y%m%dT%H%M%S%NZ)"
fi
[[ ! -e $output_directory ]] || { echo "Output already exists: $output_directory" >&2; exit 1; }
python=${ALIGNMENT_PYTHON:-}
if [[ -z $python ]]; then
  if [[ -x $STACK_ROOT/.venv-mapping/bin/python ]]; then
    python="$STACK_ROOT/.venv-mapping/bin/python"
  else
    python=python3
  fi
fi
export MPLCONFIGDIR=${MPLCONFIGDIR:-$STACK_ROOT/.cache/matplotlib}
mkdir -p "$MPLCONFIGDIR"
if ! "$python" -c 'import numpy, scipy, yaml, matplotlib'; then
  echo "Alignment needs NumPy, SciPy, PyYAML and Matplotlib in $python." >&2
  echo "For system python3 on Ubuntu: sudo apt install python3-numpy python3-scipy python3-yaml python3-matplotlib" >&2
  echo "Then use ALIGNMENT_PYTHON=python3 with this command." >&2
  exit 1
fi
echo "Calculating alignment for app map: $map_selection"
echo "Output directory: $output_directory"
exec "$python" "$STACK_ROOT/scripts/align_pedestrian_cloud.py" "$cloud" "$metadata" "$output_directory" \
  --map "$map_directory" --map-name "$map_selection"
