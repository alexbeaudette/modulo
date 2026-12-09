#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
profile=${1:-sensors}
[[ $# -eq 0 ]] || shift
case "$profile" in
  sensors) packages=(agilex_vehicle rslidar_sdk lidar_obstacles agilex_bringup) ;;
  vehicle) packages=(agilex_vehicle) ;;
  lidar) packages=(rslidar_sdk lidar_obstacles agilex_bringup) ;;
  localization) packages=(agilex_vehicle rslidar_sdk lidar_obstacles agilex_localization agilex_bringup agilex_description agilex_rviz agilex_app) ;;
  controller) packages=(truck_trailer_mpc truck_mpc truck_lqr truck_trailer_lqr differential_controller agilex_bringup) ;;
  sim) packages=(agilex_sim agilex_localization planner truck_hybrid_astar truck_trailer_mpc truck_mpc truck_lqr truck_trailer_lqr differential_controller agilex_bringup agilex_description agilex_rviz agilex_app) ;;
  differential) packages=(differential_controller vehicle_serial airy_lidar lidar_obstacles agilex_localization agilex_vehicle agilex_bringup agilex_description agilex_app) ;;
  manual) packages=(agilex_localization agilex_vehicle vehicle_serial differential_drive airy_lidar agilex_bringup agilex_description agilex_app) ;;
  all) packages=() ;;
  -h|--help) echo "Usage: $0 [sensors|vehicle|lidar|localization|controller|sim|differential|manual|all] [colcon build options]"; exit 0 ;;
  *) echo "Unknown build profile: $profile" >&2; exit 2 ;;
esac
source_ros
cd "$STACK_ROOT"
# Include local dependencies without requiring unselected launch components.
selection=()
if [[ $profile != all ]]; then
  selection=(--packages-up-to "${packages[@]}")
fi
build_workspace() {
  colcon --log-base "log/build_$ROS_DISTRO" build --base-paths src \
    --build-base "build/$ROS_DISTRO" --install-base "install/$ROS_DISTRO" \
    --symlink-install "${selection[@]}" "$@"
}
for argument in "$@"; do
  if [[ $argument == --help || $argument == -h ]]; then
    build_workspace "$@"
    exit
  fi
done
# Serialize builds before inspecting or clearing the shared generated output.
mkdir -p "$STACK_ROOT/build"
exec 9>"$STACK_ROOT/build/.agilex-$ROS_DISTRO.lock"
flock -n 9 || { echo "Another build is already using ROS $ROS_DISTRO." >&2; exit 1; }
python3 "$STACK_ROOT/scripts/build_state.py" prepare "$STACK_ROOT" "$ROS_DISTRO"
build_workspace "$@"
python3 "$STACK_ROOT/scripts/build_state.py" finish "$STACK_ROOT" "$ROS_DISTRO"
