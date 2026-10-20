#!/usr/bin/env bash
# Records already-running sensors. ./launch_terminals.sh mapping starts those for you.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
if [[ ${1:-} == --help ]]; then echo "Usage: $0 [new-bag-directory] (sensors must already run)"; exit 0; fi
[[ $# -le 1 ]] || { echo "Expected at most one output path." >&2; exit 2; }
source_stack
bag=${1:-${AGILEX_BAG_PATH:-${BAG_ROOT:-$STACK_ROOT/rosbags}/mapping_$(date +%Y%m%d_%H%M%S)}}
[[ ! -e $bag ]] || { echo "Refusing to overwrite $bag" >&2; exit 1; }
mkdir -p -- "$(dirname -- "$bag")"
topics=(/rslidar_points /sensing/imu/imu_data /vehicle/status/velocity_status
        /sensing/lidar/timing
        /vehicle/status/steering_status /vehicle/status/control_mode /tf /tf_static /rosout
        /vehicle/trailer_state /hitch_angle_raw /hitch_angle_kalman
        /hitch/calibration_status /hitch/selected_points /hitch_visualization)
required=("/rslidar_points sensor_msgs/msg/PointCloud2"
          "/sensing/imu/imu_data sensor_msgs/msg/Imu"
          "/vehicle/status/velocity_status agilex_msgs/msg/VelocityReport")
recorder=
finish() {
  trap '' INT TERM HUP
  if [[ -n $recorder ]]; then
    echo "Flushing recording; please wait..."
    kill -TERM "$recorder" 2>/dev/null || true
    wait "$recorder" || true
    recorder=
    [[ ! -f $bag/metadata.yaml ]] || ros2 bag info "$bag"
  fi
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
for pair in "${required[@]}"; do
  read -r topic type <<< "$pair"
  echo "Waiting for $topic..."
  timeout "${SENSOR_TIMEOUT:-40}" ros2 topic echo "$topic" "$type" --once \
    --qos-reliability best_effort --field header > /dev/null 2>&1 || {
      # VelocityReport has a header, as do PointCloud2 and Imu.
      echo "No sample on $topic. Check its driver terminal before recording." >&2; exit 1;
    }
done
echo "Recording to $bag. Ctrl+C finishes and writes metadata."
flag=(--topics)
[[ $ROS_DISTRO != humble ]] || flag=()  # Humble takes the topics as plain arguments
ros2 bag record -s mcap -o "$bag" "${flag[@]}" "${topics[@]}" &
recorder=$!
wait "$recorder"
