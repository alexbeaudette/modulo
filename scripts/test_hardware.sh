#!/usr/bin/env bash
# Start only the requested driver(s), collect bounded samples, then stop.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
imu=${IMU_PORT:-/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0}
can=${CAN_INTERFACE:-can0}
components=()
for arg in "$@"; do
  case "$arg" in
    all) components+=(can imu lidar) ;;
    lidar|imu|can) components+=("$arg") ;;
    imu_port:=*) imu=${arg#*:=} ;;
    can_interface:=*) can=${arg#*:=} ;;
    --help|-h) echo "Usage: $0 [all | lidar imu can ...] [imu_port:=... can_interface:=...]"; exit 0 ;;
    *) echo "Unsupported check argument: $arg" >&2; exit 2 ;;
  esac
done
[[ ${#components[@]} -gt 0 ]] || components=(can imu lidar)
source_stack
pids=()
cleanup() {
  trap '' INT TERM
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for component in "${components[@]}"; do
  # Replace a leftover local LiDAR driver before binding its UDP port again.
  # ROS discovery may still list the stopped node briefly; use process exit,
  # rather than that stale graph entry, to decide when it is safe to restart.
  if [[ $component == lidar ]]; then
    python3 "$STACK_ROOT/scripts/stop_check_lidar.py"
  fi
  # Avoid competing IMU/CAN drivers or passing from someone else's topic.
  node=$component
  case "$component" in can) node=hunter_can ;; imu) node=wt905_imu ;; lidar) node=rslidar_sdk_node ;; esac
  if [[ $component != lidar ]] && ros2 node list 2>/dev/null | grep -qx "/$node"; then
    echo "$node is already running. Stop that session before this isolated check." >&2; exit 1
  fi
  case "$component" in
    can)
      if ! check_can "$can"; then
        echo "Bringing up $can at 500 kbit/s (sudo may prompt)..."
        "$STACK_ROOT/scripts/can_up.sh" "$can"
        check_can "$can"
      fi ;;
    imu) check_imu "$imu" ;;
  esac
  setsid "$STACK_ROOT/scripts/run_component.sh" "$component" receive_only:=true \
    "imu_port:=$imu" "can_interface:=$can" > "$ROS_LOG_DIR/check_$component.log" 2>&1 &
  pids+=("$!")
done
failed=0
for component in "${components[@]}"; do
  case "$component" in
    lidar) topic=/rslidar_points; type=sensor_msgs/msg/PointCloud2 ;;
    imu) topic=/sensing/imu/imu_data; type=sensor_msgs/msg/Imu ;;
    can) topic=/vehicle/status/velocity_status; type=agilex_msgs/msg/VelocityReport ;;
  esac
  sample=$ROS_LOG_DIR/sample_$component.yaml
  if timeout "${SENSOR_TIMEOUT:-40}" ros2 topic echo "$topic" "$type" --once \
       --qos-reliability best_effort > "$sample" 2>&1; then
    echo "PASS $component: receiving $topic ($sample)"
  else
    echo "FAIL $component: no data; see $ROS_LOG_DIR/check_$component.log" >&2
    tail -n 8 "$ROS_LOG_DIR/check_$component.log" >&2
    failed=1
  fi
done
echo "Checks confirm incoming messages, not calibration or sensor accuracy. CAN stayed receive-only."
exit "$failed"
