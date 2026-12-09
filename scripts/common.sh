#!/usr/bin/env bash
# Shared environment; source this file from scripts, not from .bashrc.
STACK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-25}
export AGILEX_MAPS=${AGILEX_MAPS:-$STACK_ROOT/maps}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

source_ros() {
  local distro=${ROS_DISTRO:-lyrical}
  local setup=/opt/ros/$distro/setup.bash
  [[ -f $setup ]] || { echo "Missing $setup; install/source ROS 2 first." >&2; return 1; }
  # ROS-generated setup scripts can refer to unset variables.
  set +u
  source "$setup"
  set -u
}

source_stack() {
  source_ros
  python3 "$STACK_ROOT/scripts/build_state.py" check "$STACK_ROOT" "$ROS_DISTRO" || return 1
  local setup=$STACK_ROOT/install/$ROS_DISTRO/local_setup.bash
  [[ -f $setup ]] || {
    echo "Build first: $STACK_ROOT/scripts/build.sh sensors (missing $setup)." >&2
    return 1
  }
  set +u
  source "$setup"
  set -u
  export ROS_LOG_DIR=${ROS_LOG_DIR:-$STACK_ROOT/log/runtime_$(date +%Y%m%d_%H%M%S)}
  export ROS_HOME=${ROS_HOME:-$STACK_ROOT/log/ros_home}
  mkdir -p "$ROS_LOG_DIR" "$ROS_HOME"
}

check_can() {
  local interface=${1:-can0}
  ip -details link show "$interface" 2>/dev/null | grep -Eq '<[^>]*\bUP\b' || {
    echo "$interface is missing/down. Run: $STACK_ROOT/scripts/can_up.sh $interface" >&2
    return 1
  }
}

check_imu() {
  local port=${1:-/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0}
  [[ -r $port && -w $port ]] || {
    echo "IMU missing/inaccessible: $port. Set IMU_PORT or imu_port:=...; check dialout permissions." >&2
    return 1
  }
}
