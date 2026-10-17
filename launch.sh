#!/usr/bin/env bash
# The AgileX app: drive the simulator or the robot, check the sensors, record a rosbag and make a map.
# First time: ./scripts/setup.sh (dependencies and build). The RViz version is ./scripts/gui.sh.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/common.sh"
source_ros
[[ -d $STACK_ROOT/install/$ROS_DISTRO/agilex_app ]] || {
  echo "Set up first: ./scripts/setup.sh (installs the dependencies and builds the stack)." >&2
  exit 1
}
source_stack
export AGILEX_STACK_ROOT="$STACK_ROOT"
exec python3 -m agilex_bringup.session_node --app "$@"
