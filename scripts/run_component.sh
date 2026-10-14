#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
component=${1:?Usage: run_component.sh component [ROS launch arguments]}
shift
source_stack
exec ros2 launch agilex_bringup agilex.launch.py "component:=$component" "$@"
