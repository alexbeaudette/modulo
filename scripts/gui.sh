#!/usr/bin/env bash
# The AgileX GUI: RViz with the AgileX panel, for simulation and the robot.
# Usage: ./scripts/gui.sh [--headless] [rviz_rendering:=auto|hardware|software]
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
source_stack
export AGILEX_STACK_ROOT="$STACK_ROOT"
exec python3 -m agilex_bringup.session_node "$@"
