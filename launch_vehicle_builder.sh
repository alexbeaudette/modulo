#!/usr/bin/env bash
# Standalone profile builder: no running ROS session or colcon build required.
set -euo pipefail
builder_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export AGILEX_STACK_ROOT="$builder_root"
export PYTHONPATH="$builder_root/src/gui/agilex_app:$builder_root/src/bringup/agilex_bringup${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m agilex_app.vehicle_builder "$@"
