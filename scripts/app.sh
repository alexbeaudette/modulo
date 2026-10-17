#!/usr/bin/env bash
# The AgileX app: the GUI's session controls and dashboard beside a top-down map, without RViz.
# Usage: ./scripts/app.sh
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
source_stack
export AGILEX_STACK_ROOT="$STACK_ROOT"
exec python3 -m agilex_bringup.session_node --app "$@"
