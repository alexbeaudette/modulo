#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
source_stack
export AGILEX_STACK_ROOT="$STACK_ROOT"
exec python3 -m agilex_bringup.experiment_gui "$@"
