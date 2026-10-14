#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
case "${1:-}" in
  inspect|create)
    source_ros
    python=${MAPPING_PYTHON:-$STACK_ROOT/.venv-mapping/bin/python}
    [[ -x $python ]] || python=python3
    export MPLCONFIGDIR=${MPLCONFIGDIR:-$STACK_ROOT/log/matplotlib}
    exec "$python" "$STACK_ROOT/scripts/offline_map.py" "$@" ;;
  preview)
    [[ $# -eq 2 ]] || { echo "Usage: $0 preview <map-folder>" >&2; exit 2; }
    map=$2
    [[ $map == /* ]] || map=$STACK_ROOT/maps/$map
    source_stack
    exec ros2 launch agilex_bringup agilex.launch.py component:=visualization "map:=$map" ;;
  *)
    echo "Usage: $0 inspect <bag>"
    echo "       $0 create <bag> <new-map-name> [--topic /points] [--trailer] [--max-scans N] [--config path]"
    echo "       $0 preview <map-folder>"
    [[ ${1:-} == --help ]] || exit 2 ;;
esac
