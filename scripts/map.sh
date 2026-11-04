#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
case "${1:-}" in
  record)
    [[ $# -ge 2 ]] || { echo "Usage: $0 record <new-map-name> [mapper options]" >&2; exit 2; }
    name=$2
    shift 2
    [[ $name =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Use letters, digits, underscores or hyphens for the map name." >&2; exit 2; }
    bag=${BAG_ROOT:-$STACK_ROOT/rosbags}/$name
    [[ ! -e $bag && ! -e $STACK_ROOT/maps/generated/$name ]] || {
      echo "Bag or map already exists for $name; choose a new name." >&2; exit 1;
    }
    export AGILEX_BAG_PATH=$bag
    echo "Recording $name; Ctrl+C in this terminal finishes recording, then creates the fused parking map."
    trap ':' INT
    status=0
    "$STACK_ROOT/launch_terminals.sh" mapping || status=$?
    trap - INT
    [[ $status -eq 0 || $status -eq 130 ]] || exit "$status"
    [[ -f $bag/metadata.yaml ]] || { echo "No completed recording found at $bag; no map created." >&2; exit 1; }
    exec "$STACK_ROOT/scripts/map.sh" create "$bag" "$name" "$@" ;;
  inspect|create)
    source_stack
    python=${MAPPING_PYTHON:-$STACK_ROOT/.venv-mapping/bin/python}
    [[ -x $python ]] || python=python3
    export MPLCONFIGDIR=${MPLCONFIGDIR:-$STACK_ROOT/log/matplotlib}
    exec "$python" "$STACK_ROOT/scripts/offline_map.py" "$@" ;;
  preview)
    [[ $# -eq 2 || ( $# -eq 3 && $3 == --rviz ) ]] || {
      echo "Usage: $0 preview <map-folder> [--rviz]" >&2; exit 2;
    }
    map=$2
    [[ $map == /* ]] || map=$STACK_ROOT/maps/$map
    if [[ $# -eq 2 && -f $map/preview.png ]]; then
      command -v xdg-open >/dev/null || { echo "Open $map/preview.png in your image viewer."; exit 0; }
      exec xdg-open "$map/preview.png"
    fi
    source_stack
    exec ros2 launch agilex_bringup agilex.launch.py component:=visualization "map:=$map" ;;
  *)
    echo "Usage: $0 record <new-map-name> [--trailer] [--config path]"
    echo "Usage: $0 inspect <bag>"
    echo "       $0 create <bag> <new-map-name> [--topic /points] [--trailer] [--max-scans N] [--config path] [--vehicle-profile corrected.json]"
    echo "       $0 preview <map-folder> [--rviz]"
    [[ ${1:-} == --help ]] || exit 2 ;;
esac
