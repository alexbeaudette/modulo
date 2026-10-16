#!/usr/bin/env bash
# Independent input check or manual-only vehicle control.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
mode=${1:-check}
[[ $# -eq 0 ]] || shift
case "$mode" in
  check) vehicle=false ;;
  drive) vehicle=true ;;
  *) echo "Usage: $0 [check|drive] [device_id:=0] [can_interface:=can0]"; exit 2 ;;
esac
can=${CAN_INTERFACE:-can0}
for argument in "$@"; do
  case "$argument" in
    can_interface:=*) can=${argument#*:=} ;;
    device_id:=*) ;;
    *) echo "Unsupported argument: $argument" >&2; exit 2 ;;
  esac
done
source_stack
if $vehicle; then
  if ros2 node list 2>/dev/null | grep -qx '/hunter_can'; then
    echo "Stop the existing hunter_can session before gamepad driving." >&2
    exit 1
  fi
  if ! check_can "$can"; then
    "$STACK_ROOT/scripts/can_up.sh" "$can"
    check_can "$can"
  fi
  echo "Manual CAN control: hold L1/LB and use the sticks. Ctrl+C stops."
fi
exec ros2 launch "$STACK_ROOT/src/bringup/agilex_bringup/launch/gamepad.launch.py" \
  "can_interface:=$can" "$@" "vehicle:=$vehicle"
