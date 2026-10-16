#!/usr/bin/env bash
# One Terminator pane grid, with centrally managed shutdown.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/common.sh"
usage() {
  echo "Usage: $0 [sensors|mapping|sim|robot] [--dry-run] [name:=value ...]"
  echo "Default: sensors. mapping adds a recorder; robot enables the full driving stack."
  echo "Environment: ROS_DOMAIN_ID (25), IMU_PORT, CAN_INTERFACE, BAG_ROOT."
}
profile=sensors
if [[ ${1:-} != *:=* && ${1:-} != --* && $# -gt 0 ]]; then profile=$1; shift; fi
dry_run=false
args=()
imu=${IMU_PORT:-/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0}
can=${CAN_INTERFACE:-can0}
trailer=true
joy=false
for option in "$@"; do
  case "$option" in
    --dry-run) dry_run=true ;;
    -h|--help) usage; exit 0 ;;
    imu_port:=*) imu=${option#*:=} ;;
    can_interface:=*) can=${option#*:=} ;;
    trailer:=true|trailer:=false) trailer=${option#*:=} ;;
    joy:=true|joy:=false) joy=${option#*:=} ;;
    sim:=*|component:=*|receive_only:=*) echo "Choose a profile instead of overriding $option." >&2; exit 2 ;;
    *:=*) args+=("$option") ;;
    *) usage >&2; exit 2 ;;
  esac
done
sim=false; passive=true
case "$profile" in
  sensors|mapping) components=(tf can lidar imu) ;;
  sim) sim=true; components=(tf sim planning control visualization) ;;
  robot) passive=false; components=(tf can lidar imu localization planning control visualization)
         [[ $trailer == false ]] || components+=(hitch)
         [[ $joy == false ]] || components+=(joy) ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
args=("sim:=$sim" "receive_only:=$passive" "trailer:=$trailer" "joy:=$joy"
      "can_interface:=$can" "imu_port:=$imu" "${args[@]}")
if ! $dry_run; then
  command -v terminator >/dev/null || { echo "Install Terminator: sudo apt install terminator" >&2; exit 1; }
  source_stack
  if ! $sim; then
    if ! check_can "$can"; then
      echo "Bringing up $can at 500 kbit/s (sudo may prompt)..."
      "$STACK_ROOT/scripts/can_up.sh" "$can"
      check_can "$can"
    fi
    check_imu "$imu"
  fi
  # Resolve every launch before opening the pane grid, so partial builds/maps fail
  # in the calling terminal instead of starting only half of a profile.
  for component in "${components[@]}"; do
    python3 "$STACK_ROOT/scripts/check_launch.py" "component:=$component" "${args[@]}"
  done
  session=$(mktemp -d "$ROS_LOG_DIR/session_XXXXXX")
  export ROS_LOG_DIR
  windows=()
  panes=()
  cleanup() {
    trap '' INT TERM
    # Flush the bag before stopping any of its sensor publishers.
    for file in "$session/record.pid" "$session/"*.pid; do
      [[ -f $file ]] || continue
      read -r pid < "$file"
      [[ $pid =~ ^[0-9]+$ ]] || continue
      kill -TERM -- "-$pid" 2>/dev/null || true
      while kill -0 -- "-$pid" 2>/dev/null; do sleep 0.2; done
    done
    for window in "${windows[@]}"; do kill -TERM "$window" 2>/dev/null || true; done
    wait || true
    rm -rf -- "$session"
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
fi
open_terminal() {
  local name=$1; shift
  if $dry_run; then printf '%s: ' "$name"; printf '%q ' "$@"; printf '\n'; return; fi
  # Keep argv literal in a Bash script; the layout only invokes its quoted path.
  { printf 'exec '; printf '%q ' bash "$STACK_ROOT/scripts/terminal.sh" "$session" "$name" "$@"; printf '\n'; } \
    > "$session/$name.command.sh"
  panes+=("$name")
}
for component in "${components[@]}"; do
  open_terminal "$component" "$STACK_ROOT/scripts/run_component.sh" "$component" "${args[@]}"
done
if [[ $profile == mapping ]]; then open_terminal record "$STACK_ROOT/scripts/record_bag.sh"; fi
if ! $dry_run; then
  python3 "$STACK_ROOT/scripts/terminal_layout.py" "$session" "${panes[@]}"
  terminator --no-dbus --maximise --title="AgileX: $profile" --working-directory="$STACK_ROOT" \
    --config-json "$session/layout.json" &
  windows+=("$!")
  echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID. Logs: $ROS_LOG_DIR"
  echo "Press Ctrl+C HERE to stop the whole session and flush the recording."
  wait
fi
