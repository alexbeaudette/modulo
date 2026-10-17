#!/usr/bin/env bash
# A terminal-owned process group plus a PID file for the launcher to stop.
set -uo pipefail
session=${1:?}; name=${2:?}; shift 2
pid=
cleanup() {
  trap '' INT TERM HUP
  if [[ -n $pid ]]; then
    kill -TERM -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
  rm -f -- "$session/$name.pid"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
if [[ -n ${ROS_LOG_DIR:-} ]]; then
  # Preserve pane output after the session closes, including recorder failures.
  setsid "$@" > >(tee -a "$ROS_LOG_DIR/$name.log") 2>&1 &
else
  setsid "$@" &
fi
pid=$!
printf '%s\n' "$pid" > "$session/$name.pid"
wait "$pid"
status=$?
cleanup
pid=
echo "[$name] exited with status $status. Press Enter to close."
read -r _ || true
exit "$status"
