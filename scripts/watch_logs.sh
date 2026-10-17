#!/usr/bin/env bash
# Follow a GUI session's logs live in one Terminator window, a pane per log (the app's Terminals button).
#   ./scripts/watch_logs.sh <log-dir> [name ...]   names: logs that start later, such as planning and control
# The panes only watch: closing the window stops nothing.
set -euo pipefail
dir=${1:?Usage: $0 <log-dir> [name ...]}
shift
command -v terminator >/dev/null || { echo "Install Terminator: sudo apt install terminator" >&2; exit 1; }
names=()
for log in "$dir"/*.log; do
  [[ -f $log ]] && names+=("$(basename -- "$log" .log)")
done
for name in "$@"; do
  [[ " ${names[*]} " == *" $name "* ]] || names+=("$name")
done
[[ ${#names[@]} -gt 0 ]] || { echo "No logs in $dir yet." >&2; exit 1; }
panes=$dir/.terminals
mkdir -p "$panes"
for name in "${names[@]}"; do
  log=$dir/$name.log
  { printf '[[ -f %q ]] || echo %q\n' "$log" "$name has not started yet."
    printf 'until [[ -f %q ]]; do sleep 0.5; done\n' "$log"
    printf 'exec tail -n 200 -F %q\n' "$log"; } > "$panes/$name.command.sh"
done
python3 "$(dirname -- "${BASH_SOURCE[0]}")/terminal_layout.py" "$panes" "${names[@]}"
exec terminator --no-dbus --title="AgileX logs: $(basename -- "$dir")" --config-json "$panes/layout.json"
