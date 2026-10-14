#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
profile=${1:-hardware}
[[ $# -eq 0 ]] || shift
paths=("$STACK_ROOT/tests")
packages=()
case "$profile" in
  hardware) packages=(agilex_vehicle) ;;
  localization) packages=(agilex_localization) ;;
  planner) packages=(planner planner_core) ;;
  controller) packages=(four_state_mpc_controller truck_controller) ;;
  sim) packages=(agilex_sim) ;;
  all) packages=(agilex_vehicle agilex_localization planner planner_core four_state_mpc_controller truck_controller agilex_sim) ;;
  --help|-h) echo "Usage: $0 [hardware|localization|planner|controller|sim|all] [pytest options]"; exit 0 ;;
  *) echo "Unknown test profile: $profile" >&2; exit 2 ;;
esac
source_stack
for package in "${packages[@]}"; do
  ros2 pkg prefix "$package" >/dev/null || { echo "Build $package first (see docs/building.md)." >&2; exit 1; }
  for directory in "$STACK_ROOT/src"/*/"$package"; do
    [[ ! -d $directory/test ]] || paths+=("$directory/test")
  done
done
python=${TEST_PYTHON:-python3}
if [[ -z ${TEST_PYTHON:-} && -x $STACK_ROOT/.venv-mapping/bin/python ]]; then python=$STACK_ROOT/.venv-mapping/bin/python; fi
cd "$STACK_ROOT"
exec "$python" -m pytest -q "${paths[@]}" "$@"
