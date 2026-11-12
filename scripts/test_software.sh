#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
profile=${1:-hardware}
[[ $# -eq 0 ]] || shift
paths=("$STACK_ROOT"/tests/test_*.py)
packages=()
case "$profile" in
  hardware) packages=(agilex_vehicle) ;;
  localization) packages=(agilex_localization lidar_obstacles) ;;
  planner) packages=(planner planner_core) ;;
  controller) packages=(truck_trailer_mpc truck_mpc truck_lqr truck_trailer_lqr thesis_controllers) ;;
  sim) packages=(agilex_sim) ;;
  all) packages=(agilex_vehicle agilex_localization lidar_obstacles planner planner_core truck_trailer_mpc truck_mpc truck_lqr truck_trailer_lqr thesis_controllers agilex_sim) ;;
  --help|-h) echo "Usage: $0 [hardware|localization|planner|controller|sim|all] [pytest options]"; exit 0 ;;
  *) echo "Unknown test profile: $profile" >&2; exit 2 ;;
esac
source_stack
if [[ $profile == controller || $profile == all ]]; then
  paths+=("$STACK_ROOT/tests/control")
fi
shopt -s globstar nullglob
for package in "${packages[@]}"; do
  ros2 pkg prefix "$package" >/dev/null || { echo "Build $package first (see docs/building.md)." >&2; exit 1; }
  for directory in "$STACK_ROOT/src"/**/"$package"; do
    [[ ! -d $directory/test ]] || paths+=("$directory/test")
  done
done
python=${TEST_PYTHON:-python3}
if [[ -z ${TEST_PYTHON:-} && -x $STACK_ROOT/.venv-mapping/bin/python ]]; then python=$STACK_ROOT/.venv-mapping/bin/python; fi
cd "$STACK_ROOT"
mkdir -p .cache/pytest
exec "$python" -m pytest -q "${paths[@]}" "$@"
