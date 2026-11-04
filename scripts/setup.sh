#!/usr/bin/env bash
# One-time setup: dependencies and build. Then run ./launch.sh.
#   ./scripts/setup.sh          everything the app uses, including the offline mapper for Make map
#   ./scripts/setup.sh mapping  only sensors, localization and the offline mapper
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
profile=${1:-all}
source_ros
case "$profile" in
  mapping)
    "$STACK_ROOT/scripts/install_deps.sh" localization
    "$STACK_ROOT/scripts/build.sh" localization
    "$STACK_ROOT/scripts/install_mapping_deps.sh" ;;
  all)
    "$STACK_ROOT/scripts/install_deps.sh" all
    "$STACK_ROOT/scripts/build.sh" all
    "$STACK_ROOT/scripts/install_mapping_deps.sh" ;;
  sensors|sim|manual|differential)
    "$STACK_ROOT/scripts/install_deps.sh" "$profile"
    "$STACK_ROOT/scripts/build.sh" "$profile" ;;
  --help|-h) echo "Usage: $0 [all|mapping|sensors|sim|differential|manual]" ;;
  *) echo "Unknown setup profile: $profile" >&2; exit 2 ;;
esac
