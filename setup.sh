#!/usr/bin/env bash
# One-time setup; normal recording and mapping need no rebuild.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/common.sh"
profile=${1:-mapping}
source_ros
case "$profile" in
  mapping)
    "$STACK_ROOT/scripts/install_deps.sh" localization
    "$STACK_ROOT/scripts/build.sh" localization
    "$STACK_ROOT/scripts/install_mapping_deps.sh" ;;
  sensors|sim|all)
    "$STACK_ROOT/scripts/install_deps.sh" "$profile"
    "$STACK_ROOT/scripts/build.sh" "$profile" ;;
  --help|-h) echo "Usage: $0 [mapping|sensors|sim|all]" ;;
  *) echo "Unknown setup profile: $profile" >&2; exit 2 ;;
esac
