#!/usr/bin/env bash
# Compatibility entry point for the standalone modulo app.
set -euo pipefail
exec "$(dirname -- "${BASH_SOURCE[0]}")/../launch.sh" "$@"
