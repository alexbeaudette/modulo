#!/usr/bin/env bash
# Optional dependencies, confined to this workspace; no system pip changes.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
source_ros
python3 -m venv --system-site-packages "$STACK_ROOT/.venv-mapping"
python=$STACK_ROOT/.venv-mapping/bin/python
# KISS-ICP 1.3.0's source build uses scikit-build-core's pre-0.8 config key.
# Install the build backend first, then disable build isolation for this package.
"$python" -m pip install 'scikit-build-core==0.7.1' 'pyproject-metadata==0.8.0' pathspec pybind11 ninja pyyaml matplotlib scipy
# The PyPI 1.3.0 source archive omits its pybind sources; use the pinned
# upstream tag so source builds (including Python 3.14) have those files.
"$python" -m pip install --no-build-isolation 'git+https://github.com/PRBonn/kiss-icp.git@v1.3.0#subdirectory=python'
"$python" -c 'from kiss_icp.kiss_icp import KissICP; import rosbag2_py; print("Offline mapper ready")'
