#!/usr/bin/env bash
# Explicit opt-in installation of the SAME shared cores used by CarSim.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "Usage: $0 /path/to/four_state_mpc-0.1.0-py3-none-any.whl /path/to/thesis_lqr-0.1.0-py3-none-any.whl" >&2
  exit 2
fi
wheel=$(realpath "$1")
lqr=$(realpath "$2")
[[ -f "$wheel" && -f "$lqr" ]] || { echo "Frozen MPC/LQR wheel missing" >&2; exit 2; }
expected=bcbe7ff60358aa502060f345ef05f49d3e2300395ac6974da1b10ae2f30f8731
actual=$(sha256sum "$wheel")
[[ ${actual%% *} == "$expected" ]] || { echo "Frozen MPC wheel hash mismatch; refusing a different controller" >&2; exit 2; }
expected_lqr=cb90ed60feec679cd57f759c3d2cb87dfc702cc19a392a2761155227121e46a3
actual_lqr=$(sha256sum "$lqr")
[[ ${actual_lqr%% *} == "$expected_lqr" ]] || { echo "Frozen LQR wheel hash mismatch; refusing a different controller" >&2; exit 2; }
python=${THESIS_PYTHON:-python3}
# Run on the target ROS Python installation. Numerical dependencies are supplied
# by install_deps.sh; no CarSim/FMPy dependency is needed for these control APIs.
install_flags=(--no-deps --force-reinstall)
if "$python" -c 'import sys; sys.exit(0 if sys.prefix == sys.base_prefix else 1)'; then
  install_flags+=(--user --break-system-packages)
fi
"$python" -m pip install "${install_flags[@]}" "$wheel" "$lqr"
"$python" -c 'from four_state_mpc import ErrorStateV1MpcController, ExperimentalKinematicMpc; from thesis_lqr import ArticulatedLQRController; import four_state_mpc, thesis_lqr; print(four_state_mpc.__file__); print(thesis_lqr.__file__)'
