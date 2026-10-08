#!/usr/bin/env bash
# Install what this stack needs on top of a ROS 2 desktop install.
# Written for Ubuntu 26.04 + ROS 2 Lyrical; also works on Jazzy/Humble.
#
#   source /opt/ros/lyrical/setup.bash
#   ./scripts/install_deps.sh
set -euo pipefail

DISTRO="${ROS_DISTRO:?source /opt/ros/<distro>/setup.bash first}"

sudo apt-get update
sudo apt-get install -y \
  python3-colcon-common-extensions \
  python3-numpy python3-scipy python3-yaml python3-serial python3-matplotlib python3-pytest \
  libpcap-dev libyaml-cpp-dev can-utils \
  "ros-${DISTRO}-sensor-msgs-py" "ros-${DISTRO}-tf2-ros" "ros-${DISTRO}-rviz2" \
  "ros-${DISTRO}-joy" "ros-${DISTRO}-std-srvs"

# OSQP (the four-state MPC's QP solver) is the only pip package. Ubuntu marks
# the system Python as externally managed, hence --break-system-packages; it
# installs into ~/.local only.
if ! python3 -c "import osqp" 2>/dev/null; then
  sudo apt-get install -y python3-osqp 2>/dev/null \
    || python3 -m pip install --user --break-system-packages osqp
fi
python3 -c "import numpy, scipy, osqp, yaml, serial; print('python deps OK: numpy', numpy.__version__, '| scipy', scipy.__version__, '| osqp', osqp.__version__)"

# Serial and CAN access without sudo for the IMU (dialout).
if ! id -nG "$USER" | grep -qw dialout; then
  sudo usermod -aG dialout "$USER"
  echo "Added $USER to dialout: log out and back in for the IMU port to be readable."
fi
