#!/usr/bin/env bash
# Install what this stack needs on top of a ROS 2 desktop install.
# Written for Ubuntu 26.04 + ROS 2 Lyrical; also works on Jazzy/Humble.
#
#   source /opt/ros/lyrical/setup.bash
#   ./scripts/install_deps.sh
set -euo pipefail

DISTRO="${ROS_DISTRO:?source /opt/ros/<distro>/setup.bash first}"

profile=${1:-all}
packages=(git build-essential cmake python3-dev python3-colcon-common-extensions python3-numpy python3-yaml python3-serial
          libpcap-dev libyaml-cpp-dev can-utils terminator python3-venv python3-pip python3-pil
          "ros-${DISTRO}-sensor-msgs-py" "ros-${DISTRO}-tf2-ros" "ros-${DISTRO}-rviz2"
          "ros-${DISTRO}-std-srvs" "ros-${DISTRO}-rosbag2-storage-mcap"
          "ros-${DISTRO}-robot-state-publisher" "ros-${DISTRO}-xacro")
case "$profile" in
  sensors) ;;
  localization) packages+=(python3-scipy) ;;
  manual|differential) packages+=(python3-scipy python3-pytest "ros-${DISTRO}-joy") ;;
  sim|all) packages+=(python3-scipy python3-matplotlib python3-pytest "ros-${DISTRO}-joy") ;;
  --help|-h) echo "Usage: $0 [sensors|localization|sim|differential|manual|all]"; exit 0 ;;
  *) echo "Unknown dependency profile: $profile" >&2; exit 2 ;;
esac
if [[ $profile == localization || $profile == differential || $profile == manual || $profile == all ]]; then
  packages+=("ros-${DISTRO}-slam-toolbox")
fi
sudo apt-get update
sudo apt-get install -y "${packages[@]}"
if [[ $profile == sim || $profile == manual || $profile == differential || $profile == all ]]; then
  # Qt for Python for ./launch.sh: PySide6 where packaged (Ubuntu 24.04+), else PyQt5.
  sudo apt-get install -y python3-pyside6.qtwidgets 2>/dev/null || sudo apt-get install -y python3-pyqt5
fi
if [[ $profile == sim || $profile == all ]]; then
  if ! python3 -c "import osqp; assert int(osqp.__version__.split('.')[0]) == 1" 2>/dev/null; then
    sudo apt-get install -y python3-osqp 2>/dev/null || true
    if ! python3 -c "import osqp; assert int(osqp.__version__.split('.')[0]) == 1" 2>/dev/null; then
      python3 -m pip install --user --break-system-packages 'osqp>=1,<2'
    fi
  fi
  python3 -c "import numpy, scipy, osqp, yaml, serial; print('python dependencies OK')"
fi

# Serial and CAN access without sudo for the IMU (dialout).
if ! id -nG "$USER" | grep -qw dialout; then
  sudo usermod -aG dialout "$USER"
  echo "Added $USER to dialout: log out and back in for the IMU port to be readable."
fi
