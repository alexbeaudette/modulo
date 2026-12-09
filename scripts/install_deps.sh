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
          libpcap-dev libyaml-cpp-dev can-utils terminator python3-venv python3-pip
          "ros-${DISTRO}-sensor-msgs-py" "ros-${DISTRO}-tf2-ros" "ros-${DISTRO}-rviz2"
          "ros-${DISTRO}-std-srvs" "ros-${DISTRO}-rosbag2-storage-mcap"
          "ros-${DISTRO}-robot-state-publisher" "ros-${DISTRO}-xacro")
case "$profile" in
  sensors) ;;
  localization) packages+=(python3-scipy) ;;
  sim|all) packages+=(python3-scipy python3-matplotlib python3-pytest "ros-${DISTRO}-joy") ;;
  --help|-h) echo "Usage: $0 [sensors|localization|sim|all]"; exit 0 ;;
  *) echo "Unknown dependency profile: $profile" >&2; exit 2 ;;
esac
sudo apt-get update
sudo apt-get install -y "${packages[@]}"
if [[ $profile == sim || $profile == all ]]; then
  # Qt for Python for ./launch.sh: PySide6 where packaged (Ubuntu 24.04+), else PyQt5.
  sudo apt-get install -y python3-pyside6.qtwidgets 2>/dev/null || sudo apt-get install -y python3-pyqt5
fi
if [[ $profile == sim || $profile == all ]]; then
  # Colcon's ROS entry points use the system interpreter, even in an active venv.
  ros_python=/usr/bin/python3
  if ! "$ros_python" -c "import osqp; assert int(osqp.__version__.split('.')[0]) == 1" 2>/dev/null; then
    sudo apt-get install -y python3-osqp 2>/dev/null || true
    if ! "$ros_python" -c "import osqp; assert int(osqp.__version__.split('.')[0]) == 1" 2>/dev/null; then
      "$ros_python" -m pip install --user --break-system-packages 'osqp>=1,<2'
    fi
  fi
  if ! "$ros_python" -c "import quadprog; from importlib.metadata import version; assert (0, 1, 13) <= tuple(map(int, version('quadprog').split('.')[:3])) < (0, 2, 0)" 2>/dev/null; then
    "$ros_python" -m pip install --user --break-system-packages 'quadprog>=0.1.13,<0.2'
  fi
  "$ros_python" -c "import numpy, scipy, osqp, quadprog, yaml, serial; print('python dependencies OK')"
fi

# Serial and CAN access without sudo for the IMU (dialout).
if ! id -nG "$USER" | grep -qw dialout; then
  sudo usermod -aG dialout "$USER"
  echo "Added $USER to dialout: log out and back in for the IMU port to be readable."
fi
