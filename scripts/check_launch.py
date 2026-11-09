#!/usr/bin/env python3
"""Evaluate the selected launch component without executing any nodes."""
import importlib.util
import os
from pathlib import Path
import sys

from ament_index_python.packages import PackageNotFoundError, get_package_prefix, get_package_share_directory
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
from launch_ros.actions import Node
from launch_ros.substitutions import ExecutableInPackage


def main():
    path = Path(get_package_share_directory("agilex_bringup")) / "launch/agilex.launch.py"
    spec = importlib.util.spec_from_file_location("agilex_launch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context = LaunchContext()
    declarations = [action for action in module.generate_launch_description().entities
                    if isinstance(action, DeclareLaunchArgument)]
    for declaration in declarations:
        context.launch_configurations[declaration.name] = perform_substitutions(context, declaration.default_value)
    for argument in sys.argv[1:]:
        name, value = argument.split(":=", 1)
        if name not in context.launch_configurations:
            raise ValueError(f"Unknown launch argument: {name}")
        context.launch_configurations[name] = value
    for action in module._setup(context):
        if isinstance(action, Node):
            package = perform_substitutions(context, normalize_to_list_of_substitutions(action.node_package))
            executable = perform_substitutions(context, normalize_to_list_of_substitutions(action.node_executable))
            try:
                get_package_prefix(package)
            except PackageNotFoundError:
                if package == "slam_toolbox":
                    raise RuntimeError("2D mapping needs SLAM Toolbox. Install with: sudo apt-get install "
                                       f"ros-{os.environ.get('ROS_DISTRO', 'lyrical')}-slam-toolbox") from None
                raise
            ExecutableInPackage(package=package, executable=executable).perform(context)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"Launch preflight failed: {error}")
