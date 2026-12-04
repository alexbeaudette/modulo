"""Independent standardized PS4/Xbox input check or manual CAN driving."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    vehicle_config = str(Path(get_package_share_directory("agilex_vehicle")) /
                         "config/hunter_can.param.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("vehicle", default_value="false"),
        DeclareLaunchArgument("device_id", default_value="0"),
        DeclareLaunchArgument("can_interface", default_value="can1"),
        Node(package="joy", executable="game_controller_node", name="joy_node",
             output="screen", parameters=[{
                 "device_id": ParameterValue(LaunchConfiguration("device_id"), value_type=int),
                 "autorepeat_rate": 20.0, "deadzone": 0.05, "sticky_buttons": False,
             }]),
        Node(package="agilex_vehicle", executable="hunter_can", name="hunter_can",
             output="screen", condition=IfCondition(LaunchConfiguration("vehicle")),
             parameters=[vehicle_config, {
                 "can_interface": LaunchConfiguration("can_interface"),
                 "receive_only": False, "manual_only": True, "joy_enabled": True,
                 # SDL standardized indices, shared by supported PS4 and Xbox pads.
                 "joy_speed_axis": 1, "joy_steer_axis": 2,
                 "joy_deadman_button": 9, "joy_engage_button": 6,
                 "joy_auto_enable_button": 10, "joy_max_speed_mps": 0.3,
             }]),
    ])
