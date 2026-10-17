"""Truck-only Hybrid A* planner.

    ros2 launch truck_hybrid_astar truck_hybrid_astar.launch.py \
        map_file:=/path/to/maps/tractor_trailer_rl_lab_parking_map/lanelet2_map.osm

Arguments: map_file (.osm or .yaml, optional when map_topic is used), map_topic,
params_file (defaults to the package's config), use_sim_time.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_params = str(Path(get_package_share_directory("truck_hybrid_astar"),
                              "config", "truck_hybrid_astar.param.yaml"))
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=default_params),
        DeclareLaunchArgument("map_file", default_value=""),
        DeclareLaunchArgument("map_topic", default_value=""),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        Node(
            package="truck_hybrid_astar",
            executable="truck_hybrid_astar_node",
            name="truck_hybrid_astar",
            output="screen",
            parameters=[
                LaunchConfiguration("params_file"),
                {
                    "map_file": LaunchConfiguration("map_file"),
                    "map_topic": LaunchConfiguration("map_topic"),
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                },
            ],
        ),
    ])
