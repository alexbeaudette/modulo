cmake_minimum_required(VERSION 3.16)
project(agilex_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Control.msg"
  "msg/Lateral.msg"
  "msg/Longitudinal.msg"
  "msg/Trajectory.msg"
  "msg/TrajectoryPoint.msg"
  "msg/VelocityReport.msg"
  "msg/WheelRpm.msg"
  "msg/SteeringReport.msg"
  "msg/ControlModeReport.msg"
  "msg/TrailerState.msg"
  "msg/SessionStatus.msg"
  "srv/SessionCommand.srv"
  DEPENDENCIES builtin_interfaces geometry_msgs std_msgs)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
