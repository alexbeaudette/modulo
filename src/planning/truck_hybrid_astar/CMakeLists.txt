cmake_minimum_required(VERSION 3.20)
project(truck_hybrid_astar C CXX)

# The search is ~10x slower unoptimised; colcon passes no build type by default.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  msg/TrajectoryPoint.msg
  msg/Trajectory.msg
  DEPENDENCIES std_msgs)

# ROS-free planning core (map, footprint check, Reeds-Shepp, Hybrid A*, trajectory).
add_library(${PROJECT_NAME}_core STATIC
  src/core/grid_map.cpp
  src/core/reeds_shepp.cpp
  src/core/planner.cpp
  src/core/trajectory.cpp)
target_include_directories(${PROJECT_NAME}_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(${PROJECT_NAME}_core PUBLIC cxx_std_17)
set_target_properties(${PROJECT_NAME}_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(${PROJECT_NAME}_node src/planner_node.cpp)
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} rosidl_typesupport_cpp)
target_link_libraries(${PROJECT_NAME}_node
  ${PROJECT_NAME}_core
  rclcpp::rclcpp
  ${std_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${visualization_msgs_TARGETS}
  "${cpp_typesupport_target}")

install(TARGETS ${PROJECT_NAME}_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  enable_testing()
  add_executable(truck_pedestrian_gate_test test/pedestrian_gate_test.cpp)
  target_link_libraries(truck_pedestrian_gate_test ${PROJECT_NAME}_core)
  add_test(NAME truck_pedestrian_gate_test COMMAND truck_pedestrian_gate_test)
endif()

install(DIRECTORY include/ DESTINATION include)
ament_export_include_directories(include)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
