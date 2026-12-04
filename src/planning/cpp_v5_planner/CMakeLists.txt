cmake_minimum_required(VERSION 3.20)
project(cpp_v5_planner VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
include(CTest)
option(CPP_V5_WITH_ROS "Build the ROS 2 planner node" ON)

# The vendored core is an independent, versioned source copy. No sibling
# research checkout, Python process or runtime package download is required.
add_subdirectory(vendor/v5)
find_package(Threads REQUIRED)
add_library(cpp_v5_robot STATIC src/map.cpp src/adapter.cpp)
target_include_directories(cpp_v5_robot PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(cpp_v5_robot PUBLIC v5_planner Threads::Threads)
target_compile_features(cpp_v5_robot PUBLIC cxx_std_17)
if(MSVC)
  target_compile_options(cpp_v5_robot PRIVATE /W4 /permissive-)
else()
  target_compile_options(cpp_v5_robot PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(cpp_v5_plan_offline app/offline.cpp)
target_link_libraries(cpp_v5_plan_offline PRIVATE cpp_v5_robot)
if(BUILD_TESTING)
  add_executable(cpp_v5_adapter_tests tests/adapter_tests.cpp)
  target_link_libraries(cpp_v5_adapter_tests PRIVATE cpp_v5_robot)
  add_test(NAME cpp_v5_adapter COMMAND cpp_v5_adapter_tests)
  set_tests_properties(cpp_v5_adapter PROPERTIES TIMEOUT 45)
endif()

if(CPP_V5_WITH_ROS)
  find_package(ament_cmake REQUIRED)
  find_package(rclcpp REQUIRED)
  find_package(truck_hybrid_astar REQUIRED)
  find_package(rcl_interfaces REQUIRED)
  find_package(agilex_msgs REQUIRED)
  find_package(geometry_msgs REQUIRED)
  find_package(nav_msgs REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(std_msgs REQUIRED)
  find_package(visualization_msgs REQUIRED)
  add_executable(cpp_v5_planner src/node.cpp)
  target_include_directories(cpp_v5_planner PRIVATE ${truck_hybrid_astar_INCLUDE_DIRS})
  target_link_libraries(cpp_v5_planner PRIVATE
    cpp_v5_robot
    rclcpp::rclcpp
    ${rcl_interfaces_TARGETS}
    ${agilex_msgs_TARGETS}
    ${geometry_msgs_TARGETS}
    ${nav_msgs_TARGETS}
    ${sensor_msgs_TARGETS}
    ${std_msgs_TARGETS}
    ${visualization_msgs_TARGETS})
  if(BUILD_TESTING)
    foreach(direction forward reverse)
      add_test(NAME cpp_v5_ros_${direction}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/ros_smoke.py
          --executable $<TARGET_FILE:cpp_v5_planner> --direction ${direction})
      set_tests_properties(cpp_v5_ros_${direction} PROPERTIES TIMEOUT 40 RUN_SERIAL TRUE)
    endforeach()
    foreach(source map lidar)
      add_test(NAME cpp_v5_override_${source}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/ros_collision_override.py
          --executable $<TARGET_FILE:cpp_v5_planner> --source ${source})
      set_tests_properties(cpp_v5_override_${source} PROPERTIES TIMEOUT 45 RUN_SERIAL TRUE)
      add_test(NAME cpp_v5_override_${source}_pedestrian
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/ros_collision_override.py
          --executable $<TARGET_FILE:cpp_v5_planner> --source ${source} --pedestrian)
      set_tests_properties(cpp_v5_override_${source}_pedestrian PROPERTIES TIMEOUT 45 RUN_SERIAL TRUE)
    endforeach()
  endif()
  install(TARGETS cpp_v5_planner cpp_v5_plan_offline DESTINATION lib/${PROJECT_NAME})
  install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
  ament_package()
else()
  install(TARGETS cpp_v5_plan_offline DESTINATION bin)
endif()
