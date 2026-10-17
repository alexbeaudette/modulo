cmake_minimum_required(VERSION 3.16)
project(agilex_rviz)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(agilex_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rviz_common REQUIRED)
find_package(std_msgs REQUIRED)

# Use the Qt that rviz_common was built with: Qt 5 on Humble, Qt 6 on newer distributions.
if(TARGET Qt6::Widgets)
  set(QT_WIDGETS Qt6::Widgets)
else()
  find_package(Qt5 REQUIRED COMPONENTS Widgets)
  set(QT_WIDGETS Qt5::Widgets)
endif()
set(CMAKE_AUTOMOC ON)

add_library(${PROJECT_NAME} SHARED
  src/agilex_panel.cpp src/agilex_panel.hpp
  src/theme.cpp src/theme.hpp
  src/widgets.cpp src/widgets.hpp)
target_compile_features(${PROJECT_NAME} PRIVATE cxx_std_17)
target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra)
target_link_libraries(${PROJECT_NAME} PRIVATE
  ${QT_WIDGETS}
  ${agilex_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${std_msgs_TARGETS}
  pluginlib::pluginlib
  rclcpp::rclcpp
  rviz_common::rviz_common)

pluginlib_export_plugin_description_file(rviz_common plugin_description.xml)
install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION lib)

ament_package()
