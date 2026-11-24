#pragma once

#include "geometry_msgs/msg/pose.hpp"
#include "std_msgs/msg/header.hpp"

#include <cstdint>
#include <vector>

namespace v5_native_nav_msgs::msg
{

struct MapMetaData
{
  double resolution = 0.0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  v5_native_geometry_msgs::msg::Pose origin;
};

struct OccupancyGrid
{
  v5_native_std_msgs::msg::Header header;
  MapMetaData info;
  std::vector<std::int8_t> data;
};

}  // namespace v5_native_nav_msgs::msg
