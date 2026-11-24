#pragma once

#include "geometry_msgs/msg/pose.hpp"
#include "std_msgs/msg/header.hpp"

namespace v5_native_geometry_msgs::msg
{

struct PoseStamped
{
  v5_native_std_msgs::msg::Header header;
  Pose pose;
};

}  // namespace v5_native_geometry_msgs::msg
