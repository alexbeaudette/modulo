#pragma once

#include "geometry_msgs/msg/pose.hpp"

#include <cmath>

namespace v5_native_autoware_utils
{

inline v5_native_geometry_msgs::msg::Quaternion create_quaternion_from_yaw(const double yaw)
{
  v5_native_geometry_msgs::msg::Quaternion q;
  q.z = std::sin(0.5 * yaw);
  q.w = std::cos(0.5 * yaw);
  return q;
}

}  // namespace autoware_utils
