#pragma once

#include "geometry_msgs/msg/pose.hpp"

#include <cmath>

namespace v5_native_tf2
{

inline double getYaw(const v5_native_geometry_msgs::msg::Quaternion & q)
{
  const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
  const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
  return std::atan2(siny_cosp, cosy_cosp);
}

}  // namespace tf2
