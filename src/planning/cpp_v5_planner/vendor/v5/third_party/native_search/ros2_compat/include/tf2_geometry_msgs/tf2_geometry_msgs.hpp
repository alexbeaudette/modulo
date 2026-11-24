#pragma once

#include "geometry_msgs/msg/pose.hpp"
#include "tf2/LinearMath/Transform.h"
#include "tf2/utils.h"

namespace v5_native_tf2
{

inline void convert(const v5_native_geometry_msgs::msg::Pose & pose, Transform & transform)
{
  transform = Transform(pose.position.x, pose.position.y, getYaw(pose.orientation));
}

}  // namespace tf2
