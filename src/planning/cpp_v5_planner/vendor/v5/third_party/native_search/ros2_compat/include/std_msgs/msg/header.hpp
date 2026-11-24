#pragma once

#include "rclcpp/time.hpp"

#include <string>

namespace v5_native_std_msgs::msg
{

struct Header
{
  v5_native_rclcpp::Time stamp;
  std::string frame_id;
};

}  // namespace v5_native_std_msgs::msg
