#pragma once

#include "rclcpp/time.hpp"

#include <memory>

namespace v5_native_rclcpp
{

class Clock
{
public:
  using SharedPtr = std::shared_ptr<Clock>;

  Time now() const { return Time{}; }
};

}  // namespace rclcpp
