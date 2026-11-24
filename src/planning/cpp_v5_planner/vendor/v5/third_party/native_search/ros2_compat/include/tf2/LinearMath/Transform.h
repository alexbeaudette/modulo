#pragma once

#include <cmath>

namespace v5_native_tf2
{

class Vector3
{
public:
  Vector3() = default;
  Vector3(const double x, const double y, const double z) : x_(x), y_(y), z_(z) {}

  double x() const { return x_; }
  double y() const { return y_; }
  double z() const { return z_; }

private:
  double x_ = 0.0;
  double y_ = 0.0;
  double z_ = 0.0;
};

class Transform
{
public:
  Transform() = default;
  Transform(const double x, const double y, const double yaw) : x_(x), y_(y), yaw_(yaw) {}

  Transform inverse() const
  {
    const double c = std::cos(yaw_);
    const double s = std::sin(yaw_);
    return Transform(-(c * x_ + s * y_), s * x_ - c * y_, -yaw_);
  }

  Vector3 operator*(const Vector3 & v) const
  {
    const double c = std::cos(yaw_);
    const double s = std::sin(yaw_);
    return Vector3(x_ + c * v.x() - s * v.y(), y_ + s * v.x() + c * v.y(), v.z());
  }

private:
  double x_ = 0.0;
  double y_ = 0.0;
  double yaw_ = 0.0;
};

}  // namespace tf2
