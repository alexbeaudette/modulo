// Turns a planned path into a timed reference: exact samples, signed speed, gear segments. ROS-free.
#pragma once

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "hybrid_astar_truck_planner/common.hpp"

namespace hybrid_astar_truck_planner
{

struct SpeedParams
{
  double resolution{0.05};          // [m] point spacing
  double max_speed_forward{0.30};   // [m/s]
  double max_speed_reverse{0.25};   // [m/s]
  double min_speed{0.08};           // [m/s] floor everywhere except the stop at each segment end
  double max_accel{0.25};           // [m/s^2]
  double max_decel{0.25};           // [m/s^2]
  double max_lateral_accel{0.35};   // [m/s^2]
  double max_steer_rate{0.8};       // [rad/s] slows down where the tire angle has to change
  double steer_window{0.30};        // [m] travel allowed for a tire-angle change
  double slow_clearance{0.20};      // [m] below this body clearance the speed ramps down...
  double slow_speed{0.10};          // [m/s] ...to this at zero clearance
};

struct TrajectoryPoint
{
  double x{0.0}, y{0.0}, yaw{0.0};
  double curvature{0.0};  // dyaw / d(signed distance)
  double steering{0.0};   // front tire angle [rad]
  double velocity{0.0};   // signed [m/s]; 0 at every cusp and at the end
  double s{0.0};          // cumulative distance travelled [m]
  double t{0.0};          // time from start [s]
  int8_t direction{1};    // +1 forward, -1 reverse
};

// Samples the path (cusp points appear once, as the end of the incoming segment).
// `clearance` (optional) gives the body's clearance to obstacles at a pose [m].
std::vector<TrajectoryPoint> buildTrajectory(
  const Path & path, const VehicleParams & vehicle, const SpeedParams & speed,
  const std::function<double(const Pose2D &)> & clearance = nullptr);

// [first, last] index ranges of the single-gear segments. Consecutive ranges share
// the cusp point (last of one == first of the next).
std::vector<std::pair<size_t, size_t>> gearSegments(const std::vector<TrajectoryPoint> & traj);

}  // namespace hybrid_astar_truck_planner
