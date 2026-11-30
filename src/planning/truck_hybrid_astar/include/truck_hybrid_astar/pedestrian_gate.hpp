// ROS-free contract for the optional pedestrian supervisor. Distances are map metres.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "truck_hybrid_astar/grid_map.hpp"

namespace truck_hybrid_astar
{

using PedestrianBox = std::array<double, 4>;  // xmin, ymin, xmax, ymax

class PedestrianGate
{
public:
  // Wire layout: [version=1, hold=0|1, generation, box...]. A generation is
  // issued once by the supervisor, never by the planner's normal stall policy.
  bool ingest(const std::vector<double> & values, double received_s)
  {
    valid_ = false;  // malformed input must invalidate an earlier permission
    if (values.size() < 3 || (values.size() - 3) % 4 != 0 || values.size() > 4099 ||
      !std::isfinite(received_s) || values[0] != 1.0 ||
      (values[1] != 0.0 && values[1] != 1.0) || !std::isfinite(values[2]) ||
      values[2] < 0.0 || values[2] > 9007199254740991.0 || std::floor(values[2]) != values[2])
    {return false;}
    const auto generation = static_cast<uint64_t>(values[2]);
    if (generation < generation_ || (generation > generation_ && values[1] != 1.0)) {
      return false;
    }
    std::vector<PedestrianBox> boxes;
    for (size_t k = 3; k < values.size(); k += 4) {
      PedestrianBox b{values[k], values[k + 1], values[k + 2], values[k + 3]};
      for (double v : b) {
        if (!std::isfinite(v) || std::fabs(v) > 1e6) {return false;}
      }
      if (b[0] > b[2] || b[1] > b[3]) {return false;}
      boxes.push_back(b);
    }
    generation_ = generation;
    hold_ = values[1] == 1.0;
    boxes_ = std::move(boxes);
    received_s_ = received_s;
    valid_ = true;
    return true;
  }

  bool fresh(double now_s, double timeout_s = 0.3) const
  {
    const double age = now_s - received_s_;
    return valid_ && std::isfinite(now_s) && age >= 0 && age <= timeout_s;
  }
  bool holding(double now_s, double timeout_s = 0.3) const
  {return !fresh(now_s, timeout_s) || hold_;}
  uint64_t generation() const {return generation_;}
  const std::vector<PedestrianBox> & boxes() const {return boxes_;}

private:
  bool valid_{false}, hold_{true};
  double received_s_{0.0};
  uint64_t generation_{0};
  std::vector<PedestrianBox> boxes_;
};

// Copy the full static map, including parking-space semantics. Mark every cell
// touched by a box (not only centres); static obstacles can never be cleared.
inline MapData pedestrianOverlay(const MapData & base, const std::vector<PedestrianBox> & boxes)
{
  MapData result = base;
  auto & grid = result.grid;
  if (grid.empty()) {return result;}
  const double res = grid.resolution(), ox = grid.originX(), oy = grid.originY();
  auto & occupancy = grid.occupancy();
  for (const auto & b : boxes) {
    if (b[2] < ox || b[3] < oy || b[0] > ox + res * grid.width() ||
      b[1] > oy + res * grid.height()) {continue;}
    auto first = [&](double v, double origin, int size) {
        const double cell = std::floor(std::nextafter((v - origin) / res,
              -std::numeric_limits<double>::infinity()));
        return static_cast<int>(std::clamp(cell, 0.0, static_cast<double>(size - 1)));
      };
    auto last = [&](double v, double origin, int size) {
        return static_cast<int>(std::clamp(std::floor((v - origin) / res),
                 0.0, static_cast<double>(size - 1)));
      };
    const int imin = first(b[0], ox, grid.width()), imax = last(b[2], ox, grid.width());
    const int jmin = first(b[1], oy, grid.height()), jmax = last(b[3], oy, grid.height());
    for (int j = jmin; j <= jmax; ++j) {
      for (int i = imin; i <= imax; ++i) {
        occupancy[static_cast<size_t>(j) * grid.width() + i] = 1;
      }
    }
  }
  grid.finalize();
  return result;
}

}  // namespace truck_hybrid_astar
