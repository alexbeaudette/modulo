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
#include "truck_hybrid_astar/pedestrian_protocol.hpp"

namespace truck_hybrid_astar
{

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
