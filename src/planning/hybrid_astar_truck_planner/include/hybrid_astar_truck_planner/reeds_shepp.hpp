// Reeds-Shepp curves: every word of the 48 families (Reeds & Shepp 1990, with the
// OMPL corrections), not only the shortest, so the planner can fall back to the
// next candidate when the shortest one collides. ROS-free.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "hybrid_astar_truck_planner/common.hpp"

namespace hybrid_astar_truck_planner
{
namespace rs
{

enum class Seg : uint8_t { kNop = 0, kLeft, kStraight, kRight };

struct RsPath
{
  std::array<Seg, 5> type{};
  std::array<double, 5> len{};  // signed, in units of the turning radius (< 0 = reverse)
  double total{0.0};            // sum of |len|
};

// All candidate words from (0, 0, 0) to (x, y, phi) for a unit turning radius.
void allPaths(double x, double y, double phi, std::vector<RsPath> & out);
// Length of the shortest word for a unit turning radius.
double shortestLength(double x, double y, double phi);

// World-frame helpers.
void candidates(const Pose2D & from, const Pose2D & to, double radius, std::vector<RsPath> & out);
double distance(const Pose2D & from, const Pose2D & to, double radius);
// Appends the word as constant-curvature pieces (zero-length segments dropped).
void appendPieces(const RsPath & path, double radius, std::vector<Piece> & out);

}  // namespace rs
}  // namespace hybrid_astar_truck_planner
