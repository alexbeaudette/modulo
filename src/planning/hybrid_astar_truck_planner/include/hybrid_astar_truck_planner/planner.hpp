// Hybrid A* for a car-like truck with Reeds-Shepp analytic expansion. ROS-free.
//
// plan() runs a short ladder, cheapest first, and stops at the first success:
//   tier 0  default lattice, non-target parking bays blocked
//   tier 1  finer lattice (half the cell, more steering samples), all empty bays usable
//   tier 2  as tier 1 with the collision margin scaled by fallback_margin_scale
// Every tier starts with a direct Reeds-Shepp shot from the start (all words,
// cheapest first), keeps shooting during the search, and keeps searching a
// little after the first solution to improve it. The result is then shortened
// with Reeds-Shepp shortcuts and re-validated densely.
#pragma once

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "hybrid_astar_truck_planner/common.hpp"
#include "hybrid_astar_truck_planner/grid_map.hpp"

namespace hybrid_astar_truck_planner
{

// Footprint test: circumscribed/inscribed disc against the distance field first,
// then the exact rectangle against the occupancy rows.
class CollisionChecker
{
public:
  CollisionChecker(const GridMap * grid, const VehicleParams & vehicle);
  bool collides(double x, double y, double c, double s, double margin) const;
  bool collides(const Pose2D & p, double margin) const
  {
    return collides(p.x, p.y, std::cos(p.yaw), std::sin(p.yaw), margin);
  }
  // Clearance of the body centre minus the inflated half width [m] (< 0 near a wall).
  double lateralClearance(double x, double y, double c, double s, double margin) const;

private:
  const GridMap * grid_;
  double offset_, half_len_, half_wid_, slack_;
};

// 2-D Dijkstra from the goal's body centre over cells where the body centre fits
// (clearance >= inflated half width). Gives the obstacle-aware lower bound and a
// fail-fast reachability test.
class HolonomicHeuristic
{
public:
  void compute(const GridMap & grid, double gx, double gy, double min_clearance, double resolution);
  double at(double x, double y) const;  // infinity when unreachable

private:
  int w_{0}, h_{0};
  double res_{0.1}, ox_{0.0}, oy_{0.0};
  std::vector<float> cost_;
};

class Planner
{
public:
  Planner(const VehicleParams & vehicle, const PlannerParams & params);

  void setMap(std::shared_ptr<const MapData> map);
  bool hasMap() const {return map_ != nullptr;}
  const VehicleParams & vehicle() const {return vehicle_;}
  const PlannerParams & params() const {return params_;}
  void setParams(const PlannerParams & params) {params_ = params;}

  PlanResult plan(const Pose2D & start, const Pose2D & goal);

  // Dense collision check of a path with the given margin; empty string if valid.
  std::string validate(const Path & path, double margin) const;
  bool poseCollides(const Pose2D & p, double margin) const;
  // Body-centre clearance minus the half width [m]: a cheap, conservative
  // measure of how close the body is to obstacles (used for the speed profile).
  double bodyClearance(const Pose2D & p) const;

private:
  struct Context;
  struct Tier;

  bool searchTier(
    Context & ctx, const Tier & tier, Path & out, PlanStats & stats, std::string & why, bool & exhausted);
  void smooth(Context & ctx, Path & path) const;

  VehicleParams vehicle_;
  PlannerParams params_;
  std::shared_ptr<const MapData> map_;
};

}  // namespace hybrid_astar_truck_planner
