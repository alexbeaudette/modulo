// Shared types for the truck-only Hybrid A* planner. ROS-free.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace hybrid_astar_truck_planner
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

inline double normalizeAngle(double a)
{
  a = std::fmod(a + kPi, kTwoPi);
  if (a < 0.0) {a += kTwoPi;}
  return a - kPi;
}

struct Pose2D
{
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
};

// One constant-curvature piece of a path: the exact solution of the kinematic
// bicycle model at a fixed tire angle. length < 0 means reverse.
struct Piece
{
  double kappa{0.0};   // dyaw / d(signed distance) = tan(steer) / wheelbase [1/m]
  double length{0.0};  // signed arc length [m]
};

// Exact pose after driving a piece for signed distance s (closed form, no integration error).
inline Pose2D advance(const Pose2D & p, double kappa, double s)
{
  const double dyaw = kappa * s;
  Pose2D q;
  if (std::fabs(dyaw) < 1e-9) {
    q.x = p.x + s * std::cos(p.yaw);
    q.y = p.y + s * std::sin(p.yaw);
  } else {
    q.x = p.x + (std::sin(p.yaw + dyaw) - std::sin(p.yaw)) / kappa;
    q.y = p.y - (std::cos(p.yaw + dyaw) - std::cos(p.yaw)) / kappa;
  }
  q.yaw = normalizeAngle(p.yaw + dyaw);
  return q;
}

// A path is a start pose plus pieces; every pose on it follows exactly from them.
struct Path
{
  Pose2D start;
  std::vector<Piece> pieces;

  double length() const
  {
    double l = 0.0;
    for (const auto & pc : pieces) {l += std::fabs(pc.length);}
    return l;
  }
  int cusps() const
  {
    int n = 0;
    int dir = 0;
    for (const auto & pc : pieces) {
      const int d = pc.length >= 0.0 ? 1 : -1;
      if (dir != 0 && d != dir) {++n;}
      dir = d;
    }
    return n;
  }
  Pose2D end() const
  {
    Pose2D p = start;
    for (const auto & pc : pieces) {p = advance(p, pc.kappa, pc.length);}
    return p;
  }
};

struct VehicleParams
{
  double wheelbase{0.70};      // [m] rear axle -> front axle (shared stack model)
  double max_steer{0.38};      // [rad] steering the planner may use (physical lock 0.42)
  double length{1.15};         // [m] body length
  double width{0.74};         // [m] body width
  double rear_overhang{0.15};  // [m] rear axle -> rear bumper

  double maxCurvature() const {return std::tan(max_steer) / wheelbase;}
  double minTurningRadius() const {return wheelbase / std::tan(max_steer);}
  // Body centre ahead of the rear axle (the planning point).
  double centerOffset() const {return 0.5 * length - rear_overhang;}
};

struct PlannerParams
{
  // Collision
  double collision_margin{0.10};        // [m] added on every side of the body
  double relaxed_margin_radius{1.0};    // [m] around a start/goal that only fits with a smaller margin
  double fallback_margin_scale{0.5};    // last tier's margin = scale * collision_margin (1 disables it)
  double collision_step{0.05};          // [m] spacing of footprint checks along motions

  // Search lattice
  double xy_resolution{0.10};           // [m] closed-set cell size
  int yaw_bins{72};                     // closed-set heading bins (5 deg)
  double primitive_length{0.0};         // [m] arc length per expansion; <= 0 picks it from the lattice
  int steer_samples{5};                 // per gear, odd (includes straight)
  bool allow_reverse{true};

  // Costs (metres of forward driving)
  double reverse_penalty{1.25};         // multiplier on reverse length...
  double reverse_cheap_length{3.0};     // [m] ...for this much of each reverse segment,
  double reverse_long_penalty{2.5};     // then this one (prefer turning around to long reversing)
  double switch_penalty{2.0};           // per gear change
  double steer_penalty{0.05};           // per metre at full lock
  double steer_change_penalty{0.25};    // per full-lock-to-straight change
  double clearance_weight{0.4};         // per metre when touching the margin
  double clearance_preferred{0.30};     // [m] lateral clearance beyond the margin that costs nothing
  double min_segment_length{0.25};      // [m] shortest gear segment (no micro-shuffles)
  double heuristic_weight{1.5};

  // Analytic (Reeds-Shepp) expansion
  std::vector<double> rs_radius_scales{1.0, 1.6, 2.5};  // x min turning radius
  int rs_check_candidates{6};           // collision-check the cheapest N candidates per shot
  double rs_shot_max_distance{25.0};    // [m]

  // Parking bays (lanelet2 parking_space): tier 0 keeps out of every empty bay
  // except the goal's and bays closer than this to it.
  double bay_unlock_distance{1.0};      // [m]

  // Goal
  int arrival_direction{0};             // 0 any, +1 forward, -1 reverse
  double goal_tolerance_xy{0.05};       // [m] for nodes that land on the goal without a shot
  double goal_tolerance_yaw{0.035};     // [rad]

  // Budget
  double time_budget{3.0};              // [s] whole plan() call
  int max_expansions{300000};
  double improve_ratio{0.3};            // after the first solution, search this much longer

  // Post-processing
  bool smooth{true};
  double smooth_time_budget{0.15};      // [s]
};

struct PlanStats
{
  int expansions{0};
  int attempts{0};
  int tier{-1};
  double time_ms{0.0};
  double margin_used{0.0};
  double cost{0.0};
  bool goal_out{false};  // found by the search rooted at the goal (path reversed)
};

struct PlanResult
{
  bool success{false};
  std::string message;
  Path path;
  PlanStats stats;
};

}  // namespace hybrid_astar_truck_planner
