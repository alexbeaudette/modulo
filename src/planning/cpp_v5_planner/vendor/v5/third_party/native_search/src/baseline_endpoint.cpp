// Opt-in standalone baseline analytic expansion. No route, V5 template or
// previously solved trajectory is used: seeds are tractor Reeds--Shepp curves.
#include "autoware/truck_trailer_freespace_planner/hybrid_astar.hpp"
#include "autoware/freespace_planning_algorithms/reeds_shepp.hpp"
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace autoware::truck_trailer_freespace_planner
{
double TruckTrailerHybridAstar::planningArticulationLimit() const
{
  // Conservative planner-only clearance for independent replay integrators;
  // the requested external hard limit and common acceptance remain unchanged.
  return param_.max_articulation_angle-kBaselineArticulationBufferRad;
}
std::vector<TruckTrailerState> TruckTrailerHybridAstar::baselineGoalTargets(
    const TruckTrailerState &state) const
{
  if (!param_.goal_region_enabled) return {goal_};
  constexpr double pi = 3.14159265358979323846;
  const double c = std::cos(param_.parking_yaw), s = std::sin(param_.parking_yaw);
  const double dx = state.x - param_.parking_origin_x, dy = state.y - param_.parking_origin_y;
  const double local_x = c*dx + s*dy, local_y = -s*dx + c*dy;
  const double rear = std::max(geometry_.tractor.rear_overhang,
      geometry_.trailer.wheel_base - geometry_.tractor_base2hinge + geometry_.trailer.rear_overhang);
  const double front = std::max(geometry_.tractor.wheel_base + geometry_.tractor.front_overhang,
      geometry_.tractor_base2hinge + geometry_.trailer.front_overhang);
  const double half_width = 0.5 * std::max(geometry_.tractor.width, geometry_.trailer.width);
  const double lo_y = param_.parking_min_lateral + half_width;
  const double hi_y = param_.parking_max_lateral - half_width;
  std::vector<TruckTrailerState> out;
  const int facings = !param_.parking_nominal_orientation &&
      (!param_.parking_require_trailer_yaw || param_.parking_trailer_yaw_either_polarity) ? 2 : 1;
  for (int facing = 0; facing < facings; ++facing)
  {
    const double lo = param_.parking_min_longitudinal + (facing ? front : rear);
    const double hi = param_.parking_max_longitudinal - (facing ? rear : front);
    if (lo > hi || lo_y > hi_y) continue;
    const double yaw = normalizeAngle(param_.parking_yaw + facing*pi);
    // Centre first for connectors; the nearest admissible aligned pose also
    // removes the nominal-point bias from the region heuristic.
    for (int sample = 0; sample < 2; ++sample)
    {
      const double x = sample ? std::clamp(local_x, lo, hi) : 0.5*(lo+hi);
      const double y = sample ? std::clamp(local_y, lo_y, hi_y) : 0.5*(lo_y+hi_y);
      out.push_back({param_.parking_origin_x+c*x-s*y, param_.parking_origin_y+s*x+c*y,
                     yaw, yaw, param_.goal_direction < 0});
    }
  }
  if (out.empty()) out.push_back(goal_);
  return out;
}

std::optional<std::vector<TruckTrailerState>> TruckTrailerHybridAstar::tryArticulatedEndpointShot(
    const TruckTrailerState &start, const double start_steering) const
{
  using RS = autoware::freespace_planning_algorithms::ReedsSheppStateSpace;
  // Each attempt and each residual evaluation checks the encompassing mission
  // deadline. This per-call ceiling avoids starving ordinary OPEN expansion.
  const auto local_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(80);
  bool deadline_recorded=false;
  const auto expired = [&] {
    const bool result=budgetExpired() || std::chrono::steady_clock::now() >= local_deadline;
    if(result && !deadline_recorded) { ++metrics_.endpoint_fit_deadlines; deadline_recorded=true; }
    return result;
  };
  struct Segment { double direction, length, steering; };
  using Residual = std::array<double, 5>;
  const double yaw_scale = std::max(geometry_.trailer.wheel_base, 2.0);
  const auto norm = [](const Residual &r) { double n=0; for(double v:r) n+=v*v; return n; };
  for (const auto &target : baselineGoalTargets(start))
  {
    if (std::hypot(start.x-target.x,start.y-target.y) > param_.reeds_shepp_shot_distance) continue;
    for (double fraction : {1.0, 0.5, 0.25})
    {
      if (expired()) return std::nullopt;
      const double angle = param_.max_steering_angle_rad*fraction;
      const double radius = geometry_.tractor.wheel_base/std::tan(angle);
      RS rs(radius);
      const auto path = rs.reedsShepp({start.x,start.y,start.yaw},{target.x,target.y,target.yaw});
      std::vector<Segment> seed;
      for (int i=0;i<5;++i)
      {
        const double length = radius*path.length_[i];
        if (std::abs(length)<1e-6) continue;
        const double steer = path.type_[i]==RS::RS_LEFT ? angle : path.type_[i]==RS::RS_RIGHT ? -angle : 0.0;
        seed.push_back({length<0 ? -1.0 : 1.0,std::abs(length),steer});
      }
      if (seed.empty()) continue;
      if ((!param_.use_back && std::any_of(seed.begin(),seed.end(),[](const auto &v){return v.direction<0;})) ||
          (!param_.use_forward && std::any_of(seed.begin(),seed.end(),[](const auto &v){return v.direction>0;}))) continue;
      // Explicit requested final gear, never manufacture it from a stop.
      if (param_.goal_direction && seed.back().direction != param_.goal_direction)
        seed.push_back({static_cast<double>(param_.goal_direction),
                       std::max(2.0,param_.minimum_direction_switch_distance_m),0.0});
      ++metrics_.endpoint_fit_attempts;
      const int variables = static_cast<int>(2*seed.size());
      std::vector<double> parameters;
      for(const auto &v:seed) { parameters.push_back(v.length); parameters.push_back(v.steering); }
      const auto clamp_parameters = [&](std::vector<double> &p)
      {
        for(int i=0;i<variables;i+=2) {
          p[i]=std::clamp(p[i],0.05,param_.reeds_shepp_shot_distance);
          p[i+1]=std::clamp(p[i+1],-param_.max_steering_angle_rad,param_.max_steering_angle_rad);
        }
      };
      const auto evaluate = [&](const std::vector<double> &p, Residual &residual, bool *goal_candidate=nullptr)
      {
        ++metrics_.endpoint_fit_evaluations;
        TruckTrailerState q=start;
        double steer=start_steering, max_gamma=0.0;
        for(std::size_t i=0;i<seed.size();++i)
        {
          // The same propagation and rate law as authoritative rollout. The
          // optimization omits collision queries, never acceptance checks.
          const int steps=std::max(1,static_cast<int>(std::ceil(p[2*i]/param_.propagation_resolution_m)));
          const double ds=seed[i].direction*p[2*i]/steps;
          for(int k=0;k<steps;++k)
          {
            if (expired()) return false;
            const double change=param_.maximum_steering_change_per_metre*std::abs(ds);
            steer+=std::clamp(p[2*i+1]-steer,-change,change);
            q=propagate(q,steer,ds);
            max_gamma=std::max(max_gamma,angleDiff(q.yaw,q.trailer_yaw));
          }
        }
        residual={q.x-target.x,q.y-target.y,
                  yaw_scale*normalizeAngle(q.yaw-target.yaw),
                  yaw_scale*normalizeAngle(q.trailer_yaw-target.trailer_yaw),
                  20.0*std::max(0.0,max_gamma-planningArticulationLimit()+kBaselineOptimizerArticulationMarginRad)};
        // Optimization targets the interior, but acceptance uses the actual
        // parking region, never a residual-to-centre threshold.
        if(goal_candidate) *goal_candidate=isGoal(q,steer);
        return std::all_of(residual.begin(),residual.end(),[](double v){return std::isfinite(v);});
      };
      const auto authoritative = [&](const std::vector<double> &p) -> std::optional<std::vector<TruckTrailerState>>
      {
        std::vector<TruckTrailerState> states{start};
        std::vector<AppliedControl> controls;
        double steer=start_steering;
        for(std::size_t i=0;i<seed.size();++i) {
          const auto leg=rolloutPrimitive(states.back(),steer,p[2*i+1],seed[i].direction*p[2*i]);
          if(!leg) { ++metrics_.endpoint_fit_physical_rejections; return std::nullopt; }
          states.insert(states.end(),leg->states.begin(),leg->states.end());
          controls.insert(controls.end(),leg->controls.begin(),leg->controls.end());
          steer=leg->final_steering;
        }
        if(!isGoal(states.back(),steer)) { ++metrics_.endpoint_fit_terminal_rejections; return std::nullopt; }
        // The caller combines this suffix with the actual root ancestry and
        // acceptCandidate checks its complete switch history and dense replay.
        shot_controls_=std::move(controls);
        ++metrics_.endpoint_fit_valid_suffixes;
        return states;
      };
      clamp_parameters(parameters);
      Residual residual{};
      bool goal_candidate=false;
      if(!evaluate(parameters,residual,&goal_candidate)) return std::nullopt;
      double cost=norm(residual), damping=0.05;
      for(int iteration=0;iteration<60 && !expired();++iteration)
      {
        if(goal_candidate) {
          ++metrics_.endpoint_fit_goal_candidates;
          if(auto result=authoritative(parameters)) return result;
        }
        // Damped minimum-norm Gauss--Newton step: J' (J J' + lambda I)^-1 r.
        // Five residuals keep the linear solve small without dependencies.
        std::vector<Residual> jacobian(static_cast<std::size_t>(variables));
        for(int col=0;col<variables;++col) {
          auto perturbed=parameters;
          const double step=col%2 ? 1e-4 : 1e-3;
          perturbed[col]+=step;
          Residual shifted{};
          if(!evaluate(perturbed,shifted)) return std::nullopt;
          for(int row=0;row<5;++row) jacobian[col][row]=(shifted[row]-residual[row])/step;
        }
        double matrix[5][6]{};
        for(int row=0;row<5;++row) {
          for(int col=0;col<5;++col) {
            for(int var=0;var<variables;++var) matrix[row][col]+=jacobian[var][row]*jacobian[var][col];
            if(row==col) matrix[row][col]+=damping;
          }
          matrix[row][5]=residual[row];
        }
        for(int col=0;col<5;++col) {
          int pivot=col;
          for(int row=col+1;row<5;++row) if(std::abs(matrix[row][col])>std::abs(matrix[pivot][col])) pivot=row;
          for(int j=col;j<=5;++j) std::swap(matrix[col][j],matrix[pivot][j]);
          const double divisor=matrix[col][col];
          for(int j=col;j<=5;++j) matrix[col][j]/=divisor;
          for(int row=0;row<5;++row) if(row!=col) {
            const double factor=matrix[row][col];
            for(int j=col;j<=5;++j) matrix[row][j]-=factor*matrix[col][j];
          }
        }
        std::vector<double> step(static_cast<std::size_t>(variables));
        for(int col=0;col<variables;++col) {
          for(int row=0;row<5;++row) step[col]+=jacobian[col][row]*matrix[row][5];
          step[col]=std::clamp(step[col],col%2 ? -0.2 : -4.0,col%2 ? 0.2 : 4.0);
        }
        bool improved=false;
        for(double fraction_step : {1.0,0.5,0.25}) {
          auto candidate=parameters;
          for(int col=0;col<variables;++col) candidate[col]-=fraction_step*step[col];
          clamp_parameters(candidate);
          Residual next{};
          bool next_goal=false;
          if(!evaluate(candidate,next,&next_goal)) return std::nullopt;
          if(next_goal) {
            ++metrics_.endpoint_fit_goal_candidates;
            if(auto result=authoritative(candidate)) return result;
          }
          const double next_cost=norm(next);
          if(next_cost+1e-10<cost) {
            parameters=std::move(candidate); residual=next; cost=next_cost;
            goal_candidate=next_goal;
            damping=std::max(1e-5,damping*0.5); improved=true; break;
          }
        }
        if(!improved) { damping*=10.0; if(damping>1e6) break; }
      }
      if(!expired()) if(auto result=authoritative(parameters)) return result;
    }
  }
  return std::nullopt;
}
} // namespace autoware::truck_trailer_freespace_planner
