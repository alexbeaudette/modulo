// Copyright 2026 Electrans
//
// Licensed under the Apache License, Version 2.0

#include "autoware/truck_trailer_freespace_planner/hybrid_astar.hpp"
#include "v5/planner.hpp"
#include "v5/collision_samples.hpp"
#include "v5/distance_field.hpp"

#include <autoware/freespace_planning_algorithms/reeds_shepp.hpp>
#include <autoware_utils/geometry/geometry.hpp>

#include <tf2/LinearMath/Transform.h>
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <iomanip>
#include <queue>
#include <sstream>
#include <utility>

namespace autoware::truck_trailer_freespace_planner
{

namespace
{
using ReedsSheppStateSpace = autoware::freespace_planning_algorithms::ReedsSheppStateSpace;
constexpr double kPi = 3.141592653589793238462643383279502884;

bool isReverseSegment(const ReedsSheppStateSpace::ReedsSheppPath &path, const double normalized_length)
{
  double accum = 0.0;
  for (int i = 0; i < 5; ++i)
  {
    const double segment_length = std::abs(path.length_[i]);
    if (segment_length < 1.0e-9) continue;
    if (normalized_length <= accum + segment_length + 1.0e-9)
    {
      return path.length_[i] < 0.0;
    }
    accum += segment_length;
  }
  return path.length_[4] < 0.0;
}

double reverseRatio(const ReedsSheppStateSpace::ReedsSheppPath &path)
{
  double reverse_length = 0.0;
  double total_length = 0.0;
  for (int i = 0; i < 5; ++i)
  {
    const double length = std::abs(path.length_[i]);
    total_length += length;
    if (path.length_[i] < 0.0) reverse_length += length;
  }
  if (total_length < 1.0e-6) return 0.0;
  return reverse_length / total_length;
}
int pythonRound(const double value)
{
  const double lower=std::floor(value), fraction=value-lower;
  if (fraction < 0.5) return static_cast<int>(lower);
  if (fraction > 0.5) return static_cast<int>(lower + 1.0);
  return static_cast<int>(std::fmod(lower,2.0)==0.0 ? lower : lower + 1.0);
}
} // namespace

std::size_t TruckTrailerHybridAstar::KeyHash::operator()(const Key &key) const
{
  std::size_t h = 1469598103934665603ULL;
  const auto mix = [&h](const int v)
  { h ^= static_cast<std::size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
  mix(key.x);
  mix(key.y);
  mix(key.yaw);
  mix(key.trailer_yaw);
  mix(key.direction);
  mix(key.level);
  mix(key.steering);
  if (key.remaining_switch_distance > 0.0)
    h ^= std::hash<double>{}(key.remaining_switch_distance) + (h << 6) + (h >> 2);
  return h;
}

TruckTrailerHybridAstar::TruckTrailerHybridAstar(const HybridAstarParam &param, const TruckTrailerGeometry &geometry,
                                                 const v5_native_rclcpp::Clock::SharedPtr &clock)
    : param_(param), geometry_(geometry), clock_(clock)
{
  param_.turning_steps = std::max(param_.turning_steps, 1);
  param_.maximum_steering_change_per_metre =
      std::max(param_.maximum_steering_change_per_metre, 1.0e-6);
  param_.steering_bin_width_rad = std::max(param_.steering_bin_width_rad, 1.0e-6);
  param_.adaptive_steering_grid_rad = std::max(param_.adaptive_steering_grid_rad, 1.0e-6);
  param_.adaptive_steering_local_steps = std::max(param_.adaptive_steering_local_steps, 1);
  param_.theta_size = std::max(param_.theta_size, 8);
  param_.trailer_theta_size = std::max(param_.trailer_theta_size, 8);
  param_.xy_resolution = std::max(param_.xy_resolution, 1.0e-3);
  param_.step_length = std::max(param_.step_length, 0.05);
  param_.body_sample_resolution = std::max(param_.body_sample_resolution, 0.05);
  param_.propagation_resolution_m = std::max(param_.propagation_resolution_m, 0.01);
  param_.rs_prefilter_resolution_m = std::max(param_.rs_prefilter_resolution_m, 0.05);
  param_.primitive_far_length_m = std::max(param_.primitive_far_length_m, 0.05);
  param_.primitive_medium_length_m = std::max(param_.primitive_medium_length_m, 0.05);
  param_.primitive_near_length_m = std::max(param_.primitive_near_length_m, 0.05);
  param_.near_goal_refinement_distance_m = std::max(param_.near_goal_refinement_distance_m, 0.0);
  param_.near_goal_turning_steps = std::max(param_.near_goal_turning_steps, param_.turning_steps);
  param_.trailer_position_heuristic_weight = std::max(param_.trailer_position_heuristic_weight, 0.0);
  param_.truck_yaw_heuristic_weight = std::max(param_.truck_yaw_heuristic_weight, 0.0);
  param_.trailer_goal_yaw_heuristic_weight = std::max(param_.trailer_goal_yaw_heuristic_weight, 0.0);
  param_.terminal_direction_heuristic_weight = std::max(param_.terminal_direction_heuristic_weight, 0.0);
  param_.curve_weight = std::max(param_.curve_weight, 0.0);
  param_.reverse_weight = std::max(param_.reverse_weight, 0.0);
  param_.steering_change_weight = std::max(param_.steering_change_weight, 0.0);
  param_.direction_change_weight = std::max(param_.direction_change_weight, 0.0);
  param_.trailer_yaw_weight = std::max(param_.trailer_yaw_weight, 0.0);
  param_.reeds_shepp_shot_step = std::max(param_.reeds_shepp_shot_step, 0.05);
  param_.reeds_shepp_shot_interval = std::max(param_.reeds_shepp_shot_interval, 1);
  if (param_.steering_targets_rad.empty())
  {
    for (int i = -param_.turning_steps; i <= param_.turning_steps; ++i)
      param_.steering_targets_rad.push_back(
          param_.max_steering_angle_rad * static_cast<double>(i) / param_.turning_steps);
  }
  for (double &target : param_.steering_targets_rad)
    target = std::clamp(target, -param_.max_steering_angle_rad, param_.max_steering_angle_rad);
  std::sort(param_.steering_targets_rad.begin(), param_.steering_targets_rad.end());
  param_.steering_targets_rad.erase(
      std::unique(param_.steering_targets_rad.begin(), param_.steering_targets_rad.end(),
                  [](const double a, const double b) { return std::abs(a - b) <= 1.0e-12; }),
      param_.steering_targets_rad.end());

  geometry_.tractor.width += 2.0 * geometry_.collision_margin;
  geometry_.tractor.front_overhang += geometry_.collision_margin;
  geometry_.tractor.rear_overhang += geometry_.collision_margin;
  geometry_.trailer.width += 2.0 * geometry_.collision_margin;
  geometry_.trailer.front_overhang += geometry_.collision_margin;
  geometry_.trailer.rear_overhang += geometry_.collision_margin;
}

double TruckTrailerHybridAstar::normalizeAngle(double angle)
{
  while (angle >= kPi) angle -= 2.0 * kPi;
  while (angle < -kPi) angle += 2.0 * kPi;
  return angle;
}

double TruckTrailerHybridAstar::angleDiff(const double a, const double b) { return std::abs(normalizeAngle(a - b)); }

int TruckTrailerHybridAstar::discretizeAngle(const double angle, const int size)
{
  const int safe_size = std::max(size, 1);
  double normalized = normalizeAngle(angle);
  if (normalized < 0.0) normalized += 2.0 * kPi;
  const double resolution = 2.0 * kPi / static_cast<double>(safe_size);
  int index = static_cast<int>(std::floor(normalized / resolution + 0.5));
  if (index >= safe_size) index -= safe_size;
  return index;
}

double TruckTrailerHybridAstar::cellSoftCost(const std::size_t id) const
{
  double cost = 0.0;
  if (param_.traversal_cost.size() == costmap_.data.size()) cost += std::max(0.0f, param_.traversal_cost[id]);
  if (param_.clearance_gap_m > 0.0 && param_.clearance_gap_weight > 0.0 && id < occupancy_clearance_.size())
  {
    // Cell-level version of the body gap cost: penalise cells whose clearance
    // leaves less than the gap around the widest inflated body half-width.
    const double body_radius = 0.5 * std::max(geometry_.tractor.width, geometry_.trailer.width);
    const double deficit = body_radius + param_.clearance_gap_m - gapClearance(id);
    if (deficit > 0.0)
      cost += param_.clearance_gap_weight * std::min(1.0, deficit / param_.clearance_gap_m);
  }
  return cost;
}

double TruckTrailerHybridAstar::softCostPerMetre(const TruckTrailerState &state) const
{
  const bool traversal = param_.traversal_cost.size() == costmap_.data.size() && !param_.traversal_cost.empty();
  const bool gap = param_.clearance_gap_m > 0.0 && param_.clearance_gap_weight > 0.0 && !occupancy_clearance_.empty();
  if (!traversal && !gap) return 0.0;
  const double hitch_x = state.x + geometry_.tractor_base2hinge * std::cos(state.yaw);
  const double hitch_y = state.y + geometry_.tractor_base2hinge * std::sin(state.yaw);
  const double axle_x = hitch_x - geometry_.trailer.wheel_base * std::cos(state.trailer_yaw);
  const double axle_y = hitch_y - geometry_.trailer.wheel_base * std::sin(state.trailer_yaw);
  double extra = 0.0;
  if (traversal)
  {
    // Mean cell cost at the truck axle, truck centre, hitch, trailer centre
    // and trailer axle, so partly entering a costly region costs partly.
    const double truck_mid = 0.5 * (geometry_.tractor.wheel_base + geometry_.tractor.front_overhang -
                                    geometry_.tractor.rear_overhang);
    const std::array<std::pair<double, double>, 5> points{{
        {state.x, state.y},
        {state.x + truck_mid * std::cos(state.yaw), state.y + truck_mid * std::sin(state.yaw)},
        {hitch_x, hitch_y},
        {0.5 * (hitch_x + axle_x), 0.5 * (hitch_y + axle_y)},
        {axle_x, axle_y},
    }};
    double sum = 0.0;
    for (const auto &[x, y] : points)
    {
      int gx = 0;
      int gy = 0;
      if (worldToGrid(x, y, gx, gy))
        sum += std::max(0.0f, param_.traversal_cost[static_cast<std::size_t>(gy * static_cast<int>(costmap_.info.width) + gx)]);
    }
    extra += sum / static_cast<double>(points.size());
  }
  if (gap)
  {
    // Minimum clearance over the inflated rectangles' corners and edge
    // midpoints (the same rectangles used for collision checking).
    double minimum = std::numeric_limits<double>::infinity();
    const auto sample = [&](const double ox, const double oy, const double yaw, const double front,
                            const double rear, const double width)
    {
      const double c = std::cos(yaw);
      const double s = std::sin(yaw);
      const double h = 0.5 * width;
      const double mid = 0.5 * (front - rear);
      const std::array<std::pair<double, double>, 8> local{{
          {front, h}, {front, -h}, {-rear, -h}, {-rear, h},
          {front, 0.0}, {-rear, 0.0}, {mid, h}, {mid, -h},
      }};
      for (const auto &[lx, ly] : local)
        minimum = std::min(minimum, gapClearanceAt(ox + lx * c - ly * s, oy + lx * s + ly * c));
    };
    sample(state.x, state.y, state.yaw, geometry_.tractor.wheel_base + geometry_.tractor.front_overhang,
           geometry_.tractor.rear_overhang, geometry_.tractor.width);
    sample(axle_x, axle_y, state.trailer_yaw, geometry_.trailer.wheel_base + geometry_.trailer.front_overhang,
           geometry_.trailer.rear_overhang, geometry_.trailer.width);
    const double deficit = param_.clearance_gap_m - minimum;
    if (deficit > 0.0) extra += param_.clearance_gap_weight * std::min(1.0, deficit / param_.clearance_gap_m);
  }
  return extra;
}

double TruckTrailerHybridAstar::parkingTrailerYawError(const double trailer_yaw) const
{
  const double error = angleDiff(trailer_yaw, param_.parking_yaw);
  if (!param_.parking_trailer_yaw_either_polarity || param_.parking_nominal_orientation) return error;
  return std::min(error, kPi - error);
}

void TruckTrailerHybridAstar::setMap(const v5_native_nav_msgs::msg::OccupancyGrid &costmap)
{
  occupancy_prefix_ready_=false;
  occupancy_prefix_.clear();occupancy_prefix_stride_=0;
  costmap_ = costmap;
  obstacle_table_.assign(costmap_.data.size(), false);
  obstacle_heuristic_.clear();
  parking_occupancy_clearance_.clear();
  gate_distance_.clear();
  gate_blocked_.clear();
  guidance_fields_.clear();
  route_field_.clear();
  gate_field_status_ = GridDistanceStatus::Unavailable;
  for (std::size_t i = 0; i < costmap_.data.size(); ++i)
  {
    if ((i & 4095) == 0 && budgetExpired()) return;
    const int cost = costmap_.data[i];
    obstacle_table_[i] = cost < 0 || param_.obstacle_threshold <= cost;
  }
  const int width = static_cast<int>(costmap_.info.width);
  const int height = static_cast<int>(costmap_.info.height);
  const double resolution = costmap_.info.resolution;
  const double map_yaw=v5_native_tf2::getYaw(costmap_.info.origin.orientation);
  prefix_map_cosine_=std::cos(map_yaw);prefix_map_sine_=std::sin(map_yaw);
  const auto prefix_width=static_cast<std::size_t>(width)+1;
  const auto prefix_height=static_cast<std::size_t>(height)+1;
  if(param_.collision_cascade && width>0 && height>0 && std::isfinite(resolution) && resolution>0 &&
     std::isfinite(costmap_.info.origin.position.x) && std::isfinite(costmap_.info.origin.position.y) &&
     std::isfinite(prefix_map_cosine_) && std::isfinite(prefix_map_sine_) &&
     static_cast<std::size_t>(width)<=std::numeric_limits<std::size_t>::max()/static_cast<std::size_t>(height) &&
     obstacle_table_.size()==static_cast<std::size_t>(width)*static_cast<std::size_t>(height) &&
     prefix_width<=std::numeric_limits<std::size_t>::max()/prefix_height)
  {
    occupancy_prefix_stride_=prefix_width;
    occupancy_prefix_.assign(prefix_width*prefix_height,0);
    for(int y=0;y<height;++y)
    {
      if(budgetExpired()) return;
      std::uint64_t row_count=0;
      for(int x=0;x<width;++x)
      {
        row_count+=obstacle_table_[static_cast<std::size_t>(y)*width+x]?1U:0U;
        occupancy_prefix_[(static_cast<std::size_t>(y)+1)*prefix_width+static_cast<std::size_t>(x)+1]=
          occupancy_prefix_[static_cast<std::size_t>(y)*prefix_width+static_cast<std::size_t>(x)+1]+row_count;
      }
    }
    if(budgetExpired()) return;
    occupancy_prefix_ready_=true;
  }
  occupancy_clearance_.assign(costmap_.data.size(), std::numeric_limits<double>::infinity());
  std::queue<std::size_t> frontier;
  for (int y = 0; y < height; ++y)
  {
    if (budgetExpired()) return;
    for (int x = 0; x < width; ++x)
    {
      const auto id = static_cast<std::size_t>(y * width + x);
      const bool boundary = x == 0 || y == 0 || x + 1 == width || y + 1 == height;
      const double seed = obstacle_table_[id] ? 0.0 : (boundary ? resolution : std::numeric_limits<double>::infinity());
      if (std::isfinite(seed))
      {
        occupancy_clearance_[id] = seed;
        frontier.push(id);
      }
    }
  }
  const std::array<std::pair<int, int>, 8> neighbors{
      {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}, {1, 1}}};
  while (!frontier.empty())
  {
    if (budgetExpired()) return;
    const auto id = frontier.front();
    frontier.pop();
    const int x = static_cast<int>(id % static_cast<std::size_t>(width));
    const int y = static_cast<int>(id / static_cast<std::size_t>(width));
    const double next_distance = occupancy_clearance_[id] + resolution;
    for (const auto &offset : neighbors)
    {
      const int nx = x + offset.first;
      const int ny = y + offset.second;
      if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
      const auto nid = static_cast<std::size_t>(ny * width + nx);
      if (next_distance + 1.0e-12 >= occupancy_clearance_[nid]) continue;
      occupancy_clearance_[nid] = next_distance;
      frontier.push(nid);
    }
  }

  if (param_.v5_parking_profile)
  {
    std::vector<unsigned char> occupied(obstacle_table_.size());
    for (std::size_t i=0;i<occupied.size();++i) occupied[i]=obstacle_table_[i]?1:0;
    try
    {
      parking_occupancy_clearance_=v5::detail::occupancy_clearance(width,height,resolution,occupied,
          external_deadline_==std::chrono::steady_clock::time_point{} ?
              std::chrono::steady_clock::time_point::max() : external_deadline_);
    }
    catch (const std::runtime_error &) { return; }
  }
  gap_clearance_.clear();
  if (param_.traversal_cost.size() != costmap_.data.size()) return;
  gap_clearance_ = occupancy_clearance_;
  for (std::size_t id = 0; id < gap_clearance_.size(); ++id)
  {
    if (param_.traversal_cost[id] > 0.0f && gap_clearance_[id] > 0.0)
    {
      gap_clearance_[id] = 0.0;
      frontier.push(id);
    }
  }
  while (!frontier.empty())
  {
    const auto id = frontier.front();
    frontier.pop();
    const int x = static_cast<int>(id % static_cast<std::size_t>(width));
    const int y = static_cast<int>(id / static_cast<std::size_t>(width));
    const double next_distance = gap_clearance_[id] + resolution;
    for (const auto &offset : neighbors)
    {
      const int nx = x + offset.first;
      const int ny = y + offset.second;
      if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
      const auto nid = static_cast<std::size_t>(ny * width + nx);
      if (next_distance + 1.0e-12 >= gap_clearance_[nid]) continue;
      gap_clearance_[nid] = next_distance;
      frontier.push(nid);
    }
  }
}

double TruckTrailerHybridAstar::gapClearance(const std::size_t id) const
{
  return gap_clearance_.empty() ? occupancy_clearance_[id] : gap_clearance_[id];
}

double TruckTrailerHybridAstar::gapClearanceAt(const double x, const double y) const
{
  int grid_x = 0;
  int grid_y = 0;
  if (!worldToGrid(x, y, grid_x, grid_y) || occupancy_clearance_.empty()) return 0.0;
  return gapClearance(static_cast<std::size_t>(grid_y * static_cast<int>(costmap_.info.width) + grid_x));
}

TruckTrailerHybridAstar::Key TruckTrailerHybridAstar::stateKey(const TruckTrailerState &state,
                                                              const double steering,
                                                              const double distance_since_switch) const
{
  Key key;
  if (param_.v5_lane_cost || param_.v5_parking_profile)
  {
    const double quantum=param_.v5_parking_profile && !param_.adaptive_primitives ? param_.step_length :
        std::min({param_.primitive_far_length_m,param_.primitive_medium_length_m,param_.primitive_near_length_m});
    const double xy=std::min(param_.xy_resolution,quantum);
    key.x=pythonRound(state.x/xy);key.y=pythonRound(state.y/xy);
    key.yaw=pythonRound(normalizeAngle(state.yaw)/(2.0*kPi/param_.theta_size));
    key.trailer_yaw=pythonRound(normalizeAngle(state.trailer_yaw)/(2.0*kPi/param_.trailer_theta_size));
    key.steering=pythonRound(steering/param_.steering_bin_width_rad);
    key.direction=state.is_back?-1:1;
    key.remaining_switch_distance=std::min(std::floor(distance_since_switch/quantum+1e-9),
                                          std::ceil(param_.minimum_direction_switch_distance_m/quantum));
    return key;
  }
  key.level = 0;
  key.x = static_cast<int>(std::floor(state.x / param_.xy_resolution + 0.5));
  key.y = static_cast<int>(std::floor(state.y / param_.xy_resolution + 0.5));
  key.yaw = discretizeAngle(state.yaw, param_.theta_size);
  key.trailer_yaw = discretizeAngle(state.trailer_yaw, param_.trailer_theta_size);
  key.direction = (param_.direction_aware_dominance || param_.minimum_direction_switch_distance_m > 0.0)
                      ? (state.is_back ? -1 : 1) : 0;
  key.steering = static_cast<int>(std::llround(steering / param_.steering_bin_width_rad));
  if (distance_since_switch + 1.0e-12 < param_.minimum_direction_switch_distance_m)
    key.remaining_switch_distance = param_.minimum_direction_switch_distance_m - distance_since_switch;
  return key;
}

TruckTrailerState TruckTrailerHybridAstar::propagate(const TruckTrailerState &state, const double steering,
                                                     const double signed_distance) const
{
  v5::Geometry model;
  model.truck_wheelbase = geometry_.tractor.wheel_base;
  model.trailer_wheelbase = geometry_.trailer.wheel_base;
  model.hitch_offset = geometry_.tractor_base2hinge;
  const auto next = v5::propagate({state.x, state.y, state.yaw, state.trailer_yaw},
                                  steering, signed_distance, model);
  return {next.x1, next.y1, next.psi1, next.psi2, signed_distance < 0.0};
}

std::optional<TruckTrailerHybridAstar::RolloutResult>
TruckTrailerHybridAstar::rolloutPrimitive(const TruckTrailerState &state, const double parent_steering,
                                          const double target_steering, const double signed_distance) const
{
  if (!std::isfinite(parent_steering) || !std::isfinite(target_steering) || !std::isfinite(signed_distance) ||
      std::abs(parent_steering) > param_.max_steering_angle_rad + 1.0e-12 ||
      std::abs(target_steering) > param_.max_steering_angle_rad + 1.0e-12)
    return std::nullopt;
  const int steps =
      std::max(1, static_cast<int>(std::ceil(std::abs(signed_distance) / param_.propagation_resolution_m)));
  const double ds = signed_distance / static_cast<double>(steps);

  RolloutResult result;
  result.states.reserve(static_cast<std::size_t>(steps));
  result.controls.reserve(static_cast<std::size_t>(steps));
  TruckTrailerState current = state;
  double current_steering = parent_steering;
  for (int i = 0; i < steps; ++i)
  {
    const double max_change = param_.maximum_steering_change_per_metre * std::abs(ds);
    current_steering += std::clamp(target_steering - current_steering, -max_change, max_change);
    current = propagate(current, current_steering, ds);
    if (budgetExpired()) return std::nullopt;
    if (!isStateValid(current)) return std::nullopt;
    result.states.push_back(current);
    result.controls.push_back(AppliedControl{ds, current_steering});
  }
  result.final_steering = current_steering;
  return result;
}

std::optional<std::vector<TruckTrailerState>>
TruckTrailerHybridAstar::replayParkingShot(const TruckTrailerState &start,const double start_steering,
    const std::vector<std::pair<double,double>> &segments) const
{
  std::vector<TruckTrailerState> states{start};
  shot_controls_.clear();
  double applied=start_steering;
  for (const auto& segment:segments)
  {
    if (budgetExpired()) return std::nullopt;
    const double distance=segment.first,target=segment.second;
    if (!std::isfinite(distance) || !std::isfinite(target) ||
        std::abs(target)>param_.max_steering_angle_rad+1e-12) return std::nullopt;
    if (std::abs(distance)<=1e-10) continue;
    const int direction=distance<0?-1:1;
    const double change=std::abs(target-applied);
    if (change>1e-12)
    {
      auto stopped=states.back();stopped.is_back=direction<0;
      shot_controls_.push_back({0.0,target,change/param_.stationary_steering_rate,direction});
      states.push_back(stopped);
    }
    const auto rollout=rolloutPrimitive(states.back(),target,target,distance);
    if (!rollout) { shot_controls_.clear();return std::nullopt; }
    states.insert(states.end(),rollout->states.begin(),rollout->states.end());
    for (auto control:rollout->controls)
    {
      control.direction=direction;shot_controls_.push_back(control);
    }
    applied=target;
  }
  if (states.size()<2 || !isGoal(states.back(),applied))
  {
    shot_controls_.clear();return std::nullopt;
  }
  return states;
}

bool TruckTrailerHybridAstar::parkingAnalyticOpportunity(const TruckTrailerState &state,
                                                        const std::uint64_t expansion) const
{
  return param_.use_reeds_shepp_shot &&
      (expansion==1 || expansion%static_cast<std::uint64_t>(param_.reeds_shepp_shot_interval)==0) &&
      angleDiff(state.yaw,state.trailer_yaw)<=param_.max_articulation_angle-param_.parking_rs_articulation_reserve_rad &&
      reedsSheppDistance(state,goal_)<=param_.reeds_shepp_shot_distance;
}

std::optional<std::vector<TruckTrailerState>>
TruckTrailerHybridAstar::tryStraightShot(const TruckTrailerState &start, const double start_steering,
                                         const TruckTrailerState &goal) const
{
  if (param_.v5_parking_profile)
  {
    // Source parking_targets order: nominal R/F, then mirrored R/F when the
    // original parking goal permits them. These targets guide shots only.
    for (const auto& target:param_.parking_shot_targets)
    {
      if (angleDiff(start.yaw,target.yaw)>param_.angle_goal_range ||
          angleDiff(start.trailer_yaw,target.yaw)>param_.trailer_angle_goal_range) continue;
      const double c=std::cos(target.yaw),s=std::sin(target.yaw);
      const double dx=target.x-start.x,dy=target.y-start.y;
      const double along=c*dx+s*dy,lateral=-s*dx+c*dy;
      if (std::abs(lateral)>param_.parking_straight_side_margin_m || along*target.direction<=0 ||
          std::abs(along)>param_.parking_straight_max_distance_m) continue;
      if (auto shot=replayParkingShot(start,start_steering,{{along,0.0}})) return shot;
      // Source tests the first geometrically eligible straight target only;
      // a failed physical replay then falls through to its ordinary RS shot.
      return std::nullopt;
    }
    return std::nullopt;
  }
  if (angleDiff(start.yaw, goal.yaw) > param_.angle_goal_range) return std::nullopt;
  if (angleDiff(start.trailer_yaw, goal.trailer_yaw) > param_.trailer_angle_goal_range)
  {
    return std::nullopt;
  }

  const double c = std::cos(start.yaw);
  const double s = std::sin(start.yaw);
  const double dx = goal.x - start.x;
  const double dy = goal.y - start.y;
  const double longitudinal = c * dx + s * dy;
  const double lateral = -s * dx + c * dy;
  if (std::abs(lateral) > 0.5 * param_.lateral_goal_range) return std::nullopt;
  if (longitudinal < 0.0 && !param_.use_back) return std::nullopt;
  if (longitudinal > 0.0 && !param_.use_forward) return std::nullopt;
  if (std::abs(longitudinal) < 1.0e-12) return std::nullopt;
  const auto rollout = rolloutPrimitive(start, start_steering, 0.0, longitudinal);
  if (!rollout || rollout->states.empty() || !isGoal(rollout->states.back(), rollout->final_steering))
    return std::nullopt;
  std::vector<TruckTrailerState> states;
  states.reserve(rollout->states.size() + 1);
  states.push_back(start);
  states.insert(states.end(), rollout->states.begin(), rollout->states.end());
  shot_controls_ = rollout->controls;
  return states;
}

std::optional<std::vector<TruckTrailerState>>
TruckTrailerHybridAstar::tryReedsSheppShot(const TruckTrailerState &start, const double start_steering,
                                           const TruckTrailerState &goal) const
{
  if (!param_.use_reeds_shepp_shot) return std::nullopt;
#ifdef AWTT_BASELINE_ENDPOINT_REFINEMENT
  if (const auto refined = tryArticulatedEndpointShot(start, start_steering)) return refined;
#endif

  ReedsSheppStateSpace::StateXYT from{start.x, start.y, start.yaw};
  ReedsSheppStateSpace::StateXYT to{goal.x, goal.y, goal.yaw};
  std::vector<double> connector_angles{param_.max_steering_angle_rad};
  const int connector_steps = std::max(param_.turning_steps, 1);
  for (int i = connector_steps - 1; param_.multi_radius_rs_connectors && i >= 1 && connector_angles.size() < 6U; --i)
  {
    connector_angles.push_back(param_.max_steering_angle_rad * static_cast<double>(i) /
                               static_cast<double>(connector_steps));
  }
  for (const double connector_angle : connector_angles)
  {
    const double min_turning_radius = std::max(geometry_.tractor.wheel_base / std::tan(connector_angle), 1.0e-3);
    ReedsSheppStateSpace reeds_shepp(min_turning_radius);
    auto rs_path = reeds_shepp.reedsShepp(from, to);
    if (param_.v5_parking_profile)
    {
      const auto candidates=reeds_shepp.candidatePaths(from,to);
      if (candidates.empty()) continue;
      rs_path=candidates.front();
    }
    const double path_length = min_turning_radius * rs_path.length();
    if (!std::isfinite(path_length) || path_length > param_.reeds_shepp_shot_distance)
    {
      continue;
    }
    if (param_.v5_parking_profile)
    {
      std::vector<std::pair<double,double>> segments;
      for (int i=0;i<5;++i)
      {
        const double distance=min_turning_radius*rs_path.length_[i];
        if (rs_path.type_[i]==ReedsSheppStateSpace::RS_NOP || std::abs(distance)<=1e-10) continue;
        const double target=rs_path.type_[i]==ReedsSheppStateSpace::RS_LEFT?connector_angle:
                            rs_path.type_[i]==ReedsSheppStateSpace::RS_RIGHT?-connector_angle:0.0;
        segments.emplace_back(distance,target);
      }
      ++metrics_.rs_full_replays;
      if (auto shot=replayParkingShot(start,start_steering,segments)) return shot;
      ++metrics_.rs_rejected;continue;
    }
    const double goal_longitudinal =
        std::cos(start.yaw) * (goal.x - start.x) + std::sin(start.yaw) * (goal.y - start.y);
    if (param_.require_reverse_rs_when_goal_behind && goal_longitudinal < 0.0 &&
        reverseRatio(rs_path) < param_.min_reverse_ratio_for_rs_shot)
    {
      continue;
    }

    if (param_.rs_prefilter_enabled)
    {
      // Stage A is deliberately permissive and never publishes a path. Values
      // near a constraint are uncertain and continue to authoritative replay.
      // Only gross numerical/articulation failures and active terminal-yaw
      // requirements are screened.
      enum class ScreenResult
      {
        Pass,
        Uncertain,
        Fail
      };
      ScreenResult screen = ScreenResult::Pass;
      TruckTrailerState approximate = start;
      double approximate_steering = start_steering;
      for (int segment = 0; segment < 5 && screen != ScreenResult::Fail; ++segment)
      {
        const double signed_length = min_turning_radius * rs_path.length_[segment];
        if (std::abs(signed_length) < 1.0e-12) continue;
        double steering = 0.0;
        if (rs_path.type_[segment] == ReedsSheppStateSpace::RS_LEFT)
        {
          steering = connector_angle;
        }
        else if (rs_path.type_[segment] == ReedsSheppStateSpace::RS_RIGHT)
        {
          steering = -connector_angle;
        }
        const int count =
            std::max(1, static_cast<int>(std::ceil(std::abs(signed_length) / param_.rs_prefilter_resolution_m)));
        const double ds = signed_length / static_cast<double>(count);
        for (int i = 0; i < count; ++i)
        {
          if (budgetExpired()) return std::nullopt;
          const double maximum_change =
              param_.maximum_steering_change_per_metre * std::abs(ds);
          approximate_steering += std::clamp(
              steering - approximate_steering, -maximum_change, maximum_change);
          approximate = propagate(approximate, approximate_steering, ds);
          const double articulation = angleDiff(approximate.yaw, approximate.trailer_yaw);
          if (!std::isfinite(approximate.x) || !std::isfinite(approximate.y) || !std::isfinite(approximate.yaw) ||
              !std::isfinite(approximate.trailer_yaw) || articulation > param_.max_articulation_angle + 0.35)
          {
            screen = ScreenResult::Fail;
            break;
          }
          if (articulation > param_.max_articulation_angle - 0.15 || clearanceAt(approximate.x, approximate.y) < 2.0)
          {
            screen = ScreenResult::Uncertain;
          }
        }
      }
      const bool screen_terminal_yaw = !param_.goal_region_enabled || param_.parking_require_trailer_yaw;
      if (screen_terminal_yaw)
      {
        const double terminal_tolerance = param_.goal_region_enabled ? param_.parking_trailer_yaw_tolerance
                                                                     : param_.trailer_angle_goal_range;
        const double trailer_error = param_.goal_region_enabled
                                         ? parkingTrailerYawError(approximate.trailer_yaw)
                                         : angleDiff(approximate.trailer_yaw, goal.trailer_yaw);
        if (trailer_error > terminal_tolerance + 0.75)
          screen = ScreenResult::Fail;
        else if (trailer_error > terminal_tolerance + 0.25 && screen == ScreenResult::Pass)
          screen = ScreenResult::Uncertain;
      }
      if (screen == ScreenResult::Fail)
      {
        ++metrics_.rs_screened_out;
        continue;
      }
      if (screen == ScreenResult::Uncertain)
        ++metrics_.rs_screen_uncertain;
      else
        ++metrics_.rs_screen_passes;
    }

    std::vector<TruckTrailerState> states;
    ++metrics_.rs_full_replays;
    states.push_back(start);
    shot_controls_.clear();
    double current_steering = start_steering;
    bool rollout_valid = true;
    for (int segment = 0; segment < 5; ++segment)
    {
      const double signed_length = min_turning_radius * rs_path.length_[segment];
      if (budgetExpired()) return std::nullopt;
      if (std::abs(signed_length) < 1.0e-12) continue;
      double steering = 0.0;
      if (rs_path.type_[segment] == ReedsSheppStateSpace::RS_LEFT)
      {
        steering = connector_angle;
      }
      else if (rs_path.type_[segment] == ReedsSheppStateSpace::RS_RIGHT)
      {
        steering = -connector_angle;
      }
      const auto rollout = rolloutPrimitive(states.back(), current_steering, steering, signed_length);
      if (!rollout)
      {
        rollout_valid = false;
        break;
      }
      states.insert(states.end(), rollout->states.begin(), rollout->states.end());
      shot_controls_.insert(shot_controls_.end(), rollout->controls.begin(), rollout->controls.end());
      current_steering = rollout->final_steering;
    }

    if (!rollout_valid)
    {
      ++metrics_.rs_rejected;
      continue;
    }
    const double terminal_steering = shot_controls_.empty() ? start_steering : shot_controls_.back().steering;
    if (states.size() < 2 || !isGoal(states.back(), terminal_steering))
    {
      ++metrics_.rs_rejected;
      continue;
    }
    return states;
  }
  shot_controls_.clear();
  return std::nullopt;
}

double TruckTrailerHybridAstar::reedsSheppDistance(const TruckTrailerState &state, const TruckTrailerState &goal) const
{
  ++metrics_.rs_cache_queries;
  const double min_turning_radius =
      std::max(geometry_.tractor.wheel_base / std::tan(param_.max_steering_angle_rad), 1.0e-3);
  ReedsSheppStateSpace reeds_shepp(min_turning_radius);
  Key cache_key = stateKey(state);
  if (param_.v5_parking_profile)
  {
    cache_key.x=pythonRound(state.x/param_.xy_resolution);
    cache_key.y=pythonRound(state.y/param_.xy_resolution);
  }
  cache_key.trailer_yaw = 0;
  cache_key.direction = 0;
  if (param_.rs_heuristic_cache)
  {
    const auto found = rs_cache_.find(cache_key);
    if (found != rs_cache_.end())
    {
      ++metrics_.rs_cache_hits;
      return found->second;
    }
  }
  ++metrics_.rs_cache_misses;
  const double value = reeds_shepp.distance(ReedsSheppStateSpace::StateXYT{state.x, state.y, state.yaw},
                                            ReedsSheppStateSpace::StateXYT{goal.x, goal.y, goal.yaw});
  if (param_.rs_heuristic_cache) rs_cache_.emplace(cache_key, value);
  return value;
}

void TruckTrailerHybridAstar::computeObstacleHeuristic()
{
  obstacle_heuristic_.assign(costmap_.data.size(), std::numeric_limits<double>::infinity());
  if (costmap_.data.empty()) return;

  int goal_x = 0;
  int goal_y = 0;
  if (!worldToGrid(goal_.x, goal_.y, goal_x, goal_y)) return;

  const auto width = static_cast<int>(costmap_.info.width);
  const auto height = static_cast<int>(costmap_.info.height);
  const auto goal_id = static_cast<std::size_t>(goal_y * width + goal_x);
  if (obstacle_table_.empty() || obstacle_table_.at(goal_id)) return;

  using Item = std::pair<double, std::size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
  obstacle_heuristic_.at(goal_id) = 0.0;
  open.emplace(0.0, goal_id);
#ifdef AWTT_BASELINE_ENDPOINT_REFINEMENT
  if (param_.goal_region_enabled)
  {
    // Seed every grid cell at an admissible aligned truck pose, for every
    // allowed facing. The old single nominal seed biased parallel parking.
    const double grid_yaw=v5_native_tf2::getYaw(costmap_.info.origin.orientation);
    const double grid_c=std::cos(grid_yaw), grid_s=std::sin(grid_yaw);
    for (int y=0;y<height;++y) for (int x=0;x<width;++x)
    {
      if (budgetExpired()) return;
      const auto id=static_cast<std::size_t>(y*width+x);
      if(obstacle_table_[id]) continue;
      const double local_x=(x+0.5)*costmap_.info.resolution;
      const double local_y=(y+0.5)*costmap_.info.resolution;
      TruckTrailerState probe{costmap_.info.origin.position.x+grid_c*local_x-grid_s*local_y,
                              costmap_.info.origin.position.y+grid_s*local_x+grid_c*local_y,
                              param_.parking_yaw,param_.parking_yaw,param_.goal_direction<0};
      bool admissible=isGoal(probe,0.0);
      if(!admissible && !param_.parking_nominal_orientation &&
          (!param_.parking_require_trailer_yaw || param_.parking_trailer_yaw_either_polarity)) {
        probe.yaw=probe.trailer_yaw=normalizeAngle(param_.parking_yaw+kPi);
        admissible=isGoal(probe,0.0);
      }
      if(admissible && obstacle_heuristic_[id]!=0.0) {
        obstacle_heuristic_[id]=0.0; open.emplace(0.0,id);
      }
    }
  }
#endif

  const std::array<std::pair<int, int>, 8> offsets{{
      {-1, 0},
      {1, 0},
      {0, -1},
      {0, 1},
      {-1, -1},
      {-1, 1},
      {1, -1},
      {1, 1},
  }};

  while (!open.empty())
  {
    const auto [cost, id] = open.top();
    open.pop();
    if (budgetExpired()) return;
    if (cost > obstacle_heuristic_.at(id) + 1.0e-9) continue;

    const int x = static_cast<int>(id % static_cast<std::size_t>(width));
    const int y = static_cast<int>(id / static_cast<std::size_t>(width));
    for (const auto &[dx, dy] : offsets)
    {
      const int nx = x + dx;
      const int ny = y + dy;
      if (nx < 0 || width <= nx || ny < 0 || height <= ny) continue;
      const auto nid = static_cast<std::size_t>(ny * width + nx);
      if (obstacle_table_.at(nid)) continue;

      const double step_cost = costmap_.info.resolution * ((dx == 0 || dy == 0) ? 1.0 : std::sqrt(2.0));
      const double new_cost = cost + step_cost;
      if (new_cost >= obstacle_heuristic_.at(nid)) continue;
      obstacle_heuristic_.at(nid) = new_cost;
      open.emplace(new_cost, nid);
    }
  }
}

void TruckTrailerHybridAstar::computeGuidanceField()
{
  guidance_fields_.clear();
  route_field_.clear();
  if (param_.guidance_poses.empty() || costmap_.data.empty() || obstacle_table_.empty()) return;
  if (param_.guidance_turn_radius_m > 0.0)
  {
    computeGuidanceRouteField();
    return;
  }
  // Group guidance poses by heading (8 bins of 45 deg) and build one field
  // per non-empty bin. A single field labelled by the cheapest pose mixes
  // opposite headings (e.g. both facings of a bay) and its heading-mismatch
  // term then creates spurious minima; per-bin fields keep the heuristic
  // meaningful: a rig follows the field of poses it is (nearly) aligned with.
  constexpr int kBins = 8;
  std::array<std::vector<std::size_t>, kBins> groups;
  for (std::size_t index = 0; index < param_.guidance_poses.size(); ++index)
    groups[static_cast<std::size_t>(discretizeAngle(param_.guidance_poses[index].yaw, kBins))].push_back(index);
  for (const auto &sources : groups)
  {
    if (sources.empty()) continue;
    GuidanceField field;
    computeGuidanceFieldFor(sources, field);
    if (!field.distance.empty()) guidance_fields_.push_back(std::move(field));
  }
}

void TruckTrailerHybridAstar::computeGuidanceFieldFor(const std::vector<std::size_t> &sources,
                                                      GuidanceField &field) const
{
  const auto width = static_cast<int>(costmap_.info.width);
  const auto height = static_cast<int>(costmap_.info.height);
  field.distance.assign(costmap_.data.size(), std::numeric_limits<double>::infinity());
  field.label.assign(costmap_.data.size(), -1);

  // Multi-source Dijkstra: each free source cell starts at its pose's cost to
  // goal, so every cell records the cheapest guidance pose and its label.
  // Every free cell gets a value, so the heuristic has one scale everywhere
  // (cells without a value would fall back to the unweighted goal heuristic
  // and look artificially cheap, drawing the search into them). Cells whose
  // clearance cannot admit the widest inflated body are merely expensive to
  // cross, so routes still avoid gaps (e.g. between parked trailers) that only
  // a point could pass. Steps are also weighted by the soft cell cost.
  constexpr double kNarrowCellPenalty = 10.0;
  const double body_radius = 0.5 * std::max(geometry_.tractor.width, geometry_.trailer.width);
  const auto traversable = [&](const std::size_t id) { return !obstacle_table_.at(id); };
  const auto narrow_penalty = [&](const std::size_t id)
  {
    return !occupancy_clearance_.empty() && occupancy_clearance_.at(id) + 1.0e-9 < body_radius
               ? kNarrowCellPenalty
               : 0.0;
  };
  using Item = std::pair<double, std::size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
  for (const std::size_t index : sources)
  {
    const auto &pose = param_.guidance_poses[index];
    int x = 0;
    int y = 0;
    if (!worldToGrid(pose.x, pose.y, x, y)) continue;
    const auto id = static_cast<std::size_t>(y * width + x);
    if (obstacle_table_.at(id)) continue;
    const double cost = std::max(0.0, pose.cost_to_goal_m);
    if (cost >= field.distance.at(id)) continue;
    field.distance.at(id) = cost;
    field.label.at(id) = static_cast<int>(index);
    open.emplace(cost, id);
  }
  if (open.empty())
  {
    field.distance.clear();
    field.label.clear();
    return;
  }

  const std::array<std::pair<int, int>, 8> offsets{{
      {-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {-1, 1}, {1, -1}, {1, 1},
  }};
  while (!open.empty())
  {
    const auto [cost, id] = open.top();
    open.pop();
    if (budgetExpired()) return;
    if (cost > field.distance.at(id) + 1.0e-9) continue;
    const int x = static_cast<int>(id % static_cast<std::size_t>(width));
    const int y = static_cast<int>(id / static_cast<std::size_t>(width));
    for (const auto &[dx, dy] : offsets)
    {
      const int nx = x + dx;
      const int ny = y + dy;
      if (nx < 0 || width <= nx || ny < 0 || height <= ny) continue;
      const auto nid = static_cast<std::size_t>(ny * width + nx);
      if (!traversable(nid)) continue;
      const double step_cost = costmap_.info.resolution * ((dx == 0 || dy == 0) ? 1.0 : std::sqrt(2.0)) *
                               (1.0 + cellSoftCost(nid) + narrow_penalty(nid));
      const double new_cost = cost + step_cost;
      if (new_cost >= field.distance.at(nid)) continue;
      field.distance.at(nid) = new_cost;
      field.label.at(nid) = field.label.at(id);
      open.emplace(new_cost, nid);
    }
  }
}

namespace
{
// Route-field lattice headings: the directions of these integer cell steps,
// so a straight step along any heading ends exactly on a cell centre.
constexpr std::array<std::array<int, 2>, 16> kRouteSteps{{
    {1, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 1}, {-1, 2}, {-1, 1}, {-2, 1},
    {-1, 0}, {-2, -1}, {-1, -1}, {-1, -2}, {0, -1}, {1, -2}, {1, -1}, {2, -1}}};

double routeHeadingAngle(const int heading)
{
  return std::atan2(static_cast<double>(kRouteSteps[static_cast<std::size_t>(heading)][1]),
                    static_cast<double>(kRouteSteps[static_cast<std::size_t>(heading)][0]));
}

// One lattice motion in cell units: from a cell centre with start_heading to
// the cell centre (dx, dy) with end_heading. cells/weights are the swept cell
// offsets and the path length inside each.
struct RoutePrimitive
{
  int start_heading{0};
  int end_heading{0};
  int dx{0};
  int dy{0};
  bool turning{false};
  std::vector<std::array<int, 2>> cells;
  std::vector<double> weights;
};

// Straight steps along every heading, and turns to each neighbouring heading
// made of a straight, an arc of radius_cells and a straight, with the two
// straights chosen so the motion ends (within 0.2 cell) on a cell centre.
std::vector<RoutePrimitive> buildRoutePrimitives(const double radius_cells)
{
  constexpr int K = 16;
  constexpr double kSample = 0.1;
  std::vector<RoutePrimitive> primitives;
  const auto sweep = [&](RoutePrimitive &primitive, const std::vector<std::array<double, 3>> &pieces)
  {
    // pieces: (length, start heading angle, curvature) from the origin.
    double x = 0.0;
    double y = 0.0;
    for (const auto &[length, start_angle, kappa] : pieces)
    {
      const int samples = std::max(1, static_cast<int>(std::ceil(length / kSample)));
      const double ds = length / samples;
      for (int k = 0; k < samples; ++k)
      {
        const double s = (k + 0.5) * ds;
        const double angle = start_angle + kappa * s;
        double sx = x + s * std::cos(start_angle);
        double sy = y + s * std::sin(start_angle);
        if (kappa != 0.0)
        {
          sx = x + (std::sin(angle) - std::sin(start_angle)) / kappa;
          sy = y + (std::cos(start_angle) - std::cos(angle)) / kappa;
        }
        const std::array<int, 2> cell{static_cast<int>(std::lround(sx)), static_cast<int>(std::lround(sy))};
        if (primitive.cells.empty() || primitive.cells.back() != cell)
        {
          primitive.cells.push_back(cell);
          primitive.weights.push_back(0.0);
        }
        primitive.weights.back() += ds;
      }
      const double end_angle = start_angle + kappa * length;
      if (kappa == 0.0)
      {
        x += length * std::cos(start_angle);
        y += length * std::sin(start_angle);
      }
      else
      {
        x += (std::sin(end_angle) - std::sin(start_angle)) / kappa;
        y += (std::cos(start_angle) - std::cos(end_angle)) / kappa;
      }
    }
  };
  for (int i = 0; i < K; ++i)
  {
    const double a = routeHeadingAngle(i);
    RoutePrimitive straight;
    straight.start_heading = straight.end_heading = i;
    straight.dx = kRouteSteps[static_cast<std::size_t>(i)][0];
    straight.dy = kRouteSteps[static_cast<std::size_t>(i)][1];
    sweep(straight, {{std::hypot(straight.dx, straight.dy), a, 0.0}});
    primitives.push_back(std::move(straight));
    for (const int j : {(i + 1) % K, (i + K - 1) % K})
    {
      const double b = routeHeadingAngle(j);
      const double delta = std::atan2(std::sin(b - a), std::cos(b - a));
      const double kappa = (delta > 0.0 ? 1.0 : -1.0) / radius_cells;
      const double arc_x = (std::sin(b) - std::sin(a)) / kappa;
      const double arc_y = (std::cos(a) - std::cos(b)) / kappa;
      double best = std::numeric_limits<double>::infinity();
      double best_l0 = 0.0;
      double best_l1 = 0.0;
      int best_dx = 0;
      int best_dy = 0;
      const double limit = 3.0 + 0.5 * radius_cells;
      for (double l0 = 0.0; l0 <= limit; l0 += 0.02)
      {
        for (double l1 = 0.0; l1 <= limit; l1 += 0.02)
        {
          const double ex = l0 * std::cos(a) + arc_x + l1 * std::cos(b);
          const double ey = l0 * std::sin(a) + arc_y + l1 * std::sin(b);
          const double error = std::hypot(ex - std::round(ex), ey - std::round(ey));
          if (error > 0.2) continue;
          const double score = l0 + l1 + 5.0 * error;
          if (score >= best) continue;
          best = score;
          best_l0 = l0;
          best_l1 = l1;
          best_dx = static_cast<int>(std::lround(ex));
          best_dy = static_cast<int>(std::lround(ey));
        }
      }
      if (!std::isfinite(best)) continue;
      RoutePrimitive turn;
      turn.start_heading = i;
      turn.end_heading = j;
      turn.dx = best_dx;
      turn.dy = best_dy;
      turn.turning = true;
      sweep(turn, {{best_l0, a, 0.0}, {std::abs(delta) * radius_cells, a, kappa}, {best_l1, b, 0.0}});
      primitives.push_back(std::move(turn));
    }
  }
  return primitives;
}
}  // namespace

void TruckTrailerHybridAstar::computeGuidanceRouteField()
{
  // Dijkstra over a state lattice of (coarse cell, heading), run backwards
  // from the guidance poses. Lattice motions are forward straights and turns
  // of radius guidance_turn_radius_m that end exactly on cell centres, so
  // every state is covered and headings do not drift. The value of a state is
  // the cost of driving forward from it, with bounded curvature, to the
  // cheapest guidance pose, arriving with that pose's heading, plus the
  // pose's cost to goal. Cells cost the same soft cell cost and narrow-cell
  // penalty as the per-heading grid fields; turns cost slightly more than
  // straights, so equal-length routes prefer straight, lane-like driving.
  const int width = static_cast<int>(costmap_.info.width);
  const int height = static_cast<int>(costmap_.info.height);
  const double resolution = costmap_.info.resolution;
  if (width <= 0 || height <= 0 || resolution <= 0.0) return;
  route_cell_stride_ = std::max(1, static_cast<int>(std::lround(param_.guidance_cell_m / resolution)));
  const double cell = resolution * route_cell_stride_;
  route_width_ = (width + route_cell_stride_ - 1) / route_cell_stride_;
  route_height_ = (height + route_cell_stride_ - 1) / route_cell_stride_;
  constexpr int K = kRouteHeadings;
  const std::size_t cells = static_cast<std::size_t>(route_width_) * route_height_;

  constexpr double kNarrowCellPenalty = 10.0;
  constexpr double kTurnCostFactor = 1.05;
  const double body_radius = 0.5 * std::max(geometry_.tractor.width, geometry_.trailer.width);
  std::vector<double> cell_cost(cells, std::numeric_limits<double>::infinity());
  for (int cy = 0; cy < route_height_; ++cy)
  {
    for (int cx = 0; cx < route_width_; ++cx)
    {
      // Blocked and narrow status from the centre costmap cell; the soft cost
      // is the mean over the free costmap cells of the coarse cell, so thin
      // features (e.g. lines between costed bays) cannot open cheap lanes.
      const int fx = std::min(width - 1, cx * route_cell_stride_ + route_cell_stride_ / 2);
      const int fy = std::min(height - 1, cy * route_cell_stride_ + route_cell_stride_ / 2);
      const auto fine = static_cast<std::size_t>(fy * width + fx);
      if (obstacle_table_[fine]) continue;
      double soft = 0.0;
      int free_cells = 0;
      for (int y = cy * route_cell_stride_; y < std::min(height, (cy + 1) * route_cell_stride_); ++y)
      {
        for (int x = cx * route_cell_stride_; x < std::min(width, (cx + 1) * route_cell_stride_); ++x)
        {
          const auto id = static_cast<std::size_t>(y * width + x);
          if (obstacle_table_[id]) continue;
          soft += cellSoftCost(id);
          ++free_cells;
        }
      }
      double cost = 1.0 + soft / std::max(1, free_cells);
      if (!occupancy_clearance_.empty() && occupancy_clearance_[fine] + 1.0e-9 < body_radius)
        cost += kNarrowCellPenalty;
      cell_cost[static_cast<std::size_t>(cy) * route_width_ + cx] = cost;
    }
  }

  const auto primitives = buildRoutePrimitives(param_.guidance_turn_radius_m / cell);
  std::array<std::vector<const RoutePrimitive *>, K> arriving;
  for (const auto &primitive : primitives)
    arriving[static_cast<std::size_t>(primitive.end_heading)].push_back(&primitive);

  route_field_.assign(cells * K, std::numeric_limits<double>::infinity());
  using Item = std::pair<double, std::size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
  for (const auto &guide : param_.guidance_poses)
  {
    int gx = 0;
    int gy = 0;
    if (!worldToGrid(guide.x, guide.y, gx, gy) || obstacle_table_[static_cast<std::size_t>(gy * width + gx)])
      continue;
    const int cx = gx / route_cell_stride_;
    const int cy = gy / route_cell_stride_;
    int heading = 0;
    double nearest = std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; ++k)
    {
      const double error = angleDiff(guide.yaw, routeHeadingAngle(k));
      if (error < nearest)
      {
        nearest = error;
        heading = k;
      }
    }
    const auto id = (static_cast<std::size_t>(cy) * route_width_ + cx) * K + heading;
    const double cost = std::max(0.0, guide.cost_to_goal_m);
    if (cost >= route_field_[id]) continue;
    route_field_[id] = cost;
    open.emplace(cost, id);
  }
  if (open.empty())
  {
    route_field_.clear();
    return;
  }
  while (!open.empty())
  {
    const auto [cost, id] = open.top();
    open.pop();
    if (budgetExpired()) return;
    if (cost > route_field_[id] + 1.0e-9) continue;
    const auto cell_id = id / K;
    const int heading = static_cast<int>(id % K);
    const int cx = static_cast<int>(cell_id % static_cast<std::size_t>(route_width_));
    const int cy = static_cast<int>(cell_id / static_cast<std::size_t>(route_width_));
    for (const RoutePrimitive *primitive : arriving[static_cast<std::size_t>(heading)])
    {
      const int px = cx - primitive->dx;
      const int py = cy - primitive->dy;
      double step = 0.0;
      bool valid = true;
      for (std::size_t k = 0; k < primitive->cells.size(); ++k)
      {
        const int sx = px + primitive->cells[k][0];
        const int sy = py + primitive->cells[k][1];
        if (sx < 0 || route_width_ <= sx || sy < 0 || route_height_ <= sy)
        {
          valid = false;
          break;
        }
        const double value = cell_cost[static_cast<std::size_t>(sy) * route_width_ + sx];
        if (!std::isfinite(value))
        {
          valid = false;
          break;
        }
        step += primitive->weights[k] * value;
      }
      if (!valid) continue;
      const double next = cost + cell * step * (primitive->turning ? kTurnCostFactor : 1.0);
      const auto previous =
          (static_cast<std::size_t>(py) * route_width_ + px) * K + static_cast<std::size_t>(primitive->start_heading);
      if (next + 1.0e-9 >= route_field_[previous]) continue;
      route_field_[previous] = next;
      open.emplace(next, previous);
    }
  }
}


double TruckTrailerHybridAstar::guidanceRouteCost(const TruckTrailerState &state) const
{
  if (route_field_.empty()) return std::numeric_limits<double>::infinity();
  constexpr int K = kRouteHeadings;
  // Bracketing lattice headings (angles increase with the index).
  double yaw = normalizeAngle(param_.guidance_reference_trailer ? state.trailer_yaw : state.yaw);
  if (yaw < 0.0) yaw += 2.0 * kPi;
  int h0 = K - 1;
  double t = 0.0;
  for (int k = 0; k < K; ++k)
  {
    double lower = routeHeadingAngle(k);
    double upper = routeHeadingAngle((k + 1) % K);
    if (lower < 0.0) lower += 2.0 * kPi;
    if (upper <= lower) upper += 2.0 * kPi;
    if (lower <= yaw && yaw < upper)
    {
      h0 = k;
      t = (yaw - lower) / (upper - lower);
      break;
    }
  }
  const int h1 = (h0 + 1) % K;
  // Bilinear interpolation between the four surrounding cell centres, over
  // the finite values only.
  const auto &origin = costmap_.info.origin;
  const double origin_yaw = v5_native_tf2::getYaw(origin.orientation);
  const double trailer_x = state.x + geometry_.tractor_base2hinge * std::cos(state.yaw) -
                           geometry_.trailer.wheel_base * std::cos(state.trailer_yaw);
  const double trailer_y = state.y + geometry_.tractor_base2hinge * std::sin(state.yaw) -
                           geometry_.trailer.wheel_base * std::sin(state.trailer_yaw);
  const double dx = (param_.guidance_reference_trailer ? trailer_x : state.x) - origin.position.x;
  const double dy = (param_.guidance_reference_trailer ? trailer_y : state.y) - origin.position.y;
  const double cell = costmap_.info.resolution * route_cell_stride_;
  const double u = (std::cos(origin_yaw) * dx + std::sin(origin_yaw) * dy) / cell - 0.5;
  const double v = (-std::sin(origin_yaw) * dx + std::cos(origin_yaw) * dy) / cell - 0.5;
  const int x0 = static_cast<int>(std::floor(u));
  const int y0 = static_cast<int>(std::floor(v));
  const double fu = u - x0;
  const double fv = v - y0;
  double sum = 0.0;
  double weight = 0.0;
  for (int oy = 0; oy <= 1; ++oy)
  {
    for (int ox = 0; ox <= 1; ++ox)
    {
      const int cx = x0 + ox;
      const int cy = y0 + oy;
      if (cx < 0 || route_width_ <= cx || cy < 0 || route_height_ <= cy) continue;
      const double w = (ox ? fu : 1.0 - fu) * (oy ? fv : 1.0 - fv);
      const std::size_t base = (static_cast<std::size_t>(cy) * route_width_ + cx) * K;
      const double f0 = route_field_[base + h0];
      const double f1 = route_field_[base + h1];
      double value = std::numeric_limits<double>::infinity();
      if (std::isfinite(f0) && std::isfinite(f1)) value = (1.0 - t) * f0 + t * f1;
      else if (std::isfinite(f0)) value = f0;
      else if (std::isfinite(f1)) value = f1;
      if (!std::isfinite(value) || w <= 0.0) continue;
      sum += w * value;
      weight += w;
    }
  }
  if (weight > 1.0e-9) return sum / weight;
  // No forward route with this heading nearby (e.g. facing a dead end): the
  // cheapest heading of the containing cell plus a half-turn of the guidance
  // turn radius.
  const int cx = std::clamp(static_cast<int>(std::floor(u + 0.5)), 0, route_width_ - 1);
  const int cy = std::clamp(static_cast<int>(std::floor(v + 0.5)), 0, route_height_ - 1);
  const std::size_t base = (static_cast<std::size_t>(cy) * route_width_ + cx) * K;
  double best = std::numeric_limits<double>::infinity();
  for (int k = 0; k < K; ++k) best = std::min(best, route_field_[base + k]);
  return best + kPi * param_.guidance_turn_radius_m;
}

void TruckTrailerHybridAstar::computeGateDistanceField()
{
  gate_distance_.clear();
  gate_blocked_.clear();
  gate_field_status_ = GridDistanceStatus::Unavailable;
  if (!param_.direct_goal_gate_enabled || obstacle_table_.empty() || costmap_.info.resolution <= 0.0) return;
  const int width = static_cast<int>(costmap_.info.width);
  const int height = static_cast<int>(costmap_.info.height);
  const double resolution = costmap_.info.resolution;
  const double derived_radius = 0.5 * std::max(geometry_.tractor.width, geometry_.trailer.width);
  const double radius = param_.direct_goal_gate_clearance_radius_m >= 0.0
                            ? param_.direct_goal_gate_clearance_radius_m
                            : derived_radius;
  gate_blocked_.assign(obstacle_table_.size(), false);
  const int reach = static_cast<int>(std::ceil(radius / resolution)) + 1;
  for (int y = 0; y < height; ++y)
  {
    for (int x = 0; x < width; ++x)
    {
      bool blocked = radius <= 1.0e-12
                         ? obstacle_table_[static_cast<std::size_t>(y * width + x)]
                         : x * resolution <= radius || y * resolution <= radius ||
                     (width - x - 1) * resolution <= radius || (height - y - 1) * resolution <= radius;
      for (int dy = -reach; radius > 1.0e-12 && !blocked && dy <= reach; ++dy)
      {
        for (int dx = -reach; dx <= reach; ++dx)
        {
          const int ox = x + dx;
          const int oy = y + dy;
          if (ox < 0 || oy < 0 || ox >= width || oy >= height) continue;
          if (!obstacle_table_[static_cast<std::size_t>(oy * width + ox)]) continue;
          // Distance from the candidate cell centre to the occupied cell
          // square, rather than the less-conservative centre-to-centre value.
          const double gap_x = std::max(0.0, std::abs(dx) - 0.5) * resolution;
          const double gap_y = std::max(0.0, std::abs(dy) - 0.5) * resolution;
          if (std::hypot(gap_x, gap_y) <= radius + 1.0e-12)
          {
            blocked = true;
            break;
          }
        }
      }
      gate_blocked_[static_cast<std::size_t>(y * width + x)] = blocked;
    }
  }
  int gx = 0;
  int gy = 0;
  if (!worldToGrid(goal_.x, goal_.y, gx, gy))
  {
    gate_field_status_ = GridDistanceStatus::OutsideGrid;
    return;
  }
  const auto goal_id = static_cast<std::size_t>(gy * width + gx);
  if (gate_blocked_[goal_id])
  {
    gate_field_status_ = GridDistanceStatus::GoalBlocked;
    return;
  }
  gate_distance_.assign(obstacle_table_.size(), std::numeric_limits<double>::infinity());
  using Item = std::pair<double, std::size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
  gate_distance_[goal_id] = 0.0;
  open.emplace(0.0, goal_id);
  const std::array<std::pair<int, int>, 8> offsets{{
      {-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {-1, 1}, {1, -1}, {1, 1}}};
  while (!open.empty())
  {
    const auto [cost, id] = open.top();
    open.pop();
    if (budgetExpired()) return;
    if (cost > gate_distance_[id] + 1.0e-12) continue;
    const int x = static_cast<int>(id % static_cast<std::size_t>(width));
    const int y = static_cast<int>(id / static_cast<std::size_t>(width));
    for (const auto &[dx, dy] : offsets)
    {
      const int nx = x + dx;
      const int ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
      const auto nid = static_cast<std::size_t>(ny * width + nx);
      if (gate_blocked_[nid]) continue;
      if (dx != 0 && dy != 0)
      {
        if (gate_blocked_[static_cast<std::size_t>(y * width + nx)] ||
            gate_blocked_[static_cast<std::size_t>(ny * width + x)]) continue;
      }
      const double next = cost + resolution * ((dx == 0 || dy == 0) ? 1.0 : std::sqrt(2.0));
      if (next + 1.0e-12 >= gate_distance_[nid]) continue;
      gate_distance_[nid] = next;
      open.emplace(next, nid);
    }
  }
  gate_field_status_ = GridDistanceStatus::Reachable;
}

GridDistanceQuery TruckTrailerHybridAstar::queryGateDistance(const double x, const double y) const
{
  if (gate_field_status_ != GridDistanceStatus::Reachable) return {gate_field_status_, 0.0};
  int gx = 0;
  int gy = 0;
  if (!worldToGrid(x, y, gx, gy)) return {GridDistanceStatus::OutsideGrid, 0.0};
  const auto id = static_cast<std::size_t>(gy * static_cast<int>(costmap_.info.width) + gx);
  if (gate_blocked_.empty() || gate_blocked_[id] || !std::isfinite(gate_distance_[id]))
    return {GridDistanceStatus::UnreachableInGateGrid, 0.0};
  return {GridDistanceStatus::Reachable, gate_distance_[id]};
}

double TruckTrailerHybridAstar::obstacleHeuristic(const double x, const double y) const
{
  int grid_x = 0;
  int grid_y = 0;
  const double euclidean = std::hypot(goal_.x - x, goal_.y - y);
  if (!worldToGrid(x, y, grid_x, grid_y) || obstacle_heuristic_.empty()) return euclidean;

  const auto id = static_cast<std::size_t>(grid_y * costmap_.info.width + grid_x);
  const double cost = obstacle_heuristic_.at(id);
  return std::isfinite(cost) ? cost : euclidean;
}

double TruckTrailerHybridAstar::heuristic(const TruckTrailerState &state) const
{
  if (heuristic_function_) return heuristic_function_(state);
  if (param_.v5_lane_cost && goal_predicate_ && goal_predicate_(state, 0.0)) return 0.0;
#ifdef AWTT_BASELINE_ENDPOINT_REFINEMENT
  if (param_.goal_region_enabled && param_.guidance_poses.empty())
  {
    if (isGoal(state,0.0)) return 0.0;
    double best=std::numeric_limits<double>::infinity();
    const double radius=geometry_.tractor.wheel_base/std::tan(param_.max_steering_angle_rad);
    ReedsSheppStateSpace rs(radius);
    for(const auto &target:baselineGoalTargets(state)) {
      double h=std::hypot(target.x-state.x,target.y-state.y);
      if(param_.use_constrained_heuristic) {
        ++metrics_.rs_cache_queries; ++metrics_.rs_cache_misses;
        h=std::max(h,rs.distance({state.x,state.y,state.yaw},{target.x,target.y,target.yaw}));
      }
      if(param_.use_unconstrained_heuristic) h=std::max(h,obstacleHeuristic(state.x,state.y));
      double value=param_.distance_heuristic_weight*h;
      if(param_.use_articulated_heuristic_guidance) {
        const double d=geometry_.trailer.wheel_base, hitch=geometry_.tractor_base2hinge;
        const double tx=state.x+hitch*std::cos(state.yaw)-d*std::cos(state.trailer_yaw);
        const double ty=state.y+hitch*std::sin(state.yaw)-d*std::sin(state.trailer_yaw);
        const double gx=target.x+(hitch-d)*std::cos(target.yaw);
        const double gy=target.y+(hitch-d)*std::sin(target.yaw);
        value+=param_.trailer_position_heuristic_weight*std::hypot(tx-gx,ty-gy);
        value+=param_.truck_yaw_heuristic_weight*angleDiff(state.yaw,target.yaw);
        if(param_.parking_require_trailer_yaw)
          value+=param_.trailer_goal_yaw_heuristic_weight*parkingTrailerYawError(state.trailer_yaw);
        if(param_.goal_direction && (state.is_back ? -1 : 1)!=param_.goal_direction)
          value+=param_.terminal_direction_heuristic_weight;
      }
      best=std::min(best,value);
    }
    return best;
  }
#endif
  if (!route_field_.empty())
  {
    const double route = guidanceRouteCost(state);
    if (std::isfinite(route)) return param_.guidance_heuristic_weight * route;
  }
  if (!guidance_fields_.empty())
  {
    int grid_x = 0;
    int grid_y = 0;
    if (worldToGrid(state.x, state.y, grid_x, grid_y))
    {
      const auto id = static_cast<std::size_t>(grid_y * costmap_.info.width + grid_x);
      double best = std::numeric_limits<double>::infinity();
      for (const auto &field : guidance_fields_)
      {
        const double distance_to_guidance = field.distance[id];
        const int label = field.label[id];
        if (!std::isfinite(distance_to_guidance) || label < 0) continue;
        const auto &pose = param_.guidance_poses[static_cast<std::size_t>(label)];
        best = std::min(best, distance_to_guidance + param_.guidance_yaw_weight_m * angleDiff(state.yaw, pose.yaw));
      }
      if (std::isfinite(best)) return param_.guidance_heuristic_weight * best;
    }
  }
  const double distance = std::hypot(goal_.x - state.x, goal_.y - state.y);
  double h = distance;
  if (param_.use_constrained_heuristic)
  {
    h = std::max(h, reedsSheppDistance(state, goal_));
  }
  if (param_.use_unconstrained_heuristic)
  {
    h = std::max(h, obstacleHeuristic(state.x, state.y));
  }
  double guided = param_.distance_heuristic_weight * h;
  if (!param_.use_articulated_heuristic_guidance) return guided;

  const auto trailer_axle = [this](const TruckTrailerState &value)
  {
    const double hitch_x = value.x + geometry_.tractor_base2hinge * std::cos(value.yaw);
    const double hitch_y = value.y + geometry_.tractor_base2hinge * std::sin(value.yaw);
    return std::pair<double, double>{hitch_x - geometry_.trailer.wheel_base * std::cos(value.trailer_yaw),
                                     hitch_y - geometry_.trailer.wheel_base * std::sin(value.trailer_yaw)};
  };
  const auto current_trailer = trailer_axle(state);
  const auto goal_trailer = trailer_axle(goal_);
  guided += param_.trailer_position_heuristic_weight *
            std::hypot(goal_trailer.first - current_trailer.first, goal_trailer.second - current_trailer.second);
  const double truck_yaw_target =
      param_.goal_region_enabled && param_.parking_nominal_orientation ? param_.parking_yaw : goal_.yaw;
  const double trailer_yaw_target =
      param_.goal_region_enabled && param_.parking_require_trailer_yaw ? param_.parking_yaw : goal_.trailer_yaw;
  guided += param_.truck_yaw_heuristic_weight * angleDiff(state.yaw, truck_yaw_target);
  guided += param_.trailer_goal_yaw_heuristic_weight *
            (param_.goal_region_enabled && param_.parking_require_trailer_yaw
                 ? parkingTrailerYawError(state.trailer_yaw)
                 : angleDiff(state.trailer_yaw, trailer_yaw_target));
  if (param_.goal_direction != 0 && (state.is_back ? -1 : 1) != param_.goal_direction)
  {
    guided += param_.terminal_direction_heuristic_weight;
  }
  return guided;
}

double TruckTrailerHybridAstar::terminalResidual(const TruckTrailerState &state, const double steering) const
{
  const double xy_scale = std::max(param_.xy_resolution, 0.05);
  const double truck_yaw_scale = std::max(param_.angle_goal_range, 0.05);
  const double trailer_yaw_scale =
      std::max(param_.goal_region_enabled && param_.parking_require_trailer_yaw ? param_.parking_trailer_yaw_tolerance
                                                                                : param_.trailer_angle_goal_range,
               0.05);
  const auto trailer_axle = [this](const TruckTrailerState &value)
  {
    const double hitch_x = value.x + geometry_.tractor_base2hinge * std::cos(value.yaw);
    const double hitch_y = value.y + geometry_.tractor_base2hinge * std::sin(value.yaw);
    return std::pair<double, double>{hitch_x - geometry_.trailer.wheel_base * std::cos(value.trailer_yaw),
                                     hitch_y - geometry_.trailer.wheel_base * std::sin(value.trailer_yaw)};
  };
  const auto state_trailer = trailer_axle(state);

  if (param_.goal_region_enabled)
  {
    double residual = 0.0;
    if (param_.goal_direction != 0 && (state.is_back ? -1 : 1) != param_.goal_direction)
    {
      residual += 10.0;
    }
    residual += std::max(0.0, angleDiff(state.yaw, state.trailer_yaw) - param_.parking_max_abs_articulation) /
                trailer_yaw_scale;
    residual += std::max(0.0, std::abs(steering) - param_.parking_max_abs_steering - 1.0e-12) /
                std::max(param_.max_steering_angle_rad, 0.05);
    if (param_.parking_nominal_orientation)
    {
      const auto polarity_excess = [](const double error)
      { return error < 0.5 * kPi ? 0.0 : error - 0.5 * kPi + 1.0e-6; };
      residual += polarity_excess(angleDiff(state.yaw, param_.parking_yaw)) / truck_yaw_scale;
      residual += polarity_excess(angleDiff(state.trailer_yaw, param_.parking_yaw)) / trailer_yaw_scale;
    }
    if (param_.parking_require_trailer_yaw)
    {
      residual +=
          std::max(0.0, parkingTrailerYawError(state.trailer_yaw) - param_.parking_trailer_yaw_tolerance) /
          trailer_yaw_scale;
    }

    const double c = std::cos(param_.parking_yaw);
    const double s = std::sin(param_.parking_yaw);
    const auto footprint_excess = [&](const double ox, const double oy, const double yaw, const double front,
                                      const double rear, const double width)
    {
      const double bc = std::cos(yaw);
      const double bs = std::sin(yaw);
      const double half_width = 0.5 * width;
      const std::array<std::pair<double, double>, 4> local{
          {{front, half_width}, {front, -half_width}, {-rear, -half_width}, {-rear, half_width}}};
      double excess = 0.0;
      for (const auto &point : local)
      {
        const double wx = ox + point.first * bc - point.second * bs;
        const double wy = oy + point.first * bs + point.second * bc;
        const double dx = wx - param_.parking_origin_x;
        const double dy = wy - param_.parking_origin_y;
        const double longitudinal = c * dx + s * dy;
        const double lateral = -s * dx + c * dy;
        excess += std::max({0.0, param_.parking_min_longitudinal - longitudinal - 1.0e-9,
                            longitudinal - param_.parking_max_longitudinal - 1.0e-9});
        excess += std::max({0.0, param_.parking_min_lateral - lateral - 1.0e-9,
                            lateral - param_.parking_max_lateral - 1.0e-9});
      }
      return excess / xy_scale;
    };
    residual +=
        footprint_excess(state.x, state.y, state.yaw, geometry_.tractor.wheel_base + geometry_.tractor.front_overhang,
                         geometry_.tractor.rear_overhang, geometry_.tractor.width);
    residual += footprint_excess(state_trailer.first, state_trailer.second, state.trailer_yaw,
                                 geometry_.trailer.wheel_base + geometry_.trailer.front_overhang,
                                 geometry_.trailer.rear_overhang, geometry_.trailer.width);
    return residual;
  }

  const auto goal_trailer = trailer_axle(goal_);
  double residual = std::hypot(goal_.x - state.x, goal_.y - state.y) / xy_scale;
  residual +=
      std::hypot(goal_trailer.first - state_trailer.first, goal_trailer.second - state_trailer.second) / xy_scale;
  residual += angleDiff(state.yaw, goal_.yaw) / truck_yaw_scale;
  residual += angleDiff(state.trailer_yaw, goal_.trailer_yaw) / trailer_yaw_scale;
  if (param_.goal_direction != 0 && (state.is_back ? -1 : 1) != param_.goal_direction)
  {
    residual += 10.0;
  }
  return residual;
}

double TruckTrailerHybridAstar::transitionCost(const Node &current, const TruckTrailerState &next,
                                               const double steering, const bool is_direction_switch,
                                               const double edge_length, const double peak_articulation,
                                               const double articulation_integral) const
{
  const double arc = std::abs(edge_length);
  double cost = current.g + arc;
  if (param_.v5_parking_profile)
  {
    if (next.is_back) cost+=param_.reverse_weight*arc;
    // The caller passes the actual rate-limited endpoint steering, not the
    // requested target. Articulation is integrated over every rollout sample.
    cost+=param_.steering_change_weight*std::abs(steering-current.steering);
    cost+=param_.trailer_yaw_weight*articulation_integral;
    if (is_direction_switch) cost+=param_.direction_change_weight;
    return cost;
  }
  if (param_.v5_lane_cost)
  {
    if (next.is_back) cost += 0.15 * arc;
    // Reconstruct the same applied moving ramps used by rolloutPrimitive.
    const int steps = std::max(1, static_cast<int>(std::ceil(arc / param_.propagation_resolution_m)));
    const double ds = arc / steps;
    double applied = current.steering;
    for (int i = 0; i < steps; ++i)
    {
      const double maximum_change = param_.maximum_steering_change_per_metre * ds;
      applied += std::clamp(steering - applied, -maximum_change, maximum_change);
      cost += param_.steering_magnitude_weight * applied * applied * ds;
    }
    cost += param_.steering_change_weight * std::abs(applied - current.steering);
    cost += 0.05 * articulation_integral;
    if (is_direction_switch) cost += 4.0;
    return cost;
  }
  cost += arc * softCostPerMetre(next);
  cost += param_.curve_weight * (std::abs(steering) / std::max(param_.max_steering_angle_rad, 1.0e-3));
  if (next.is_back) cost += param_.reverse_weight * arc;
  const double normalized_articulation = peak_articulation / std::max(param_.max_articulation_angle, 1.0e-3);
  cost += param_.trailer_yaw_weight * normalized_articulation;
  cost += param_.steering_change_weight * std::abs(steering - current.steering) /
          std::max(param_.max_steering_angle_rad, 1.0e-3);
  if (is_direction_switch)
  {
    cost += param_.direction_change_weight;
  }
  return cost;
}

bool TruckTrailerHybridAstar::isGoal(const TruckTrailerState &state, const double terminal_steering,
                                    const double distance_since_switch,const bool has_moved) const
{
  if (context_goal_predicate_) return context_goal_predicate_(state,terminal_steering,distance_since_switch,has_moved);
  if (goal_predicate_) return goal_predicate_(state, terminal_steering);
  if (param_.goal_direction != 0 && (state.is_back ? -1 : 1) != param_.goal_direction) return false;
  if (param_.goal_region_enabled)
  {
    if (angleDiff(state.yaw, state.trailer_yaw) > param_.parking_max_abs_articulation) return false;
    if (std::abs(terminal_steering) > param_.parking_max_abs_steering + 1.0e-12) return false;
    if (param_.parking_nominal_orientation && (angleDiff(state.yaw, param_.parking_yaw) >= 0.5 * kPi ||
                                               angleDiff(state.trailer_yaw, param_.parking_yaw) >= 0.5 * kPi))
      return false;
    if (param_.parking_require_trailer_yaw &&
        parkingTrailerYawError(state.trailer_yaw) > param_.parking_trailer_yaw_tolerance)
      return false;

    const double c = std::cos(param_.parking_yaw);
    const double s = std::sin(param_.parking_yaw);
    const auto contained = [&](const double ox, const double oy, const double yaw, const double front,
                               const double rear, const double width)
    {
      const double bc = std::cos(yaw);
      const double bs = std::sin(yaw);
      const double half_width = 0.5 * width;
      const std::array<std::pair<double, double>, 4> local{
          {{front, half_width}, {front, -half_width}, {-rear, -half_width}, {-rear, half_width}}};
      for (const auto &point : local)
      {
        const double wx = ox + point.first * bc - point.second * bs;
        const double wy = oy + point.first * bs + point.second * bc;
        const double dx = wx - param_.parking_origin_x;
        const double dy = wy - param_.parking_origin_y;
        const double longitudinal = c * dx + s * dy;
        const double lateral = -s * dx + c * dy;
        if (longitudinal < param_.parking_min_longitudinal - 1.0e-9 ||
            longitudinal > param_.parking_max_longitudinal + 1.0e-9 || lateral < param_.parking_min_lateral - 1.0e-9 ||
            lateral > param_.parking_max_lateral + 1.0e-9)
          return false;
      }
      return true;
    };
    const double tractor_front = geometry_.tractor.wheel_base + geometry_.tractor.front_overhang;
    if (!contained(state.x, state.y, state.yaw, tractor_front, geometry_.tractor.rear_overhang,
                   geometry_.tractor.width))
      return false;
    const double hitch_x = state.x + geometry_.tractor_base2hinge * std::cos(state.yaw);
    const double hitch_y = state.y + geometry_.tractor_base2hinge * std::sin(state.yaw);
    const double axle_x = hitch_x - geometry_.trailer.wheel_base * std::cos(state.trailer_yaw);
    const double axle_y = hitch_y - geometry_.trailer.wheel_base * std::sin(state.trailer_yaw);
    return contained(axle_x, axle_y, state.trailer_yaw, geometry_.trailer.wheel_base + geometry_.trailer.front_overhang,
                     geometry_.trailer.rear_overhang, geometry_.trailer.width);
  }
  const double c = std::cos(goal_.yaw);
  const double s = std::sin(goal_.yaw);
  const double dx = state.x - goal_.x;
  const double dy = state.y - goal_.y;
  const double longitudinal = c * dx + s * dy;
  const double lateral = -s * dx + c * dy;
  if (param_.only_behind_solutions && longitudinal > 0.0) return false;
  if (std::abs(longitudinal) > 0.5 * param_.longitudinal_goal_range) return false;
  if (std::abs(lateral) > 0.5 * param_.lateral_goal_range) return false;
  if (angleDiff(state.yaw, goal_.yaw) > 0.5 * param_.angle_goal_range) return false;
  if (angleDiff(state.trailer_yaw, goal_.trailer_yaw) > 0.5 * param_.trailer_angle_goal_range)
  {
    return false;
  }
  return true;
}

bool TruckTrailerHybridAstar::worldToGrid(const double x, const double y, int &grid_x, int &grid_y) const
{
  v5_native_tf2::Transform origin_tf;
  v5_native_tf2::convert(costmap_.info.origin, origin_tf);
  const v5_native_tf2::Vector3 local = origin_tf.inverse() * v5_native_tf2::Vector3(x, y, 0.0);
  grid_x = static_cast<int>(std::floor(local.x() / costmap_.info.resolution));
  grid_y = static_cast<int>(std::floor(local.y() / costmap_.info.resolution));
  return 0 <= grid_x && grid_x < static_cast<int>(costmap_.info.width) && 0 <= grid_y &&
         grid_y < static_cast<int>(costmap_.info.height);
}

bool TruckTrailerHybridAstar::isPoseOccupied(const double x, const double y) const
{
  int grid_x = 0;
  int grid_y = 0;
  if (!worldToGrid(x, y, grid_x, grid_y)) return true;
  const auto id = static_cast<std::size_t>(grid_y * costmap_.info.width + grid_x);
  return obstacle_table_.empty() || obstacle_table_.at(id);
}

double TruckTrailerHybridAstar::clearanceAt(const double x, const double y) const
{
  int grid_x = 0;
  int grid_y = 0;
  if (!worldToGrid(x, y, grid_x, grid_y) || occupancy_clearance_.empty()) return 0.0;
  return occupancy_clearance_[static_cast<std::size_t>(grid_y * static_cast<int>(costmap_.info.width) + grid_x)];
}

bool TruckTrailerHybridAstar::broadPhaseProvesFree(const double origin_x, const double origin_y, const double yaw,
                                                   const double front, const double rear, const double width) const
{
  ++metrics_.collision_broad_phase_queries;
  const double length = front + rear;
  const int slab_count = std::max(1, static_cast<int>(std::ceil(length / 1.0)));
  const double slab_length = length / static_cast<double>(slab_count);
  const double radius = std::hypot(0.5 * slab_length, 0.5 * width);
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  v5_native_tf2::Transform origin_tf;
  v5_native_tf2::convert(costmap_.info.origin, origin_tf);
  for (int i = 0; i < slab_count; ++i)
  {
    ++metrics_.collision_broad_phase_circle_queries;
    const double local_x = -rear + (static_cast<double>(i) + 0.5) * slab_length;
    const double world_x = origin_x + local_x * c;
    const double world_y = origin_y + local_x * s;
    int grid_x = 0;
    int grid_y = 0;
    if (!worldToGrid(world_x, world_y, grid_x, grid_y))
    {
      ++metrics_.collision_broad_phase_misses;
      return false;
    }
    const v5_native_tf2::Vector3 local = origin_tf.inverse() * v5_native_tf2::Vector3(world_x, world_y, 0.0);
    const double cell_x = (static_cast<double>(grid_x) + 0.5) * costmap_.info.resolution;
    const double cell_y = (static_cast<double>(grid_y) + 0.5) * costmap_.info.resolution;
    const double centre_offset = std::hypot(local.x() - cell_x, local.y() - cell_y);
    const double allowance = costmap_.info.resolution / std::sqrt(2.0) + 1.0e-12;
    const auto id = static_cast<std::size_t>(grid_y * static_cast<int>(costmap_.info.width) + grid_x);
    if (occupancy_clearance_[id] <= radius + centre_offset + allowance)
    {
      ++metrics_.collision_broad_phase_misses;
      return false;
    }
  }
  ++metrics_.collision_broad_phase_hits;
  return true;
}

bool TruckTrailerHybridAstar::occupancyAabbProvesFree(const double origin_x,const double origin_y,const double yaw,
    const double front,const double rear,const double width) const
{
  ++metrics_.collision_aabb_queries;
  const auto uncertain=[&]() { ++metrics_.collision_aabb_uncertain;return false; };
  if(!occupancy_prefix_ready_) return uncertain();
  for(double value:{origin_x,origin_y,yaw,front,rear,width})
    if(!std::isfinite(value)) return uncertain();
  if(front<0 || rear<0 || width<=0) return uncertain();
  const double resolution=costmap_.info.resolution;
  // The exact path and this proof use the same trigonometric coefficients.
  // One outward cell on every side encloses their independent linear-rounding
  // paths. Decline the proof if a conservative roundoff bound could reach even
  // a quarter cell; extreme-coordinate inputs then retain the original path.
  const double scale=std::abs(origin_x)+std::abs(origin_y)+std::abs(costmap_.info.origin.position.x)+
    std::abs(costmap_.info.origin.position.y)+front+rear+width+1.0;
  const double roundoff=64.0*std::numeric_limits<double>::epsilon()*scale/resolution;
  if(!std::isfinite(roundoff) || roundoff>=.25) return uncertain();
  const double c=std::cos(yaw),s=std::sin(yaw);
  double min_x=std::numeric_limits<double>::infinity(),min_y=min_x,max_x=-min_x,max_y=-min_x;
  for(double x:{front,-rear}) for(double y:{.5*width,-.5*width})
  {
    const double dx=origin_x+x*c-y*s-costmap_.info.origin.position.x;
    const double dy=origin_y+x*s+y*c-costmap_.info.origin.position.y;
    const double gx=(prefix_map_cosine_*dx+prefix_map_sine_*dy)/resolution;
    const double gy=(-prefix_map_sine_*dx+prefix_map_cosine_*dy)/resolution;
    if(!std::isfinite(gx) || !std::isfinite(gy)) return uncertain();
    min_x=std::min(min_x,gx);max_x=std::max(max_x,gx);min_y=std::min(min_y,gy);max_y=std::max(max_y,gy);
  }
  const auto w=static_cast<std::int64_t>(costmap_.info.width),h=static_cast<std::int64_t>(costmap_.info.height);
  if(!(min_x>=0 && min_y>=0 && max_x<w && max_y<h)) return uncertain();
  const auto x0=static_cast<std::int64_t>(std::floor(min_x))-1;
  const auto y0=static_cast<std::int64_t>(std::floor(min_y))-1;
  const auto x1=static_cast<std::int64_t>(std::floor(max_x))+1;
  const auto y1=static_cast<std::int64_t>(std::floor(max_y))+1;
  if(x0<0 || y0<0 || x1>=w || y1>=h) return uncertain();
  const auto at=[&](std::int64_t x,std::int64_t y) {
    return occupancy_prefix_[static_cast<std::size_t>(y)*occupancy_prefix_stride_+static_cast<std::size_t>(x)];
  };
  const auto count=at(x1+1,y1+1)+at(x0,y0)-at(x0,y1+1)-at(x1+1,y0);
  if(count!=0) return uncertain();
  ++metrics_.collision_aabb_hits;
  return true;
}

bool TruckTrailerHybridAstar::budgetExpired() const
{
  if(v5::cancellation_requested()) return true;
  if (external_deadline_ != std::chrono::steady_clock::time_point{} &&
      std::chrono::steady_clock::now() >= external_deadline_) return true;
  if (plan_start_ == std::chrono::steady_clock::time_point{}) return false;
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - plan_start_).count();
  return elapsed_ms > param_.time_limit_ms;
}

bool TruckTrailerHybridAstar::footprintCollides(const double origin_x, const double origin_y, const double yaw,
                                                const double front, const double rear, const double width) const
{
  ++metrics_.collision_queries;
  if (param_.collision_cascade && occupancyAabbProvesFree(origin_x,origin_y,yaw,front,rear,width)) return false;
  if (param_.collision_cascade && broadPhaseProvesFree(origin_x, origin_y, yaw, front, rear, width)) return false;
  ++metrics_.exact_footprint_checks;
  // Port common/collision.py's filled np.linspace body samples. The former
  // native rectangle/cell SAT was more conservative and was not V5 parity.
  const double map_yaw = v5_native_tf2::getYaw(costmap_.info.origin.orientation);
  const double mc = std::cos(map_yaw), ms = std::sin(map_yaw);
  const double c = std::cos(yaw), s = std::sin(yaw);
  const auto& offsets = v5::body_sample_offsets(front, rear, width, param_.body_sample_resolution);
  const int width_cells = static_cast<int>(costmap_.info.width);
  const int height_cells = static_cast<int>(costmap_.info.height);
  for (const auto& offset : offsets)
  {
      const double dx = origin_x + offset.first * c - offset.second * s - costmap_.info.origin.position.x;
      const double dy = origin_y + offset.first * s + offset.second * c - costmap_.info.origin.position.y;
      const int gx = static_cast<int>(std::floor((mc * dx + ms * dy) / costmap_.info.resolution));
      const int gy = static_cast<int>(std::floor((-ms * dx + mc * dy) / costmap_.info.resolution));
      if (gx < 0 || gy < 0 || gx >= width_cells || gy >= height_cells ||
          obstacle_table_[static_cast<std::size_t>(gy * width_cells + gx)])
      {
        ++metrics_.exact_collisions;
        return true;
      }
  }
  return false;
}

bool TruckTrailerHybridAstar::stateCollides(const TruckTrailerState &state) const
{
  const double tractor_front = geometry_.tractor.wheel_base + geometry_.tractor.front_overhang;
  if (footprintCollides(state.x, state.y, state.yaw, tractor_front, geometry_.tractor.rear_overhang,
                        geometry_.tractor.width))
  {
    return true;
  }

  const double hitch_x = state.x + geometry_.tractor_base2hinge * std::cos(state.yaw);
  const double hitch_y = state.y + geometry_.tractor_base2hinge * std::sin(state.yaw);
  const double trailer_axle_x = hitch_x - geometry_.trailer.wheel_base * std::cos(state.trailer_yaw);
  const double trailer_axle_y = hitch_y - geometry_.trailer.wheel_base * std::sin(state.trailer_yaw);
  const double trailer_front = geometry_.trailer.wheel_base + geometry_.trailer.front_overhang;
  return footprintCollides(trailer_axle_x, trailer_axle_y, state.trailer_yaw, trailer_front,
                           geometry_.trailer.rear_overhang, geometry_.trailer.width);
}

bool TruckTrailerHybridAstar::isStateValid(const TruckTrailerState &state) const
{
  if (angleDiff(state.yaw, state.trailer_yaw) > planningArticulationLimit()) return false;
  return !stateCollides(state);
}

std::vector<TruckTrailerState> TruckTrailerHybridAstar::reconstruct(const std::vector<Node> &nodes,
                                                                    std::size_t goal_index) const
{
  std::vector<TruckTrailerState> path;
  while (true)
  {
    const auto &node = nodes.at(goal_index);
    path.push_back(node.state);
    if (!node.parent) break;
    goal_index = *node.parent;
  }
  std::reverse(path.begin(), path.end());
  return path;
}

std::vector<AppliedControl> TruckTrailerHybridAstar::reconstructControls(const std::vector<Node> &nodes,
                                                                         std::size_t goal_index) const
{
  std::vector<std::size_t> edge_nodes;
  while (nodes.at(goal_index).parent)
  {
    edge_nodes.push_back(goal_index);
    goal_index = *nodes.at(goal_index).parent;
  }
  double current_steering = nodes.at(goal_index).steering;
  std::reverse(edge_nodes.begin(), edge_nodes.end());
  std::vector<AppliedControl> dense;
  for (const std::size_t edge_index : edge_nodes)
  {
    const auto &edge = nodes.at(edge_index).control;
    const int count =
        std::max(1, static_cast<int>(std::ceil(std::abs(edge.signed_distance) / param_.propagation_resolution_m)));
    const double ds = edge.signed_distance / static_cast<double>(count);
    for (int i = 0; i < count; ++i)
    {
      const double maximum_change = param_.maximum_steering_change_per_metre * std::abs(ds);
      current_steering += std::clamp(edge.steering - current_steering, -maximum_change, maximum_change);
      dense.push_back(AppliedControl{ds, current_steering});
    }
  }
  return dense;
}

bool TruckTrailerHybridAstar::switchHistoryValid(const std::vector<AppliedControl> &controls) const
{
  if (param_.minimum_direction_switch_distance_m <= 0.0) return true;
  int direction = param_.start_direction;
  double distance = param_.initial_distance_since_switch_m;
  for (const auto &control : controls)
  {
    if (!std::isfinite(control.signed_distance)) return false;
    const bool moving=std::abs(control.signed_distance)>1e-12;
    const int next_direction=control.direction!=0?control.direction:
        (moving?(control.signed_distance>0?1:-1):direction);
    if (next_direction != direction)
    {
      if (distance + 1.0e-12 < param_.minimum_direction_switch_distance_m) return false;
      distance = 0.0;
      direction = next_direction;
    }
    distance += std::abs(control.signed_distance);
  }
  return true;
}

bool TruckTrailerHybridAstar::acceptCandidate(const TruckTrailerState &start,
                                              const std::vector<AppliedControl> &controls)
{
  // All ordinary paths, straight/RS shots and callback suffixes pass this
  // complete-prefix replay; a suffix cannot reset or omit switch history.
  if (!switchHistoryValid(controls)) return false;
  if (param_.first_motion_direction != 0)
  {
    const auto first = std::find_if(controls.begin(), controls.end(), [](const AppliedControl &control)
                                    { return std::abs(control.signed_distance) > 1.0e-12; });
    if (first != controls.end() && (first->signed_distance > 0.0 ? 1 : -1) != param_.first_motion_direction)
      return false;
  }
  std::vector<TruckTrailerState> replayed{start};
  TruckTrailerState current = start;
  double previous_steering = param_.start_steering_rad;
  double distance_since_switch=param_.initial_distance_since_switch_m;
  int previous_direction=param_.start_direction;
  bool has_moved=false;
  for (const auto &control : controls)
  {
    if (!std::isfinite(control.signed_distance)||!std::isfinite(control.steering)||
        !std::isfinite(control.stationary_seconds)||control.stationary_seconds<0.0) return false;
    const bool moving=std::abs(control.signed_distance)>1e-12;
    const int gear=control.direction!=0?control.direction:(moving?(control.signed_distance<0?-1:1):previous_direction);
    if((gear!=1&&gear!=-1)||(moving&&gear!=(control.signed_distance<0?-1:1))) return false;
    if ((control.signed_distance > 1.0e-12 && !param_.use_forward) ||
        (control.signed_distance < -1.0e-12 && !param_.use_back)) return false;
    if (std::abs(control.signed_distance) > param_.propagation_resolution_m + 1.0e-9 ||
        std::abs(control.steering) > param_.max_steering_angle_rad + 1.0e-12)
      return false;
    if (std::abs(control.signed_distance)<=1.0e-12)
    {
      if (control.stationary_seconds<=0.0 || std::abs(control.steering-previous_steering)>
          param_.stationary_steering_rate*control.stationary_seconds+1e-12) return false;
    }
    else if (std::abs(control.steering - previous_steering) >
             param_.maximum_steering_change_per_metre * std::abs(control.signed_distance) + 1.0e-12)
      return false;
    if (std::abs(control.signed_distance) > 1.0e-12)
      metrics_.maximum_observed_steering_change_per_metre = std::max(
          metrics_.maximum_observed_steering_change_per_metre,
          std::abs(control.steering - previous_steering) / std::abs(control.signed_distance));
    if (std::abs(control.signed_distance)>1.0e-12)
      current = propagate(current, control.steering, control.signed_distance);
    else current.is_back=gear<0;
    if (!isStateValid(current)) { ++metrics_.replay_physical_rejections;return false; }
    replayed.push_back(current);
    previous_steering = control.steering;
    if (gear!=previous_direction) distance_since_switch=0.0;
    distance_since_switch+=std::abs(control.signed_distance);previous_direction=gear;
    if(moving) has_moved=true;
  }
  const double terminal_steering = controls.empty() ? param_.start_steering_rad : controls.back().steering;
  if (!isGoal(current, terminal_steering,distance_since_switch,has_moved))
    { ++metrics_.replay_terminal_rejections;return false; }
  controls_ = controls;
  setWaypoints(replayed);
  metrics_.final_replay_valid = true;
  return true;
}

double TruckTrailerHybridAstar::primitiveLength(const TruckTrailerState &state, const double steering) const
{
  if (!param_.adaptive_primitives) return param_.step_length;
  const double hitch_x = state.x + geometry_.tractor_base2hinge * std::cos(state.yaw);
  const double hitch_y = state.y + geometry_.tractor_base2hinge * std::sin(state.yaw);
  const double axle_x = hitch_x - geometry_.trailer.wheel_base * std::cos(state.trailer_yaw);
  const double axle_y = hitch_y - geometry_.trailer.wheel_base * std::sin(state.trailer_yaw);
  const double goal_hitch_x = goal_.x + geometry_.tractor_base2hinge * std::cos(goal_.yaw);
  const double goal_hitch_y = goal_.y + geometry_.tractor_base2hinge * std::sin(goal_.yaw);
  const double goal_axle_x = goal_hitch_x - geometry_.trailer.wheel_base * std::cos(goal_.trailer_yaw);
  const double goal_axle_y = goal_hitch_y - geometry_.trailer.wheel_base * std::sin(goal_.trailer_yaw);
  const double distance = distance_function_ ? distance_function_(state) :
      std::hypot(goal_axle_x-axle_x, goal_axle_y-axle_y);
  if (param_.v5_parking_profile)
  {
    int tier=distance>param_.primitive_far_distance_m?2:(distance>param_.primitive_near_distance_m?1:0);
    bool constrained=angleDiff(state.yaw,state.trailer_yaw)+1e-12>=param_.adaptive_articulation_threshold_rad;
    const auto body_near=[&](double x,double y,double yaw,double front,double rear,double width) {
      const double c=std::cos(yaw),s=std::sin(yaw);
      for (const auto& point:v5::body_sample_offsets(front,rear,width,param_.body_sample_resolution))
      {
        int gx=0,gy=0;
        if (!worldToGrid(x+c*point.first-s*point.second,y+s*point.first+c*point.second,gx,gy)) return true;
        const auto id=static_cast<std::size_t>(gy)*costmap_.info.width+gx;
        if (parking_occupancy_clearance_.empty() ||
            parking_occupancy_clearance_[id]<param_.adaptive_clearance_threshold_m) return true;
      }
      return false;
    };
    if (!constrained)
      constrained=body_near(state.x,state.y,state.yaw,geometry_.tractor.wheel_base+geometry_.tractor.front_overhang,
                           geometry_.tractor.rear_overhang,geometry_.tractor.width) ||
                  body_near(axle_x,axle_y,state.trailer_yaw,geometry_.trailer.wheel_base+geometry_.trailer.front_overhang,
                           geometry_.trailer.rear_overhang,geometry_.trailer.width);
    if (constrained) tier=std::max(0,tier-1);
    return tier==2?param_.primitive_far_length_m:tier==1?param_.primitive_medium_length_m:param_.primitive_near_length_m;
  }
  int tier = (param_.v5_lane_cost ? distance > param_.primitive_far_distance_m :
                                  distance >= param_.primitive_far_distance_m) ? 2 :
             (distance > param_.primitive_near_distance_m ? 1 : 0);
  double conservative_clearance = std::numeric_limits<double>::infinity();
  const auto body_clearance = [&](const double ox, const double oy, const double yaw,
                                  const double front, const double rear, const double width)
  {
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    const double half_width = 0.5 * width;
    const std::array<std::pair<double, double>, 4> points{{
      {front, half_width}, {front, -half_width}, {-rear, -half_width}, {-rear, half_width}}};
    double result = std::numeric_limits<double>::infinity();
    for (const auto &point : points)
      result = std::min(result, clearanceAt(ox + point.first*c - point.second*s,
                                             oy + point.first*s + point.second*c));
    return result;
  };
  conservative_clearance = std::min(
      body_clearance(state.x, state.y, state.yaw,
                     geometry_.tractor.wheel_base + geometry_.tractor.front_overhang,
                     geometry_.tractor.rear_overhang, geometry_.tractor.width),
      body_clearance(axle_x, axle_y, state.trailer_yaw,
                     geometry_.trailer.wheel_base + geometry_.trailer.front_overhang,
                     geometry_.trailer.rear_overhang, geometry_.trailer.width));
  if (param_.v5_lane_cost)
  {
    if (angleDiff(state.yaw, state.trailer_yaw) >= param_.adaptive_articulation_threshold_rad ||
        std::abs(steering) >= 0.2617993877991494 ||
        conservative_clearance < param_.adaptive_clearance_threshold_m)
      tier = std::max(0, tier - 1);
  }
  else if (distance > param_.primitive_near_distance_m &&
           conservative_clearance < param_.adaptive_clearance_threshold_m)
    tier = 0;
  if (!param_.v5_lane_cost && angleDiff(state.yaw, state.trailer_yaw) >= param_.adaptive_articulation_threshold_rad)
    tier = 0;
  if (tier == 2) return param_.primitive_far_length_m;
  if (tier == 1) return param_.primitive_medium_length_m;
  return param_.primitive_near_length_m;
}

std::vector<double> TruckTrailerHybridAstar::steeringTargets(
    const double current_steering, const double primitive_length, const bool near_goal_refinement) const
{
  std::vector<double> requested = param_.steering_targets_rad;
  if (param_.near_goal_steering_refinement && near_goal_refinement)
  {
    for (int i = -param_.near_goal_turning_steps; i <= param_.near_goal_turning_steps; ++i)
      requested.push_back(param_.max_steering_angle_rad * static_cast<double>(i) /
                          static_cast<double>(param_.near_goal_turning_steps));
  }
  if (param_.adaptive_steering_selection)
  {
    const double grid = param_.adaptive_steering_grid_rad;
    const double scaled = current_steering / grid;
    const double rounded = scaled >= 0.0 ? std::floor(scaled + 0.5) : std::ceil(scaled - 0.5);
    const double centre = std::clamp(
        rounded * grid, -param_.max_steering_angle_rad, param_.max_steering_angle_rad);
    for (int offset = -param_.adaptive_steering_local_steps;
         offset <= param_.adaptive_steering_local_steps; ++offset)
      requested.push_back(std::clamp(centre + offset * grid,
                                     -param_.max_steering_angle_rad,
                                     param_.max_steering_angle_rad));
  }
  std::sort(requested.begin(), requested.end());
  requested.erase(std::unique(requested.begin(), requested.end(),
                              [](const double a, const double b) { return std::abs(a - b) <= 1.0e-12; }),
                  requested.end());

  // For a fixed parent steering, length and substep density, rate-saturated
  // targets with the same endpoint have the same complete monotone profile.
  const double reachable = param_.maximum_steering_change_per_metre * primitive_length;
  std::vector<double> unique_targets;
  std::vector<double> endpoints;
  for (const double target : requested)
  {
    const double endpoint = current_steering + std::clamp(target - current_steering, -reachable, reachable);
    const bool duplicate = std::any_of(endpoints.begin(), endpoints.end(),
                                       [endpoint](const double value) { return std::abs(value - endpoint) <= 1.0e-12; });
    if (duplicate)
    {
      ++metrics_.duplicate_rate_saturated_actions;
      continue;
    }
    endpoints.push_back(endpoint);
    unique_targets.push_back(target);
  }
  return unique_targets;
}

void TruckTrailerHybridAstar::retainBranch(const TruckTrailerState &start, const std::vector<Node> &nodes,
                                           const std::size_t node_index, const std::string &label)
{
  // Retained branches and existing planner_core diagnostics are preserved for
  // restart studies and future research/data collection. They are passive.
  // If more speed is needed, profile this section and reduce or disable costly
  // retention/trace exports before changing search correctness. Keep essential
  // counters and failure reasons, and report the selected diagnostic mode.
  const auto controls = reconstructControls(nodes, node_index);
  std::vector<TruckTrailerState> replayed{start};
  TruckTrailerState current = start;
  double previous_steering = param_.start_steering_rad;
  for (const auto &control : controls)
  {
    if (std::abs(control.steering - previous_steering) >
        param_.maximum_steering_change_per_metre * std::abs(control.signed_distance) + 1.0e-12)
      return;
    current = propagate(current, control.steering, control.signed_distance);
    if (!isStateValid(current)) return;
    replayed.push_back(current);
    previous_steering = control.steering;
  }
  if (replayed.size() <= 1) return;
  controls_.assign(controls.begin(), controls.begin() + static_cast<std::ptrdiff_t>(replayed.size() - 1));
  setWaypoints(replayed);
  retained_branch_label_ = label;
}

void TruckTrailerHybridAstar::setWaypoints(const std::vector<TruckTrailerState> &states)
{
  states_ = states;
  waypoints_.header.stamp = clock_->now();
  waypoints_.header.frame_id = costmap_.header.frame_id;
  waypoints_.waypoints.clear();
  waypoints_.waypoints.reserve(states.size());

  for (const auto &state : states)
  {
    PlannerWaypoint waypoint;
    waypoint.tractor_pose.header = waypoints_.header;
    waypoint.tractor_pose.pose.position.x = state.x;
    waypoint.tractor_pose.pose.position.y = state.y;
    waypoint.tractor_pose.pose.position.z = 0.0;
    waypoint.tractor_pose.pose.orientation = v5_native_autoware_utils::create_quaternion_from_yaw(state.yaw);
    waypoint.trailer_yaw = state.trailer_yaw;
    waypoint.is_back = state.is_back;
    waypoints_.waypoints.push_back(waypoint);
  }
}

bool TruckTrailerHybridAstar::hasObstacleOnPath(const std::vector<TruckTrailerState> &path) const
{
  return std::any_of(path.begin(), path.end(), [this](const auto &state) { return stateCollides(state); });
}

void TruckTrailerHybridAstar::learningEvent(const Node &parent, const std::size_t parent_id,
    const double steering, const double distance, const char *status, std::optional<std::size_t> child)
{
  if (!learning_cap_) return;
  ++learning_events_seen_;
  // Full sibling fans for the first 64 expansions and every 256th thereafter.
  if (learning_events_.size() >= learning_cap_ ||
      (metrics_.processed_expansions > 64 && metrics_.processed_expansions % 256 != 0)) return;
  std::ostringstream out;
  out << std::setprecision(17) << "{\"parent_id\":" << parent_id
      << ",\"expansion\":" << metrics_.processed_expansions << ",\"child_id\":";
  if (child) out << *child; else out << "null";
  out << ",\"state\":[" << parent.state.x << ',' << parent.state.y << ',' << parent.state.yaw
      << ',' << parent.state.trailer_yaw << ',' << (parent.state.is_back ? -1 : 1)
      << "],\"incoming_steering\":" << parent.steering << ",\"distance_since_switch\":" << parent.dir_distance
      << ",\"g\":" << parent.g << ",\"h\":" << parent.f-parent.g
      << ",\"target_steering\":" << steering << ",\"signed_distance\":" << distance
      << ",\"status\":\"" << status << "\"}";
  learning_events_.push_back(out.str());
}

void TruckTrailerHybridAstar::finishLearningTrace(const std::vector<Node> &nodes,
    std::size_t endpoint, const char *source, const bool success,
    const std::unordered_map<Key, double, KeyHash> *best)
{
  if (!learning_cap_) return;
  std::vector<std::size_t> ancestry;
  for (std::size_t id = endpoint; !nodes.empty() && nodes.at(id).parent; id = *nodes.at(id).parent)
    ancestry.push_back(id);
  std::reverse(ancestry.begin(), ancestry.end());
  std::ostringstream out;
  out << std::setprecision(17) << "{\"schema\":\"awtt_learning_trace/v1\",\"success\":"
      << (success ? "true" : "false") << ",\"source\":\"" << source
      << "\",\"event_sampling\":\"first_64_expansions_then_every_256_until_cap\",\"event_cap\":" << learning_cap_
      << ",\"events_seen\":" << learning_events_seen_ << ",\"events\":[";
  for (std::size_t i=0; i<learning_events_.size(); ++i) { if(i) out << ','; out << learning_events_[i]; }
  out << "],\"sampled_node_final_status\":{";
  // Only event-referenced node IDs need final OPEN disposition; ancestry is uncapped below.
  bool comma=false;
  for (std::size_t i=0; i<learning_node_status_.size(); ++i)
    if (learning_node_status_[i] & 4U) {
      if (comma) out << ','; comma=true;
      const auto status=learning_node_status_[i] & 3U;
      const auto &n=nodes[i];
      const bool superseded = best && best->at(stateKey(n.state, n.steering, n.dir_distance)) < n.g - 1.0e-6;
      out << '\"' << i << "\":\"" << (superseded ? "dominated_at_termination" : status==0 ? "live_at_termination" : status==1 ? "expanded" : "stale_pruned") << '\"';
    }
  out << "},\"ancestry\":[";
  std::size_t offset=0;
  for (std::size_t i=0; i<ancestry.size(); ++i) {
    const auto id=ancestry[i]; const auto &n=nodes[id]; const auto &p=nodes[*n.parent];
    const auto count=std::max(1, static_cast<int>(std::ceil(std::abs(n.control.signed_distance)/param_.propagation_resolution_m)));
    if(i) out << ',';
    out << "{\"node_id\":" << id << ",\"parent_id\":" << *n.parent
        << ",\"control_start\":" << offset << ",\"control_end\":" << offset+count
        << ",\"state\":[" << p.state.x << ',' << p.state.y << ',' << p.state.yaw << ',' << p.state.trailer_yaw << ',' << (p.state.is_back ? -1 : 1)
        << "],\"incoming_steering\":" << p.steering << ",\"distance_since_switch\":" << p.dir_distance
        << ",\"target_steering\":" << n.control.steering << ",\"signed_distance\":" << n.control.signed_distance
        << ",\"g\":" << p.g << ",\"h\":" << p.f-p.g << ",\"child_g\":" << n.g
        << ",\"child_h\":" << n.f-n.g << ",\"incremental_cost\":" << n.g-p.g << '}';
    offset+=count;
  }
  out << "],\"ordinary_control_count\":" << offset << ",\"total_control_count\":" << controls_.size()
      << ",\"endpoint_node_id\":" << endpoint << '}';
  learning_json_=out.str();
}

bool TruckTrailerHybridAstar::makePlan(const v5_native_geometry_msgs::msg::Pose &start_pose, const double start_trailer_yaw,
                                       const v5_native_geometry_msgs::msg::Pose &goal_pose, const double goal_trailer_yaw)
{
  const auto t0 = std::chrono::steady_clock::now();
  plan_start_ = t0;
  learning_events_.clear(); learning_node_status_.clear(); learning_events_seen_=0; learning_json_="{}";
  last_error_.clear();
  retained_branch_label_.clear();
  waypoints_ = PlannerWaypoints{};
  states_.clear();
  controls_.clear();
  shot_controls_.clear();
  metrics_ = PlannerMetrics{};
  rs_cache_.clear();
  debug_expanded_states_.clear();
  debug_tree_edges_.clear();
  if (costmap_.data.empty())
  {
    last_error_ = "costmap is empty";
    return false;
  }
  if (!std::isfinite(param_.minimum_direction_switch_distance_m) ||
      param_.minimum_direction_switch_distance_m < 0.0 ||
      !std::isfinite(param_.initial_distance_since_switch_m) ||
      param_.initial_distance_since_switch_m < 0.0 ||
      (param_.minimum_direction_switch_distance_m > 0.0 &&
       param_.start_direction != -1 && param_.start_direction != 1))
  {
    last_error_ = "invalid direction-switch history";
    return false;
  }
  if (!std::isfinite(param_.start_steering_rad) ||
      std::abs(param_.start_steering_rad) > param_.max_steering_angle_rad + 1.0e-12)
  {
    last_error_ = "initial steering exceeds the configured limit";
    return false;
  }

  TruckTrailerState start{start_pose.position.x, start_pose.position.y, v5_native_tf2::getYaw(start_pose.orientation),
                          normalizeAngle(start_trailer_yaw), param_.start_direction < 0};
  goal_ = TruckTrailerState{goal_pose.position.x, goal_pose.position.y, v5_native_tf2::getYaw(goal_pose.orientation),
                            normalizeAngle(goal_trailer_yaw), false};
  computeGateDistanceField();
  goal_is_behind_start_ = std::cos(start.yaw) * (goal_.x - start.x) + std::sin(start.yaw) * (goal_.y - start.y) < 0.0;
  if (!isStateValid(start))
  {
    last_error_ = "start state is invalid or colliding";
    return false;
  }
  if (isGoal(start, param_.start_steering_rad,param_.initial_distance_since_switch_m,false))
  {
    if (param_.goal_direction != 0 && param_.start_direction == 0)
    {
      last_error_ = "zero motion cannot manufacture an arrival direction";
      return false;
    }
    const bool accepted=acceptCandidate(start, {});
    finishLearningTrace({}, 0, "already_goal", accepted);
    return accepted;
  }

  if (!param_.v5_parking_profile && !param_.direct_goal_gate_enabled && param_.use_straight_shot)
  {
    ++metrics_.straight_attempts;
    if (const auto straight_path = tryStraightShot(start, param_.start_steering_rad, goal_))
    {
      if (acceptCandidate(start, shot_controls_)) { finishLearningTrace({}, 0, "straight", true); return true; }
    }
  }
  if (!param_.v5_parking_profile && !param_.direct_goal_gate_enabled)
  {
    ++metrics_.rs_generated;
    if (const auto rs_path = tryReedsSheppShot(start, param_.start_steering_rad, goal_))
    {
      if (acceptCandidate(start, shot_controls_)) { finishLearningTrace({}, 0, "reeds_shepp", true); return true; }
    }
  }
  if (!param_.use_hybrid_astar_fallback && !param_.direct_goal_gate_enabled)
  {
    last_error_ = "connectors failed and hybrid astar fallback is disabled";
    return false;
  }
  if (budgetExpired())
  {
    last_error_ = "planning budget exhausted during initial connectors";
    return false;
  }
  computeObstacleHeuristic();
  computeGuidanceField();
  if (budgetExpired())
  {
    last_error_ = "planning budget exhausted during heuristic preprocessing";
    return false;
  }

  std::vector<double> direction_set;
  if (!param_.v5_parking_profile && param_.use_back && goal_is_behind_start_) direction_set.push_back(-1.0);
  if (param_.use_forward) direction_set.push_back(1.0);
  if (param_.use_back && (param_.v5_parking_profile || !goal_is_behind_start_)) direction_set.push_back(-1.0);
  if (direction_set.empty())
  {
    last_error_ = "both forward and reverse motion are disabled";
    return false;
  }

  std::priority_queue<QueueItem> open;
  std::unordered_map<Key, double, KeyHash> best_g;
  std::vector<Node> nodes;
  nodes.push_back(Node{start, std::nullopt, 0.0, heuristic(start), param_.start_steering_rad,
                       param_.initial_distance_since_switch_m, {}});
  if (learning_cap_) learning_node_status_.push_back(0);
  best_g.emplace(stateKey(start, param_.start_steering_rad, param_.initial_distance_since_switch_m), 0.0);
  open.push(QueueItem{nodes.front().f, 0, 0});
  metrics_.admitted_nodes = 1;
  metrics_.peak_open_size = 1;
  metrics_.final_open_entries = 1;
  std::size_t serial = 1;
  std::size_t closest_node_index = 0;
  double closest_goal_residual = terminalResidual(start, param_.start_steering_rad);
  std::uint64_t last_candidate_expansion = 0;
  std::uint64_t candidate_attempts = 0;
  double candidate_elapsed_ms = 0.0;

  while (!open.empty())
  {
    if (budgetExpired())
    {
      metrics_.deadline_terminated=true;
      retainBranch(start, nodes, closest_node_index, "best_overall_explored");
      last_error_ = "search timed out";
      finishLearningTrace(nodes, closest_node_index, "timeout", false, &best_g);
      return false;
    }
    const QueueItem item = open.top();
    open.pop();
    metrics_.final_open_entries=open.size();
    ++metrics_.queue_pops;
    const Node current = nodes.at(item.node_index);
    const auto best = best_g.find(stateKey(current.state, current.steering, current.dir_distance));
    if (best != best_g.end() && current.g > best->second + (param_.v5_parking_profile?1.0e-12:1.0e-6))
    {
      ++metrics_.stale_pops;
      if (learning_cap_) learning_node_status_[item.node_index] |= 2U;
      continue;
    }
    if (metrics_.processed_expansions >= param_.max_expansions)
    {
      metrics_.expansion_limit_terminated=true;
      retainBranch(start, nodes, closest_node_index, "best_overall_explored");
      last_error_ = "search expansion budget exhausted";
      finishLearningTrace(nodes, closest_node_index, "expansion_budget", false, &best_g);
      return false;
    }
    ++metrics_.processed_expansions;
    if (learning_cap_) learning_node_status_[item.node_index] |= 1U;
    const double goal_residual = terminalResidual(current.state, current.steering);
    if (goal_residual < closest_goal_residual)
    {
      closest_goal_residual = goal_residual;
      closest_node_index = item.node_index;
    }
    if (debug_expanded_states_.size() < param_.debug_record_cap)
    {
      debug_expanded_states_.push_back(current.state);
    }
    if (isGoal(current.state, current.steering,current.dir_distance,current.parent.has_value()) &&
        acceptCandidate(start, reconstructControls(nodes, item.node_index)))
      { finishLearningTrace(nodes, item.node_index, "ordinary_goal", true, &best_g); return true; }

    const bool parking_analytic=param_.v5_parking_profile &&
        parkingAnalyticOpportunity(current.state,metrics_.processed_expansions);
    if (param_.use_straight_shot && (!param_.v5_parking_profile || parking_analytic))
    {
      ++metrics_.straight_attempts;
      if (tryStraightShot(current.state, current.steering, goal_))
      {
        auto candidate = reconstructControls(nodes, item.node_index);
        candidate.insert(candidate.end(), shot_controls_.begin(), shot_controls_.end());
        if (acceptCandidate(start, candidate)) { finishLearningTrace(nodes, item.node_index, "straight", true, &best_g); return true; }
      }
    }

    const double search_elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - plan_start_).count();
    const double mission_remaining_ms = std::max(0.0, param_.time_limit_ms - search_elapsed_ms);
    const bool connector_budget_available = param_.candidate_total_time_limit_ms <= 0.0 ||
        candidate_elapsed_ms < param_.candidate_total_time_limit_ms;
    if (param_.direct_goal_gate_enabled && candidate_callback_ && connector_budget_available &&
        mission_remaining_ms > param_.ordinary_search_reserve_ms &&
        (param_.candidate_max_attempts == 0 || candidate_attempts < param_.candidate_max_attempts))
    {
      const GridDistanceQuery gate = queryGateDistance(current.state.x, current.state.y);
      ++metrics_.gate_queries;
      switch (gate.status)
      {
        case GridDistanceStatus::Reachable: ++metrics_.gate_reachable; break;
        case GridDistanceStatus::UnreachableInGateGrid: ++metrics_.gate_unreachable; break;
        case GridDistanceStatus::Unavailable: ++metrics_.gate_unavailable; break;
        case GridDistanceStatus::OutsideGrid: ++metrics_.gate_outside; break;
        case GridDistanceStatus::GoalBlocked: ++metrics_.gate_goal_blocked; break;
      }
      const bool interval_ok = candidate_attempts == 0 ||
          metrics_.processed_expansions - last_candidate_expansion >= param_.candidate_min_expansion_interval;
      const bool normal_opportunity = gate.status == GridDistanceStatus::Reachable &&
          gate.distance_m <= param_.direct_goal_dijkstra_distance_m;
      const bool fallback_opportunity = param_.candidate_fallback_expansion_interval > 0 &&
          metrics_.processed_expansions % param_.candidate_fallback_expansion_interval == 0;
      if (interval_ok && (normal_opportunity || fallback_opportunity))
      {
        double callback_remaining_ms = mission_remaining_ms - param_.ordinary_search_reserve_ms;
        if (param_.candidate_attempt_time_limit_ms > 0.0)
          callback_remaining_ms = std::min(callback_remaining_ms, param_.candidate_attempt_time_limit_ms);
        if (param_.candidate_total_time_limit_ms > 0.0)
          callback_remaining_ms = std::min(
              callback_remaining_ms, param_.candidate_total_time_limit_ms - candidate_elapsed_ms);
        CandidateAttempt attempt{current.state, current.steering,
            current.parent.has_value() || param_.start_direction != 0 ? (current.state.is_back ? -1 : 1) : 0,
            static_cast<std::uint64_t>(item.node_index), metrics_.processed_expansions, gate,
            std::max(0.0, callback_remaining_ms),current.dir_distance};
        std::vector<AppliedControl> suffix;
        ++metrics_.candidate_callbacks;
        ++candidate_attempts;
        last_candidate_expansion = metrics_.processed_expansions;
        const auto callback_start = std::chrono::steady_clock::now();
        const int callback_verdict = candidate_callback_(attempt, suffix);
        candidate_elapsed_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - callback_start).count();
        if (callback_verdict > 0)
        {
          auto candidate = reconstructControls(nodes, item.node_index);
          candidate.insert(candidate.end(), suffix.begin(), suffix.end());
          const auto validation_start = std::chrono::steady_clock::now();
          if (acceptCandidate(start, candidate))
          {
            candidate_elapsed_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - validation_start).count();
            ++metrics_.candidate_suffix_accepted;
            finishLearningTrace(nodes, item.node_index, "callback_suffix", true, &best_g);
            return true;
          }
          candidate_elapsed_ms += std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - validation_start).count();
          ++metrics_.candidate_suffix_invalid;
        }
        else if (callback_verdict == 0)
        {
          ++metrics_.candidate_callback_rejected;
        }
        else if (callback_verdict == -2)
        {
          ++metrics_.candidate_suffix_invalid;
        }
        else
        {
          ++metrics_.candidate_callback_errors;
        }
      }
    }

    if (param_.v5_parking_profile ? parking_analytic :
        metrics_.processed_expansions % static_cast<std::uint64_t>(param_.reeds_shepp_shot_interval) == 0)
    {
      ++metrics_.rs_generated;
      if (tryReedsSheppShot(current.state, current.steering, goal_))
      {
        auto candidate = reconstructControls(nodes, item.node_index);
        candidate.insert(candidate.end(), shot_controls_.begin(), shot_controls_.end());
        if (acceptCandidate(start, candidate)) { finishLearningTrace(nodes, item.node_index, "reeds_shepp", true, &best_g); return true; }
      }
    }

    if (!param_.use_hybrid_astar_fallback)
    {
      last_error_ = "connectors failed and hybrid astar fallback is disabled";
      return false;
    }

    const double edge_length = primitiveLength(current.state, current.steering);
    const bool near_goal_refinement = std::hypot(goal_.x - current.state.x, goal_.y - current.state.y) <=
                                      param_.near_goal_refinement_distance_m;
    const auto active_steer_set = steeringTargets(current.steering, edge_length, near_goal_refinement);
    for (const double direction : direction_set)
    {
      if ((direction < 0.0) != current.state.is_back &&
          current.dir_distance + 1.0e-12 < param_.minimum_direction_switch_distance_m)
        continue;
      if (!current.parent.has_value() && param_.first_motion_direction != 0 &&
          static_cast<int>(direction) != param_.first_motion_direction)
        continue;
      for (const double steering : active_steer_set)
      {
        ++metrics_.generated_actions;
        const double signed_distance = direction * edge_length;
        const auto primitive = rolloutPrimitive(current.state, current.steering, steering, signed_distance);
        if (!primitive) {
          if(budgetExpired()) ++metrics_.budget_interrupted_actions;
          else ++metrics_.hard_rejected_actions;
          learningEvent(current, item.node_index, steering, signed_distance,
                        budgetExpired() ? "budget_interrupted" : "hard_rejected");
          continue;
        }
        ++metrics_.valid_successors;
        const TruckTrailerState next = primitive->states.back();
        const bool switched =
            next.is_back != current.state.is_back && (current.parent.has_value() || param_.start_direction != 0);
        const double direction_distance = switched ? edge_length : current.dir_distance + edge_length;
        const Key key = stateKey(next, primitive->final_steering, direction_distance);
        double peak_articulation = 0.0;
        double articulation_integral = 0.0;
        for (const auto &sample : primitive->states)
        {
          peak_articulation = std::max(peak_articulation, angleDiff(sample.yaw, sample.trailer_yaw));
          articulation_integral += angleDiff(sample.yaw,sample.trailer_yaw) *
              edge_length/static_cast<double>(primitive->states.size());
        }
        const double new_g = transitionCost(
            current, next, primitive->final_steering, switched, edge_length, peak_articulation, articulation_integral);
        const auto old = best_g.find(key);
        if (old != best_g.end() && (param_.v5_parking_profile ? new_g>old->second-1e-12 : new_g>=old->second)) {
          ++metrics_.dominated_successors;
          learningEvent(current, item.node_index, steering, signed_distance, "dominated");
          continue;
        }
        best_g[key] = new_g;
        nodes.push_back(Node{next, item.node_index, new_g, new_g + heuristic(next), primitive->final_steering, direction_distance,
                             AppliedControl{signed_distance, steering}});
        if (learning_cap_) {
          learning_node_status_.push_back(0);
          const auto before=learning_events_.size();
          learningEvent(current, item.node_index, steering, signed_distance, "admitted", nodes.size()-1);
          if (learning_events_.size()!=before) learning_node_status_.back() |= 4U;
        }
        ++metrics_.admitted_nodes;
        if (debug_tree_edges_.size() < param_.debug_record_cap)
        {
          debug_tree_edges_.push_back(SearchDebugEdge{current.state, next, next.is_back});
        }
        open.push(QueueItem{nodes.back().f, serial++, nodes.size() - 1});
        metrics_.final_open_entries=open.size();
        metrics_.peak_open_size = std::max<std::uint64_t>(metrics_.peak_open_size, open.size());
      }
    }
  }
  retainBranch(start, nodes, closest_node_index, "ordinary_best_failed");
  last_error_ = "open list is empty";
  finishLearningTrace(nodes, closest_node_index, "open_exhausted", false, &best_g);
  return false;
}

} // namespace autoware::truck_trailer_freespace_planner
