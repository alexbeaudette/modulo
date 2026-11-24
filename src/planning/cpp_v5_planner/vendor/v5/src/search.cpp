#include "v5/planner.hpp"
#include "point_route.hpp"
#include "parallel_opportunities.hpp"
#include "parallel_connector.hpp"
#include "parallel_rs_seeds.hpp"
#include "parallel_variants.hpp"

#include "autoware/truck_trailer_freespace_planner/hybrid_astar.hpp"
#include "autoware_utils/geometry/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>

namespace v5 {
namespace {
namespace native = autoware::truck_trailer_freespace_planner;

void export_collision_metrics(std::map<std::string,std::uint64_t>& output,const native::PlannerMetrics& metrics,
                              const std::string& prefix="",bool accumulate=false) {
  const std::pair<const char*,std::uint64_t> counters[]{
    {"collision_queries",metrics.collision_queries},
    {"collision_aabb_queries",metrics.collision_aabb_queries},
    {"collision_aabb_hits",metrics.collision_aabb_hits},
    {"collision_aabb_uncertain",metrics.collision_aabb_uncertain},
    {"collision_broad_phase_queries",metrics.collision_broad_phase_queries},
    {"collision_broad_phase_hits",metrics.collision_broad_phase_hits},
    {"collision_broad_phase_misses",metrics.collision_broad_phase_misses},
    {"collision_broad_phase_circle_queries",metrics.collision_broad_phase_circle_queries},
    {"exact_footprint_checks",metrics.exact_footprint_checks},
    {"exact_collisions",metrics.exact_collisions}};
  for(const auto& counter:counters) {
    auto& value=output[prefix+counter.first];
    if(accumulate) value+=counter.second;else value=counter.second;
  }
}

State convert(const native::TruckTrailerState& value) {
  return {value.x, value.y, value.yaw, value.trailer_yaw};
}

v5_native_geometry_msgs::msg::Pose pose(const State& value) {
  v5_native_geometry_msgs::msg::Pose result;
  result.position.x = value.x1;
  result.position.y = value.y1;
  result.orientation = v5_native_autoware_utils::create_quaternion_from_yaw(value.psi1);
  return result;
}

native::TruckTrailerGeometry native_geometry(const Geometry& value) {
  native::TruckTrailerGeometry result;
  result.tractor.wheel_base = value.truck_wheelbase;
  result.tractor.width = value.truck_width;
  result.tractor.front_overhang = value.truck_front_overhang;
  result.tractor.rear_overhang = value.truck_rear_overhang;
  result.trailer.wheel_base = value.trailer_wheelbase;
  result.trailer.width = value.trailer_width;
  result.trailer.front_overhang = value.trailer_front_overhang;
  result.trailer.rear_overhang = value.trailer_rear_overhang;
  result.tractor_base2hinge = value.hitch_offset;
  result.collision_margin = value.collision_margin;
  return result;
}

v5_native_nav_msgs::msg::OccupancyGrid native_grid(const Grid& value) {
  value.validate();
  v5_native_nav_msgs::msg::OccupancyGrid result;
  result.info.width = static_cast<std::uint32_t>(value.width);
  result.info.height = static_cast<std::uint32_t>(value.height);
  result.info.resolution = value.resolution;
  result.info.origin.position.x = value.origin_x;
  result.info.origin.position.y = value.origin_y;
  result.info.origin.orientation = v5_native_autoware_utils::create_quaternion_from_yaw(value.origin_yaw);
  result.data.assign(value.cells.begin(), value.cells.end());
  return result;
}

bool approach_contains(const State& state, const Geometry& geometry,
                       const std::vector<Approach>& approaches) {
  return detail::approaches_contain(state,geometry,approaches);
}

State nominal_goal(const Request& request) {
  const auto& g = request.geometry;
  const auto& goal = request.goal;
  const double rear = std::max(g.truck_rear_overhang,
      g.trailer_wheelbase - g.hitch_offset + g.trailer_rear_overhang) + g.collision_margin;
  const double front = std::max(g.truck_wheelbase + g.truck_front_overhang,
      g.hitch_offset + g.trailer_front_overhang) + g.collision_margin;
  const double x = 0.5 * (goal.min_longitudinal + rear + goal.max_longitudinal - front);
  const double y = 0.5 * (goal.min_lateral + goal.max_lateral);
  const double c = std::cos(goal.yaw), s = std::sin(goal.yaw);
  return {goal.origin_x + c * x - s * y, goal.origin_y + s * x + c * y,
          goal.yaw, goal.yaw};
}

native::HybridAstarParam parameters(const Request& request, double steering, int direction,
                                   double distance_since_switch, bool lane) {
  const auto& limits = request.limits;
  native::HybridAstarParam result;
  result.xy_resolution = 0.5;
  result.theta_size = lane ? 48 : 36;
  result.trailer_theta_size = lane ? 48 : 36;
  result.turning_steps = 3;
  result.max_steering_angle_rad = limits.steering;
  result.maximum_steering_change_per_metre = limits.steering_per_metre;
  result.stationary_steering_rate = limits.stationary_steering_rate;
  result.steering_bin_width_rad = radians(lane?10:5);
  result.adaptive_steering_selection = true;
  result.adaptive_steering_grid_rad = radians(5);
  result.adaptive_steering_local_steps = 1;
  for (const double angle : {-30., -20., -10., 0., 10., 20., 30.})
    result.steering_targets_rad.push_back(std::clamp(radians(angle), -limits.steering, limits.steering));
  result.start_steering_rad = steering;
  result.start_direction = direction;
  result.initial_distance_since_switch_m = distance_since_switch;
  result.minimum_direction_switch_distance_m = limits.minimum_switch_distance;
  result.use_back = !lane;
  result.use_forward = true;
  result.max_articulation_angle = limits.articulation;
  result.body_sample_resolution = limits.body_sample_resolution;
  result.obstacle_threshold = limits.obstacle_threshold;
  result.propagation_resolution_m = limits.replay_resolution;
  result.max_expansions = lane ? request.config.lane_expansions : request.config.fallback_expansions;
  result.adaptive_primitives = true;
  result.primitive_far_length_m = 2.0;
  result.primitive_medium_length_m = 1.0;
  result.primitive_near_length_m = 0.5;
  result.primitive_far_distance_m = 20.0;
  result.primitive_near_distance_m = 10.0;
  result.adaptive_clearance_threshold_m = 3.0;
  result.adaptive_articulation_threshold_rad = radians(30);
  result.use_constrained_heuristic = !lane;
  result.use_unconstrained_heuristic = !lane;
  result.use_reeds_shepp_shot = !lane;
  result.use_straight_shot = !lane;
  result.use_hybrid_astar_fallback = true;
  result.require_reverse_rs_when_goal_behind = false;
  result.min_reverse_ratio_for_rs_shot = 0.0;
  result.only_behind_solutions = false;
  result.prefer_reverse_when_goal_behind = false;
  result.reverse_weight = 0.25;
  result.direction_change_weight = 2.0;
  result.steering_change_weight = 0.2;
  result.curve_weight = 0.0;
  result.trailer_yaw_weight = 0.0;
  result.distance_heuristic_weight = request.config.lane_heuristic_weight;
  result.debug_record_cap = 0;
  result.final_replay_required = true;
  result.v5_lane_cost = lane;
  result.steering_magnitude_weight = request.config.lane_steering_magnitude_weight;
  result.use_articulated_heuristic_guidance = !lane;
  result.trailer_position_heuristic_weight = 1.0;
  result.truck_yaw_heuristic_weight = 2.0;
  result.trailer_goal_yaw_heuristic_weight = 4.0;
  result.terminal_direction_heuristic_weight = 2.0;
  const auto& goal = request.goal;
  result.goal_direction = lane ? 1 : goal.arrival_direction;
  result.goal_region_enabled = !lane;
  result.parking_origin_x = goal.origin_x;
  result.parking_origin_y = goal.origin_y;
  result.parking_yaw = goal.yaw;
  result.parking_min_longitudinal = goal.min_longitudinal;
  result.parking_max_longitudinal = goal.max_longitudinal;
  result.parking_min_lateral = goal.min_lateral;
  result.parking_max_lateral = goal.max_lateral;
  result.parking_nominal_orientation = goal.nominal_orientation;
  result.parking_max_abs_articulation = goal.max_articulation;
  result.parking_max_abs_steering = goal.max_steering;
  result.parking_require_trailer_yaw = goal.require_yaw;
  result.parking_trailer_yaw_tolerance = goal.yaw_tolerance;
  result.parking_trailer_yaw_either_polarity = goal.either_yaw;
  return result;
}

native::HybridAstarParam parking_parameters(const Request& request,double steering,int direction,
                                           double distance_since_switch) {
  auto result=parameters(request,steering,direction,distance_since_switch,false);
  result.v5_parking_profile=true;
  result.step_length=1;
  result.xy_resolution=.75;
  result.theta_size=result.trailer_theta_size=24;
  result.steering_bin_width_rad=radians(10);
  result.steering_targets_rad.clear();
  for(int degrees=-30;degrees<=30;degrees+=5)
    if(std::abs(radians(degrees))<=request.limits.steering+1e-12)
      result.steering_targets_rad.push_back(radians(degrees));
  result.reverse_weight=.15;
  result.direction_change_weight=4;
  result.steering_change_weight=.2;
  result.trailer_yaw_weight=.05;
  result.distance_heuristic_weight=2;
  result.use_articulated_heuristic_guidance=false;
  result.trailer_position_heuristic_weight=0;
  result.truck_yaw_heuristic_weight=10;
  result.trailer_goal_yaw_heuristic_weight=15;
  result.terminal_direction_heuristic_weight=0;
  result.reeds_shepp_shot_interval=25;
  result.reeds_shepp_shot_distance=35;
  result.rs_prefilter_enabled=false;
  result.multi_radius_rs_connectors=false;
  result.angle_goal_range=result.trailer_angle_goal_range=radians(5);
  const auto& g=request.geometry;const auto& goal=request.goal;
  const double half_width=.5*std::max(g.truck_width,g.trailer_width)+g.collision_margin;
  result.parking_straight_side_margin_m=std::min(goal.max_lateral-half_width,-half_width-goal.min_lateral);
  const double aligned=g.trailer_wheelbase-g.hitch_offset;
  const double rear=std::min(aligned-g.truck_rear_overhang-g.collision_margin,
                             -g.trailer_rear_overhang-g.collision_margin);
  const double front=std::max(aligned+g.truck_wheelbase+g.truck_front_overhang+g.collision_margin,
                              g.trailer_wheelbase+g.trailer_front_overhang+g.collision_margin);
  const int polarities=!goal.nominal_orientation&&goal.either_yaw?2:1;
  for(int polarity=0;polarity<polarities;++polarity) {
    const double yaw=wrap_to_pi(goal.yaw+polarity*pi),shift=polarity?rear+front:0;
    const double x=goal.origin_x+shift*std::cos(goal.yaw)+aligned*std::cos(yaw);
    const double y=goal.origin_y+shift*std::sin(goal.yaw)+aligned*std::sin(yaw);
    for(int arrival:{-1,1}) if(goal.arrival_direction==0||arrival==goal.arrival_direction)
      result.parking_shot_targets.push_back({x,y,yaw,arrival});
  }
  return result;
}

SearchResult run_search(const Request& request, const State& start, double steering, int direction,
                        double distance_since_switch, const std::vector<Approach>* approaches,
                        Deadline deadline,const detail::PointRouteField* prepared=nullptr) {
  const auto started = Clock::now();
  const bool lane = approaches != nullptr;
  SearchResult output;
  output.metrics.name = lane ? "lane" : "fallback";
  output.trajectory.start = start;
  output.trajectory.initial_steering = steering;
  output.trajectory.start_direction = direction;
  output.trajectory.initial_distance_since_switch = distance_since_switch;
  auto finish = [&](std::string reason) {
    output.reason = std::move(reason);
    output.metrics.reason = output.reason;
    output.metrics.seconds = std::chrono::duration<double>(Clock::now() - started).count();
    return output;
  };
  if (started >= deadline) return finish("deadline");
  if (lane && std::none_of(approaches->begin(), approaches->end(),
                           [](const Approach& value) { return value.lane_setup; }))
    return finish("no_lane_approaches");
  if (lane && direction==1 && approach_contains(start,request.geometry,*approaches)) {
    output.trajectory.states.push_back(start);
    const auto checked=replay(output.trajectory,request.geometry,request.physical_grid,request.limits,
                               nullptr,&request.transit_grid,&request.parking_grid);
    if(!checked.valid) return finish("initial_replay:"+checked.reason);
    output.success=true;
    return finish("already_in_approach_region");
  }
  auto params = lane ? parameters(request,steering,direction,distance_since_switch,true) :
                       parking_parameters(request,steering,direction,distance_since_switch);
  State target = nominal_goal(request);
  if(!lane) {
    const double aligned=request.geometry.trailer_wheelbase-request.geometry.hitch_offset;
    target={request.goal.origin_x+aligned*std::cos(request.goal.yaw),
            request.goal.origin_y+aligned*std::sin(request.goal.yaw),request.goal.yaw,request.goal.yaw};
  }
  std::unique_ptr<detail::PointRouteField> owned_route;
  const detail::PointRouteField* route=prepared;
  if (lane) {
    const auto first = std::find_if(approaches->begin(), approaches->end(),
                                   [](const Approach& value) { return value.lane_setup; });
    target = first->state;
    try {
      if(!route) { owned_route=std::make_unique<detail::PointRouteField>(request,*approaches,deadline);route=owned_route.get(); }
    }
    catch(const std::runtime_error& error) { return finish(error.what()); }
  }
  params.time_limit_ms = std::chrono::duration<double, std::milli>(deadline - Clock::now()).count();
  native::TruckTrailerHybridAstar planner(params, native_geometry(request.geometry),
                                        std::make_shared<v5_native_rclcpp::Clock>());
  planner.setPlanningDeadline(deadline);
  if (lane) {
    planner.setGoalPredicate([&](const native::TruckTrailerState& value, double) {
      return !value.is_back && approach_contains(convert(value), request.geometry, *approaches);
    });
    const auto target_axle=trailer_axle(target,request.geometry);
    planner.setDistanceFunction([&,target_axle](const native::TruckTrailerState& value) {
      const State state=convert(value);const auto axle=trailer_axle(state,request.geometry);
      const double guide=route->query(axle.first,axle.second,state.psi2);
      return std::isfinite(guide)?guide:std::hypot(axle.first-target_axle.first,axle.second-target_axle.second);
    });
    planner.setHeuristicFunction([&,target_axle](const native::TruckTrailerState& value) {
      const State state=convert(value);
      if(approach_contains(state,request.geometry,*approaches)) return 0.0;
      const auto axle=trailer_axle(state,request.geometry);
      const double euclidean=std::hypot(axle.first-target_axle.first,axle.second-target_axle.second);
      const double guide=route->query(axle.first,axle.second,state.psi2);
      const double selected=std::isfinite(guide)?guide:1e6+euclidean;
      double alignment=0.0;
      for(const auto& setup:*approaches) {
        if(!setup.lane_setup) continue;
        const auto other=trailer_axle(setup.state,request.geometry);
        const double dx=axle.first-other.first,dy=axle.second-other.second,distance=std::hypot(dx,dy);
        if(distance>=25.0) continue;
        const double yaw=std::abs(wrap_to_pi(state.psi2-setup.state.psi2));
        if(yaw>radians(45)) continue;
        const double lateral=-std::sin(setup.state.psi2)*dx+std::cos(setup.state.psi2)*dy;
        const double error=std::abs(lateral)+request.geometry.trailer_wheelbase*yaw;
        const double next=(1.0-distance/25.0)*error;
        alignment=alignment==0.0?next:std::min(alignment,next);
      }
      return request.config.lane_heuristic_weight*selected+alignment;
    });
  } else {
    planner.setGoalPredicate([&](const native::TruckTrailerState& value, double applied) {
      return goal_contains(convert(value), applied, value.is_back ? -1 : 1,
                           request.geometry, request.goal);
    });
  }
  const auto& grid = lane ? request.transit_grid : request.parking_grid;
  planner.setMap(native_grid(grid));
  if (Clock::now() >= deadline) return finish("deadline_during_map_preparation");
  planner.setTimeLimitMs(std::chrono::duration<double, std::milli>(deadline - Clock::now()).count());
  const bool solved = planner.makePlan(pose(start), start.psi2, pose(target), target.psi2);
  const auto& work = planner.getMetrics();
  output.metrics.expansions = work.processed_expansions;
  output.metrics.generated = work.generated_actions;
  output.metrics.rejected = work.generated_actions - std::min(work.generated_actions, work.valid_successors);
  export_collision_metrics(output.metrics.counters,work);
  if(!lane) {
    output.metrics.counters["source_parking_profile"]=1;
    output.metrics.counters["rs_generated"]=work.rs_generated;
    output.metrics.counters["rs_full_replays"]=work.rs_full_replays;
    output.metrics.counters["rs_rejected"]=work.rs_rejected;
    output.metrics.counters["straight_attempts"]=work.straight_attempts;
    output.metrics.counters["search_open_entries_at_termination"]=work.final_open_entries;
  }
  if (!solved) {
    const auto reason=planner.getLastError();
    return finish(reason=="open list is empty"?"open_list_exhausted":
                  reason=="search expansion budget exhausted"?"expansion_limit":
                  reason.find("budget exhausted")!=std::string::npos||reason=="search timed out"?"deadline":reason);
  }
  for (const auto& control : planner.getControls()) {
    const int gear = control.direction!=0?control.direction:
      (control.signed_distance<0?-1:control.signed_distance>0?1:
        (output.trajectory.controls.empty()?direction:output.trajectory.controls.back().direction));
    output.trajectory.controls.push_back({control.signed_distance, control.steering, control.stationary_seconds, gear,
                                          lane ? "lane" : "fallback"});
  }
  // Preserve the actual native rollout as independent replay evidence. A
  // disagreement rejects the plan rather than silently canonicalizing states.
  for (const auto& state : planner.getStates()) output.trajectory.states.push_back(convert(state));
  auto checked = replay(output.trajectory, request.geometry, request.physical_grid, request.limits,
                        lane ? nullptr : &request.goal,
                        &request.transit_grid, &request.parking_grid);
  if (!checked.valid) return finish("independent_replay:" + checked.reason);
  if (lane && !approach_contains(checked.terminal, request.geometry, *approaches))
    return finish("independent_approach_check_failed");
  output.success = true;
  return finish("success");
}
#include "parallel_search.hpp"
}  // namespace

SearchResult search_lane(const Request& request, const State& start, double steering, int direction,
                         double distance_since_switch, const std::vector<Approach>& approaches,
                         Deadline deadline) {
  return run_search(request, start, steering, direction, distance_since_switch, &approaches, deadline);
}

SearchResult search_parking(const Request& request, const State& start, double steering, int direction,
                            double distance_since_switch, Deadline deadline) {
  return run_search(request, start, steering, direction, distance_since_switch, nullptr, deadline);
}

SearchResult search_recovery(const Request& request,const State& start,double steering,int direction,
    double distance_since_switch,const std::vector<Approach>& approaches,Deadline deadline) {
  const auto started=Clock::now();
  SearchResult output;output.metrics.name="recovery";
  const auto finish=[&](const std::string& reason) {
    output.reason=reason;output.metrics.reason=reason;
    output.metrics.seconds=std::chrono::duration<double>(Clock::now()-started).count();return output;
  };
  if(request.config.start_recovery=="off") return finish("recovery_disabled");
  if(Clock::now()>=deadline) return finish("recovery_deadline");
  std::unique_ptr<detail::PointRouteField> field;
  try { field=std::make_unique<detail::PointRouteField>(request,approaches,deadline); }
  catch(const std::runtime_error& error) { return finish(error.what()); }
  Deadline tier_deadline=deadline;
  const auto can_start=[&](const State& state) {
    if(Clock::now()>=tier_deadline||!state_valid(state,request.geometry,request.transit_grid,request.limits)) return false;
    const auto axle=trailer_axle(state,request.geometry);
    const double before=field->query(axle.first,axle.second,state.psi2);
    if(!std::isfinite(before)) return false;
    const double length=request.geometry.trailer_wheelbase;
    const int steps=std::max(1,static_cast<int>(std::ceil(length/0.5)));
    for(double degrees:{0.,-10.,10.,-20.,20.,-30.,30.}) {
      const double target=radians(degrees);
      if(std::abs(target)>request.limits.steering+1e-12) continue;
      State probe=state;bool valid=true;
      for(int step=0;step<steps;++step) {
        if(Clock::now()>=tier_deadline) return false;
        probe=propagate(probe,target,length/steps,request.geometry);
        if(!state_valid(probe,request.geometry,request.transit_grid,request.limits)) { valid=false;break; }
      }
      if(valid) {
        const auto next=trailer_axle(probe,request.geometry);
        if(field->query(next.first,next.second,probe.psi2)<=before-0.5*length) return true;
      }
    }
    return false;
  };
  const int tiers=request.config.start_recovery=="aisles_then_empty_spaces"?2:1;
  std::string reason="recovery_no_time";
  for(int tier=0;tier<tiers;++tier) {
    if(Clock::now()>=deadline) break;
    tier_deadline=parallel_bound(deadline,request.config.recovery_seconds);
    auto params=parameters(request,steering,direction,distance_since_switch,true);
    params.goal_direction=0;params.goal_region_enabled=false;params.use_back=true;
    params.steering_magnitude_weight=0;params.max_expansions=request.config.recovery_expansions;
    params.primitive_far_length_m=1.0;params.primitive_medium_length_m=0.75;params.primitive_near_length_m=0.5;
    params.time_limit_ms=std::chrono::duration<double,std::milli>(tier_deadline-Clock::now()).count();
    native::TruckTrailerHybridAstar planner(params,native_geometry(request.geometry),std::make_shared<v5_native_rclcpp::Clock>());
    planner.setPlanningDeadline(tier_deadline);
    planner.setHeuristicFunction([](const native::TruckTrailerState&) { return 0.0; });
    planner.setContextGoalPredicate([&](const native::TruckTrailerState& value,double,double since,bool moved) {
      return moved&&(!value.is_back||since+1e-12>=request.limits.minimum_switch_distance)&&can_start(convert(value));
    });
    const auto& grid=tier==0?request.transit_grid:request.physical_grid;
    planner.setMap(native_grid(grid));
    if(Clock::now()>=tier_deadline) continue;
    planner.setTimeLimitMs(std::chrono::duration<double,std::milli>(tier_deadline-Clock::now()).count());
    const bool success=planner.makePlan(pose(start),start.psi2,pose(start),start.psi2);
    const auto& work=planner.getMetrics();
    output.metrics.expansions+=work.processed_expansions;output.metrics.generated+=work.generated_actions;
    output.metrics.rejected+=work.generated_actions-std::min(work.generated_actions,work.valid_successors);
    const std::string label=tier==0?"recovery_aisles":"recovery_empty_spaces";
    reason=label+":"+planner.getLastError();
    if(!success) continue;
    Trajectory trajectory;trajectory.start=start;trajectory.initial_steering=steering;
    trajectory.start_direction=direction;trajectory.initial_distance_since_switch=distance_since_switch;
    for(const auto& control:planner.getControls())
      trajectory.controls.push_back({control.signed_distance,control.steering,0.0,control.signed_distance<0?-1:1,label});
    for(const auto& state:planner.getStates()) trajectory.states.push_back(convert(state));
    auto audit=replay(trajectory,request.geometry,grid,request.limits);
    if(!audit.valid) { reason=label+":independent_replay:"+audit.reason;continue; }
    audit=replay(trajectory,request.geometry,request.physical_grid,request.limits);
    if(!audit.valid||!can_start(audit.terminal)||
       (audit.direction<0&&audit.distance_since_switch+1e-12<request.limits.minimum_switch_distance)) {
      reason=label+":independent_handoff_rejected";continue;
    }
    output.success=true;output.trajectory=std::move(trajectory);
    return finish("success:"+label);
  }
  return finish(Clock::now()>=deadline?"recovery_deadline":reason);
}
SearchResult search_parallel(const Request& request,const State& start,double steering,int direction,
    double distance_since_switch,const std::vector<Approach>& approaches,Deadline deadline,double allocation_seconds) {
  return run_parallel(request,start,steering,direction,distance_since_switch,approaches,deadline,allocation_seconds);
}
namespace detail {
SearchResult search_lane_prepared(const Request& request,const State& start,double steering,int direction,
    double distance_since_switch,const std::vector<Approach>& approaches,Deadline deadline,const PointRouteField& field) {
  return run_search(request,start,steering,direction,distance_since_switch,&approaches,deadline,&field);
}
}
}  // namespace v5
