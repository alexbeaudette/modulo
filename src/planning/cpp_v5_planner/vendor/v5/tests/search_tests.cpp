#include "v5/planner.hpp"
#include "autoware/truck_trailer_freespace_planner/hybrid_astar.hpp"
#include "autoware_utils/geometry/geometry.hpp"
#include "../src/point_route.hpp"
#include "../src/parallel_opportunities.hpp"
#include "../src/parallel_rs_seeds.hpp"
#include "../src/parallel_variants.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>

namespace native = autoware::truck_trailer_freespace_planner;
namespace autoware::truck_trailer_freespace_planner {
struct HybridAstarTestAccess {
  static TruckTrailerState advance(const TruckTrailerHybridAstar& planner,
                                   const TruckTrailerState& state, double steering, double distance) {
    return planner.propagate(state, steering, distance);
  }
  static bool collides(const TruckTrailerHybridAstar& planner, const TruckTrailerState& state) {
    return planner.stateCollides(state);
  }
  static bool aabb(const TruckTrailerHybridAstar& planner,double x,double y,double yaw,
                   double front,double rear,double width) {
    return planner.occupancyAabbProvesFree(x,y,yaw,front,rear,width);
  }
  static bool prefix_ready(const TruckTrailerHybridAstar& planner) { return planner.occupancy_prefix_ready_; }
  static bool footprint(const TruckTrailerHybridAstar& planner,double x,double y,double yaw,
                        double front,double rear,double width) {
    return planner.footprintCollides(x,y,yaw,front,rear,width);
  }
  static bool accept(TruckTrailerHybridAstar& planner,const TruckTrailerState& state,
                     const std::vector<AppliedControl>& controls) { return planner.acceptCandidate(state,controls); }
  static void goal(TruckTrailerHybridAstar& planner,const TruckTrailerState& state) {
    planner.goal_=state;planner.computeObstacleHeuristic();
  }
  static std::array<double,7> key(const TruckTrailerHybridAstar& planner,const TruckTrailerState& state,
                                 double steering,double since) {
    const auto k=planner.stateKey(state,steering,since);
    return {{double(k.x),double(k.y),double(k.yaw),double(k.trailer_yaw),double(k.steering),
             double(k.direction),k.remaining_switch_distance}};
  }
  static double cost(const TruckTrailerHybridAstar& planner) {
    TruckTrailerHybridAstar::Node parent;parent.g=2;parent.steering=.2;
    TruckTrailerState child;child.is_back=true;
    return planner.transitionCost(parent,child,.25,true,.5,.8,.4);
  }
  static double primitive(const TruckTrailerHybridAstar& planner,const TruckTrailerState& state,double steering=0) {
    return planner.primitiveLength(state,steering);
  }
  static double heuristic(const TruckTrailerHybridAstar& planner,const TruckTrailerState& state) {
    return planner.heuristic(state);
  }
  static bool analytic(const TruckTrailerHybridAstar& planner,const TruckTrailerState& state,std::uint64_t expansion) {
    return planner.parkingAnalyticOpportunity(state,expansion);
  }
  static bool straight(const TruckTrailerHybridAstar& planner,const TruckTrailerState& state,double steering,
                       std::vector<AppliedControl>& controls) {
    const auto result=planner.tryStraightShot(state,steering,planner.goal_);
    controls=planner.shot_controls_;return result.has_value();
  }
  static double parking_clearance(const TruckTrailerHybridAstar& planner,int x,int y) {
    return planner.parking_occupancy_clearance_.at(static_cast<std::size_t>(y)*planner.costmap_.info.width+x);
  }
};
}

namespace {
void require(bool condition, const char* explanation) {
  if (!condition) throw std::runtime_error(explanation);
}
v5::Request open_request() {
  v5::Request request;
  auto& grid = request.physical_grid;
  grid.width = grid.height = 240;
  grid.resolution = 0.25;
  grid.cells.assign(static_cast<std::size_t>(grid.width) * grid.height, 0);
  request.transit_grid = request.parking_grid = grid;
  request.start = {20.0, 20.0, 0.0, 0.0};
  request.goal.origin_x = 28.0;
  request.goal.origin_y = 20.0;
  request.goal.min_longitudinal = -9.0;
  request.goal.max_longitudinal = 5.0;
  request.goal.min_lateral = -2.0;
  request.goal.max_lateral = 2.0;
  return request;
}

void test_lane_is_forward_and_fresh() {
  auto request = open_request();
  v5::Approach setup;
  setup.state = {28.0, 20.0, 0.0, 0.0};
  setup.backoff = 0.0;
  const auto result = v5::search_lane(request, request.start, 0.0, 1, 0.5,
                                     {setup}, v5::Clock::now() + std::chrono::seconds(2));
  require(result.success, "open forward lane must reach the actual approach region");
  require(!result.trajectory.controls.empty(), "lane search must produce physical motion");
  require(result.trajectory.states.back().x1 >= 25.0 - 1.0e-9,
          "lane terminal must satisfy the approach window");
  for (const auto& control : result.trajectory.controls)
    require(control.signed_distance > 0.0 && control.direction == 1,
            "lane must never reverse or steer in place");
  request.transit_grid.cells.assign(request.transit_grid.cells.size(), 100);
  const auto blocked = v5::search_lane(request, request.start, 0.0, 1, 0.5,
                                      {setup}, v5::Clock::now() + std::chrono::seconds(1));
  require(!blocked.success, "changed occupancy must invalidate a subsequent fresh request");
}

void test_direct_only_setup_not_a_lane_goal() {
  auto request = open_request();
  v5::Approach setup;
  setup.state = request.start;
  setup.lane_setup = false;
  const auto result = v5::search_lane(request, request.start, 0.0, 1, 0.5,
                                     {setup}, v5::Clock::now() + std::chrono::seconds(1));
  require(!result.success && result.reason == "no_lane_approaches",
          "bent direct-only exits must not become lane handoffs");
}

void test_parking_uses_directed_region_and_shared_replay() {
  auto request = open_request();
  // Correct the fixture's nominal trailer-axle metadata while preserving the
  // exact same world acceptance rectangle [19,33] x [18,22].
  request.goal.origin_x-=request.geometry.trailer_wheelbase-request.geometry.hitch_offset;
  request.goal.min_longitudinal+=request.geometry.trailer_wheelbase-request.geometry.hitch_offset;
  request.goal.max_longitudinal+=request.geometry.trailer_wheelbase-request.geometry.hitch_offset;
  request.start.x1 = 30.0;
  request.initial_steering=v5::radians(20);
  const auto result = v5::search_parking(request, request.start, request.initial_steering, 1, 0.5,
                                        v5::Clock::now() + std::chrono::seconds(2));
  require(result.success, "open straight reverse parking must solve");
  auto trajectory = result.trajectory;
  const auto checked = v5::replay(trajectory, request.geometry, request.physical_grid,
                                 request.limits, &request.goal);
  require(checked.valid && checked.direction == -1,
          "parking output must independently replay to the requested arrival gear");
  require(v5::goal_contains(checked.terminal, checked.steering, checked.direction,
                            request.geometry, request.goal), "terminal region must accept the complete rig");
  require(result.metrics.counters.at("source_parking_profile")==1,
          "ordinary parking must select its own source profile");
  require(result.trajectory.controls.front().signed_distance==0 &&
          result.trajectory.controls.front().direction==-1 &&
          std::abs(result.trajectory.controls.front().stationary_seconds-1)<1e-12,
          "parking analytic dry-steer must retain its actual stopped reverse gear and duration");
}

void test_source_parking_cost_keys_primitives_and_shots() {
  auto request=open_request();
  const auto& g=request.geometry;
  native::TruckTrailerGeometry geometry;
  geometry.tractor={g.truck_wheelbase,g.truck_width,g.truck_front_overhang,g.truck_rear_overhang};
  geometry.trailer={g.trailer_wheelbase,g.trailer_width,g.trailer_front_overhang,g.trailer_rear_overhang};
  geometry.tractor_base2hinge=g.hitch_offset;geometry.collision_margin=g.collision_margin;
  native::HybridAstarParam p;
  p.v5_parking_profile=true;p.xy_resolution=.75;p.theta_size=p.trailer_theta_size=24;
  p.steering_bin_width_rad=v5::radians(10);p.propagation_resolution_m=.1;
  p.max_steering_angle_rad=v5::radians(30);p.max_articulation_angle=v5::radians(68.75);
  p.reverse_weight=.15;p.direction_change_weight=4;p.steering_change_weight=.2;p.trailer_yaw_weight=.05;
  p.distance_heuristic_weight=2;p.use_articulated_heuristic_guidance=false;
  p.reeds_shepp_shot_interval=25;p.reeds_shepp_shot_distance=35;p.rs_prefilter_enabled=false;
  p.start_direction=1;p.initial_distance_since_switch_m=p.minimum_direction_switch_distance_m=.5;
  p.parking_straight_side_margin_m=.3;p.angle_goal_range=p.trailer_angle_goal_range=v5::radians(5);
  p.parking_shot_targets={{25,25,0,-1}};
  native::TruckTrailerHybridAstar planner(p,geometry,std::make_shared<v5_native_rclcpp::Clock>());
  v5_native_nav_msgs::msg::OccupancyGrid grid;
  grid.info.width=request.physical_grid.width;grid.info.height=request.physical_grid.height;
  grid.info.resolution=request.physical_grid.resolution;grid.info.origin.orientation.w=1;
  grid.data=request.physical_grid.cells;planner.setMap(grid);
  using Access=native::HybridAstarTestAccess;
  require(std::abs(Access::cost(planner)-6.605)<1e-12,
          "parking source cost uses 1.15 reverse length, applied steering delta and integrated articulation");
  const native::TruckTrailerState half{-0.25,.25,v5::radians(7.5),v5::radians(-7.5),true};
  require(Access::key(planner,half,v5::radians(5),.25)==std::array<double,7>{{0,0,0,0,0,-1,0}},
          "parking keys use effective .5m width, ties-to-even yaw/steering and source switch quantum");
  require(Access::key(planner,half,0,.5)==Access::key(planner,half,0,3),
          "parking mature switch histories share one source key");
  Access::goal(planner,{55,25,0,0,false});
  require(Access::primitive(planner,{25,25,0,0,false},v5::radians(20))==2,
          "source parking does not shorten a primitive for steering magnitude alone");
  require(Access::primitive(planner,{25,25,v5::radians(40),0,false})==1,
          "source constrained far primitive drops exactly one tier");
  require(Access::primitive(planner,{35,25,0,0,false})==1,
          "source far primitive threshold uses strict greater-than at20m");
  require(std::abs(Access::heuristic(planner,{25,25,0,.8,false})-60)<1e-9,
          "source parking heuristic has no articulated/yaw additions");
  require(Access::analytic(planner,{25,25,0,0,false},1) &&
          !Access::analytic(planner,{25,25,0,0,false},24) &&
          Access::analytic(planner,{25,25,0,0,false},25) &&
          !Access::analytic(planner,{19.9,25,0,0,false},25) &&
          !Access::analytic(planner,{25,25,0,v5::radians(64.75),false},25),
          "parking RS opportunities retain root/25 cadence,35m range and5degree reserve");
  grid.data[110*240+82]=100;planner.setMap(grid);
  require(std::abs(Access::parking_clearance(planner,85,114)-1.25)<1e-12,
          "parking primitive clearance uses padded Euclidean EDT, including diagonal distance");
  require(Access::primitive(planner,{25,25,0,0,false})==1,
          "full inflated body samples detect a nearby obstacle away from body corners");
  grid.data=request.physical_grid.cells;planner.setMap(grid);
  Access::goal(planner,{25,25,0,0,true});
  planner.setGoalPredicate([](const native::TruckTrailerState& value,double steering) {
    return std::abs(value.x-25)<1e-8&&std::abs(value.y-25)<1e-8&&value.is_back&&std::abs(steering)<1e-12;
  });
  std::vector<native::AppliedControl> controls;
  const native::TruckTrailerState start{30,25,0,0,false};
  require(Access::straight(planner,start,v5::radians(20),controls) && !controls.empty() &&
          controls.front().signed_distance==0 && controls.front().direction==-1 &&
          std::abs(controls.front().stationary_seconds-1)<1e-12,
          "source straight proposal dry-steers in the explicit arrival gear");
  // Full-prefix acceptance still enforces the real incoming steering/history.
  p.start_steering_rad=v5::radians(20);
  native::TruckTrailerHybridAstar accepting(p,geometry,std::make_shared<v5_native_rclcpp::Clock>());
  accepting.setMap(grid);accepting.setGoalPredicate([](const native::TruckTrailerState& value,double) {
    return value.is_back&&std::abs(value.x-25)<1e-8;
  });
  require(Access::accept(accepting,start,controls),"valid dry-steer reverse suffix must pass complete-prefix replay");
  p.initial_distance_since_switch_m=.1;
  native::TruckTrailerHybridAstar immature(p,geometry,std::make_shared<v5_native_rclcpp::Clock>());
  immature.setMap(grid);immature.setGoalPredicate([](const native::TruckTrailerState&,double) { return true; });
  require(!Access::accept(immature,start,controls),"dry steering cannot reset immature incoming switch history");
}

void test_native_propagation_and_collision_share_contract() {
  auto request = open_request();
  native::TruckTrailerGeometry geometry;
  const auto& g = request.geometry;
  geometry.tractor = {g.truck_wheelbase, g.truck_width, g.truck_front_overhang, g.truck_rear_overhang};
  geometry.trailer = {g.trailer_wheelbase, g.trailer_width, g.trailer_front_overhang, g.trailer_rear_overhang};
  geometry.tractor_base2hinge = g.hitch_offset;
  geometry.collision_margin = g.collision_margin;
  native::HybridAstarParam parameters;
  parameters.body_sample_resolution = request.limits.body_sample_resolution;
  parameters.max_articulation_angle = request.limits.articulation;
  parameters.propagation_resolution_m = request.limits.replay_resolution;
  native::TruckTrailerHybridAstar planner(parameters, geometry, std::make_shared<v5_native_rclcpp::Clock>());
  v5_native_nav_msgs::msg::OccupancyGrid grid;
  grid.info.width = request.physical_grid.width;
  grid.info.height = request.physical_grid.height;
  grid.info.resolution = request.physical_grid.resolution;
  grid.info.origin.orientation.w = 1.0;
  request.physical_grid.cells[100 * 240 + 100] = -1;
  grid.data = request.physical_grid.cells;
  planner.setMap(grid);
  for (int i = 0; i < 100; ++i) {
    const v5::State state{15.0 + i * 0.15, 25.0, 0.003 * i, -0.002 * i};
    const native::TruckTrailerState native_state{state.x1, state.y1, state.psi1, state.psi2, false};
    for (const double distance : {-0.1, 0.1}) {
      const double steering = v5::radians(-25.0 + i * 0.5);
      const auto expected = v5::propagate(state, steering, distance, g);
      const auto actual = native::HybridAstarTestAccess::advance(planner, native_state, steering, distance);
      require(std::abs(actual.x - expected.x1) < 1.0e-13 &&
              std::abs(actual.y - expected.y1) < 1.0e-13 &&
              std::abs(actual.yaw - expected.psi1) < 1.0e-13 &&
              std::abs(actual.trailer_yaw - expected.psi2) < 1.0e-13,
              "native expansion must use the authoritative midpoint propagation");
    }
    const bool collision = native::HybridAstarTestAccess::collides(planner, native_state);
    const bool valid = v5::state_valid(state, g, request.physical_grid, request.limits);
    require(collision != valid, "native sampled footprint and standalone kernel must agree");
  }
}

void test_point_route_matches_python_reference(bool west=false) {
  auto request=open_request();
  auto& grid=request.transit_grid;
  grid.width=grid.height=160;grid.resolution=0.25;
  grid.origin_x=-5.0;grid.origin_y=3.0;grid.origin_yaw=0.2;
  grid.cells.assign(160*160,0);
  if(west) {
    request.lane_policy.enabled=true;request.lane_policy.min_x=3;request.lane_policy.max_x=20;
    request.lane_policy.min_y=3;request.lane_policy.max_y=40;request.lane_policy.junction_y_ranges={{20,23}};
  }
  for(int j=40;j<90;++j) grid.cells[static_cast<std::size_t>(j)*160+70]=100;
  for(int j=115;j<120;++j) for(int i=110;i<116;++i) grid.cells[static_cast<std::size_t>(j)*160+i]=-1;
  const double c=std::cos(0.2),s=std::sin(0.2);
  const auto state=[&](double x,double y,double yaw,double gamma) {
    return v5::State{-5.0+c*x-s*y,3.0+s*x+c*y,yaw+0.2+gamma,yaw+0.2};
  };
  v5::Approach a,b;a.state=state(30,25,0.3,0.1);b.state=state(26,10,0,-0.05);
  a.backoff=b.backoff=8.0;
  const std::vector<v5::Approach> setups{a,b};
  const v5::detail::PointRouteField field(request,setups,v5::Clock::now()+std::chrono::seconds(5));
  const auto fixture=std::filesystem::path(__FILE__).parent_path()/"data"/
      (west?"point_route_python_west_reference.txt":"point_route_python_reference.txt");
  std::ifstream reference(fixture);
  require(bool(reference),"Python point-route reference must be available with source tests");
  std::string schema;reference>>schema;
  require(schema=="V5_POINT_ROUTE_PYTHON_REFERENCE1","point-route reference schema");
  std::size_t width=0,height=0,bins=0,free_count=0,finite_count=0,source_count=0;
  std::uint64_t expected_free_hash=0,expected_source_hash=0;
  reference>>width>>height>>bins>>free_count>>finite_count>>source_count>>expected_free_hash>>expected_source_hash;
  require(width==static_cast<std::size_t>(field.width())&&height==static_cast<std::size_t>(field.height())&&bins==32,
          "point-route lattice shape matches Python");
  std::uint64_t free_hash=1469598103934665603ULL,source_hash=free_hash;
  std::size_t actual_free=0,actual_finite=0;
  for(const auto value:field.free_cells()) { actual_free+=value!=0;free_hash=(free_hash^value)*1099511628211ULL; }
  std::vector<std::size_t> source_keys;
  for(const auto& value:field.window_sources()) source_keys.push_back(value.first);
  std::sort(source_keys.begin(),source_keys.end());
  for(auto key:source_keys) for(int i=0;i<8;++i) source_hash=(source_hash^((key>>(8*i))&255))*1099511628211ULL;
  require(actual_free==free_count&&free_hash==expected_free_hash,"coarse occupied raster and Euclidean inflation match Python");
  if(source_keys.size()!=source_count||source_hash!=expected_source_hash)
    std::cerr<<"Window sources expected "<<source_count<<" / "<<expected_source_hash
             <<", actual "<<source_keys.size()<<" / "<<source_hash<<'\n';
  require(source_keys.size()==source_count&&source_hash==expected_source_hash,
          "clipped accepted-window articulated witness sources match Python");
  double actual_sum=0,actual_square=0;
  for(double value:field.values()) if(std::isfinite(value)) { ++actual_finite;actual_sum+=value;actual_square+=value*value; }
  double expected_sum=0,expected_square=0;reference>>expected_sum>>expected_square;
  require(actual_finite==finite_count,"finite heading-lattice reachability matches Python");
  require(std::abs(actual_sum-expected_sum)<=1e-10*std::max(1.0,std::abs(expected_sum))&&
          std::abs(actual_square-expected_square)<=1e-10*std::max(1.0,std::abs(expected_square)),
          "complete point-field costs match Python Dijkstra");
  std::size_t queries=0;reference>>queries;
  for(std::size_t i=0;i<queries;++i) {
    double x=0,y=0,yaw=0;std::string text;reference>>x>>y>>yaw>>text;
    require(bool(reference),"complete point-field query reference");
    const double expected=std::stod(text),actual=field.query(x,y,yaw);
    if(std::isfinite(expected)) require(std::isfinite(actual)&&std::abs(actual-expected)<=2e-9,
                                       "periodic interpolation and finite-neighbour fallback match Python");
    else require(!std::isfinite(actual),"unreachable/outside point queries match Python");
  }
  bool expired=false;
  try { v5::detail::PointRouteField late(request,setups,v5::Clock::now()-std::chrono::seconds(1)); }
  catch(const std::runtime_error& error) { expired=std::string(error.what())=="lane_route_deadline"; }
  require(expired,"point-guide construction must honor the absolute planning deadline");
}

void test_variable_approach_anchor_and_exclusions() {
  auto request=open_request();v5::Approach setup;
  setup.state={26,20,0,0};setup.source_anchor_explicit=true;setup.source_anchor=request.start;
  setup.backoff=0;setup.longitudinal_tolerance=2;setup.lateral_tolerance=1;
  setup.yaw_tolerance=v5::radians(20);setup.max_articulation=v5::radians(45);
  const v5::State bent{20,20,v5::radians(25),0};
  require(v5::detail::approaches_contain(bent,request.geometry,{setup}),
          "portal acceptance uses variable articulation and source anchor rather than representative");
  const auto axle=v5::trailer_axle(bent,request.geometry);
  setup.excluded_buckets.push_back({v5::detail::approach_bucket(axle.first/setup.bucket_m),
    v5::detail::approach_bucket(axle.second/setup.bucket_m),
    v5::detail::approach_bucket(v5::wrap_to_pi(bent.psi2)/setup.bucket_rad),
    v5::detail::approach_bucket(v5::wrap_to_pi(bent.psi1-bent.psi2)/setup.bucket_rad)});
  require(!v5::detail::approaches_contain(bent,request.geometry,{setup}),"excluded actual handoff bucket is rejected");
  require(v5::detail::approaches_contain(bent,request.geometry,{setup},false),
          "goal witness sources do not turn handoff exclusions into occupancy");
}

void test_optional_matched_approach_articulation() {
  const auto request=open_request();const auto& geometry=request.geometry;
  v5::Approach setup;setup.state={30,25,v5::radians(4.623129),0};
  const auto anchor=setup.state;const auto axle=v5::trailer_axle(anchor,geometry);
  const double trailer_yaw=v5::radians(-9.863905),gamma=v5::radians(19.919679);
  const double truck_yaw=v5::wrap_to_pi(trailer_yaw+gamma);
  const v5::State near_bound{
    axle.first+1.087665-geometry.hitch_offset*std::cos(truck_yaw)+geometry.trailer_wheelbase*std::cos(trailer_yaw),
    axle.second+1.146319-geometry.hitch_offset*std::sin(truck_yaw)+geometry.trailer_wheelbase*std::sin(trailer_yaw),
    truck_yaw,trailer_yaw};
  require(v5::state_valid(near_bound,geometry,request.physical_grid,request.limits),
          "near-bound handoff fixture must satisfy the actual hard physical limits");
  require(setup.articulation_tolerance<0 && v5::detail::approaches_contain(near_bound,geometry,{setup}),
          "default source region still admits a handoff near yaw/lateral/absolute-articulation bounds");
  setup.articulation_tolerance=setup.yaw_tolerance;
  require(!v5::detail::approaches_contain(near_bound,geometry,{setup}),
          "explicit relative-articulation matching rejects the15degree anchor mismatch");
  require(v5::state_valid(anchor,geometry,request.physical_grid,request.limits) &&
          v5::detail::approaches_contain(anchor,geometry,{setup}),
          "the same physically valid goal-out anchor remains an admissible matched handoff");
  setup.source_anchor_explicit=true;setup.source_anchor=anchor;setup.state.psi1=v5::radians(19);
  require(!v5::detail::approaches_contain(near_bound,geometry,{setup}) &&
          v5::detail::approaches_contain(anchor,geometry,{setup}),
          "relative articulation uses the explicit acceptance anchor rather than the representative pose");
}

void test_native_stationary_reverse_direction() {
  auto request=open_request();const auto& g=request.geometry;
  native::TruckTrailerGeometry geometry;
  geometry.tractor={g.truck_wheelbase,g.truck_width,g.truck_front_overhang,g.truck_rear_overhang};
  geometry.trailer={g.trailer_wheelbase,g.trailer_width,g.trailer_front_overhang,g.trailer_rear_overhang};
  geometry.tractor_base2hinge=g.hitch_offset;geometry.collision_margin=g.collision_margin;
  native::HybridAstarParam params;params.start_direction=-1;params.start_steering_rad=0;
  params.minimum_direction_switch_distance_m=.5;params.initial_distance_since_switch_m=.5;
  params.propagation_resolution_m=.1;
  v5_native_nav_msgs::msg::OccupancyGrid grid;grid.info.width=240;grid.info.height=240;grid.info.resolution=.25;
  grid.info.origin.orientation.w=1;grid.data=request.physical_grid.cells;
  native::TruckTrailerHybridAstar planner(params,geometry,std::make_shared<v5_native_rclcpp::Clock>());
  planner.setMap(grid);planner.setGoalPredicate([](const native::TruckTrailerState&,double) { return true; });
  const native::TruckTrailerState start{20,20,0,0,true};
  const std::vector<native::AppliedControl> controls{{0,.2,.2/params.stationary_steering_rate,-1},{-.1,.2,0,-1}};
  require(native::HybridAstarTestAccess::accept(planner,start,controls),"explicit stationary reverse steering passes physical rate audit");
  require(planner.getStates()[1].is_back&&planner.getControls()[0].direction==-1,
          "stopped callback interval preserves actual reverse gear");
  params.start_direction=1;params.initial_distance_since_switch_m=.1;
  native::TruckTrailerHybridAstar immature(params,geometry,std::make_shared<v5_native_rclcpp::Clock>());
  immature.setMap(grid);immature.setGoalPredicate([](const native::TruckTrailerState&,double) { return true; });
  require(!native::HybridAstarTestAccess::accept(immature,{20,20,0,0,false},controls),
          "stationary control cannot erase an immature direction-switch history");
}

void test_recovery_tiers_and_history() {
  auto request=open_request();request.config.start_recovery="aisles_then_empty_spaces";
  request.config.recovery_seconds=2;request.config.recovery_expansions=400;
  v5::Approach setup;setup.state={36,20,0,0};setup.backoff=0;
  const auto first=v5::search_recovery(request,request.start,0,-1,.1,{setup},
                                      v5::Clock::now()+std::chrono::seconds(4));
  require(first.success&&!first.trajectory.controls.empty(),"uniform-cost recovery must actually move");
  auto trace=first.trajectory;
  const auto audit=v5::replay(trace,request.geometry,request.physical_grid,request.limits);
  require(audit.valid&&(audit.direction>0||audit.distance_since_switch>=.5-1e-12),
          "reverse recovery handoff must retain enough switch distance for the lane");
  // A block touching only the original trailer's rear edge makes the aisle
  // root invalid. A short forward move in the physical empty-space tier can
  // leave it behind and reach a forward-startable transit state.
  const int gx=static_cast<int>(11.6/.25),gy=static_cast<int>(20.0/.25);
  request.transit_grid.cells[static_cast<std::size_t>(gy)*240+gx]=100;
  const auto second=v5::search_recovery(request,request.start,0,1,.5,{setup},
                                       v5::Clock::now()+std::chrono::seconds(4));
  require(second.success&&second.reason=="success:recovery_empty_spaces",
          "empty spaces are a second tier after aisle recovery fails");
}

void test_parallel_expanded_latch_complete_replay() {
  auto request=open_request();request.config.bay_kind="parallel";
  // Start before the parking pose in forward gear, with reverse arrival
  // required. A straight shot towards the bay reaches it in the wrong gear;
  // the expanded-state latch must drive past it before replaying its tail.
  request.start={24,20,0,0};request.goal.origin_x=28-(8.0-.127);request.goal.origin_y=20;
  request.goal.min_longitudinal=-1.11;request.goal.max_longitudinal=12.773;
  request.goal.min_lateral=-1.87;request.goal.max_lateral=1.87;
  v5::Approach setup;setup.goal_state={28,20,0,0};setup.state={36,20,0,0};
  setup.length=8;setup.arrival_direction=-1;setup.backoff=0;
  for(int i=0;i<3;++i) setup.exit_controls.push_back({8.0/3,0,0,1,"exit_seed"});
  const auto result=v5::search_parallel(request,request.start,0,1,.5,{setup},
                                       v5::Clock::now()+std::chrono::seconds(4));
  require(result.success,"coupled side-on parking with goal-out latch must solve");
  if(result.metrics.evaluations==0||result.trajectory.controls.empty()||
     result.trajectory.controls.front().signed_distance<=0)
    std::cerr<<"Parallel latch evidence: reason="<<result.reason<<", evaluations="<<result.metrics.evaluations
             <<", expansions="<<result.metrics.expansions<<", first_distance="
             <<(result.trajectory.controls.empty()?0:result.trajectory.controls.front().signed_distance)<<'\n';
  require(result.metrics.evaluations>0&&!result.trajectory.controls.empty()&&
          result.trajectory.controls.front().signed_distance>0,
          "expanded-state latch connector must build a forward join before its reverse tail");
  auto trace=result.trajectory;
  const auto audit=v5::replay(trace,request.geometry,request.physical_grid,request.limits,&request.goal);
  require(audit.valid&&audit.direction==-1,"coupled controls require complete independent physical parking replay");
  for(const auto& control:trace.controls) require(control.stage=="parallel","coupled stages retain their explicit map contract label");
}

void test_parallel_opportunities_follow_source_contract() {
  using Ledger=v5::detail::ParallelOpportunityLedger;
  Ledger ledger(10.0);const Ledger::Region here{{1,2,3}},nearby{{2,2,3}},later{{3,2,3}};
  ledger.begin_latch(here);
  ledger.complete(.01,false,9001);
  require(ledger.residual_rows()==9001&&ledger.allowance(5,5)>0,
          "more than 8000 diagnostic rows cannot consume a parallel mission-global solver credit");
  require(ledger.variant_available("r_s_3",here)&&ledger.variant_available("fr_3x3",here),
          "a failed latch opportunity cannot suppress R and FR at the same pose bucket");
  require(ledger.begin_variant("r_s_3",here,{0}),"first reverse entry opportunity");
  require(!ledger.variant_available("r_s_3",here)&&ledger.variant_available("fr_3x3",here),
          "entry-region suppression is per variant, not global");
  require(ledger.begin_variant("r_s_3",nearby,{0}),"second reverse attempt for an exit");
  require(!ledger.exit_available("r_s_3",0)&&ledger.exit_available("fr_3x3",0),
          "two-attempt exit quota is per variant");
  require(!ledger.begin_variant("r_s_3",later,{0}),"exhausted exit cannot consume another attempt");
  require(ledger.begin_variant("r_s_3",later,{1}),"different reverse exit remains available after prior work");
  require(ledger.begin_variant("r_s_3",{{4,2,3}},{2}),"fourth reverse variant opportunity");
  require(!ledger.begin_variant("r_s_3",{{5,2,3}},{3}),"source per-variant cap is four attempts");
  require(ledger.begin_variant("fr_3x3",here,{0}),"forward/reverse opportunity is independent of reverse quota");
  ledger.complete(6.0,true,20000);
  require(ledger.allowance(5,5,true)==0&&ledger.allowance(5,5,false)>0,
          "multi-leg work cannot consume the reserved single-leg share of solver time");
}

void test_all_source_variant_windows() {
  const auto& gates=v5::detail::parallel_variant_gates();v5::Geometry geometry;double score=0;
  v5::Approach exit;exit.state={20,20,0,0};exit.exit_controls={{2,0,0,1,"exit_seed"}};
  require(v5::detail::parallel_gate_match(gates[0],{20.5,20.1,.02,.02},exit,geometry,score),
          "single-arc window uses its own one-section exit");
  exit.exit_controls.resize(3);
  require(!v5::detail::parallel_gate_match(gates[0],{20,20,0,0},exit,geometry,score),
          "single-arc gate cannot consume a three-section exit");
  require(v5::detail::parallel_gate_match(gates[1],{25,22,0,0},exit,geometry,score),"reverse S window uses metre bounds");
  require(v5::detail::parallel_gate_match(gates[2],{12,20,0,0},exit,geometry,score),"FR window accepts compatible state behind cusp");
  const v5::State rfr{20,20,v5::radians(60),v5::radians(60)};
  require(v5::detail::parallel_gate_match(gates[3],rfr,exit,geometry,score)&&
          !v5::detail::parallel_gate_match(gates[2],rfr,exit,geometry,score),
          "RFR opportunities remain available when forward-only prefix window cannot apply");
  const v5::State frfr{28,20,v5::radians(90),v5::radians(90)};
  require(v5::detail::parallel_gate_match(gates[4],frfr,exit,geometry,score)&&
          !v5::detail::parallel_gate_match(gates[3],frfr,exit,geometry,score),
          "FRFR window represents the wider three-leg prefix orientation");
}

void test_rs_candidates_and_prefixes_match_python() {
  namespace rs=autoware::freespace_planning_algorithms;
  const auto fixture=std::filesystem::path(__FILE__).parent_path()/"data"/"parallel_rs_python_reference.txt";
  std::ifstream input(fixture);std::string schema;input>>schema;
  require(schema=="V4_PARALLEL_RS_REFERENCE1","source RS prefix fixture schema");
  double radius=0;std::size_t cases=0;input>>radius>>cases;rs::ReedsSheppStateSpace space(radius);
  for(std::size_t c=0;c<cases;++c) {
    rs::ReedsSheppStateSpace::StateXYT from{},to{};std::size_t count=0;
    input>>from.x>>from.y>>from.yaw>>to.x>>to.y>>to.yaw>>count;
    const double before=space.distance(from,to);const auto candidates=space.candidatePaths(from,to);
    require(candidates.size()==count,"all distinct native RS candidate families match Python source");
    require(std::abs(space.distance(from,to)-before)<1e-12,"enumerating candidates preserves ordinary shortest-distance behavior");
    struct ExpectedPath { double total;std::array<int,5> types;std::array<double,5> lengths; };
    std::vector<ExpectedPath> expected(count);
    for(auto& path:expected) {
      input>>path.total;for(auto& type:path.types)input>>type;for(auto& length:path.lengths)input>>length;
    }
    std::vector<bool> matched(count,false);
    for(std::size_t p=0;p<count;++p) {
      // The source sorts by raw floating-point total. Distinct RS words can
      // have mathematically equal totals differing by a single libm ULP, so
      // their relative order is not a platform-independent geometric contract.
      // Keep every original tolerance and rank-length check, and require a
      // bijection of complete signed sections inside that equal-length group.
      require(std::abs(candidates[p].length()-expected[p].total)<1e-9,
              "RS candidates retain source shortest-first order");
      bool found=false;
      for(std::size_t q=0;q<count&&!found;++q) {
        if(matched[q]||std::abs(expected[q].total-expected[p].total)>=1e-9)continue;
        bool same=true;
        for(int k=0;k<5;++k)
          same= same && static_cast<int>(candidates[p].type_[k])==expected[q].types[k] &&
              std::abs(candidates[p].length_[k]-expected[q].lengths[k])<1e-9;
        if(same){matched[q]=true;found=true;}
      }
      if(!found)std::cerr<<"RS unmatched signed source candidate case="<<c<<", rank="<<p<<'\n';
      require(found,"signed candidate sections match source geometry bijectively within length ties");
    }
    std::size_t options=0;input>>options;v5::Geometry geometry;
    const auto actual=v5::detail::rs_prefix_options({from.x,from.y,from.yaw,from.yaw},
        {to.x,to.y,to.yaw,to.yaw},geometry,{"fr_3x3","rfr_2x2x3","frfr_2x2x2x3"});
    require(actual.size()==options,"source RS prefix gear-pattern selection");
    for(std::size_t p=0;p<options;++p) {
      std::string variant;double length=0;std::size_t sections=0;input>>variant>>length>>sections;
      require(actual[p].variant==variant&&std::abs(actual[p].length-length)<1e-8&&actual[p].lengths.size()==sections,
              "RS prefix variant and section allocation match source");
      for(std::size_t k=0;k<sections;++k) { double value=0;input>>value;
        require(std::abs(actual[p].lengths[k]-value)<1e-8,"source shortest-section merge/longest split lengths"); }
      for(std::size_t k=0;k<sections;++k) { double value=0;input>>value;
        require(std::abs(actual[p].steering[k]-value)<1e-9,"source weighted prefix steering fit"); }
    }
    require(bool(input),"complete source RS prefix reference");
  }
}
}

namespace {
void test_immutable_occupancy_aabb_proof_matches_filled_samples() {
  using Access=native::HybridAstarTestAccess;
  native::TruckTrailerGeometry geometry;
  geometry.tractor={2.95,2.49,1.35,.81};geometry.trailer={13.868,2.591,.914,1.372};
  geometry.tractor_base2hinge=.127;geometry.collision_margin=.2;
  native::HybridAstarParam accelerated_parameters;
  accelerated_parameters.body_sample_resolution=.15;
  accelerated_parameters.obstacle_threshold=50;
  accelerated_parameters.collision_cascade=true;
  auto exact_parameters=accelerated_parameters;exact_parameters.collision_cascade=false;
  native::TruckTrailerHybridAstar accelerated(accelerated_parameters,geometry,std::make_shared<v5_native_rclcpp::Clock>());
  native::TruckTrailerHybridAstar exact(exact_parameters,geometry,std::make_shared<v5_native_rclcpp::Clock>());
  v5_native_nav_msgs::msg::OccupancyGrid grid;
  grid.info.width=240;grid.info.height=200;grid.info.resolution=.25;
  grid.info.origin.position.x=-12.5;grid.info.origin.position.y=5.25;
  grid.data.assign(static_cast<std::size_t>(grid.info.width)*grid.info.height,0);
  const auto world=[&](double x,double y,double angle) {
    return std::pair<double,double>{grid.info.origin.position.x+std::cos(angle)*x-std::sin(angle)*y,
      grid.info.origin.position.y+std::sin(angle)*x+std::cos(angle)*y};
  };
  grid.info.origin.orientation=v5_native_autoware_utils::create_quaternion_from_yaw(.63);
  accelerated.setMap(grid);exact.setMap(grid);
  require(Access::prefix_ready(accelerated),"complete immutable map must enable AABB proofs");
  const auto middle=world(30,25,.63);
  for(int i=0;i<64;++i) {
    const double yaw=-v5::pi+i*(2*v5::pi/64);
    const native::TruckTrailerState state{middle.first,middle.second,yaw,yaw+.3,false};
    require(!Access::collides(accelerated,state)&&!Access::collides(exact,state),"free rotated-map reference classification");
  }
  require(accelerated.getMetrics().collision_aabb_hits>=128 && accelerated.getMetrics().exact_footprint_checks==0,
          "empty covered cell rectangles must skip filled loops for both bodies");
  std::mt19937 random(20261124);
  std::uniform_real_distribution<double> x(-2,62),y(-2,52),yaw(-v5::pi,v5::pi),articulation(-1.2,1.2);
  std::uniform_int_distribution<int> cell_x(1,238),cell_y(1,198);
  for(double rotation:{0.0,.63,-1.17}) {
    grid.info.origin.orientation=v5_native_autoware_utils::create_quaternion_from_yaw(rotation);
    grid.data.assign(grid.data.size(),0);
    for(int i=0;i<110;++i) grid.data[static_cast<std::size_t>(cell_y(random))*240+cell_x(random)]=
      static_cast<signed char>(i%4==0?-1:i%4==1?49:i%4==2?50:100);
    // One-cell obstacles and narrow slits must never become a false-free proof.
    for(int row=55;row<115;++row) { grid.data[static_cast<std::size_t>(row)*240+110]=100;
                                   grid.data[static_cast<std::size_t>(row)*240+126]=-1; }
    accelerated.setMap(grid);exact.setMap(grid);
    for(int i=0;i<1000;++i) {
      const auto point=world(x(random),y(random),rotation);
      const double truck_yaw=yaw(random),trailer_yaw=truck_yaw+articulation(random);
      const native::TruckTrailerState state{point.first,point.second,truck_yaw,trailer_yaw,i%2!=0};
      require(Access::collides(accelerated,state)==Access::collides(exact,state),
              "AABB/circle cascade must exactly match filled samples on rotated, unknown and boundary cells");
    }
  }
  // Rebuild checks use a single exact cell-boundary corner. Occupancy outside
  // the precise footprint is uncertain, never an authoritative hard rejection.
  grid.info.origin.position.x=grid.info.origin.position.y=0;
  grid.info.origin.orientation=v5_native_autoware_utils::create_quaternion_from_yaw(0);
  grid.data.assign(grid.data.size(),0);
  accelerated.setMap(grid);exact.setMap(grid);
  grid.info.origin.position.x=grid.info.origin.position.y=0;
  grid.info.origin.orientation=v5_native_autoware_utils::create_quaternion_from_yaw(0);
  grid.data.assign(grid.data.size(),0);accelerated.setMap(grid);exact.setMap(grid);
  require(Access::aabb(accelerated,10,10,0,1,1,2),"free corner-aligned rectangle must prove free");
  const auto corner=static_cast<std::size_t>(36)*240+44;
  for(int occupancy:{-1,49,50,100}) {
    grid.data[corner]=static_cast<signed char>(occupancy);
    accelerated.setMap(grid);exact.setMap(grid);
    require(Access::footprint(accelerated,10,10,0,1,1,2)==Access::footprint(exact,10,10,0,1,1,2),
            "changed unknown/threshold corner occupancy must rebuild and preserve exact classification");
    require(Access::aabb(accelerated,10,10,0,1,1,2)==(occupancy==49),
            "prefix sums must use the configured occupancy threshold and unknown semantics");
  }
  require(!Access::aabb(accelerated,.1,10,0,1,1,2),"outside-map rectangle cannot prove free by clipping");
  require(!Access::aabb(accelerated,std::numeric_limits<double>::infinity(),10,0,1,1,2),
          "nonfinite rectangle must fall back without integer conversion");
  grid.data.assign(grid.data.size(),0);accelerated.setMap(grid);
  require(Access::aabb(accelerated,10,10,0,1,1,2),"occupied-to-free map edit must rebuild the prefix sum");
  accelerated.setPlanningDeadline(std::chrono::steady_clock::now()-std::chrono::seconds(1));
  grid.data[corner]=100;accelerated.setMap(grid);
  require(!Access::prefix_ready(accelerated)&&!Access::aabb(accelerated,10,10,0,1,1,2),
          "interrupted setMap must invalidate a previous ready free-map prefix");
  accelerated.setPlanningDeadline(std::chrono::steady_clock::time_point{});accelerated.setMap(grid);
  require(Access::prefix_ready(accelerated)&&!Access::aabb(accelerated,10,10,0,1,1,2),
          "subsequent complete setMap must see the actual current occupied cell");
}
}

int main() {
  try {
    test_lane_is_forward_and_fresh();
    test_direct_only_setup_not_a_lane_goal();
    test_parking_uses_directed_region_and_shared_replay();
    test_source_parking_cost_keys_primitives_and_shots();
    test_native_propagation_and_collision_share_contract();
    test_immutable_occupancy_aabb_proof_matches_filled_samples();
    test_point_route_matches_python_reference();
    test_point_route_matches_python_reference(true);
    test_variable_approach_anchor_and_exclusions();
    test_optional_matched_approach_articulation();
    test_native_stationary_reverse_direction();
    test_recovery_tiers_and_history();
    test_parallel_expanded_latch_complete_replay();
    test_parallel_opportunities_follow_source_contract();
    test_all_source_variant_windows();
    test_rs_candidates_and_prefixes_match_python();
    std::cout << "Standalone native search tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
