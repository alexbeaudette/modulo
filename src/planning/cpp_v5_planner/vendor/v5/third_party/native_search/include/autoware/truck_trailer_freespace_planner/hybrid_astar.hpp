// Copyright 2026 Electrans
//
// Licensed under the Apache License, Version 2.0

#ifndef AUTOWARE__TRUCK_TRAILER_FREESPACE_PLANNER__HYBRID_ASTAR_HPP_
#define AUTOWARE__TRUCK_TRAILER_FREESPACE_PLANNER__HYBRID_ASTAR_HPP_

#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <rclcpp/clock.hpp>
#include <rclcpp/time.hpp>
#include <std_msgs/msg/header.hpp>
#include <algorithm>
#include <chrono>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace autoware::truck_trailer_freespace_planner
{

#ifdef AWTT_BASELINE_ENDPOINT_REFINEMENT
inline constexpr double kBaselineArticulationBufferRad = 0.001 * 3.14159265358979323846 / 180.0;
inline constexpr double kBaselineOptimizerArticulationMarginRad = 0.1 * 3.14159265358979323846 / 180.0;
#else
inline constexpr double kBaselineArticulationBufferRad = 0.0;
inline constexpr double kBaselineOptimizerArticulationMarginRad = 0.0;
#endif

struct HybridAstarTestAccess;

struct TractorGeometry
{
  double wheel_base{0.70};
  double width{0.74};
  double front_overhang{0.30};
  double rear_overhang{0.15};
};

struct TrailerGeometry
{
  double wheel_base{2.75};
  double width{0.62};
  double front_overhang{0.39};
  double rear_overhang{0.51};
};

struct TruckTrailerGeometry
{
  TractorGeometry tractor;
  TrailerGeometry trailer;
  double tractor_base2hinge{0.20};
  double collision_margin{0.10};
};

// Optional search guidance target: a truck rear-axle pose from which a
// goal-side manoeuvre can finish, with its remaining cost to the goal.
struct GuidancePose
{
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
  double cost_to_goal_m{0.0};
};

struct ParkingShotTarget
{
  double x{0.0}, y{0.0}, yaw{0.0};
  int direction{-1};
};

struct HybridAstarParam
{
  double xy_resolution{0.20};
  int theta_size{72};
  int trailer_theta_size{72};
  double time_limit_ms{15000.0};
  double step_length{0.80};
  int turning_steps{1};
  double max_steering_angle_rad{0.523599};
  double maximum_steering_change_per_metre{0.35};
  double stationary_steering_rate{0.3490658503988659};
  double steering_bin_width_rad{0.08726646259971647};
  std::vector<double> steering_targets_rad{};
  bool adaptive_steering_selection{false};
  double adaptive_steering_grid_rad{0.08726646259971647};
  int adaptive_steering_local_steps{1};
  bool use_back{true};
  bool use_forward{true};
  bool only_behind_solutions{false};
  double max_articulation_angle{1.20};
  double body_sample_resolution{0.15};
  int obstacle_threshold{100};
  bool use_constrained_heuristic{true};
  bool use_unconstrained_heuristic{true};
  bool use_reeds_shepp_shot{true};
  bool use_straight_shot{true};
  bool use_hybrid_astar_fallback{true};
  bool require_reverse_rs_when_goal_behind{true};
  double min_reverse_ratio_for_rs_shot{0.6};
  double reeds_shepp_shot_distance{15.0};
  double reeds_shepp_shot_step{0.20};
  int reeds_shepp_shot_interval{1};
  double lateral_goal_range{0.5};
  double longitudinal_goal_range{1.0};
  double angle_goal_range{0.10472};
  double trailer_angle_goal_range{0.174533};
  double distance_heuristic_weight{2.0};
  bool use_articulated_heuristic_guidance{false};
  double trailer_position_heuristic_weight{0.0};
  double truck_yaw_heuristic_weight{0.0};
  double trailer_goal_yaw_heuristic_weight{0.0};
  double terminal_direction_heuristic_weight{0.0};
  double curve_weight{0.5};
  double reverse_weight{0.0};
  bool prefer_reverse_when_goal_behind{true};
  double forward_penalty_when_goal_behind{5.0};
  double steering_change_weight{0.5};
  // Standalone V5 lane-only integral of squared applied steering.
  double steering_magnitude_weight{0.0};
  bool v5_lane_cost{false};
  // Source V5 parking fallback semantics, independent of lane and V4 parallel.
  bool v5_parking_profile{false};
  double parking_straight_side_margin_m{0.0};
  double parking_straight_max_distance_m{40.0};
  double parking_rs_articulation_reserve_rad{0.08726646259971647};
  std::vector<ParkingShotTarget> parking_shot_targets{};
  double direction_change_weight{2.0};
  double trailer_yaw_weight{0.2};
  // Keep the existing planner's 0.15 m propagation/checking density initially.
  // If profiling shows this remains a bottleneck in C++, benchmark a larger
  // interval through configuration. Revalidate collision and articulation
  std::size_t debug_record_cap{50000};
  // outcomes before accepting it; C++ alone does not justify coarser checks.
  double propagation_resolution_m{0.15};
  std::uint64_t max_expansions{200000};
  bool adaptive_primitives{true};
  double primitive_far_length_m{2.0};
  double primitive_medium_length_m{1.0};
  double primitive_near_length_m{0.5};
  double primitive_far_distance_m{20.0};
  double primitive_near_distance_m{10.0};
  bool near_goal_steering_refinement{false};
  double near_goal_refinement_distance_m{20.0};
  int near_goal_turning_steps{6};
  double adaptive_clearance_threshold_m{3.0};
  double adaptive_articulation_threshold_rad{0.5235987755982988};
  bool direction_aware_dominance{true};
  bool rs_heuristic_cache{true};
  bool multi_radius_rs_connectors{false};
  bool rs_prefilter_enabled{true};
  double rs_prefilter_resolution_m{0.45};
  bool collision_cascade{true};
  bool final_replay_required{true};
  int goal_direction{0};
  int start_direction{0};
  // V4 opt-in; zero preserves the historical unrestricted-switch contract.
  double minimum_direction_switch_distance_m{0.0};
  double initial_distance_since_switch_m{0.0};
  bool goal_region_enabled{false};
  double parking_origin_x{0.0};
  double parking_origin_y{0.0};
  double parking_yaw{0.0};
  double parking_min_longitudinal{0.0};
  double parking_max_longitudinal{0.0};
  double parking_min_lateral{0.0};
  double parking_max_lateral{0.0};
  bool parking_nominal_orientation{true};
  double parking_max_abs_articulation{0.17453292519943295};
  double parking_max_abs_steering{0.5235987755982988};
  bool parking_require_trailer_yaw{false};
  double parking_trailer_yaw_tolerance{0.1308996938995747};
  double start_steering_rad{0.0};
  bool direct_goal_gate_enabled{false};
  double direct_goal_dijkstra_distance_m{40.0};
  // Negative selects the derived half-maximum-width screen; zero explicitly
  // requests point occupancy (mainly useful for isolated grid tests).
  double direct_goal_gate_clearance_radius_m{-1.0};
  std::uint64_t candidate_min_expansion_interval{100};
  std::uint64_t candidate_fallback_expansion_interval{1000};
  std::uint64_t candidate_max_attempts{0};
  double candidate_attempt_time_limit_ms{0.0};
  double candidate_total_time_limit_ms{0.0};
  double ordinary_search_reserve_ms{0.0};
  // Empty keeps the goal-directed heuristic. Otherwise the heuristic is the
  // body-clearance-limited grid distance to the nearest guidance pose (plus its
  // cost to goal) and a truck-heading mismatch term scaled by
  // guidance_yaw_weight_m per radian. Cells outside that field fall back to the
  // goal-directed heuristic.
  std::vector<GuidancePose> guidance_poses{};
  double guidance_yaw_weight_m{5.0};
  // Weighted-A* inflation applied to the guidance heuristic only.
  double guidance_heuristic_weight{1.0};
  // > 0 replaces the per-heading grid fields with a guidance route field: a
  // forward-driving Dijkstra over (cell, heading) on a guidance_cell_m grid
  // whose steps are straights and arcs of this radius, run backwards from the
  // guidance poses. Its cost-to-go reflects the heading a rig must arrive
  // with (e.g. drive past a bay, then reverse in), which plain grid distance
  // plus a heading-mismatch term cannot express.
  double guidance_turn_radius_m{0.0};
  double guidance_cell_m{1.0};
  bool guidance_reference_trailer{false};
  // 0 = unrestricted; +1/-1 requires the first nonzero motion of every
  // accepted path (search, shots and connectors) to use that gear.
  int first_motion_direction{0};
  // Measure the parking trailer-yaw tolerance against the nearer facing
  // (parking_yaw or parking_yaw + pi). Only meaningful with
  // parking_nominal_orientation == false; default keeps existing semantics.
  bool parking_trailer_yaw_either_polarity{false};
  // Soft traversal costs, all off by default. traversal_cost holds an extra
  // cost per metre for every costmap cell (costmap order), sampled at body
  // points of each successor; empty keeps plain path length.
  std::vector<float> traversal_cost{};
  // Extra cost per metre, clearance_gap_weight at zero gap, while the inflated
  // body footprint is within clearance_gap_m of an obstacle.
  double clearance_gap_m{0.0};
  double clearance_gap_weight{0.0};
};

struct TruckTrailerState
{
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
  double trailer_yaw{0.0};
  bool is_back{false};
};

struct AppliedControl
{
  double signed_distance{0.0};
  double steering{0.0};
  double stationary_seconds{0.0};
  int direction{0}; // 0 keeps historical inferred moving gear / incoming stopped gear.
};

enum class GridDistanceStatus : int
{
  Reachable = 0,
  UnreachableInGateGrid = 1,
  Unavailable = 2,
  OutsideGrid = 3,
  GoalBlocked = 4,
};

struct GridDistanceQuery
{
  GridDistanceStatus status{GridDistanceStatus::Unavailable};
  double distance_m{0.0};
};

struct CandidateAttempt
{
  TruckTrailerState state;
  double incoming_steering{0.0};
  int incoming_direction{0};
  std::uint64_t candidate_id{0};
  std::uint64_t processed_expansions{0};
  GridDistanceQuery gate;
  double remaining_ms{0.0};
  double distance_since_switch{0.0};
};

using CandidateCallback = std::function<int(const CandidateAttempt &, std::vector<AppliedControl> &)>;

struct PlannerMetrics
{
  // Numerical connector work is reported separately, never counted as OPEN expansions.
  std::uint64_t endpoint_fit_attempts{0};
  std::uint64_t endpoint_fit_evaluations{0};
  std::uint64_t endpoint_fit_valid_suffixes{0};
  std::uint64_t endpoint_fit_goal_candidates{0};
  std::uint64_t endpoint_fit_physical_rejections{0};
  std::uint64_t endpoint_fit_terminal_rejections{0};
  std::uint64_t endpoint_fit_deadlines{0};
  std::uint64_t queue_pops{0};
  std::uint64_t stale_pops{0};
  std::uint64_t processed_expansions{0};
  std::uint64_t generated_actions{0};
  std::uint64_t duplicate_rate_saturated_actions{0};
  std::uint64_t valid_successors{0};
  std::uint64_t admitted_nodes{0};
  std::uint64_t peak_open_size{0};
  std::uint64_t straight_attempts{0};
  std::uint64_t rs_generated{0};
  std::uint64_t rs_screened_out{0};
  std::uint64_t rs_screen_passes{0};
  std::uint64_t rs_screen_uncertain{0};
  std::uint64_t rs_full_replays{0};
  std::uint64_t rs_rejected{0};
  std::uint64_t rs_cache_queries{0};
  std::uint64_t rs_cache_hits{0};
  std::uint64_t rs_cache_misses{0};
  std::uint64_t collision_queries{0};
  std::uint64_t collision_aabb_queries{0};
  std::uint64_t collision_aabb_hits{0};
  std::uint64_t collision_aabb_uncertain{0};
  std::uint64_t collision_broad_phase_queries{0};
  std::uint64_t collision_broad_phase_hits{0};
  std::uint64_t collision_broad_phase_misses{0};
  std::uint64_t collision_broad_phase_circle_queries{0};
  std::uint64_t exact_footprint_checks{0};
  std::uint64_t exact_collisions{0};
  std::uint64_t gate_queries{0};
  std::uint64_t gate_reachable{0};
  std::uint64_t gate_unreachable{0};
  std::uint64_t gate_unavailable{0};
  std::uint64_t gate_outside{0};
  std::uint64_t gate_goal_blocked{0};
  std::uint64_t candidate_callbacks{0};
  std::uint64_t candidate_callback_rejected{0};
  std::uint64_t candidate_callback_errors{0};
  std::uint64_t candidate_suffix_invalid{0};
  std::uint64_t candidate_suffix_accepted{0};
  std::uint64_t hard_rejected_actions{0};
  std::uint64_t budget_interrupted_actions{0};
  std::uint64_t dominated_successors{0};
  std::uint64_t final_open_entries{0};
  std::uint64_t replay_physical_rejections{0};
  std::uint64_t replay_terminal_rejections{0};
  bool deadline_terminated{false};
  bool expansion_limit_terminated{false};
  bool final_replay_valid{false};
  double maximum_observed_steering_change_per_metre{0.0};
};

struct PlannerWaypoint
{
  v5_native_geometry_msgs::msg::PoseStamped tractor_pose;
  double trailer_yaw{0.0};
  bool is_back{false};
};

struct PlannerWaypoints
{
  v5_native_std_msgs::msg::Header header;
  std::vector<PlannerWaypoint> waypoints;
};

struct SearchDebugEdge
{
  TruckTrailerState from;
  TruckTrailerState to;
  bool is_back{false};
};

class TruckTrailerHybridAstar
{
public:
  TruckTrailerHybridAstar(const HybridAstarParam &param, const TruckTrailerGeometry &geometry,
                          const v5_native_rclcpp::Clock::SharedPtr &clock);

  void setTimeLimitMs(double value) { param_.time_limit_ms = std::max(0.0, value); }
  void setPlanningDeadline(std::chrono::steady_clock::time_point deadline) { external_deadline_ = deadline; }
  void enableLearningTrace(std::size_t cap) { learning_cap_ = cap; }
  const std::string &getLearningTrace() const { return learning_json_; }
  void setCandidateCallback(CandidateCallback callback) { candidate_callback_ = std::move(callback); }
  // Standalone V5 exact approach/parking contracts; no endpoint reset.
  void setGoalPredicate(std::function<bool(const TruckTrailerState &, double)> predicate)
  { goal_predicate_ = std::move(predicate); }
  void setHeuristicFunction(std::function<double(const TruckTrailerState &)> function)
  { heuristic_function_ = std::move(function); }
  void setDistanceFunction(std::function<double(const TruckTrailerState &)> function)
  { distance_function_ = std::move(function); }
  void setContextGoalPredicate(std::function<bool(const TruckTrailerState &,double,double,bool)> predicate)
  { context_goal_predicate_=std::move(predicate); }
  void setMap(const v5_native_nav_msgs::msg::OccupancyGrid &costmap);

  bool makePlan(const v5_native_geometry_msgs::msg::Pose &start_pose, double start_trailer_yaw,
                const v5_native_geometry_msgs::msg::Pose &goal_pose, double goal_trailer_yaw);

  bool hasObstacleOnPath(const std::vector<TruckTrailerState> &path) const;

  const PlannerWaypoints &getWaypoints() const { return waypoints_; }
  const std::vector<TruckTrailerState> &getStates() const { return states_; }
  const std::vector<TruckTrailerState> &getDebugExpandedStates() const { return debug_expanded_states_; }
  const std::vector<SearchDebugEdge> &getDebugTreeEdges() const { return debug_tree_edges_; }
  const std::vector<AppliedControl> &getControls() const { return controls_; }
  const PlannerMetrics &getMetrics() const { return metrics_; }
  std::string getLastError() const { return last_error_; }
  const std::string &getRetainedBranchLabel() const { return retained_branch_label_; }

private:
  friend struct HybridAstarTestAccess;
  struct Key
  {
    int x{0};
    int y{0};
    int yaw{0};
    int trailer_yaw{0};
    int direction{0};
    int level{0};
    int steering{0};
    // Exact remaining distance avoids merging histories with different future
    // switch feasibility. Mature histories share zero.
    double remaining_switch_distance{0.0};

    bool operator==(const Key &other) const
    {
      return x == other.x && y == other.y && yaw == other.yaw && trailer_yaw == other.trailer_yaw &&
             direction == other.direction && level == other.level && steering == other.steering &&
             remaining_switch_distance == other.remaining_switch_distance;
    }
  };

  struct KeyHash
  {
    std::size_t operator()(const Key &key) const;
  };

  struct Node
  {
    TruckTrailerState state;
    std::optional<std::size_t> parent;
    double g{0.0};
    double f{0.0};
    double steering{0.0};
    double dir_distance{0.0};
    AppliedControl control;
  };

  struct QueueItem
  {
    double f{0.0};
    std::size_t serial{0};
    std::size_t node_index{0};

    bool operator<(const QueueItem &other) const
    {
      if (f == other.f) return serial > other.serial;
      return f > other.f;
    }
  };

  void finishLearningTrace(const std::vector<Node> &nodes, std::size_t endpoint,
                           const char *source, bool success,
                           const std::unordered_map<Key, double, KeyHash> *best = nullptr);
  void learningEvent(const Node &parent, std::size_t parent_id, double steering,
                     double distance, const char *status, std::optional<std::size_t> child = std::nullopt);
  std::size_t learning_cap_{0};
  std::vector<std::string> learning_events_;
  std::vector<unsigned char> learning_node_status_;
  std::uint64_t learning_events_seen_{0};
  std::string learning_json_{"{}"};

  struct RolloutResult
  {
    std::vector<TruckTrailerState> states;
    std::vector<AppliedControl> controls;
    double final_steering{0.0};
  };

  static double normalizeAngle(double angle);
  static double angleDiff(double a, double b);
  double parkingTrailerYawError(double trailer_yaw) const;
  double softCostPerMetre(const TruckTrailerState &state) const;
  double cellSoftCost(std::size_t id) const;
  static int discretizeAngle(double angle, int size);

  Key stateKey(const TruckTrailerState &state, double steering = 0.0,
               double distance_since_switch = 0.0) const;
  bool switchHistoryValid(const std::vector<AppliedControl> &controls) const;
  TruckTrailerState propagate(const TruckTrailerState &state, double steering, double signed_distance) const;
  std::optional<RolloutResult> rolloutPrimitive(const TruckTrailerState &state, double parent_steering,
                                                double target_steering, double signed_distance) const;
  std::optional<std::vector<TruckTrailerState>> tryStraightShot(const TruckTrailerState &start,
                                                                double start_steering,
                                                                const TruckTrailerState &goal) const;
  std::optional<std::vector<TruckTrailerState>> tryReedsSheppShot(const TruckTrailerState &start,
                                                                  double start_steering,
                                                                  const TruckTrailerState &goal) const;
  std::optional<std::vector<TruckTrailerState>> replayParkingShot(
      const TruckTrailerState &start,double start_steering,
      const std::vector<std::pair<double,double>> &segments) const;
  bool parkingAnalyticOpportunity(const TruckTrailerState &state,std::uint64_t expansion) const;
  double reedsSheppDistance(const TruckTrailerState &state, const TruckTrailerState &goal) const;
  std::vector<TruckTrailerState> baselineGoalTargets(const TruckTrailerState &state) const;
  std::optional<std::vector<TruckTrailerState>> tryArticulatedEndpointShot(
      const TruckTrailerState &start, double start_steering) const;
  void computeObstacleHeuristic();
  void computeGateDistanceField();
  struct GuidanceField;
  void computeGuidanceField();
  void computeGuidanceFieldFor(const std::vector<std::size_t> &sources, GuidanceField &field) const;
  void computeGuidanceRouteField();
  double guidanceRouteCost(const TruckTrailerState &state) const;
  GridDistanceQuery queryGateDistance(double x, double y) const;
  double obstacleHeuristic(double x, double y) const;
  double heuristic(const TruckTrailerState &state) const;
  double terminalResidual(const TruckTrailerState &state, double steering) const;
  double transitionCost(const Node &current, const TruckTrailerState &next, double steering, bool is_direction_switch,
                        double edge_length, double peak_articulation, double articulation_integral = 0.0) const;
  bool isGoal(const TruckTrailerState &state, double terminal_steering = 0.0,
              double distance_since_switch = 1.0e100,bool has_moved = true) const;
  bool isStateValid(const TruckTrailerState &state) const;
  double planningArticulationLimit() const;
  bool isPoseOccupied(double x, double y) const;
  bool footprintCollides(double origin_x, double origin_y, double yaw, double front, double rear, double width) const;
  double clearanceAt(double x, double y) const;
  bool broadPhaseProvesFree(double origin_x, double origin_y, double yaw, double front, double rear,
                            double width) const;
  bool occupancyAabbProvesFree(double origin_x, double origin_y, double yaw, double front, double rear,
                              double width) const;
  bool budgetExpired() const;
  void retainBranch(const TruckTrailerState &start, const std::vector<Node> &nodes, std::size_t node_index,
                    const std::string &label);
  bool stateCollides(const TruckTrailerState &state) const;
  bool worldToGrid(double x, double y, int &grid_x, int &grid_y) const;
  std::vector<TruckTrailerState> reconstruct(const std::vector<Node> &nodes, std::size_t goal_index) const;
  std::vector<AppliedControl> reconstructControls(const std::vector<Node> &nodes, std::size_t goal_index) const;
  bool acceptCandidate(const TruckTrailerState &start, const std::vector<AppliedControl> &controls);
  double primitiveLength(const TruckTrailerState &state, double steering = 0.0) const;
  std::vector<double> steeringTargets(double current_steering, double primitive_length,
                                      bool near_goal_refinement = false) const;
  void setWaypoints(const std::vector<TruckTrailerState> &states);

  HybridAstarParam param_;
  TruckTrailerGeometry geometry_;
  v5_native_rclcpp::Clock::SharedPtr clock_;
  v5_native_nav_msgs::msg::OccupancyGrid costmap_;
  std::vector<bool> obstacle_table_;
  // Immutable occupancy snapshot accelerator, rebuilt by setMap only. A zero
  // count proves the entire outward-enclosed cell rectangle free; every other
  // result retains the existing circle/filled-sample collision cascade.
  std::vector<std::uint64_t> occupancy_prefix_;
  std::size_t occupancy_prefix_stride_{0};
  bool occupancy_prefix_ready_{false};
  double prefix_map_cosine_{1.0},prefix_map_sine_{0.0};
  std::vector<double> obstacle_heuristic_;
  std::vector<double> gate_distance_;
  // One multi-source guidance field per heading bin that has guidance poses:
  // cost-to-go through the grid and the label of the pose reached.
  struct GuidanceField
  {
    std::vector<double> distance;
    std::vector<int> label;
  };
  std::vector<GuidanceField> guidance_fields_;
  // Guidance route field: cost-to-go per (coarse cell, heading bin), row-major
  // over coarse cells of route_cell_stride_ costmap cells, kRouteHeadings bins.
  static constexpr int kRouteHeadings = 16;
  std::vector<double> route_field_;
  int route_width_{0};
  int route_height_{0};
  int route_cell_stride_{1};
  std::vector<bool> gate_blocked_;
  GridDistanceStatus gate_field_status_{GridDistanceStatus::Unavailable};
  PlannerWaypoints waypoints_;
  std::vector<double> occupancy_clearance_;
  // Exact padded EDT only for source V5 parking primitive selection.
  std::vector<double> parking_occupancy_clearance_;
  // Clearance for the soft gap cost only: distance to the nearest obstacle or
  // costed traversal cell (e.g. an empty bay), so the body keeps a gap from
  // both. Empty when there is no traversal cost (occupancy_clearance_ used).
  std::vector<double> gap_clearance_;
  double gapClearance(std::size_t id) const;
  double gapClearanceAt(double x, double y) const;
  std::vector<TruckTrailerState> states_;
  std::vector<TruckTrailerState> debug_expanded_states_;
  std::vector<SearchDebugEdge> debug_tree_edges_;
  std::vector<AppliedControl> controls_;
  mutable PlannerMetrics metrics_;
  mutable std::unordered_map<Key, double, KeyHash> rs_cache_;
  mutable std::vector<AppliedControl> shot_controls_;
  TruckTrailerState goal_;
  bool goal_is_behind_start_{false};
  std::string last_error_;
  std::chrono::steady_clock::time_point plan_start_{};
  std::chrono::steady_clock::time_point external_deadline_{};
  std::string retained_branch_label_;
  CandidateCallback candidate_callback_{};
  std::function<bool(const TruckTrailerState &, double)> goal_predicate_{};
  std::function<double(const TruckTrailerState &)> heuristic_function_{};
  std::function<double(const TruckTrailerState &)> distance_function_{};
  std::function<bool(const TruckTrailerState &,double,double,bool)> context_goal_predicate_{};
};

} // namespace autoware::truck_trailer_freespace_planner

#endif // AUTOWARE__TRUCK_TRAILER_FREESPACE_PLANNER__HYBRID_ASTAR_HPP_
