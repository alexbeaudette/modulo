// ROS 2 node around the truck-only Hybrid A* planner.
//
// in : odometry (nav_msgs/Odometry, rear axle in the map frame), goal
//      (geometry_msgs/PoseStamped, truck rear-axle pose), map (a file given by
//      map_file and/or nav_msgs/OccupancyGrid on map_topic)
// out: trajectory (truck_hybrid_astar/Trajectory, latched), path
//      (nav_msgs/Path of the whole plan, latched), markers, status (latched text)
//
// It plans when the truck is stopped, publishes one gear segment at a time (or
// the whole plan), hands out the next segment once the truck has stopped at
// the end of the current one, checks the goal at the end and replans from
// where the truck stands when it missed the goal or stalled.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "truck_hybrid_astar/msg/trajectory.hpp"
#include "truck_hybrid_astar/planner.hpp"
#include "truck_hybrid_astar/pedestrian_gate.hpp"
#include "truck_hybrid_astar/trajectory.hpp"

namespace tha = truck_hybrid_astar;

namespace
{

double yawOf(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

geometry_msgs::msg::Quaternion quaternionOf(double yaw)
{
  geometry_msgs::msg::Quaternion q;
  q.z = std::sin(0.5 * yaw);
  q.w = std::cos(0.5 * yaw);
  return q;
}

int arrivalFromString(const std::string & s)
{
  if (s == "forward") {return 1;}
  if (s == "reverse") {return -1;}
  return 0;
}

}  // namespace

class TruckHybridAStarNode : public rclcpp::Node
{
public:
  explicit TruckHybridAStarNode(const rclcpp::NodeOptions & options)
  : Node("truck_hybrid_astar", options)
  {
    frame_id_ = declare_parameter<std::string>("frame_id", "map");
    publish_full_ = declare_parameter<std::string>("publish_mode", "segment") == "full";
    stopped_speed_ = declare_parameter<double>("stopped_speed", 0.02);
    stopped_time_ = declare_parameter<double>("stopped_time", 0.5);
    odom_timeout_ = declare_parameter<double>("odometry_timeout", 1.0);
    segment_tolerance_ = declare_parameter<double>("segment_arrival_tolerance", 0.30);
    goal_tolerance_ = declare_parameter<double>("goal_position_tolerance", 0.15);
    goal_yaw_tolerance_ = declare_parameter<double>("goal_yaw_tolerance_deg", 5.0) * M_PI / 180.0;
    replan_on_goal_miss_ = declare_parameter<bool>("replan_on_goal_miss", true);
    max_replans_ = declare_parameter<int>("max_replans", 3);
    stall_replan_s_ = declare_parameter<double>("stall_replan_s", 10.0);
    pedestrian_safety_enabled_ = declare_parameter<bool>("pedestrian_safety_enabled", false);

    tha::VehicleParams & v = vehicle_;
    v.wheelbase = declare_parameter<double>("vehicle.wheelbase", v.wheelbase);
    v.max_steer = declare_parameter<double>("vehicle.max_steer", v.max_steer);
    v.length = declare_parameter<double>("vehicle.length", v.length);
    v.width = declare_parameter<double>("vehicle.width", v.width);
    v.rear_overhang = declare_parameter<double>("vehicle.rear_overhang", v.rear_overhang);

    tha::PlannerParams & p = params_;
    p.collision_margin = declare_parameter<double>("planner.collision_margin", p.collision_margin);
    p.fallback_margin_scale = declare_parameter<double>("planner.fallback_margin_scale", p.fallback_margin_scale);
    p.relaxed_margin_radius = declare_parameter<double>("planner.relaxed_margin_radius", p.relaxed_margin_radius);
    p.xy_resolution = declare_parameter<double>("planner.xy_resolution", p.xy_resolution);
    p.yaw_bins = declare_parameter<int>("planner.yaw_bins", p.yaw_bins);
    p.primitive_length = declare_parameter<double>("planner.primitive_length", p.primitive_length);
    p.steer_samples = declare_parameter<int>("planner.steer_samples", p.steer_samples);
    p.allow_reverse = declare_parameter<bool>("planner.allow_reverse", p.allow_reverse);
    p.reverse_penalty = declare_parameter<double>("planner.reverse_penalty", p.reverse_penalty);
    p.reverse_cheap_length = declare_parameter<double>("planner.reverse_cheap_length", p.reverse_cheap_length);
    p.reverse_long_penalty = declare_parameter<double>("planner.reverse_long_penalty", p.reverse_long_penalty);
    p.switch_penalty = declare_parameter<double>("planner.switch_penalty", p.switch_penalty);
    p.steer_penalty = declare_parameter<double>("planner.steer_penalty", p.steer_penalty);
    p.steer_change_penalty = declare_parameter<double>("planner.steer_change_penalty", p.steer_change_penalty);
    p.clearance_weight = declare_parameter<double>("planner.clearance_weight", p.clearance_weight);
    p.clearance_preferred = declare_parameter<double>("planner.clearance_preferred", p.clearance_preferred);
    p.min_segment_length = declare_parameter<double>("planner.min_segment_length", p.min_segment_length);
    p.heuristic_weight = declare_parameter<double>("planner.heuristic_weight", p.heuristic_weight);
    p.rs_radius_scales = declare_parameter<std::vector<double>>("planner.rs_radius_scales", p.rs_radius_scales);
    p.rs_check_candidates = declare_parameter<int>("planner.rs_check_candidates", p.rs_check_candidates);
    p.rs_shot_max_distance = declare_parameter<double>("planner.rs_shot_max_distance", p.rs_shot_max_distance);
    p.bay_unlock_distance = declare_parameter<double>("planner.bay_unlock_distance", p.bay_unlock_distance);
    p.arrival_direction = arrivalFromString(declare_parameter<std::string>("planner.arrival_direction", "any"));
    p.time_budget = declare_parameter<double>("planner.time_budget", p.time_budget);
    p.smooth = declare_parameter<bool>("planner.smooth", p.smooth);

    tha::SpeedParams & s = speed_;
    s.resolution = declare_parameter<double>("speed.resolution", s.resolution);
    s.max_speed_forward = declare_parameter<double>("speed.max_speed_forward", s.max_speed_forward);
    s.max_speed_reverse = declare_parameter<double>("speed.max_speed_reverse", s.max_speed_reverse);
    s.min_speed = declare_parameter<double>("speed.min_speed", s.min_speed);
    s.max_accel = declare_parameter<double>("speed.max_accel", s.max_accel);
    s.max_decel = declare_parameter<double>("speed.max_decel", s.max_decel);
    s.max_lateral_accel = declare_parameter<double>("speed.max_lateral_accel", s.max_lateral_accel);
    s.max_steer_rate = declare_parameter<double>("speed.max_steer_rate", s.max_steer_rate);
    s.steer_window = declare_parameter<double>("speed.steer_window", s.steer_window);
    s.slow_clearance = declare_parameter<double>("speed.slow_clearance", s.slow_clearance);
    s.slow_speed = declare_parameter<double>("speed.slow_speed", s.slow_speed);

    if (pedestrian_safety_enabled_) {
      // Search with the same clearance that execution checks. A reduced-margin
      // fallback would produce a replacement the supervisor cannot release.
      p.fallback_margin_scale = 1.0;
      p.relaxed_margin_radius = 0.0;
    }
    planner_ = std::make_unique<tha::Planner>(vehicle_, params_);

    const auto latched = rclcpp::QoS(1).reliable().transient_local();
    traj_pub_ = create_publisher<tha::msg::Trajectory>(
      declare_parameter<std::string>("trajectory_topic", "/planning/hybrid_astar/trajectory"), latched);
    path_pub_ = create_publisher<nav_msgs::msg::Path>(
      declare_parameter<std::string>("path_topic", "/planning/hybrid_astar/path"), latched);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      declare_parameter<std::string>("marker_topic", "/planning/hybrid_astar/markers"), latched);
    status_pub_ = create_publisher<std_msgs::msg::String>(
      declare_parameter<std::string>("status_topic", "/planning/hybrid_astar/status"), latched);
    if (pedestrian_safety_enabled_) {
      pedestrian_status_pub_ = create_publisher<std_msgs::msg::String>(
        "/safety/pedestrian/planner_status", latched);
      pedestrian_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
        "/safety/pedestrian/planner", rclcpp::QoS(1).reliable(),
        [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr msg) {
          if (!pedestrian_gate_.ingest(msg->data, steadySeconds())) {
            pedestrianHold("invalid supervisor packet");
          }
        });
    }

    // Best effort accepts both reliable and best-effort odometry publishers.
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      declare_parameter<std::string>("odometry_topic", "/localization/kinematic_state"),
      rclcpp::SensorDataQoS(), [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {onOdometry(*msg);});
    goal_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      declare_parameter<std::string>("goal_topic", "/planning/mission_planning/goal"), rclcpp::QoS(1),
      [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr msg) {onGoal(*msg);});

    const std::string map_file = declare_parameter<std::string>("map_file", "");
    const double map_resolution = declare_parameter<double>("map_resolution", 0.05);
    const std::string map_topic = declare_parameter<std::string>("map_topic", "");
    unknown_is_occupied_ = declare_parameter<bool>("unknown_is_occupied", true);
    occupied_threshold_ = declare_parameter<int>("occupied_threshold", 50);
    if (!map_file.empty()) {
      auto map = std::make_shared<tha::MapData>();
      std::string error;
      if (tha::loadMapFile(map_file, map_resolution, *map, error)) {
        setMap(map);
      } else {
        RCLCPP_ERROR(get_logger(), "map_file: %s", error.c_str());
      }
    }
    if (!map_topic.empty()) {
      map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
        map_topic, rclcpp::QoS(1).reliable().transient_local(),
        [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr msg) {onMap(*msg);});
    }

    const double rate = declare_parameter<double>("plan_rate_hz", 10.0);
    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / std::max(rate, 0.1)), [this]() {onTimer();});
    setStatus(planner_->hasMap() ? "idle: waiting for a goal" : "idle: waiting for a map");
  }

private:
  enum class State { kIdle, kPlan, kExecuting };

  // ------------------------------------------------------------- inputs

  void onOdometry(const nav_msgs::msg::Odometry & msg)
  {
    if (msg.header.frame_id != frame_id_ ||
      !std::isfinite(msg.pose.pose.position.x) || !std::isfinite(msg.pose.pose.position.y) ||
      !std::isfinite(yawOf(msg.pose.pose.orientation)) || !std::isfinite(msg.twist.twist.linear.x))
    {
      have_odom_ = false;
      stopped_since_.reset();
      return;
    }
    pose_ = {msg.pose.pose.position.x, msg.pose.pose.position.y, yawOf(msg.pose.pose.orientation)};
    speed_now_ = msg.twist.twist.linear.x;
    odom_time_ = now();
    have_odom_ = true;
    if (std::fabs(speed_now_) > stopped_speed_) {
      moving_since_publish_ = true;
      stopped_since_.reset();
    } else if (!stopped_since_) {
      stopped_since_ = now();
    }
  }

  void onGoal(const geometry_msgs::msg::PoseStamped & msg)
  {
    if (!msg.header.frame_id.empty() && msg.header.frame_id != frame_id_) {
      RCLCPP_WARN(get_logger(), "goal in frame '%s' ignored: expected '%s'", msg.header.frame_id.c_str(),
        frame_id_.c_str());
      return;
    }
    if (!std::isfinite(msg.pose.position.x) || !std::isfinite(msg.pose.position.y) ||
      !std::isfinite(yawOf(msg.pose.orientation)))
    {
      RCLCPP_WARN(get_logger(), "nonfinite goal ignored");
      return;
    }
    goal_ = {msg.pose.position.x, msg.pose.position.y, yawOf(msg.pose.orientation)};
    have_goal_ = true;
    plan_failure_.clear();
    replans_ = 0;
    clearPlan();  // stop before planning the new goal
    state_ = State::kPlan;
    RCLCPP_INFO(get_logger(), "goal (%.2f, %.2f, %.1f deg)", goal_.x, goal_.y, goal_.yaw * 180.0 / M_PI);
  }

  void onMap(const nav_msgs::msg::OccupancyGrid & msg)
  {
    if (!msg.header.frame_id.empty() && msg.header.frame_id != frame_id_) {
      RCLCPP_WARN(get_logger(), "map in frame '%s' ignored: expected '%s'", msg.header.frame_id.c_str(),
        frame_id_.c_str());
      return;
    }
    if (!std::isfinite(yawOf(msg.info.origin.orientation)) ||
      std::fabs(yawOf(msg.info.origin.orientation)) > 1e-6) {
      RCLCPP_WARN(get_logger(), "rotated OccupancyGrid origins are not supported; rejecting map");
      return;
    }
    if (msg.info.width == 0 || msg.info.height == 0 ||
      msg.info.width >= static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
      msg.info.height >= static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
      !std::isfinite(msg.info.resolution) || msg.info.resolution <= 0 ||
      !std::isfinite(msg.info.origin.position.x) || !std::isfinite(msg.info.origin.position.y) ||
      msg.data.size() != static_cast<size_t>(msg.info.width) * msg.info.height)
    {
      RCLCPP_WARN(get_logger(), "invalid OccupancyGrid dimensions/data; rejecting map");
      return;
    }
    auto map = std::make_shared<tha::MapData>();
    map->grid = tha::GridMap(static_cast<int>(msg.info.width), static_cast<int>(msg.info.height),
        msg.info.resolution, msg.info.origin.position.x, msg.info.origin.position.y);
    auto & occ = map->grid.occupancy();
    for (size_t k = 0; k < occ.size() && k < msg.data.size(); ++k) {
      const int8_t v = msg.data[k];
      occ[k] = (v < 0) ? (unknown_is_occupied_ ? 1 : 0) : (v >= occupied_threshold_ ? 1 : 0);
    }
    map->grid.finalize();
    map->source = "OccupancyGrid";
    setMap(map);
  }

  void setMap(std::shared_ptr<tha::MapData> map)
  {
    RCLCPP_INFO(get_logger(), "map %s: %dx%d cells at %.3f m, %zu parking bays", map->source.c_str(),
      map->grid.width(), map->grid.height(), map->grid.resolution(), map->spaces.size());
    static_map_ = std::move(map);
    planner_->setMap(static_map_);
  }

  // ---------------------------------------------------------- behaviour

  void onTimer()
  {
    if (pedestrian_safety_enabled_) {
      const double tick = steadySeconds();
      if (!pedestrian_gate_.fresh(tick)) {
        pedestrian_was_holding_ = true;
        pedestrianHold("supervisor missing, invalid or stale");
        return;
      }
      const bool holding = pedestrian_gate_.holding(tick);
      if (pedestrian_gate_.generation() > pedestrian_generation_done_ && have_goal_ && holding) {
        if (!freshOdometry() || !stoppedFor(stopped_time_)) {
          setStatus("pedestrian replan: waiting for fresh odometry and measured rest");
          return;
        }
        pedestrian_generation_done_ = pedestrian_gate_.generation();
        tryPlan(true);
        pedestrian_was_holding_ = true;
        return;
      }
      // Initial/new-goal planning must remain possible under hold so the
      // supervisor can assess the route. A hold never authorizes execution.
      if (holding && state_ != State::kPlan) {
        pedestrian_was_holding_ = true;
        if (!have_goal_) {
          pedestrianHold("waiting for a goal");
        } else if (!plan_failure_.empty() && traj_.empty()) {
          pedestrianHold("no reference; waiting for clear observations; resend the goal to retry");
        } else {
          pedestrianHold(traj_.empty() ? "no current reference" : "retaining goal and current reference");
        }
        return;
      }
      if (!holding && pedestrian_was_holding_) {
        // Time intentionally spent yielding is not a controller stall.
        if (std::fabs(speed_now_) <= stopped_speed_) {stopped_since_ = now();}
        pedestrian_was_holding_ = false;
      }
    }
    if (state_ == State::kPlan) {
      tryPlan();
    } else if (state_ == State::kExecuting) {
      monitor();
    }
  }

  bool stoppedFor(double seconds)
  {
    return stopped_since_ && (now() - *stopped_since_).seconds() >= seconds;
  }

  bool freshOdometry() const
  {
    const double age = (now() - odom_time_).seconds();
    return have_odom_ && age >= 0.0 && age <= odom_timeout_;
  }

  void tryPlan(bool pedestrian_replan = false)
  {
    if (!planner_->hasMap()) {return setStatus("waiting for a map");}
    if (!freshOdometry()) {
      return setStatus("waiting for odometry");
    }
    if (!stoppedFor(stopped_time_)) {return setStatus("waiting for the truck to stop before planning");}

    if (pedestrian_safety_enabled_) {
      if (!pedestrian_gate_.fresh(steadySeconds())) {return;}
      planner_->setMap(std::make_shared<tha::MapData>(
          tha::pedestrianOverlay(*static_map_, pedestrian_gate_.boxes())));
    }
    const tha::PlanResult r = planner_->plan(pose_, goal_);
    // Every protected route must independently retain the full margin,
    // including the initial plan as well as pedestrian replacements.
    const std::string audit = r.success && pedestrian_safety_enabled_ ?
      (planner_->poseCollides(r.path.start, params_.collision_margin) ? "start pose lacks full margin" :
      planner_->validate(r.path, params_.collision_margin)) : "";
    if (!r.success || !audit.empty()) {
      if (!pedestrian_replan) {
        state_ = State::kIdle;
        clearPlan();
      }
      const std::string reason = audit.empty() ? r.message : "full-margin replay: " + audit;
      plan_failure_ = "planning failed: " + reason;
      setStatus(plan_failure_);
      pedestrianStatus("failed", reason);
      RCLCPP_WARN(get_logger(), "planning failed after %.0f ms: %s", r.stats.time_ms, reason.c_str());
      return;
    }
    plan_failure_.clear();
    traj_ = tha::buildTrajectory(r.path, vehicle_, speed_, [this](const tha::Pose2D & q) {
          return planner_->bodyClearance(q);
        });
    if (traj_.empty()) {
      state_ = State::kIdle;
      clearPlan();
      setStatus("goal reached (" + r.message + ")");
      pedestrianStatus("accepted", "already at goal");
      return;
    }
    segments_ = publish_full_ ? std::vector<std::pair<size_t, size_t>>{{0, traj_.size() - 1}} :
      tha::gearSegments(traj_);
    seg_count_ = static_cast<uint32_t>(tha::gearSegments(traj_).size());
    seg_ = 0;
    RCLCPP_INFO(get_logger(), "planned in %.0f ms (%d expansions, tier %d%s): %.2f m, %d cusps, %.0f s; %s",
      r.stats.time_ms, r.stats.expansions, r.stats.tier, r.stats.goal_out ? ", goal-out" : "",
      r.path.length(), r.path.cusps(), traj_.back().t, r.message.c_str());
    publishPath();
    publishMarkers();
    publishSegment();
    state_ = State::kExecuting;
    pedestrianStatus("accepted", pedestrian_replan ? "replacement published; hold remains supervisor-owned" :
      "initial reference published; hold remains supervisor-owned");
  }

  void monitor()
  {
    if (!freshOdometry()) {return setStatus("waiting for fresh odometry");}
    if (traj_.empty()) {
      state_ = State::kIdle;
      return;
    }
    const auto & end = traj_[segments_[seg_].second];
    const double to_end = std::hypot(pose_.x - end.x, pose_.y - end.y);
    const bool stopped = stoppedFor(stopped_time_);
    if (stopped && moving_since_publish_ && to_end <= segment_tolerance_) {
      if (seg_ + 1 < segments_.size()) {
        ++seg_;
        publishSegment();
        return;
      }
      const double dxy = std::hypot(pose_.x - goal_.x, pose_.y - goal_.y);
      const double dyaw = std::fabs(tha::normalizeAngle(pose_.yaw - goal_.yaw));
      if (dxy <= goal_tolerance_ && dyaw <= goal_yaw_tolerance_) {
        state_ = State::kIdle;
        setStatus("goal reached (" + fmt(dxy) + " m, " + fmt(dyaw * 180.0 / M_PI) + " deg)");
        return;
      }
      return replanOrStop("goal missed by " + fmt(dxy) + " m / " + fmt(dyaw * 180.0 / M_PI) + " deg");
    }
    if (stall_replan_s_ > 0.0 && stoppedFor(stall_replan_s_)) {
      replanOrStop("stalled " + fmt(to_end) + " m from the end of segment " + std::to_string(seg_ + 1));
    }
  }

  void replanOrStop(const std::string & why)
  {
    if (replan_on_goal_miss_ && replans_ < max_replans_) {
      ++replans_;
      state_ = State::kPlan;
      clearPlan();
      setStatus(why + ": replanning (" + std::to_string(replans_) + "/" + std::to_string(max_replans_) + ")");
    } else {
      state_ = State::kIdle;
      setStatus(why + ": stopped (send a new goal to retry)");
    }
  }

  // ------------------------------------------------------------ outputs

  void publishSegment()
  {
    tha::msg::Trajectory msg;
    msg.header.stamp = now();
    msg.header.frame_id = frame_id_;
    msg.segment_index = publish_full_ ? 0 : static_cast<uint32_t>(seg_);
    msg.segment_count = seg_count_;
    for (size_t i = segments_[seg_].first; i <= segments_[seg_].second; ++i) {
      const auto & p = traj_[i];
      tha::msg::TrajectoryPoint q;
      q.x = p.x;
      q.y = p.y;
      q.yaw = p.yaw;
      q.curvature = p.curvature;
      q.steering = p.steering;
      q.velocity = p.velocity;
      q.direction = p.direction;
      // The point opening a segment (the previous cusp) is driven off in this
      // segment's gear, at the speed of the point after it.
      if (i == segments_[seg_].first && i + 1 < traj_.size() && !publish_full_) {
        q.direction = traj_[i + 1].direction;
        q.velocity = traj_[i + 1].velocity;
        if (seg_ > 0) {
          q.curvature = traj_[i + 1].curvature;
          q.steering = traj_[i + 1].steering;
        }
      }
      q.s = p.s;
      q.time_from_start = p.t;
      msg.points.push_back(q);
    }
    traj_pub_->publish(msg);
    moving_since_publish_ = false;
    stopped_since_.reset();
    if (publish_full_) {
      setStatus("executing the full plan (" + std::to_string(seg_count_) + " gear segments)");
    } else {
      setStatus("executing segment " + std::to_string(seg_ + 1) + "/" + std::to_string(segments_.size()) +
        (traj_[segments_[seg_].second].direction > 0 ? " (forward)" : " (reverse)"));
    }
  }

  void clearPlan()
  {
    traj_.clear();
    segments_.clear();
    tha::msg::Trajectory msg;
    msg.header.stamp = now();
    msg.header.frame_id = frame_id_;
    traj_pub_->publish(msg);
  }

  void publishPath()
  {
    nav_msgs::msg::Path path;
    path.header.stamp = now();
    path.header.frame_id = frame_id_;
    for (const auto & p : traj_) {
      geometry_msgs::msg::PoseStamped ps;
      ps.header = path.header;
      ps.pose.position.x = p.x;
      ps.pose.position.y = p.y;
      ps.pose.orientation = quaternionOf(p.yaw);
      path.poses.push_back(ps);
    }
    path_pub_->publish(path);
  }

  void publishMarkers()
  {
    visualization_msgs::msg::MarkerArray arr;
    visualization_msgs::msg::Marker clear;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    arr.markers.push_back(clear);
    const auto stamp = now();
    int id = 0;
    auto base = [&](const std::string & ns, int type) {
        visualization_msgs::msg::Marker m;
        m.header.stamp = stamp;
        m.header.frame_id = frame_id_;
        m.ns = ns;
        m.id = id++;
        m.type = type;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.orientation.w = 1.0;
        return m;
      };
    auto point = [](double x, double y) {
        geometry_msgs::msg::Point p;
        p.x = x;
        p.y = y;
        p.z = 0.05;
        return p;
      };
    auto footprint = [&](visualization_msgs::msg::Marker & m, double x, double y, double yaw) {
        const double c = std::cos(yaw), s = std::sin(yaw);
        const double f = vehicle_.length - vehicle_.rear_overhang, r = -vehicle_.rear_overhang;
        const double w = 0.5 * vehicle_.width;
        const double xs[5] = {f, f, r, r, f}, ys[5] = {w, -w, -w, w, w};
        for (int k = 0; k < 4; ++k) {
          m.points.push_back(point(x + c * xs[k] - s * ys[k], y + s * xs[k] + c * ys[k]));
          m.points.push_back(point(x + c * xs[k + 1] - s * ys[k + 1], y + s * xs[k + 1] + c * ys[k + 1]));
        }
      };
    for (const auto & seg : tha::gearSegments(traj_)) {
      auto m = base("path", visualization_msgs::msg::Marker::LINE_STRIP);
      const bool fwd = traj_[seg.second].direction > 0;
      m.scale.x = 0.05;
      m.color.a = 1.0;
      m.color.r = fwd ? 0.1f : 0.9f;
      m.color.g = fwd ? 0.75f : 0.25f;
      m.color.b = 0.2f;
      for (size_t i = seg.first; i <= seg.second; ++i) {m.points.push_back(point(traj_[i].x, traj_[i].y));}
      arr.markers.push_back(m);
    }
    auto fp = base("footprints", visualization_msgs::msg::Marker::LINE_LIST);
    fp.scale.x = 0.01;
    fp.color.a = 0.5;
    fp.color.g = 0.6f;
    fp.color.b = 0.9f;
    double last_s = -1e9;
    for (const auto & p : traj_) {
      if (p.s - last_s >= 0.5) {
        footprint(fp, p.x, p.y, p.yaw);
        last_s = p.s;
      }
    }
    arr.markers.push_back(fp);
    auto goal = base("goal", visualization_msgs::msg::Marker::LINE_LIST);
    goal.scale.x = 0.04;
    goal.color.a = 1.0;
    goal.color.r = 1.0f;
    goal.color.g = 0.8f;
    footprint(goal, goal_.x, goal_.y, goal_.yaw);
    arr.markers.push_back(goal);
    marker_pub_->publish(arr);
  }

  void setStatus(const std::string & text)
  {
    if (text == last_status_) {return;}
    last_status_ = text;
    std_msgs::msg::String msg;
    msg.data = text;
    status_pub_->publish(msg);
    RCLCPP_INFO(get_logger(), "%s", text.c_str());
  }

  static double steadySeconds()
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  void pedestrianHold(const std::string & reason)
  {
    setStatus((plan_failure_.empty() ? "" : plan_failure_ + "; ") + "pedestrian hold: " + reason);
  }

  void pedestrianStatus(const std::string & state, const std::string & reason)
  {
    if (!pedestrian_status_pub_) {return;}
    std::string escaped;
    for (const char ch : reason) {
      if (ch == '"' || ch == '\\') {escaped.push_back('\\');}
      if (static_cast<unsigned char>(ch) >= 0x20) {escaped.push_back(ch);}
    }
    std_msgs::msg::String msg;
    msg.data = "{\"schema\":\"agilex.pedestrian_planner.v1\",\"generation\":" +
      std::to_string(pedestrian_generation_done_) + ",\"state\":\"" + state +
      "\",\"reason\":\"" + escaped + "\"}";
    pedestrian_status_pub_->publish(msg);
  }

  static std::string fmt(double v)
  {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", v);
    return buf;
  }

  // parameters
  std::string frame_id_;
  bool publish_full_{false};
  double stopped_speed_, stopped_time_, odom_timeout_, segment_tolerance_;
  double goal_tolerance_, goal_yaw_tolerance_, stall_replan_s_;
  bool replan_on_goal_miss_{true};
  int max_replans_{3};
  bool unknown_is_occupied_{true};
  int occupied_threshold_{50};
  tha::VehicleParams vehicle_;
  tha::PlannerParams params_;
  tha::SpeedParams speed_;
  bool pedestrian_safety_enabled_{false};

  // state
  std::unique_ptr<tha::Planner> planner_;
  std::shared_ptr<const tha::MapData> static_map_;
  tha::PedestrianGate pedestrian_gate_;
  uint64_t pedestrian_generation_done_{0};
  bool pedestrian_was_holding_{false}, have_goal_{false};
  State state_{State::kIdle};
  tha::Pose2D pose_, goal_;
  double speed_now_{0.0};
  bool have_odom_{false};
  rclcpp::Time odom_time_;
  std::optional<rclcpp::Time> stopped_since_;
  bool moving_since_publish_{false};
  std::vector<tha::TrajectoryPoint> traj_;
  std::vector<std::pair<size_t, size_t>> segments_;
  size_t seg_{0};
  uint32_t seg_count_{0};
  int replans_{0};
  std::string last_status_, plan_failure_;

  rclcpp::Publisher<tha::msg::Trajectory>::SharedPtr traj_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pedestrian_status_pub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr pedestrian_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TruckHybridAStarNode>(rclcpp::NodeOptions()));
  rclcpp::shutdown();
  return 0;
}
