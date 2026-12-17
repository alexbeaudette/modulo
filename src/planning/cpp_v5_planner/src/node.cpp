// Native V5 trailer planner and the existing AgileX stopped-segment ROS contract.
// Planning, map preparation, validation and reference conversion are C++.
#include "cpp_v5_planner/adapter.hpp"
#include "truck_hybrid_astar/pedestrian_protocol.hpp"

#include <agilex_msgs/msg/steering_report.hpp>
#include <agilex_msgs/msg/trailer_state.hpp>
#include <agilex_msgs/msg/trajectory.hpp>
#include <agilex_msgs/msg/trajectory_point.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace cv5 = cpp_v5_planner;
namespace
{
using Clock = std::chrono::steady_clock;
double monotonic_seconds()
{
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
double yaw_of(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}
geometry_msgs::msg::Quaternion quaternion_of(double yaw)
{
  geometry_msgs::msg::Quaternion q;
  q.z = std::sin(yaw * 0.5);
  q.w = std::cos(yaw * 0.5);
  return q;
}
std::string fixed(double value, int precision = 2)
{
  std::ostringstream out;
  out << std::fixed << std::setprecision(precision) << value;
  return out.str();
}
bool same_reference(const cv5::Segment & a, const cv5::Segment & b)
{
  if (a.size() != b.size()) {return false;}
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].truck_x != b[i].truck_x || a[i].truck_y != b[i].truck_y ||
      a[i].truck_yaw != b[i].truck_yaw || a[i].trailer_x != b[i].trailer_x ||
      a[i].trailer_y != b[i].trailer_y || a[i].trailer_yaw != b[i].trailer_yaw ||
      a[i].velocity_mps != b[i].velocity_mps)
    {return false;}
  }
  return true;
}
void validate_reference(const cv5::Segment & points)
{
  if (points.size() < 2) {throw std::invalid_argument("at least two reference points are required");}
  bool moving = false;
  int gear = 0;
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto & p = points[i];
    for (double value : {p.truck_x, p.truck_y, p.truck_yaw, p.trailer_x, p.trailer_y,
        p.trailer_yaw, p.velocity_mps})
    {
      if (!std::isfinite(value)) {throw std::invalid_argument("reference contains a nonfinite value");}
    }
    if (p.velocity_mps != 0.0) {
      moving = true;
      const int direction = p.velocity_mps > 0 ? 1 : -1;
      if (gear && gear != direction) {throw std::invalid_argument("reference mixes gear segments");}
      gear = direction;
    }
    if (i && std::hypot(p.trailer_x - points[i - 1].trailer_x,
        p.trailer_y - points[i - 1].trailer_y) <= 1.0e-6)
    {throw std::invalid_argument("reference trailer station must strictly increase");}
  }
  if (!moving) {throw std::invalid_argument("reference has no signed moving speed");}
  if (points.back().velocity_mps != 0.0) {
    throw std::invalid_argument("reference segment must end stopped");
  }
}
}  // namespace

class CppV5PlannerNode final : public rclcpp::Node
{
public:
  explicit CppV5PlannerNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("planner", options)
  {
    const auto latched = rclcpp::QoS(1).reliable().transient_local();
    frame_id_ = declare_parameter<std::string>("frame_id", "map");
    const double rate = declare_parameter<double>("plan_rate_hz", 10.0);
    stopped_speed_ = declare_parameter<double>("stopped_speed_mps", 0.02);
    stopped_hold_ = declare_parameter<double>("stopped_hold_s", 1.0);
    segment_tolerance_ = declare_parameter<double>("segment_arrival_tolerance_m", 0.3);
    goal_position_tolerance_ = declare_parameter<double>("goal_position_tolerance_m", 0.20);
    goal_yaw_tolerance_ = v5::radians(declare_parameter<double>("goal_yaw_tolerance_deg", 5.0));
    replan_on_miss_ = declare_parameter<bool>("replan_on_goal_miss", true);
    max_replans_ = declare_parameter<int>("max_replans", 3);
    stall_seconds_ = declare_parameter<double>("stall_replan_s", 10.0);
    deviation_limit_ = declare_parameter<double>("replan_deviation_m", 0.5);
    collision_stop_map_ = declare_parameter<bool>("collision_stop_map", true);
    collision_stop_lidar_ = declare_parameter<bool>("collision_stop_lidar", true);
    if (!std::isfinite(rate) || rate <= 0.0 || !std::isfinite(stopped_speed_) ||
      stopped_speed_ < 0.0 || !std::isfinite(stopped_hold_) || stopped_hold_ < 0.0 ||
      !std::isfinite(segment_tolerance_) || segment_tolerance_ <= 0.0 ||
      !std::isfinite(goal_position_tolerance_) || goal_position_tolerance_ <= 0.0 ||
      !std::isfinite(goal_yaw_tolerance_) || goal_yaw_tolerance_ <= 0.0 ||
      !std::isfinite(stall_seconds_) || !std::isfinite(deviation_limit_) || max_replans_ < 0)
    {throw std::invalid_argument("invalid stopped-state or replanning parameters");}

    const auto trajectory_topic = declare_parameter<std::string>("trajectory_topic", "/planning/planner/trajectory");
    const auto trailer_topic = declare_parameter<std::string>("trailer_path_topic", "/planning/planner/trailer_path");
    trajectory_pub_ = create_publisher<agilex_msgs::msg::Trajectory>(trajectory_topic, latched);
    trailer_pub_ = create_publisher<nav_msgs::msg::Path>(trailer_topic, latched);
    status_pub_ = create_publisher<std_msgs::msg::String>("~/status", latched);
    override_status_pub_ = create_publisher<std_msgs::msg::String>("/safety/collision_override/status", 1);
    grid_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("~/occupancy_grid", latched);
    markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("~/markers", latched);
    pedestrian_enabled_ = declare_parameter<bool>("pedestrian_safety_enabled", false);
    pedestrian_status_pub_ = create_publisher<std_msgs::msg::String>("/safety/pedestrian/planner_status", 1);
    if (pedestrian_enabled_) {
      pedestrian_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
        "/safety/pedestrian/planner", 1, [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr msg) {
          pedestrian_.ingest(msg->data, monotonic_seconds());
        });
    }

    read_geometry_and_settings();
    const auto path = declare_parameter<std::string>("lanelet2_map_path", "");
    if (path.empty()) {
      status("ERROR: lanelet2_map_path is not set; C++ V5 cannot plan");
    } else {
      planner_ = std::make_unique<cv5::RobotPlanner>(cv5::load_lanelet2_map(path), robot_, settings_);
      const auto & raster = planner_->raster();
      status("ready: C++ V5 map " + path + " (" + std::to_string(raster.width) + "x" +
        std::to_string(raster.height) + " cells at " + fixed(raster.resolution) + " m)");
      publish_map();
      publish_markers(nullptr, std::nullopt);
    }
    odometry_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      declare_parameter<std::string>("odometry_topic", "/localization/kinematic_state"),
      rclcpp::SensorDataQoS(), [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
        if ((!msg->header.frame_id.empty() && msg->header.frame_id != frame_id_) ||
          !std::isfinite(msg->pose.pose.position.x) || !std::isfinite(msg->pose.pose.position.y) ||
          !std::isfinite(yaw_of(msg->pose.pose.orientation)) || !std::isfinite(msg->twist.twist.linear.x))
        {status("cannot use invalid odometry or odometry outside the map frame"); return;}
        odometry_ = *msg;
        odometry_arrival_ = monotonic_seconds();
      });
    trailer_sub_ = create_subscription<agilex_msgs::msg::TrailerState>(
      declare_parameter<std::string>("trailer_state_topic", "/vehicle/trailer_state"),
      rclcpp::QoS(1), [this](agilex_msgs::msg::TrailerState::ConstSharedPtr msg) {
        if (std::isfinite(msg->hitch_angle)) {
          trailer_state_ = *msg; trailer_arrival_ = monotonic_seconds();
        }
      });
    steering_sub_ = create_subscription<agilex_msgs::msg::SteeringReport>(
      declare_parameter<std::string>("steering_topic", "/vehicle/status/steering_status"),
      rclcpp::QoS(1), [this](agilex_msgs::msg::SteeringReport::ConstSharedPtr msg) {
        if (std::isfinite(msg->steering_tire_angle)) {steering_ = msg->steering_tire_angle;}
      });
    goal_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      declare_parameter<std::string>("goal_topic", "/planning/mission_planning/goal"),
      rclcpp::QoS(1), [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr msg) {on_goal(*msg);});
    obstacles_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      declare_parameter<std::string>("obstacle_points_topic", "/perception/obstacle_points"),
      rclcpp::SensorDataQoS(), [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {on_obstacles(*msg);});
    map_stop_sub_ = create_subscription<std_msgs::msg::Bool>("/safety/collision_stop/map", latched,
      [this](std_msgs::msg::Bool::ConstSharedPtr msg) {collision_stop_map_ = msg->data;});
    lidar_stop_sub_ = create_subscription<std_msgs::msg::Bool>("/safety/collision_stop/lidar", latched,
      [this](std_msgs::msg::Bool::ConstSharedPtr msg) {collision_stop_lidar_ = msg->data;});
    // Volatile: an old click must never be replayed into a restarted planner.
    override_sub_ = create_subscription<std_msgs::msg::Bool>("/safety/collision_override/command", 1,
      [this](std_msgs::msg::Bool::ConstSharedPtr msg) {on_override(msg->data);});
    parameter_callback_ = add_on_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter> & parameters) {return update_runtime_parameters(parameters);});
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate), [this]() {tick();});
  }

  ~CppV5PlannerNode() override
  {
    shutting_down_.store(true);
    if (cancel_) {cancel_->store(true);}
    if (worker_.joinable()) {worker_.join();}
  }

private:
  rcl_interfaces::msg::SetParametersResult update_runtime_parameters(
    const std::vector<rclcpp::Parameter> & parameters)
  {
    // These controls were read per-cycle by the Python node. Preserve their
    // runtime behavior; algorithm, geometry and topic changes require restart
    // instead of accepting a parameter value which the live solver ignores.
    auto speed = stopped_speed_, hold = stopped_hold_, segment = segment_tolerance_;
    auto position = goal_position_tolerance_, yaw = goal_yaw_tolerance_;
    auto stall = stall_seconds_, deviation = deviation_limit_;
    auto replanning = replan_on_miss_, map_stop = collision_stop_map_, lidar_stop = collision_stop_lidar_;
    auto replans = max_replans_;
    rcl_interfaces::msg::SetParametersResult result;
    try {
      for (const auto & parameter : parameters) {
        const auto & name = parameter.get_name();
        if (name == "stopped_speed_mps") {speed = parameter.as_double();}
        else if (name == "stopped_hold_s") {hold = parameter.as_double();}
        else if (name == "segment_arrival_tolerance_m") {segment = parameter.as_double();}
        else if (name == "goal_position_tolerance_m") {position = parameter.as_double();}
        else if (name == "goal_yaw_tolerance_deg") {yaw = v5::radians(parameter.as_double());}
        else if (name == "stall_replan_s") {stall = parameter.as_double();}
        else if (name == "replan_deviation_m") {deviation = parameter.as_double();}
        else if (name == "replan_on_goal_miss") {replanning = parameter.as_bool();}
        else if (name == "collision_stop_map") {map_stop = parameter.as_bool();}
        else if (name == "collision_stop_lidar") {lidar_stop = parameter.as_bool();}
        else if (name == "max_replans") {
          const auto value = parameter.as_int();
          if (value < 0 || value > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("max_replans must be a nonnegative integer");
          }
          replans = static_cast<int>(value);
        } else if (name != "use_sim_time") {
          throw std::invalid_argument("parameter '" + name + "' requires restarting the planner");
        }
      }
      if (!std::isfinite(speed) || speed < 0.0 || !std::isfinite(hold) || hold < 0.0 ||
        !std::isfinite(segment) || segment <= 0.0 || !std::isfinite(position) || position <= 0.0 ||
        !std::isfinite(yaw) || yaw <= 0.0 || !std::isfinite(stall) || !std::isfinite(deviation))
      {throw std::invalid_argument("invalid stopped-state or replanning parameters");}
      stopped_speed_ = speed; stopped_hold_ = hold; segment_tolerance_ = segment;
      goal_position_tolerance_ = position; goal_yaw_tolerance_ = yaw;
      stall_seconds_ = stall; deviation_limit_ = deviation; max_replans_ = replans;
      replan_on_miss_ = replanning; collision_stop_map_ = map_stop; collision_stop_lidar_ = lidar_stop;
      result.successful = true;
    } catch (const std::exception & error) {
      result.successful = false;
      result.reason = error.what();
    }
    return result;
  }

  void read_geometry_and_settings()
  {
    robot_.truck_wheelbase = declare_parameter<double>("l1", 0.65);
    robot_.hitch_behind_rear_axle = declare_parameter<double>("l1c", 0.28);
    robot_.trailer_wheelbase = declare_parameter<double>("l2", robot_.trailer_wheelbase);
    robot_.truck_width = declare_parameter<double>("truck_width", 0.74);
    robot_.truck_front_overhang = declare_parameter<double>("truck_front_overhang", 0.30);
    robot_.truck_rear_overhang = declare_parameter<double>("truck_rear_overhang", 0.15);
    robot_.trailer_width = declare_parameter<double>("trailer_width", 0.62);
    robot_.trailer_front_overhang = declare_parameter<double>("trailer_front_overhang", 0.395);
    robot_.trailer_rear_overhang = declare_parameter<double>("trailer_rear_overhang", robot_.trailer_rear_overhang);
    robot_.collision_margin = declare_parameter<double>("collision_margin", 0.10);
    settings_.maximum_steering_rad = v5::radians(declare_parameter<double>("maximum_steering_deg", 21.0));
    settings_.maximum_articulation_rad = v5::radians(declare_parameter<double>("maximum_articulation_deg", 80.0));
    settings_.maximum_forward_speed_mps = declare_parameter<double>("maximum_forward_speed_mps", 0.3);
    settings_.maximum_reverse_speed_mps = declare_parameter<double>("maximum_reverse_speed_mps", 0.3);
    settings_.maximum_acceleration_mps2 = declare_parameter<double>("maximum_acceleration_mps2", 0.25);
    settings_.maximum_deceleration_mps2 = declare_parameter<double>("maximum_deceleration_mps2", 0.25);
    settings_.maximum_lateral_acceleration_mps2 = declare_parameter<double>("maximum_lateral_acceleration_mps2", 0.35);
    settings_.minimum_reference_speed_mps = declare_parameter<double>("minimum_reference_speed_mps", 0.1);
    settings_.grid_resolution_m = declare_parameter<double>("grid_resolution_m", 0.05);
    settings_.body_sample_resolution_m = declare_parameter<double>("body_sample_resolution_m", 0.05);
    const auto arrival = declare_parameter<std::string>("arrival_direction", "any");
    if (arrival != "any" && arrival != "forward" && arrival != "reverse") {
      throw std::invalid_argument("arrival_direction must be any, forward or reverse");
    }
    settings_.arrival_direction = arrival == "forward" ? 1 : arrival == "reverse" ? -1 : 0;
    settings_.prefer_reverse_entry = declare_parameter<bool>("prefer_reverse_entry", false);
    settings_.goal_front_margin_m = declare_parameter<double>("goal_front_margin_m", 0.15);
    settings_.goal_rear_margin_m = declare_parameter<double>("goal_rear_margin_m", 0.15);
    settings_.goal_left_margin_m = declare_parameter<double>("goal_left_margin_m", 0.10);
    settings_.goal_right_margin_m = declare_parameter<double>("goal_right_margin_m", 0.10);
    settings_.goal_maximum_trailer_yaw_error_rad = v5::radians(declare_parameter<double>("goal_maximum_trailer_yaw_error_deg", 3.0));
    settings_.goal_maximum_articulation_rad = v5::radians(declare_parameter<double>("goal_maximum_articulation_deg", 8.0));
    settings_.total_seconds = declare_parameter<double>("total_seconds", settings_.total_seconds);
    settings_.fallback_time_budget_s = declare_parameter<double>(
      "fallback_time_budget_s", settings_.fallback_time_budget_s);
    settings_.fallback_expansions = declare_parameter<int>("fallback_expansions", settings_.fallback_expansions);
    const int seed = declare_parameter<int>("random_seed", 0);
    if (seed < 0) {throw std::invalid_argument("random_seed must be nonnegative");}
    settings_.random_seed = seed;
    settings_.direct_section_steering = declare_parameter<std::string>("direct_section_steering", "stop");
    settings_.reference_trailer_wheelbase_m = declare_parameter<double>("reference_trailer_wheelbase_m", 8.0);
    settings_.occupied_space_ids = declare_parameter<std::vector<std::string>>("occupied_parking_spaces", {""});
    settings_.occupied_space_ids.erase(std::remove(settings_.occupied_space_ids.begin(),
      settings_.occupied_space_ids.end(), ""), settings_.occupied_space_ids.end());
    settings_.lane_stage = declare_parameter<bool>("lane_stage", false);
    settings_.direct_time_budget_s = declare_parameter<double>("direct_time_budget_s", 80.0);
    settings_.direct_clearance_samples = declare_parameter<int>("direct_clearance_samples", 12);
    settings_.direct_rollout_step_m = declare_parameter<double>("direct_rollout_step_m", 0.35);
    settings_.direct_seed_steering_deg = declare_parameter<std::vector<double>>("direct_seed_steering_deg", {21.0, 15.0});
    settings_.direct_three_gear_s = declare_parameter<double>("direct_three_gear_s", 60.0);
    settings_.direct_evaluations = declare_parameter<int>("direct_evaluations", 20000);
  }

  void status(const std::string & text)
  {
    if (text == last_status_) {return;}
    last_status_ = text;
    std_msgs::msg::String msg;
    msg.data = text;
    status_pub_->publish(msg);
    if (text.rfind("ERROR", 0) == 0 || text.rfind("planning error", 0) == 0 ||
      text.rfind("V5 failed", 0) == 0 || text.rfind("cannot", 0) == 0 || text.rfind("goal rejected", 0) == 0)
    {RCLCPP_ERROR(get_logger(), "%s", text.c_str());}
    else {RCLCPP_INFO(get_logger(), "%s", text.c_str());}
  }

  cv5::StartState measured_start(bool reverse = false) const
  {
    const auto & p = odometry_->pose.pose;
    return {p.position.x, p.position.y, yaw_of(p.orientation), trailer_state_->hitch_angle,
      steering_.value_or(0.0), reverse};
  }
  std::tuple<double, double, double> measured_trailer() const
  {
    const auto state = planner_->start_state(measured_start());
    const auto axle = v5::trailer_axle(state, planner_->real_geometry());
    return {axle.first, axle.second, state.psi2};
  }
  void on_goal(const geometry_msgs::msg::PoseStamped & msg)
  {
    if ((!msg.header.frame_id.empty() && msg.header.frame_id != frame_id_) ||
      !std::isfinite(msg.pose.position.x) || !std::isfinite(msg.pose.position.y) ||
      !std::isfinite(yaw_of(msg.pose.orientation)))
    {status("goal rejected: invalid pose or frame is not '" + frame_id_ + "'"); return;}
    clear_override();
    ++generation_;
    if (cancel_) {cancel_->store(true);}
    pending_goal_ = msg;
    replans_ = 0;
    status("goal received: waiting for the vehicle to stop, then planning");
  }

  void on_obstacles(const sensor_msgs::msg::PointCloud2 & msg)
  {
    if (msg.header.frame_id != "base_link") {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "Ignoring obstacle cloud outside base_link; received '%s'", msg.header.frame_id.c_str());
      return;
    }
    auto field = [&](const std::string & name) -> const sensor_msgs::msg::PointField * {
        for (const auto & item : msg.fields) {if (item.name == name) {return &item;}}
        return nullptr;
      };
    const auto * x = field("x");
    const auto * y = field("y");
    if (!x || !y || x->datatype != sensor_msgs::msg::PointField::FLOAT32 ||
      y->datatype != sensor_msgs::msg::PointField::FLOAT32 || x->count != 1 || y->count != 1 ||
      x->offset + sizeof(float) > msg.point_step || y->offset + sizeof(float) > msg.point_step ||
      static_cast<std::size_t>(msg.row_step) < static_cast<std::size_t>(msg.width) * msg.point_step ||
      msg.data.size() < static_cast<std::size_t>(msg.row_step) * msg.height)
    {RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Ignoring malformed obstacle point cloud"); return;}
    std::vector<cv5::Point> points;
    points.reserve(static_cast<std::size_t>(msg.width) * msg.height);
    // Respect row padding and message byte order instead of treating padding
    // as extra points. Only ground-plane XY is used by the collision contract.
    const std::uint16_t host_probe = 1;
    const bool host_big_endian = *reinterpret_cast<const unsigned char *>(&host_probe) == 0;
    auto read_float = [&](std::size_t offset) {
        unsigned char bytes[sizeof(float)];
        std::memcpy(bytes, msg.data.data() + offset, sizeof(float));
        if (msg.is_bigendian != host_big_endian) {std::reverse(std::begin(bytes), std::end(bytes));}
        float value;
        std::memcpy(&value, bytes, sizeof(float));
        return value;
      };
    for (std::uint32_t row = 0; row < msg.height; ++row) {
      for (std::uint32_t col = 0; col < msg.width; ++col) {
        const std::size_t offset = static_cast<std::size_t>(row) * msg.row_step +
          static_cast<std::size_t>(col) * msg.point_step;
        const double px = read_float(offset + x->offset), py = read_float(offset + y->offset);
        if (std::isfinite(px) && std::isfinite(py)) {points.emplace_back(px, py);}
      }
    }
    obstacle_points_ = std::move(points);
    obstacle_stamp_ = static_cast<std::int64_t>(msg.header.stamp.sec) * 1000000000LL + msg.header.stamp.nanosec;
    obstacle_arrival_ = monotonic_seconds();
  }

  std::shared_ptr<cv5::RobotPlanner> pedestrian_planner() const
  {
    auto search_planner = std::make_shared<cv5::RobotPlanner>(collision_planner());
    if (pedestrian_enabled_) {
      // Apply person occupancy AFTER the local map exception. It must remain
      // occupied even if a person enters the very cells the operator ignored.
      search_planner->block_map_boxes(pedestrian_.boxes());
    }
    return search_planner;
  }
  void start_planning(const geometry_msgs::msg::PoseStamped & msg, bool reverse = false,
    std::uint64_t detour = 0)
  {
    if (!odometry_ || !trailer_state_) {status("cannot plan yet: no odometry or trailer state"); return;}
    if (pedestrian_enabled_ && !pedestrian_.fresh(monotonic_seconds())) {return;}
    auto search_planner = pedestrian_planner();
    if (worker_.joinable()) {worker_.join();}
    pending_goal_.reset();
    mission_goal_msg_ = msg;
    goal_ = cv5::GoalPose{msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose.orientation)};
    const auto start = measured_start(reverse);
    const auto goal = *goal_;
    const auto generation = generation_;
    if (!detour) {
      plan_.reset();
      stop_points_.clear();
      stop_reason_.clear();
    }
    pedestrian_search_ = detour;
    off_path_since_.reset();
    cancel_ = std::make_shared<std::atomic<bool>>(false);
    const auto cancel = cancel_;
    busy_.store(true);
    worker_ = std::thread([this, start, goal, generation, cancel, search_planner]() {
        Completion completion;
        completion.generation = generation;
        completion.goal = goal;
        completion.start = start;
        try {
          completion.result = search_planner->plan(start, goal, [this, cancel]() {
              return cancel->load() || shutting_down_.load();
            });
        } catch (const std::exception & error) {
          completion.error = error.what();
        } catch (...) {completion.error = "unknown native planning exception";}
        {
          std::lock_guard<std::mutex> lock(completion_mutex_);
          completion_ = std::move(completion);
        }
        busy_.store(false);
      });
    status("planning: C++ V5 start (" + fixed(start.x) + ", " + fixed(start.y) + ", " +
      fixed(start.yaw * 180.0 / v5::pi, 1) + " deg) -> trailer goal (" + fixed(goal.x) + ", " +
      fixed(goal.y) + ", " + fixed(goal.yaw * 180.0 / v5::pi, 1) + " deg)");
  }
  void accept_completion()
  {
    if (busy_.load()) {return;}
    if (worker_.joinable()) {worker_.join();}
    std::optional<Completion> completed;
    {
      std::lock_guard<std::mutex> lock(completion_mutex_);
      completed.swap(completion_);
    }
    if (!completed || completed->generation != generation_ || (cancel_ && cancel_->load())) {return;}
    if (pedestrian_enabled_ && completed->result.success) {
      try {
        const auto measured = measured_start();
        const auto & start = completed->start;
        if (!pedestrian_.fresh(monotonic_seconds()) ||
          std::abs(odometry_->twist.twist.linear.x) > stopped_speed_ ||
          std::hypot(measured.x-start.x, measured.y-start.y) > .05 ||
          std::abs(v5::wrap_to_pi(measured.yaw-start.yaw)) > .05 ||
          std::abs(v5::wrap_to_pi(measured.hitch_angle-start.hitch_angle)) > .05 ||
          std::abs(measured.steering-start.steering) > .05)
        {throw std::runtime_error("measured stopped start changed during search");}
        const auto latest = pedestrian_planner();
        if (!cv5::collisions_ahead(completed->result.states, latest->real_geometry(), &latest->raster()).empty())
        {throw std::runtime_error("replacement conflicts with latest occupancy");}
        if (!pedestrian_.fresh(monotonic_seconds()))
        {throw std::runtime_error("supervisor expired during replacement validation");}
      } catch (const std::exception & error) {completed->error = error.what();}
    }
    const bool accepted = completed->error.empty() && completed->result.success &&
      !completed->result.already_at_goal && !completed->result.segments.empty() &&
      (!pedestrian_enabled_ || pedestrian_.fresh(monotonic_seconds()));
    if (pedestrian_search_) {
      std_msgs::msg::String result;
      result.data = "{\"schema\":\"agilex.pedestrian_planner.v1\",\"generation\":" +
        std::to_string(pedestrian_search_) + ",\"state\":\"" + (accepted ? "accepted" : "failed") + "\"}";
      pedestrian_status_pub_->publish(result);
      pedestrian_search_ = 0;
    }
    if (pedestrian_enabled_ && !pedestrian_.fresh(monotonic_seconds())) {return;}
    if (!completed->error.empty()) {status("planning error: " + completed->error); return;}
    auto & result = completed->result;
    if (!result.success) {
      status("V5 failed: " + result.failure_reason + " (" + fixed(result.runtime_seconds, 1) + " s)");
      return;
    }
    if (result.already_at_goal) {status("goal reached: already inside the V5 goal region"); return;}
    if (result.segments.empty()) {status("planning error: accepted native plan has no reference segments"); return;}
    try {
      for (const auto & segment : result.segments) {validate_reference(segment);}
    } catch (const std::exception & error) {status("planning error: " + std::string(error.what())); return;}
    plan_ = std::make_shared<cv5::RobotPlan>(std::move(result));
    segment_ = 0;
    stopped_since_.reset();
    status("V5 solved by " + plan_->solved_by + " in " + fixed(plan_->runtime_seconds, 1) +
      " s; segment 1/" + std::to_string(plan_->segments.size()) + " published");
    publish_markers(plan_.get(), completed->goal);
  }

  double update_stopped(double now)
  {
    if (!odometry_ || std::abs(odometry_->twist.twist.linear.x) > stopped_speed_) {
      stopped_since_.reset(); return 0.0;
    }
    if (!stopped_since_) {stopped_since_ = now;}
    return now - *stopped_since_;
  }
  std::string goal_text() const
  {
    const auto [x, y, yaw] = measured_trailer();
    const auto errors = cv5::goal_error(*goal_, x, y, yaw);
    return "trailer axle " + fixed(errors.first) + " m / " + fixed(errors.second * 180.0 / v5::pi, 1) +
           " deg from the goal";
  }
  void missed(const std::string & reason, const cv5::Segment & segment, bool give_up)
  {
    if (replan_on_miss_ && replans_ < max_replans_ && mission_goal_msg_) {
      ++replans_;
      status(reason + "; replanning from here (" + std::to_string(replans_) + "/" +
        std::to_string(max_replans_) + ")");
      const bool reverse = segment.front().velocity_mps < 0.0;
      start_planning(*mission_goal_msg_, reverse);
      return;
    }
    const auto why = replan_on_miss_ ? "no replans left (" + std::to_string(max_replans_) + " used)" :
      std::string("replanning is off");
    if (give_up) {plan_.reset();}
    status(reason + "; " + why + (give_up ? ", send a new goal" : ""));
  }
  void on_stopped(double stopped_for)
  {
    if (!plan_ || !trailer_state_ || !goal_) {return;}
    const auto segment = plan_->segments.at(segment_);
    if (!stop_reason_.empty()) {
      if (stop_replans_) {missed("stopped " + stop_reason_, segment, true);}
      else {
        status("collision stop: " + stop_reason_ +
          "; stopped. Send the goal again to continue, or use Ignore current obstacle");
      }
      return;
    }
    const auto [x, y, yaw] = measured_trailer();
    const auto progress = cv5::segment_progress(segment, x, y);
    const auto errors = cv5::goal_error(*goal_, x, y, yaw);
    const auto action = cv5::stopped_action(progress, segment_ + 1 == plan_->segments.size(),
      segment_tolerance_, stall_seconds_ > 0.0 && stopped_for >= stall_seconds_,
      errors.first <= goal_position_tolerance_ && errors.second <= goal_yaw_tolerance_);
    const auto where = "segment " + std::to_string(segment_ + 1) + "/" + std::to_string(plan_->segments.size());
    if (action == "advance") {
      ++segment_;
      stopped_since_.reset();
      status("segment " + std::to_string(segment_ + 1) + "/" + std::to_string(plan_->segments.size()) + " published");
    } else if (action == "goal_reached") {
      plan_.reset(); status("goal reached: " + goal_text());
    } else if (action == "goal_missed") {
      missed("goal missed: " + goal_text(), segment, true);
    } else if (action == "segment_missed") {
      missed("stopped " + fixed(progress.to_end_m) + " m from the end of " + where, segment, true);
    } else if (action == "stalled") {
      missed("stalled " + fixed(progress.along_to_end_m) + " m before the end of " + where, segment, false);
    }
  }

  void stop_here(const cv5::Segment & segment, double x, double y, const std::string & reason, bool replan)
  {
    stop_points_ = cv5::stop_reference(segment, x, y);
    stop_reason_ = reason;
    stop_replans_ = replan;
    off_path_since_.reset();
    status(std::string(replan ? "leaving the plan: " : "collision stop: ") + reason + "; stopping");
  }
  std::string collision_ahead(const cv5::Segment & segment, double now)
  {
    const auto start = measured_start();
    const auto state = planner_->start_state(start);
    const double speed = std::abs(odometry_->twist.twist.linear.x);
    const double direction = segment.front().velocity_mps > 0.0 ? 1.0 : -1.0;
    const auto states = cv5::predicted_states(state, start.steering,
      direction * std::max(speed * 1.0, 0.1), planner_->real_geometry());
    std::vector<cv5::Point> world_points;
    const bool fresh = obstacle_arrival_ && now - *obstacle_arrival_ <= 0.3;
    if (fresh) {
      world_points.reserve(obstacle_points_.size());
      const double cosine = std::cos(start.yaw), sine = std::sin(start.yaw);
      for (const auto & p : obstacle_points_) {
        world_points.emplace_back(start.x + p.first * cosine - p.second * sine,
          start.y + p.first * sine + p.second * cosine);
      }
    }
    if (override_) {override_->filter(world_points);}
    auto found = cv5::collisions_ahead(states, planner_->real_geometry(), &collision_planner().raster(),
      fresh ? &world_points : nullptr, 3);
    if (fresh && obstacle_stamp_ != lidar_counted_stamp_) {
      lidar_counted_stamp_ = obstacle_stamp_;
      lidar_hit_scans_ = found.count("lidar") ? lidar_hit_scans_ + 1 : 0;
    }
    if (lidar_hit_scans_ < 2) {found.erase("lidar");}
    for (const auto & source : {std::string("map"), std::string("lidar")}) {
      const auto hit = found.find(source);
      if (hit == found.end()) {continue;}
      const auto reason = hit->second.body + " would come within " + fixed(robot_.collision_margin) +
        " m of " + (source == "map" ? "a mapped wall" : "a LiDAR obstacle") +
        (hit->second.distance <= 0.0 ? " now" : " in " + fixed(hit->second.distance) + " m");
      if (source == "map" ? collision_stop_map_ : collision_stop_lidar_) {
        stop_source_ = source; return reason;
      }
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000, "Collision stop is off (%s); it would stop: %s",
        source.c_str(), reason.c_str());
    }
    return {};
  }
  const cv5::RobotPlanner & collision_planner() const
  {
    return override_planner_ ? *override_planner_ : *planner_;
  }
  void clear_override()
  {
    if (override_ && busy_.load()) {
      ++generation_;
      if (cancel_) {cancel_->store(true);}
      status("obstacle override ended during planning; send the goal again to retry");
    }
    // A restored LiDAR target was already confirmed before it was ignored.
    // Recheck immediately rather than granting another two-scan grace period.
    if (override_ && override_->source == "lidar") {lidar_hit_scans_ = 2;}
    override_.reset(); override_planner_.reset();
  }
  bool override_ready(double now) const
  {
    return planner_ && (!pedestrian_enabled_ || !pedestrian_.holding(now)) && !override_ && !busy_.load() &&
      !pending_goal_ && mission_goal_msg_ && odometry_ && trailer_state_ &&
      odometry_arrival_ && now - *odometry_arrival_ < .5 &&
      trailer_arrival_ && now - *trailer_arrival_ < .5 &&
      std::abs(odometry_->twist.twist.linear.x) <= stopped_speed_ &&
      stopped_since_ && now - *stopped_since_ >= stopped_hold_ &&
      ((!stop_reason_.empty() && !stop_replans_) || !plan_);
  }
  std::vector<v5::State> override_states() const
  {
    const auto start = measured_start();
    const double direction = plan_ && plan_->segments.at(segment_).front().velocity_mps < 0 ? -1. : 1.;
    return cv5::predicted_states(planner_->start_state(start), start.steering,
      plan_ ? direction * .3 : 0., planner_->real_geometry());
  }
  std::vector<cv5::Point> override_world_points(double now) const
  {
    std::vector<cv5::Point> points;
    if (!obstacle_arrival_ || now - *obstacle_arrival_ > .3) {return points;}
    const auto start = measured_start();
    const double c = std::cos(start.yaw), s = std::sin(start.yaw);
    for (const auto & p : obstacle_points_) {
      points.emplace_back(start.x + c*p.first - s*p.second, start.y + s*p.first + c*p.second);
    }
    return points;
  }
  std::string override_source(double now) const
  {
    if (!override_ready(now)) {return {};}
    const auto points = override_world_points(now);
    const auto found = cv5::collisions_ahead(override_states(), planner_->real_geometry(),
      &planner_->raster(), &points);
    for (const auto & source : {std::string("map"), std::string("lidar")}) {
      if (plan_ && source != stop_source_) {continue;}
      if (found.count(source) && (source == "map" ? collision_stop_map_ : collision_stop_lidar_)) {
        return source;
      }
    }
    return {};
  }
  void on_override(bool ignore)
  {
    if (!ignore) {
      clear_override();
      status("obstacle override cleared; collision checks restored");
      return;
    }
    const double now = monotonic_seconds();
    const auto source = override_source(now);
    if (source.empty()) {
      status(pedestrian_enabled_ && pedestrian_.holding(now) ?
        "cannot ignore obstacle: pedestrian stop active or supervisor feedback stale" :
        "cannot ignore obstacle: wait for a collision stop and fresh stopped feedback");
      return;
    }
    const auto start = measured_start();
    auto captured = cv5::capture_collision(override_states(), planner_->real_geometry(),
      planner_->raster(), override_world_points(now), source, now, {start.x, start.y});
    if (captured.empty()) {status("cannot ignore obstacle: no local detection to capture (map limits stay enforced)"); return;}
    override_ = std::move(captured);
    override_planner_ = std::make_unique<cv5::RobotPlanner>(*planner_);
    override_planner_->ignore_map_cells(override_->map_cells);
    lidar_hit_scans_ = 0; lidar_counted_stamp_.reset();
    if (plan_) {
      stop_reason_.clear(); stop_source_.clear(); stop_points_.clear();
      stopped_since_.reset(); last_published_.clear();
      status("ignoring captured " + source + " detection for up to 30 s / 1 m; resuming retained path");
    } else {
      // Retry the retained mission using the temporary local map mask.
      pending_goal_ = mission_goal_msg_;
      status("ignoring captured " + source + " detection for up to 30 s / 1 m; retrying retained goal");
    }
  }
  void update_override(double now)
  {
    if (override_ && odometry_) {
      const auto & p = odometry_->pose.pose.position;
      if (!odometry_arrival_ || now - *odometry_arrival_ >= .5 ||
        !trailer_arrival_ || now - *trailer_arrival_ >= .5 ||
        !override_->advance(now, {p.x, p.y}))
      {
        clear_override();
        status("obstacle override ended; collision checks restored");
      }
    }
    const auto source = override_ ? override_->source : override_source(now);
    std_msgs::msg::String message;
    message.data = "{\"available\":" + std::string(!override_ && !source.empty() ? "true" : "false") +
      ",\"active\":" + (override_ ? "true" : "false") + ",\"source\":\"" + source +
      "\",\"blocked_reason\":\"" + (pedestrian_enabled_ && pedestrian_.holding(now) ? "pedestrian_hold" : "") +
      "\",\"seconds\":" + fixed(override_ ? std::max(0., override_->expires_at - now) : 0., 1) +
      ",\"metres\":" + fixed(override_ ? std::max(0., 1. - override_->travelled_m) : 0.) + "}";
    override_status_pub_->publish(message);
  }
  void check_tracking(double now)
  {
    if (!plan_ || !stop_reason_.empty() || !odometry_ || !trailer_state_) {return;}
    const auto & segment = plan_->segments.at(segment_);
    const auto [x, y, yaw] = measured_trailer();
    (void)yaw;
    const auto collision = collision_ahead(segment, now);
    if (!collision.empty()) {stop_here(segment, x, y, collision, false); return;}
    const double deviation = cv5::path_deviation(segment, x, y);
    if (deviation_limit_ <= 0.0 || deviation <= deviation_limit_) {off_path_since_.reset(); return;}
    if (!off_path_since_) {off_path_since_ = now;}
    if (now - *off_path_since_ >= 0.5) {
      stop_here(segment, x, y, "trailer " + fixed(deviation) + " m off segment " +
        std::to_string(segment_ + 1) + "/" + std::to_string(plan_->segments.size()) +
        " (limit " + fixed(deviation_limit_) + " m)", true);
    }
  }

  void tick()
  {
    if (!planner_) {return;}
    accept_completion();
    const double now = monotonic_seconds();
    const double stopped_for = update_stopped(now);
    update_override(now);
    bool stopped = stopped_since_ && stopped_for >= stopped_hold_;
    const bool yielded = pedestrian_enabled_ && pedestrian_.holding(now);
    if (pedestrian_yielded_ && !yielded) {stopped_since_ = now; stopped = false;}
    pedestrian_yielded_ = yielded;
    if (pedestrian_enabled_ && !pedestrian_.fresh(now)) {stopped_since_.reset(); return;}
    if (pedestrian_enabled_ && pedestrian_.generation() > pedestrian_handled_ && stopped &&
      !busy_.load() && !pending_goal_ && mission_goal_msg_)
    {
      pedestrian_handled_ = pedestrian_.generation();
      const bool reverse = plan_ && !plan_->segments.empty() &&
        plan_->segments.at(segment_).front().velocity_mps < 0.0;
      start_planning(*mission_goal_msg_, reverse, pedestrian_handled_);
    }
    if (pending_goal_ && !busy_.load() && stopped) {
      const auto pending = *pending_goal_;
      const bool reverse = plan_ && !plan_->segments.empty() && plan_->segments.at(segment_).front().velocity_mps < 0.0;
      start_planning(pending, reverse);
    }
    // Check even at rest, before publishing a moving reference or advancing.
    if (plan_ && !pending_goal_ && !busy_.load() && !yielded) {check_tracking(now);}
    if (plan_ && !pending_goal_ && !busy_.load() && stopped && !yielded) {
      on_stopped(stopped_for);
    }
    if (yielded) {off_path_since_.reset();}
    if (!plan_) {return;}
    const auto & points = stop_points_.empty() ? plan_->segments.at(segment_) : stop_points_;
    if (same_reference(points, last_published_)) {return;}
    try {publish_pair(points); last_published_ = points;}
    catch (const std::exception & error) {status("planning error: reference rejected: " + std::string(error.what()));}
  }

  void publish_pair(const cv5::Segment & points)
  {
    validate_reference(points);
    std_msgs::msg::Header header;
    header.frame_id = frame_id_;
    header.stamp = get_clock()->now();
    agilex_msgs::msg::Trajectory trajectory;
    nav_msgs::msg::Path trailer;
    trajectory.header = trailer.header = header;
    trajectory.points.reserve(points.size());
    trailer.poses.reserve(points.size());
    for (const auto & p : points) {
      agilex_msgs::msg::TrajectoryPoint truck;
      truck.pose.position.x = p.truck_x;
      truck.pose.position.y = p.truck_y;
      truck.pose.orientation = quaternion_of(p.truck_yaw);
      truck.longitudinal_velocity_mps = static_cast<float>(p.velocity_mps);
      trajectory.points.push_back(truck);
      geometry_msgs::msg::PoseStamped pose;
      pose.header = header;
      pose.pose.position.x = p.trailer_x;
      pose.pose.position.y = p.trailer_y;
      pose.pose.orientation = quaternion_of(p.trailer_yaw);
      trailer.poses.push_back(pose);
    }
    trajectory_pub_->publish(trajectory);
    trailer_pub_->publish(trailer);
  }
  void publish_map()
  {
    const auto & grid = planner_->raster();
    nav_msgs::msg::OccupancyGrid message;
    message.header.frame_id = frame_id_;
    message.header.stamp = get_clock()->now();
    message.info.width = static_cast<std::uint32_t>(grid.width);
    message.info.height = static_cast<std::uint32_t>(grid.height);
    message.info.resolution = static_cast<float>(grid.resolution);
    message.info.origin.position.x = grid.origin_x;
    message.info.origin.position.y = grid.origin_y;
    message.info.origin.orientation = quaternion_of(grid.origin_yaw);
    message.data = grid.cells;
    grid_pub_->publish(message);
  }
  void publish_markers(const cv5::RobotPlan * result, const std::optional<cv5::GoalPose> & goal)
  {
    visualization_msgs::msg::MarkerArray array;
    const auto stamp = get_clock()->now();
    visualization_msgs::msg::Marker clear;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    clear.header.frame_id = frame_id_;
    array.markers.push_back(clear);
    auto strip = [&](const std::string & ns, int id, const std::vector<cv5::Point> & points,
        double red, double green, double blue, double width) {
        visualization_msgs::msg::Marker marker;
        marker.header.frame_id = frame_id_;
        marker.header.stamp = stamp;
        marker.ns = ns;
        marker.id = id;
        marker.type = visualization_msgs::msg::Marker::LINE_STRIP;
        marker.action = visualization_msgs::msg::Marker::ADD;
        marker.pose.orientation.w = 1.0;
        marker.scale.x = width;
        marker.color.r = static_cast<float>(red);
        marker.color.g = static_cast<float>(green);
        marker.color.b = static_cast<float>(blue);
        marker.color.a = 1.0f;
        for (const auto & p : points) {geometry_msgs::msg::Point point; point.x = p.first; point.y = p.second;
          point.z = 0.05; marker.points.push_back(point);}
        array.markers.push_back(std::move(marker));
      };
    const auto & yard = planner_->yard_map();
    int id = 0;
    for (const auto & space : yard.parking_spaces) {
      auto polygon = space.polygon;
      if (!polygon.empty()) {polygon.push_back(polygon.front());}
      const bool occupied = space.occupied || std::find(settings_.occupied_space_ids.begin(),
        settings_.occupied_space_ids.end(), space.id) != settings_.occupied_space_ids.end();
      const bool target = result && result->target_space_id == space.id;
      strip("parking_spaces", id++, polygon, target ? 1.0 : occupied ? 0.6 : 0.2,
        target ? 0.6 : occupied ? 0.1 : 0.4, occupied ? 0.1 : target ? 0.0 : 1.0, 0.03);
    }
    if (result) {
      int index = 0;
      for (const auto & segment : result->segments) {
        std::vector<cv5::Point> truck, trailer;
        for (const auto & p : segment) {truck.emplace_back(p.truck_x, p.truck_y); trailer.emplace_back(p.trailer_x, p.trailer_y);}
        const bool forward = segment.front().velocity_mps > 0.0;
        strip("v5_trailer_path", index, trailer, forward ? 0.1 : 0.9, forward ? 0.8 : 0.1, 0.1, 0.05);
        strip("v5_truck_path", index++, truck, 0.6, 0.6, 0.6, 0.02);
      }
      if (goal) {
        const auto & g = planner_->real_geometry();
        const double c = std::cos(goal->yaw), s = std::sin(goal->yaw);
        const double x1 = goal->x + (g.trailer_wheelbase - g.hitch_offset) * c;
        const double y1 = goal->y + (g.trailer_wheelbase - g.hitch_offset) * s;
        auto box = [&](double x, double y, double front, double rear, double width) {
            std::vector<cv5::Point> polygon;
            for (const auto & p : std::vector<cv5::Point>{{front, width / 2}, {front, -width / 2},
                {-rear, -width / 2}, {-rear, width / 2}, {front, width / 2}})
            {polygon.emplace_back(x + p.first * c - p.second * s, y + p.first * s + p.second * c);}
            return polygon;
          };
        strip("goal_footprint", 0, box(goal->x, goal->y, g.trailer_wheelbase + g.trailer_front_overhang,
          g.trailer_rear_overhang, g.trailer_width), 1.0, 1.0, 0.0, 0.03);
        strip("goal_footprint", 1, box(x1, y1, g.truck_wheelbase + g.truck_front_overhang,
          g.truck_rear_overhang, g.truck_width), 1.0, 1.0, 0.0, 0.03);
      }
    }
    markers_pub_->publish(array);
  }

  struct Completion
  {
    cv5::StartState start;
    std::uint64_t generation{};
    cv5::GoalPose goal;
    cv5::RobotPlan result;
    std::string error;
  };
  cv5::RobotGeometry robot_;
  cv5::Settings settings_;
  std::unique_ptr<cv5::RobotPlanner> planner_;
  std::unique_ptr<cv5::RobotPlanner> override_planner_;
  std::optional<cv5::CollisionException> override_;
  std::string stop_source_;
  std::optional<double> odometry_arrival_, trailer_arrival_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr override_status_pub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr override_sub_;
  bool pedestrian_enabled_{false}, pedestrian_yielded_{false};
  truck_hybrid_astar::PedestrianGate pedestrian_;
  std::uint64_t pedestrian_handled_{0}, pedestrian_search_{0};
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr pedestrian_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pedestrian_status_pub_;
  std::string frame_id_, last_status_, stop_reason_;
  double stopped_speed_{}, stopped_hold_{}, segment_tolerance_{}, goal_position_tolerance_{}, goal_yaw_tolerance_{};
  double stall_seconds_{}, deviation_limit_{};
  bool replan_on_miss_{}, collision_stop_map_{}, collision_stop_lidar_{}, stop_replans_{};
  int max_replans_{}, replans_{}, lidar_hit_scans_{};
  std::size_t segment_{};
  std::uint64_t generation_{};
  std::optional<nav_msgs::msg::Odometry> odometry_;
  std::optional<agilex_msgs::msg::TrailerState> trailer_state_;
  std::optional<double> steering_, stopped_since_, off_path_since_, obstacle_arrival_;
  std::optional<geometry_msgs::msg::PoseStamped> pending_goal_, mission_goal_msg_;
  std::optional<cv5::GoalPose> goal_;
  std::vector<cv5::Point> obstacle_points_;
  std::optional<std::int64_t> obstacle_stamp_, lidar_counted_stamp_;
  std::shared_ptr<cv5::RobotPlan> plan_;
  cv5::Segment stop_points_, last_published_;
  std::thread worker_;
  std::shared_ptr<std::atomic<bool>> cancel_;
  std::atomic<bool> busy_{false}, shutting_down_{false};
  std::mutex completion_mutex_;
  std::optional<Completion> completion_;
  rclcpp::Publisher<agilex_msgs::msg::Trajectory>::SharedPtr trajectory_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr trailer_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr grid_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_sub_;
  rclcpp::Subscription<agilex_msgs::msg::TrailerState>::SharedPtr trailer_sub_;
  rclcpp::Subscription<agilex_msgs::msg::SteeringReport>::SharedPtr steering_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr obstacles_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr map_stop_sub_, lidar_stop_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr parameter_callback_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<CppV5PlannerNode>();
    rclcpp::spin(node);
    node.reset();
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("cpp_v5_planner"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
