#pragma once

#include <v5/planner.hpp>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cpp_v5_planner {
using Point = std::pair<double, double>;
using Polygon = std::vector<Point>;
struct ParkingSpace {
  std::string id;
  Polygon polygon;
  bool occupied{false};
  std::string parking_type;
  int arrival_direction{0};
  std::optional<double> entry_yaw_rad{};  // from the aisle toward the back of the bay
};
struct YardMap {
  std::vector<Polygon> drivable;
  std::vector<ParkingSpace> parking_spaces;
  std::vector<Polygon> obstacles;
  std::string source;
};
bool point_in_polygon(double x, double y, const Polygon& polygon);
YardMap load_lanelet2_map(const std::string& path);
YardMap parse_lanelet2_osm(const std::string& xml, const std::string& source = "");
v5::Grid rasterize(const YardMap&, double resolution, double padding = 1.0,
                   const std::vector<std::string>& occupied_space_ids = {});

struct RobotGeometry {
  double truck_wheelbase{.65}, hitch_behind_rear_axle{.28}, trailer_wheelbase{2.82};
  double truck_width{.74}, truck_front_overhang{.30}, truck_rear_overhang{.15};
  double trailer_width{.62}, trailer_front_overhang{.395}, trailer_rear_overhang{.46};
  double collision_margin{.10};
  v5::Geometry planner_geometry(double scale = 1.0) const;
};
struct Settings {
  double maximum_steering_rad{v5::radians(21)}, maximum_articulation_rad{v5::radians(80)};
  double maximum_forward_speed_mps{.3}, maximum_reverse_speed_mps{.3};
  double maximum_acceleration_mps2{.25}, maximum_deceleration_mps2{.25};
  // <=0 disables the lateral acceleration limit (same public parameter convention).
  double maximum_lateral_acceleration_mps2{.35}, minimum_reference_speed_mps{.1};
  double grid_resolution_m{.05}, map_padding_m{1.0}, body_sample_resolution_m{.05};
  int arrival_direction{0};
  double goal_front_margin_m{.15}, goal_rear_margin_m{.15};
  double goal_left_margin_m{.10}, goal_right_margin_m{.10};
  double goal_maximum_trailer_yaw_error_rad{v5::radians(3)};
  double goal_maximum_articulation_rad{v5::radians(8)}, total_seconds{180};
  int random_seed{0};
  std::string direct_section_steering{"stop"};
  double reference_trailer_wheelbase_m{8.0};
  std::vector<std::string> occupied_space_ids;
  bool lane_stage{false};
  bool prefer_reverse_entry{false};
  double direct_time_budget_s{80.0};
  int direct_clearance_samples{12};
  double direct_rollout_step_m{.35};
  std::vector<double> direct_seed_steering_deg{21., 15.};
  double direct_three_gear_s{60.0};
  int direct_evaluations{20000};
  double fallback_time_budget_s{150.0};
  int fallback_expansions{500000};
  void validate() const;
};
struct StartState {
  double x{}, y{}, yaw{}, hitch_angle{}, steering{};
  bool arrived_in_reverse{false};
};
struct GoalPose {double x{}, y{}, yaw{};};
struct ReferenceSample {
  double truck_x{}, truck_y{}, truck_yaw{}, trailer_x{}, trailer_y{}, trailer_yaw{}, velocity_mps{};
};
using Segment = std::vector<ReferenceSample>;
struct RobotPlan {
  bool success{false}, already_at_goal{false};
  std::string failure_reason, solved_by;
  double runtime_seconds{};
  std::string target_space_id;
  int arrival_direction{};
  std::vector<v5::State> states;
  std::vector<int> directions;
  std::vector<double> velocity_mps;
  std::vector<Segment> segments;
  v5::PlanResult native_result;
  std::string summary() const;
};

class RobotPlanner {
public:
  RobotPlanner(YardMap map, RobotGeometry robot = {}, Settings settings = {});
  const YardMap& yard_map() const { return map_; }
  const v5::Grid& raster() const { return raster_; }
  const v5::Geometry& real_geometry() const { return real_geometry_; }
  const Settings& settings() const { return settings_; }
  // Apply only to a disposable planner copy, never the saved map.
  void ignore_map_cells(const std::vector<std::size_t>& cells);
  // Overlay after static-map exceptions, so person occupancy always wins.
  void block_map_boxes(const std::vector<std::array<double, 4>>& boxes);
  double scale() const { return scale_; }
  v5::State start_state(const StartState&) const;
  v5::State goal_state(const GoalPose&) const;
  const ParkingSpace* target_space(const GoalPose&) const;
  v5::Request request(const StartState&, const GoalPose&, std::function<bool()> cancel_requested = {}) const;
  RobotPlan plan(const StartState&, const GoalPose&, std::function<bool()> cancel_requested = {}) const;
private:
  YardMap map_;
  RobotGeometry robot_;
  Settings settings_;
  double scale_{};
  v5::Geometry geometry_, real_geometry_;
  v5::Grid raster_, scaled_grid_;
};

std::vector<Segment> build_segments(const std::vector<v5::State>& states,
    const std::vector<int>& directions, const std::vector<double>& velocity,
    const v5::Geometry&, double minimum_speed_mps, double maximum_speed_mps,
    double minimum_step_m = 1e-4);
struct SegmentProgress {
  double to_end_m{}, to_start_m{}, along_to_end_m{};
  bool at_end(double arrival_tolerance_m) const;
};
SegmentProgress segment_progress(const Segment&, double x, double y, double tangent_chord_m = .05);
double path_deviation(const Segment&, double trailer_x, double trailer_y);
std::vector<v5::State> predicted_states(const v5::State&, double steering, double travel,
    const v5::Geometry&, double step = .05);
std::pair<int,int> footprint_point_counts(const v5::State&, const v5::Geometry&, const std::vector<Point>&);
struct CollisionHit {double distance{}; std::string body;};
// A fixed, local exception. LiDAR matches allow 10 cm of scan noise; they
// cannot identify objects that later occupy the same location.
struct CollisionException {
  std::string source;
  std::vector<std::size_t> map_cells;
  std::vector<Point> lidar_points;
  double expires_at{}, travelled_m{};
  Point previous_position{};
  bool empty() const {return map_cells.empty() && lidar_points.empty();}
  bool advance(double now, Point position);  // false after 30 s or 1 m travel
  void filter(std::vector<Point>& points) const;
};
CollisionException capture_collision(const std::vector<v5::State>& states,
    const v5::Geometry&, const v5::Grid&, const std::vector<Point>&,
    const std::string& source, double now, Point position);
std::map<std::string, CollisionHit> collisions_ahead(const std::vector<v5::State>&,
    const v5::Geometry&, const v5::Grid* checker = nullptr,
    const std::vector<Point>* points = nullptr, int min_points = 3);
Segment stop_reference(const Segment&, double trailer_x, double trailer_y, int samples = 6);
std::pair<double,double> goal_error(const GoalPose&, double trailer_x, double trailer_y, double trailer_yaw);
std::string stopped_action(const SegmentProgress&, bool last_segment, double arrival_tolerance_m,
                           bool stalled, bool goal_within_tolerance);
}  // namespace cpp_v5_planner
