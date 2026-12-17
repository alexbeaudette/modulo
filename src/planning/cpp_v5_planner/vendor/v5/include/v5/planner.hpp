#pragma once

#include <chrono>
#include <functional>
#include <array>
#include <map>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace v5 {
constexpr double pi = 3.14159265358979323846;
constexpr double radians(double degrees) { return degrees * pi / 180.0; }

struct State { double x1{}, y1{}, psi1{}, psi2{}; };
struct Geometry {
  double truck_wheelbase{2.95}, hitch_offset{0.127}, trailer_wheelbase{8.0};
  double truck_width{2.49}, truck_front_overhang{1.35}, truck_rear_overhang{0.81};
  double trailer_width{2.54}, trailer_front_overhang{0.39}, trailer_rear_overhang{0.51};
  double collision_margin{0.10};
};
struct Limits {
  double steering{radians(30)}, articulation{radians(68.75)};
  double steering_per_metre{0.35}, stationary_steering_rate{radians(20)};
  double minimum_switch_distance{0.5}, replay_resolution{0.1};
  double body_sample_resolution{0.15};
  int obstacle_threshold{100};
};
struct Grid {
  int width{}, height{};
  double resolution{}, origin_x{}, origin_y{}, origin_yaw{};
  std::vector<std::int8_t> cells;
  bool occupied(double x, double y, int threshold) const;
  void validate() const;
};
struct ParkingGoal {
  double origin_x{}, origin_y{}, yaw{};
  double min_longitudinal{}, max_longitudinal{}, min_lateral{}, max_lateral{};
  double max_articulation{radians(10)}, yaw_tolerance{radians(7.5)};
  double max_steering{radians(30)};
  bool nominal_orientation{true}, require_yaw{true}, either_yaw{false};
  int arrival_direction{-1};
};
struct Control {
  double signed_distance{}, steering{}, stationary_seconds{};
  int direction{1};
  std::string stage;
};
struct Trajectory {
  State start;
  double initial_steering{};
  int start_direction{1};
  double initial_distance_since_switch{0.5};
  std::vector<Control> controls;
  std::vector<State> states;
};
struct TimingConfig {
  double forward_speed{1.0}, reverse_speed{1.0}, acceleration{0.5}, deceleration{0.5};
  double steering_rate{radians(20)}, lateral_acceleration{1.0};
};
struct TimedReference {
  std::vector<double> time, station, velocity, steering, interval_duration, acceleration, steering_rate;
  std::vector<int> direction;
  std::vector<std::size_t> stop_samples;
};
struct ReplayResult {
  bool valid{};
  std::string reason;
  std::size_t interval{};
  State terminal;
  double steering{}, distance_since_switch{}, peak_articulation{}, length{};
  int direction{1};
};
using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;
struct Config {
  double total_seconds{90}, lane_seconds{30}, direct_seconds{20}, fallback_seconds{30};
  std::uint64_t lane_expansions{20000}, fallback_expansions{200000};
  std::uint32_t seed{0};
  bool enable_lane{true}, enable_direct{true}, enable_fallback{true};
  bool enable_refinement{true};
  double lane_heuristic_weight{2.5}, lane_steering_magnitude_weight{1.0};
  std::string circulation_strategy{"global"};
  std::string bay_kind{"directed"};
  std::size_t direct_max_evaluations{8000}, direct_evaluations_per_seed{160};
  std::string start_recovery{"off"}, parallel_policy{"coupled_then_staged"}, lane_failure_policy{"fail"};
  double recovery_seconds{10.0}, parallel_coupled_seconds{40.0};
  std::uint64_t recovery_expansions{4000}, parallel_expansions{200000};
  // Explicit standalone execution-order treatment; request files retain source policy.
  std::string parallel_schedule{"source"};
  // AgileX's robot-scale direct-first policy is opt-in. Standalone defaults
  // retain the qualified yard treatment unchanged.
  bool agilex_direct_policy{false};
  bool prefer_reverse_entry{false};
  double direct_longer_seconds{0}, direct_residual_step{0.1};
  int direct_clearance_samples{4};
  std::vector<double> direct_seed_steering_deg{25.0};
  std::string direct_section_steering{"stop"};
  std::size_t direct_max_valid_candidates{1};
  double direct_quality_seconds{2.0}, direct_distance_tolerance{5.0};
};
struct RoadRegion {
  std::string id, kind, axis;
  double min_x{}, max_x{}, min_y{}, max_y{};
};
struct ParkingSpace {
  std::string id, family;
  std::vector<std::pair<double,double>> polygon;
  bool occupied{};
};
struct WestAislePolicy {
  bool enabled{false};
  double min_x{}, max_x{}, min_y{}, max_y{};
  std::vector<std::pair<double,double>> junction_y_ranges;
};
struct Request {
  Geometry geometry;
  Limits limits;
  TimingConfig timing;
  Config config;
  Grid physical_grid, transit_grid, parking_grid;
  ParkingGoal goal;
  State start;
  double initial_steering{};
  int start_direction{1};
  double initial_distance_since_switch{0.5};
  std::string case_id;
  std::vector<RoadRegion> roads;
  std::vector<ParkingSpace> spaces;
  std::string target_space;
  double final_manoeuvre_radius_m{-1.0};
  WestAislePolicy lane_policy;
  std::function<bool()> cancel_requested;
};
struct Approach {
  State state;
  double steering{}, length{}, backoff{8.0};
  // Three coarse goal-out seed sections, not executable rate-feasible controls.
  std::vector<Control> exit_controls;
  bool lane_setup{true};
  State goal_state;
  int arrival_direction{-1};
  double longitudinal_tolerance{3.0}, lateral_tolerance{1.5};
  double yaw_tolerance{radians(10)}, max_articulation{radians(20)};
  bool source_anchor_explicit{false};
  State source_anchor;
  std::vector<std::array<std::int64_t,4>> excluded_buckets;
  double bucket_m{1.0}, bucket_rad{radians(7.5)};
  // Optional diagnostic/treatment handoff match; negative retains source V5.
  double articulation_tolerance{-1.0};
};
struct StageMetrics {
  std::string name, reason;
  double seconds{};
  std::uint64_t expansions{}, evaluations{}, generated{}, rejected{};
  std::map<std::string,std::uint64_t> counters;
};
// Bounded diagnostic evidence for a rejected normal-direct candidate. These
// records are never accepted references and contain no filesystem behavior.
struct DirectSolveDiagnostic {
  std::string phase;
  std::size_t nfev{}, maximum_nfev{}, first_ftol_nfev{}, first_xtol_nfev{}, first_gtol_nfev{};
  double last_relative_reduction{}, last_reduction_ratio{}, last_step_norm{}, last_x_norm{}, last_scaled_gradient{};
};
struct DirectCandidateDiagnostic {
  std::string family, phase;
  std::size_t seed_rank{};
  State goal_state;
  int arrival_direction{};
  std::vector<double> parameters;
  std::size_t coarse_nfev{}, polish_nfev{}, coarse_remaining{}, polish_remaining{};
  double seam_position_error{}, seam_yaw_error{};
  ReplayResult rejection;
  State predecessor;
  bool has_failing_control{};
  Control failing_control;
  std::vector<DirectSolveDiagnostic> solve_diagnostics;
};
struct SearchResult {
  bool success{};
  std::string reason;
  Trajectory trajectory;
  StageMetrics metrics;
  std::vector<DirectCandidateDiagnostic> direct_diagnostics;
};
struct PlanResult {
  bool success{};
  std::string reason;
  std::string implementation{"v5_standalone_cpp"};
  bool v5_parity_qualified{false};
  double seconds{};
  Trajectory trajectory;
  TimedReference reference;
  ReplayResult replay;
  std::vector<StageMetrics> stages;
};

// Thread-local request cancellation; no shared mutable mission state.
bool cancellation_requested();
double wrap_to_pi(double value);
std::pair<double, double> trailer_axle(const State&, const Geometry&);
State propagate(const State&, double steering, double signed_distance, const Geometry&);
bool state_valid(const State&, const Geometry&, const Grid&, const Limits&, std::string* reason = nullptr);
bool goal_contains(const State&, double steering, int direction, const Geometry&, const ParkingGoal&);
ReplayResult replay(Trajectory&, const Geometry&, const Grid&, const Limits&,
                    const ParkingGoal* goal = nullptr, const Grid* transit = nullptr,
                    const Grid* parking = nullptr);
TimedReference time_parameterize(const Trajectory&, const Geometry&, const TimingConfig&);
std::vector<std::string> timing_violations(const TimedReference&, const TimingConfig&);
std::vector<Approach> generate_approaches(const Request&, Deadline, StageMetrics&);
SearchResult direct_connect(const Request&, const State&, double steering, int direction,
                            double distance_since_switch, Deadline,
                            const std::vector<Approach>&);
SearchResult search_lane(const Request&, const State&, double steering, int direction,
                         double distance_since_switch, const std::vector<Approach>&, Deadline);
SearchResult search_parking(const Request&, const State&, double steering, int direction,
                            double distance_since_switch, Deadline);
SearchResult search_recovery(const Request&, const State&, double steering, int direction,
                             double distance_since_switch, const std::vector<Approach>&, Deadline);
SearchResult search_parallel(const Request&, const State&, double steering, int direction,
                             double distance_since_switch, const std::vector<Approach>&, Deadline,
                             double allocation_seconds=-1.0);
SearchResult search_regional_lane(const Request&, const State&, double steering, int direction,
                                  double distance_since_switch, const std::vector<Approach>&, Deadline);
std::vector<Approach> parallel_circulation_approaches(const Request&, Deadline);
PlanResult plan(const Request&);
void validate_request(const Request&);
Request read_request(const std::string& path);
void write_result(const std::string& prefix, const Request&, const PlanResult&);
}  // namespace v5
