#ifndef AWTT_PLANNER_C_API_H_
#define AWTT_PLANNER_C_API_H_
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Independent baseline build identity and thread-local last-plan numerical work.
 * Flags bit 0: native endpoint fitting plus goal-region-aware heuristic. */
unsigned int awtt_baseline_feature_flags(void);
int awtt_baseline_endpoint_refinement_enabled(void);
double awtt_baseline_articulation_buffer_rad(void);
double awtt_baseline_planning_articulation_margin_rad(void);
double awtt_baseline_optimizer_articulation_margin_rad(void);
void awtt_baseline_last_refinement_rejections(uint64_t *goal_candidates,
    uint64_t *physical_rejections, uint64_t *terminal_rejections, uint64_t *deadline_calls);
void awtt_baseline_last_refinement_stats(uint64_t *attempts, uint64_t *evaluations,
                                        uint64_t *valid_suffixes);

/*
 * Stable C interface for the standalone truck-trailer planner.
 *
 * Occupancy data contains width * height row-major int8 cells. A cell is an
 * obstacle when it is negative or >= obstacle_threshold.
 */
typedef struct AwttPlanRequest
{
  int width;
  int height;
  double resolution;
  double origin_x;
  double origin_y;
  double origin_yaw;
  const signed char * data;

  double start_x;
  double start_y;
  double start_yaw;
  double start_trailer_yaw;
  double goal_x;
  double goal_y;
  double goal_yaw;
  double goal_trailer_yaw;

  double tractor_wheel_base;
  double tractor_width;
  double tractor_front_overhang;
  double tractor_rear_overhang;
  double trailer_wheel_base;
  double trailer_width;
  double trailer_front_overhang;
  double trailer_rear_overhang;
  double tractor_base2hinge;
  double collision_margin;

  double xy_resolution;
  int theta_size;
  int trailer_theta_size;
  double time_limit_ms;
  double step_length;
  int turning_steps;
  double max_steering_angle_rad;
  int use_back;
  int only_behind_solutions;
  double max_articulation_angle;
  double body_sample_resolution;
  int obstacle_threshold;
  int use_constrained_heuristic;
  int use_unconstrained_heuristic;
  int use_reeds_shepp_shot;
  int use_hybrid_astar_fallback;
  int require_reverse_rs_when_goal_behind;
  double min_reverse_ratio_for_rs_shot;
  double reeds_shepp_shot_distance;
  double reeds_shepp_shot_step;
  int reeds_shepp_shot_interval;
  double lateral_goal_range;
  double longitudinal_goal_range;
  double angle_goal_range;
  double trailer_angle_goal_range;
  double distance_heuristic_weight;
  double curve_weight;
  double reverse_weight;
  int prefer_reverse_when_goal_behind;
  double forward_penalty_when_goal_behind;
  double steering_change_weight;
  double direction_change_weight;
  double trailer_yaw_weight;
} AwttPlanRequest;

/*
 * states:         state_count rows of [x, y, yaw, trailer_yaw, is_back]
 * actions:        action_count rows of [direction, normalized_steering]
 * debug_expanded: debug_expanded_count rows in the same format as states
 * debug_edges:    debug_edge_count rows of
 *                 [from_x, from_y, from_yaw, from_trailer_yaw,
 *                  to_x, to_y, to_yaw, to_trailer_yaw, is_back]
 */
typedef struct AwttPlanResult
{
  int success;
  int expanded;
  double elapsed_sec;
  int state_count;
  int action_count;
  int debug_expanded_count;
  int debug_edge_count;
  double * states;
  double * actions;
  double * debug_expanded;
  double * debug_edges;
  char * message;
} AwttPlanResult;

#define AWTT_PLANNER_API_VERSION_V2 2u
typedef struct AwttPlanRequestV2
{
  uint32_t struct_size;
  uint32_t api_version;
  AwttPlanRequest base;
  double start_steering_rad;
  int start_direction;
  int goal_direction;
  uint64_t max_expansions;
  double propagation_resolution_m;
  int adaptive_primitives;
  double primitive_far_length_m;
  double primitive_medium_length_m;
  double primitive_near_length_m;
  double primitive_far_distance_m;
  double primitive_near_distance_m;
  double adaptive_clearance_threshold_m;
  double adaptive_articulation_threshold_rad;
  int direction_aware_dominance;
  int rs_heuristic_cache;
  int rs_prefilter_enabled;
  double rs_prefilter_resolution_m;
  int collision_cascade;
  int final_replay_required;
  int automatic_restart;
  int goal_region_enabled;
  double parking_origin_x;
  double parking_origin_y;
  double parking_yaw;
  double parking_min_longitudinal;
  double parking_max_longitudinal;
  double parking_min_lateral;
  double parking_max_lateral;
  int parking_nominal_orientation;
  double parking_max_abs_articulation;
  int parking_require_trailer_yaw;
  double parking_trailer_yaw_tolerance;
  double parking_max_abs_steering;
  int use_forward;
  int use_straight_shot;
  uint64_t debug_record_cap;
  int use_articulated_heuristic_guidance;
  double trailer_position_heuristic_weight;
  double truck_yaw_heuristic_weight;
  double trailer_goal_yaw_heuristic_weight;
  double terminal_direction_heuristic_weight;
  int near_goal_steering_refinement;
  double near_goal_refinement_distance_m;
  int near_goal_turning_steps;
  int multi_radius_rs_connectors;
  double maximum_steering_change_per_metre;
  double steering_bin_width_rad;
  int adaptive_steering_selection;
  double adaptive_steering_grid_rad;
  int adaptive_steering_local_steps;
  int steering_target_count;
  const double * steering_targets_rad;
} AwttPlanRequestV2;

typedef struct AwttPlanResultV2
{
  uint32_t struct_size;
  uint32_t api_version;
  AwttPlanResult base;
  int control_count;
  double * controls; /* rows: signed_distance_m, steering_rad */
  uint64_t queue_pops;
  uint64_t stale_pops;
  uint64_t processed_expansions;
  uint64_t generated_actions;
  uint64_t valid_successors;
  uint64_t admitted_nodes;
  uint64_t peak_open_size;
  uint64_t straight_attempts;
  uint64_t rs_generated;
  uint64_t rs_screened_out;
  uint64_t rs_screen_passes;
  uint64_t rs_screen_uncertain;
  uint64_t rs_full_replays;
  uint64_t rs_rejected;
  uint64_t rs_cache_queries;
  uint64_t rs_cache_hits;
  uint64_t rs_cache_misses;
  uint64_t collision_queries;
  uint64_t collision_broad_phase_queries;
  uint64_t collision_broad_phase_hits;
  uint64_t collision_broad_phase_misses;
  uint64_t collision_broad_phase_circle_queries;
  uint64_t exact_footprint_checks;
  uint64_t exact_collisions;
  int final_replay_valid;
  int steering_rate_evaluated;
  int minimum_switch_distance_evaluated;
  char * retained_branch_label;
  uint32_t consumed_request_struct_size;
  uint64_t duplicate_rate_saturated_actions;
  double maximum_observed_steering_change_per_metre;
} AwttPlanResultV2;

int awtt_plan(const AwttPlanRequest * request, AwttPlanResult * result);
void awtt_free_result(AwttPlanResult * result);
int awtt_plan_v2(const AwttPlanRequestV2 * request, AwttPlanResultV2 * result);
void awtt_free_result_v2(AwttPlanResultV2 * result);

#define AWTT_PLANNER_API_VERSION_V3 3u
enum AwttGridDistanceStatusV3
{
  AWTT_GATE_REACHABLE_V3 = 0,
  AWTT_GATE_UNREACHABLE_V3 = 1,
  AWTT_GATE_UNAVAILABLE_V3 = 2,
  AWTT_GATE_OUTSIDE_V3 = 3,
  AWTT_GATE_GOAL_BLOCKED_V3 = 4
};

typedef struct AwttCandidateV3
{
  uint32_t struct_size;
  uint32_t api_version;
  uint64_t candidate_id;
  uint64_t processed_expansions;
  double x;
  double y;
  double yaw;
  double trailer_yaw;
  double incoming_steering_rad;
  int incoming_direction;
  int gate_status;
  double gate_distance_m;
  double remaining_ms;
} AwttCandidateV3;

/* controls is caller-owned preallocated storage containing rows of
 * [signed_distance_m, applied_steering_rad]. Return 1 to propose, 0 to reject,
 * or a negative value on callback error. */
typedef struct AwttCandidateSuffixV3
{
  uint32_t struct_size;
  uint32_t api_version;
  int control_capacity;
  int control_count;
  double * controls;
  int family_id;
  int variant_id;
  int seed_id;
} AwttCandidateSuffixV3;

typedef int (*AwttCandidateCallbackV3)(
  const AwttCandidateV3 * candidate, AwttCandidateSuffixV3 * suffix, void * user_data);

typedef struct AwttPlanRequestV3
{
  uint32_t struct_size;
  uint32_t api_version;
  AwttPlanRequestV2 base;
  int direct_goal_gate_enabled;
  double direct_goal_dijkstra_distance_m;
  double direct_goal_gate_clearance_radius_m;
  uint64_t candidate_min_expansion_interval;
  uint64_t candidate_fallback_expansion_interval;
  uint64_t candidate_max_attempts;
  double candidate_attempt_time_limit_ms;
  double candidate_total_time_limit_ms;
  double ordinary_search_reserve_ms;
  int callback_control_capacity;
  AwttCandidateCallbackV3 candidate_callback;
  void * candidate_user_data;
  /* Optional search guidance: guidance_pose_count rows of
     (x, y, yaw, cost_to_goal_m). Zero keeps the goal-directed heuristic. */
  int guidance_pose_count;
  const double * guidance_poses;
  double guidance_yaw_weight_m;
  double guidance_heuristic_weight;
  /* 0 = unrestricted; +1/-1 = required gear of the first nonzero motion. */
  int first_motion_direction;
  /* Nonzero: parking trailer-yaw tolerance measured to the nearer facing. */
  int parking_trailer_yaw_either_polarity;
  /* Optional soft traversal costs: traversal_cost_count is 0 or width*height
     (costmap order, extra cost per metre); clearance gap cost per metre is
     clearance_gap_weight at zero gap, fading out at clearance_gap_m. */
  int traversal_cost_count;
  const float * traversal_cost;
  double clearance_gap_m;
  double clearance_gap_weight;
  /* > 0: guidance uses a (cell, heading) route field with arcs of this
     radius on a guidance_cell_m grid instead of per-heading grid fields. */
  double guidance_turn_radius_m;
  double guidance_cell_m;
} AwttPlanRequestV3;

typedef struct AwttPlanResultV3
{
  uint32_t struct_size;
  uint32_t api_version;
  AwttPlanResultV2 base;
  uint64_t gate_queries;
  uint64_t gate_reachable;
  uint64_t gate_unreachable;
  uint64_t gate_unavailable;
  uint64_t gate_outside;
  uint64_t gate_goal_blocked;
  uint64_t candidate_callbacks;
  uint64_t candidate_callback_rejected;
  uint64_t candidate_callback_errors;
  uint64_t candidate_suffix_invalid;
  uint64_t candidate_suffix_accepted;
} AwttPlanResultV3;

int awtt_plan_v3(const AwttPlanRequestV3 * request, AwttPlanResultV3 * result);
void awtt_free_result_v3(AwttPlanResultV3 * result);

/* Opt-in switch-history contract. The result remains V3 and is released with
 * awtt_free_result_v3. Existing request layouts and defaults are unchanged. */
#define AWTT_PLANNER_API_VERSION_V4 4u
typedef struct AwttPlanRequestV4
{
  uint32_t struct_size;
  uint32_t api_version;
  AwttPlanRequestV3 base;
  /* Both distances must be finite and nonnegative. start_direction must be
   * +1 or -1; the caller resolves an unspecified/mature root explicitly. */
  double minimum_direction_switch_distance_m;
  double initial_distance_since_switch_m;
} AwttPlanRequestV4;
int awtt_plan_v4(const AwttPlanRequestV4 * request, AwttPlanResultV3 * result);
/* Optional passive dataset capture. Existing request/result ABI is unchanged. */
int awtt_plan_v3_with_trace(const AwttPlanRequestV3 * request, AwttPlanResultV3 * result,
                          uint64_t event_cap, char **trace_json);
void awtt_free_trace(char *trace_json);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* AWTT_PLANNER_C_API_H_ */
