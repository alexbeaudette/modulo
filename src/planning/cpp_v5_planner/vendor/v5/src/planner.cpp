#include "v5/planner.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <set>

namespace v5 {
namespace { thread_local const std::function<bool()>* active_cancel=nullptr; }
bool cancellation_requested() { return active_cancel && *active_cancel && (*active_cancel)(); }
namespace {
double elapsed(Deadline start) { return std::chrono::duration<double>(Clock::now()-start).count(); }
Deadline bounded(Deadline outer, double seconds) {
  return std::min(outer, Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds)));
}
bool finite_state(const State& s) {
  return std::isfinite(s.x1) && std::isfinite(s.y1) && std::isfinite(s.psi1) && std::isfinite(s.psi2);
}
double state_error(const State& a, const State& b) {
  return std::max({std::hypot(a.x1-b.x1,a.y1-b.y1),std::abs(wrap_to_pi(a.psi1-b.psi1)),
                   std::abs(wrap_to_pi(a.psi2-b.psi2))});
}
bool same_grid_frame(const Grid& a,const Grid& b) {
  return a.width==b.width && a.height==b.height && a.resolution==b.resolution &&
      a.origin_x==b.origin_x && a.origin_y==b.origin_y && a.origin_yaw==b.origin_yaw;
}
void append(Trajectory& into, const Trajectory& suffix) {
  const State end=into.states.empty()?into.start:into.states.back();
  const double steering=into.controls.empty()?into.initial_steering:into.controls.back().steering;
  const int direction=into.controls.empty()?into.start_direction:into.controls.back().direction;
  if(state_error(end,suffix.start)>1e-9 || std::abs(steering-suffix.initial_steering)>1e-9 ||
      direction!=suffix.start_direction) throw std::runtime_error("stage_boundary_discontinuity");
  into.controls.insert(into.controls.end(),suffix.controls.begin(),suffix.controls.end());
  if(!suffix.states.empty()) into.states.insert(into.states.end(),suffix.states.begin()+1,suffix.states.end());
}

// A conservative port of the existing refinement contract: shorten explicit
// stationary steering only when the following moving interval can absorb the
// same target at the permitted spatial rate. Every proposal is independently
// reconstructed, replayed and checked against the unchanged final goal/maps.
void refine(const Request& request, Trajectory& trajectory, Deadline deadline, double replay_seconds,
            StageMetrics& metrics) {
  const auto started=Clock::now();
  metrics.name="refinement";
  for(std::size_t i=0;i+1<trajectory.controls.size() && (!cancellation_requested()&&Clock::now()<deadline);++i) {
    const auto& stop=trajectory.controls[i];
    const auto& next=trajectory.controls[i+1];
    if(stop.signed_distance!=0 || next.signed_distance==0 || stop.stage!=next.stage) continue;
    // A proposal is a complete replay, so starting one without enough measured
    // validation time can discard an otherwise valid reference at the deadline.
    if(std::chrono::duration<double>(deadline-Clock::now()).count()<=1.25*replay_seconds) {
      metrics.reason="validation_reserve";break;
    }
    auto proposal=trajectory;
    proposal.controls.erase(proposal.controls.begin()+static_cast<std::ptrdiff_t>(i));
    proposal.states.clear();
    ++metrics.generated;
    const auto proposal_started=Clock::now();
    const auto audit=replay(proposal,request.geometry,request.physical_grid,request.limits,
                             &request.goal,&request.transit_grid,&request.parking_grid);
    replay_seconds=std::max(replay_seconds,elapsed(proposal_started));
    if(audit.valid) { trajectory=std::move(proposal); if(i) --i; }
    else ++metrics.rejected;
  }
  metrics.seconds=elapsed(started);
}
}  // namespace

void validate_request(const Request& r) {
  r.physical_grid.validate(); r.transit_grid.validate(); r.parking_grid.validate();
  if(!same_grid_frame(r.physical_grid,r.transit_grid) || !same_grid_frame(r.physical_grid,r.parking_grid))
    throw std::invalid_argument("all grids must use the same dimensions and frame");
  const auto& g=r.geometry; const auto& l=r.limits; const auto& c=r.config; const auto& p=r.goal;
  for(double v:{g.truck_wheelbase,g.trailer_wheelbase,g.truck_width,g.truck_front_overhang,
      g.truck_rear_overhang,g.trailer_width,g.trailer_front_overhang,g.trailer_rear_overhang,
      l.steering,l.articulation,l.steering_per_metre,l.stationary_steering_rate,l.replay_resolution,
      l.body_sample_resolution,c.total_seconds,c.lane_seconds,c.direct_seconds,c.fallback_seconds,
      c.lane_heuristic_weight,r.timing.forward_speed,r.timing.reverse_speed,r.timing.acceleration,
      r.timing.deceleration,r.timing.steering_rate,p.max_articulation,
      p.max_steering,p.yaw_tolerance})
    if(!std::isfinite(v) || v<=0) throw std::invalid_argument("positive configuration value is invalid");
  for(double v:{g.collision_margin,l.minimum_switch_distance,r.initial_distance_since_switch,r.timing.lateral_acceleration,
      c.lane_steering_magnitude_weight})
    if(!std::isfinite(v)||v<0) throw std::invalid_argument("nonnegative configuration value is invalid");
  if(l.steering>=pi/2 || l.articulation>=pi || p.max_articulation>l.articulation || p.max_steering>l.steering)
    throw std::invalid_argument("angular limits are inconsistent");
  if(!std::isfinite(g.hitch_offset)) throw std::invalid_argument("nonfinite_hitch_offset");
  if(!std::isfinite(c.direct_longer_seconds)||c.direct_longer_seconds<0 ||
     !std::isfinite(c.direct_residual_step)||c.direct_residual_step<=0 ||
     c.direct_clearance_samples<1||c.direct_clearance_samples>1000 ||
     !c.direct_max_valid_candidates||!std::isfinite(c.direct_quality_seconds)||c.direct_quality_seconds<0 ||
     !std::isfinite(c.direct_distance_tolerance)||c.direct_distance_tolerance<0 ||
     (c.direct_section_steering!="stop"&&c.direct_section_steering!="ramp")||c.direct_seed_steering_deg.empty())
    throw std::invalid_argument("invalid_agilex_direct_configuration");
  for(double angle:c.direct_seed_steering_deg)
    if(!std::isfinite(angle)||angle<=0||angle>=90) throw std::invalid_argument("invalid_direct_seed_angle");
  const double clock_limit=std::chrono::duration<double>(Clock::duration::max()).count()/4;
  for(double seconds:{c.total_seconds,c.lane_seconds,c.direct_seconds,c.fallback_seconds})
    if(seconds>clock_limit) throw std::invalid_argument("time budget exceeds clock representation");
  const double maximum_section=std::max(60.0,3*g.trailer_wheelbase);
  if(maximum_section/l.replay_resolution>static_cast<double>(std::numeric_limits<int>::max())-1)
    throw std::invalid_argument("propagation sample count exceeds representation");
  for(double span:{g.truck_wheelbase+g.truck_front_overhang+g.truck_rear_overhang+2*g.collision_margin,
      g.trailer_wheelbase+g.trailer_front_overhang+g.trailer_rear_overhang+2*g.collision_margin,
      g.truck_width+2*g.collision_margin,g.trailer_width+2*g.collision_margin})
    if(!std::isfinite(span) || span/std::max(0.05,l.body_sample_resolution)>static_cast<double>(std::numeric_limits<int>::max())-1)
      throw std::invalid_argument("body sample count exceeds representation");
  if(!finite_state(r.start) || !std::isfinite(r.initial_steering) || std::abs(r.initial_steering)>l.steering+1e-12)
    throw std::invalid_argument("invalid initial state or steering");
  if((r.start_direction!=1&&r.start_direction!=-1) || (p.arrival_direction!=0&&p.arrival_direction!=1&&p.arrival_direction!=-1))
    throw std::invalid_argument("directions must be explicit +1/-1 (goal may be 0 for either)");
  for(double v:{p.origin_x,p.origin_y,p.yaw,p.min_longitudinal,p.max_longitudinal,p.min_lateral,p.max_lateral})
    if(!std::isfinite(v)) throw std::invalid_argument("nonfinite parking envelope");
  if(p.min_longitudinal>=p.max_longitudinal||p.min_lateral>=p.max_lateral)
    throw std::invalid_argument("empty parking envelope");
  if(l.obstacle_threshold<1||l.obstacle_threshold>100 || !c.lane_expansions || !c.fallback_expansions ||
      !c.direct_max_evaluations || !c.direct_evaluations_per_seed)
    throw std::invalid_argument("invalid occupancy threshold or work budget");
  if(c.circulation_strategy!="global"&&c.circulation_strategy!="regional"&&c.circulation_strategy!="auto")
    throw std::invalid_argument("unsupported_circulation_strategy:"+c.circulation_strategy);
  const bool coupled_parallel=c.bay_kind=="parallel"&&c.enable_lane&&c.enable_direct&&c.enable_fallback;
  if(c.circulation_strategy=="regional"&&r.roads.empty()&&!coupled_parallel)
    throw std::invalid_argument("regional_road_metadata_missing");
  if(c.bay_kind!="directed"&&c.bay_kind!="parallel") throw std::invalid_argument("unsupported_bay_policy:"+c.bay_kind);
  if(c.start_recovery!="off"&&c.start_recovery!="aisles"&&c.start_recovery!="aisles_then_empty_spaces")
    throw std::invalid_argument("unsupported_start_recovery:"+c.start_recovery);
  if(c.lane_failure_policy!="fail"&&c.lane_failure_policy!="plan_from_start")
    throw std::invalid_argument("unsupported_lane_failure_policy:"+c.lane_failure_policy);
  if(c.parallel_policy!="coupled"&&c.parallel_policy!="coupled_then_staged")
    throw std::invalid_argument("unsupported_parallel_policy:"+c.parallel_policy);
  if(c.parallel_schedule!="source"&&c.parallel_schedule!="staged-first")
    throw std::invalid_argument("unsupported_parallel_schedule:"+c.parallel_schedule);
  for(double seconds:{c.recovery_seconds,c.parallel_coupled_seconds})
    if(!std::isfinite(seconds)||seconds<=0||seconds>clock_limit) throw std::invalid_argument("invalid_policy_time_budget");
  if(!c.recovery_expansions||!c.parallel_expansions) throw std::invalid_argument("invalid_policy_expansion_budget");
  if(!std::isfinite(r.final_manoeuvre_radius_m)||r.final_manoeuvre_radius_m==0 ||
      (r.final_manoeuvre_radius_m<0&&r.final_manoeuvre_radius_m!=-1))
    throw std::invalid_argument("invalid_final_manoeuvre_radius");
  if(r.lane_policy.enabled) {
    const auto& policy=r.lane_policy;
    for(double value:{policy.min_x,policy.max_x,policy.min_y,policy.max_y})
      if(!std::isfinite(value)) throw std::invalid_argument("nonfinite_advisory_lane_policy");
    if(policy.min_x>=policy.max_x||policy.min_y>=policy.max_y)
      throw std::invalid_argument("empty_advisory_lane_bounds");
    for(const auto& range:policy.junction_y_ranges)
      if(!std::isfinite(range.first)||!std::isfinite(range.second)||range.first>range.second)
        throw std::invalid_argument("invalid_advisory_junction_range");
  }
  std::set<std::string> road_ids,space_ids;
  for(const auto& road:r.roads) {
    if(road.id.empty()||!road_ids.insert(road.id).second||(road.axis!="x"&&road.axis!="y"))
      throw std::invalid_argument("invalid_semantic_road_identity");
    for(double v:{road.min_x,road.max_x,road.min_y,road.max_y})
      if(!std::isfinite(v)) throw std::invalid_argument("nonfinite_semantic_road");
    if(road.min_x>=road.max_x||road.min_y>=road.max_y) throw std::invalid_argument("empty_semantic_road");
  }
  for(const auto& space:r.spaces) {
    if(space.id.empty()||!space_ids.insert(space.id).second||space.polygon.size()<3)
      throw std::invalid_argument("invalid_semantic_space_identity");
    for(const auto& point:space.polygon)
      if(!std::isfinite(point.first)||!std::isfinite(point.second)) throw std::invalid_argument("nonfinite_space_polygon");
  }
  if(c.bay_kind=="parallel"&&!space_ids.count(r.target_space))
    throw std::invalid_argument("parallel_target_space_metadata_missing");
}

namespace {
PlanResult plan_with_deadline(const Request& request, Deadline enclosing_deadline, bool staged_pass=false) {
  const auto started=Clock::now();
  PlanResult out;
  auto finish=[&](const std::string& reason) {
    out.reason=reason; out.success=reason.empty(); out.seconds=elapsed(started); return out;
  };
  try { validate_request(request); } catch(const std::exception& e) { return finish(e.what()); }
  const auto deadline=std::min(enclosing_deadline,started+
    std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(request.config.total_seconds)));
  if((cancellation_requested()||Clock::now()>=deadline)) return finish("mission_deadline_before_start");
  std::string invalid;
  if(!state_valid(request.start,request.geometry,request.physical_grid,request.limits,&invalid))
    return finish("invalid_start:"+invalid);
  out.trajectory.start=request.start;
  out.trajectory.initial_steering=request.initial_steering;
  out.trajectory.start_direction=request.start_direction;
  out.trajectory.initial_distance_since_switch=request.initial_distance_since_switch;
  out.trajectory.states.push_back(request.start);
  if(goal_contains(request.start,request.initial_steering,request.start_direction,request.geometry,request.goal)) {
    out.replay=replay(out.trajectory,request.geometry,request.physical_grid,request.limits,&request.goal,
                      &request.transit_grid,&request.parking_grid);
    out.reference=time_parameterize(out.trajectory,request.geometry,request.timing);
    if((cancellation_requested()||Clock::now()>deadline)) return finish("mission_deadline_exceeded");
    return finish(out.replay.valid?"":"initial_goal_replay_failed");
  }
  const bool coupled_parallel=request.config.bay_kind=="parallel"&&request.config.enable_lane&&
    request.config.enable_direct&&request.config.enable_fallback;
  if(!staged_pass&&request.config.parallel_schedule=="staged-first"&&coupled_parallel&&
      request.config.parallel_policy=="coupled_then_staged") {
    const auto prepass_started=Clock::now();
    const auto prepass_deadline=bounded(deadline,4.0);
    Request child=request;
    child.config.parallel_schedule="source";
    child.config.lane_failure_policy="fail";
    // Keep both the original mission stop and this treatment's four-second
    // stop absolute. Copying/validating a request never creates extra time.
    child.config.total_seconds=4.0;
    auto attempt=plan_with_deadline(child,prepass_deadline,true);
    StageMetrics prepass;prepass.name="staged_prepass";
    prepass.reason=attempt.success?"accepted":attempt.reason;
    const double wall=elapsed(prepass_started);
    double attributed=0;
    for(auto& stage:attempt.stages) {
      attributed+=stage.seconds;
      stage.name="prepass_"+stage.name;
    }
    // Child stages own their time/work. The aggregate records only overhead;
    // its wall counter describes the whole attempt without double counting.
    prepass.seconds=std::max(0.0,wall-attributed);
    prepass.counters["wall_microseconds"]=static_cast<std::uint64_t>(wall*1e6);
    prepass.counters["attempted"]=1;prepass.counters["accepted"]=attempt.success?1:0;
    out.stages.push_back(std::move(prepass));
    out.stages.insert(out.stages.end(),attempt.stages.begin(),attempt.stages.end());
    if(attempt.success) {
      out.trajectory=std::move(attempt.trajectory);
      out.reference=std::move(attempt.reference);
      out.replay=std::move(attempt.replay);
      return finish((cancellation_requested()||Clock::now()>deadline)?"mission_deadline_exceeded":"");
    }
    // A failed prepass contributes diagnostics and elapsed time only. The
    // ordinary source schedule starts from the untouched original root.
    if((cancellation_requested()||Clock::now()>=deadline)) return finish("mission_deadline_after_staged_prepass");
  }
  StageMetrics approach_metrics; approach_metrics.name="approach";
  std::vector<Approach> approaches;
  try { approaches=generate_approaches(request,deadline,approach_metrics); }
  catch(const std::exception& error) { return finish(std::string("approach_failed:")+error.what()); }
  if(staged_pass) for(auto& approach:approaches) if(approach.lane_setup) {
    // The explicit fast schedule asks for a rig posture compatible with the
    // original ramped parking setup, rather than only an absolute articulation
    // bound at the edge of its position/yaw window. Reuse that setup's existing
    // angular tolerance; final parking and physical limits are unchanged.
    approach.articulation_tolerance=approach.yaw_tolerance;
    ++approach_metrics.counters["relative_articulation_handoffs"];
  }
  out.stages.push_back(approach_metrics);
  if((cancellation_requested()||Clock::now()>=deadline)) return finish("deadline_after_approach");
  State current=request.start; double steering=request.initial_steering;
  int direction=request.start_direction; double history=request.initial_distance_since_switch;
  double lane_seconds_used=0;
  std::uint64_t lane_expansions_used=0;
  auto advance=[&](const SearchResult& stage) -> std::string {
    try { append(out.trajectory,stage.trajectory); } catch(const std::exception& e) { return e.what(); }
    auto audit=replay(out.trajectory,request.geometry,request.physical_grid,request.limits,nullptr,&request.transit_grid,&request.parking_grid);
    if(!audit.valid) return "stage_replay_failed:"+audit.reason;
    current=audit.terminal;steering=audit.steering;direction=audit.direction;history=audit.distance_since_switch;
    return "";
  };
  auto lane_attempt=[&](const std::vector<Approach>& goals) {
    SearchResult lane;
    lane.metrics.name="lane";
    if(lane_seconds_used>=request.config.lane_seconds||lane_expansions_used>=request.config.lane_expansions) {
      lane.reason="shared_lane_pool_exhausted";lane.metrics.reason=lane.reason;return lane;
    }
    Request limited=request;
    limited.config.lane_seconds=request.config.lane_seconds-lane_seconds_used;
    limited.config.lane_expansions=request.config.lane_expansions-lane_expansions_used;
    const auto stop=bounded(deadline,limited.config.lane_seconds);
    const bool regional=limited.config.circulation_strategy=="regional"||
      (limited.config.circulation_strategy=="auto"&&!limited.roads.empty());
    lane=regional?search_regional_lane(limited,current,steering,direction,history,goals,stop):
                   search_lane(limited,current,steering,direction,history,goals,stop);
    lane_seconds_used+=lane.metrics.seconds;lane_expansions_used+=lane.metrics.expansions;
    out.stages.push_back(lane.metrics);
    return lane;
  };
  bool parking_done=false, after_parallel_failure=false;
  if(coupled_parallel) {
    if(request.config.circulation_strategy!="global" && !request.roads.empty() && request.final_manoeuvre_radius_m>0) {
      std::vector<Approach> neighbours;
      try { neighbours=parallel_circulation_approaches(request,deadline); }
      catch(const std::exception& error) { return finish(std::string("parallel_circulation_failed:")+error.what()); }
      std::string prefix_failure;
      if(neighbours.empty()) prefix_failure="parallel_circulation_region_unavailable";
      else {
        const auto prefix=lane_attempt(neighbours);
        if(!prefix.success) prefix_failure="parallel_circulation_failed:"+prefix.reason;
        else prefix_failure=advance(prefix);
      }
      if(!prefix_failure.empty()) {
        if(request.config.lane_failure_policy=="fail") return finish(prefix_failure);
        // A well-formed but unreachable/empty neighbourhood is optional under
        // the source plan_from_start policy. Preserve its spent lane budget,
        // but discard every rejected prefix control and restore the exact root.
        out.trajectory.controls.clear();out.trajectory.states.assign(1,request.start);
        current=request.start;steering=request.initial_steering;
        direction=request.start_direction;history=request.initial_distance_since_switch;
        StageMetrics applied;applied.name="parallel_circulation_plan_from_start";
        applied.reason=prefix_failure;out.stages.push_back(std::move(applied));
      }
    }
    // The explicit staged-first treatment retains the same parallel-specific
    // circulation prefix. It tries the existing staged suffix at that handoff
    // before spending time generating escape/latch searches.
    if(staged_pass) after_parallel_failure=true;
    else {
    const double allocation=std::chrono::duration<double>(deadline-Clock::now()).count();
    if(allocation<=0) return finish("mission_deadline_before_parallel");
    auto coupled=search_parallel(request,current,steering,direction,history,approaches,
      bounded(deadline,request.config.parallel_policy=="coupled"?allocation:request.config.parallel_coupled_seconds),allocation);
    out.stages.push_back(coupled.metrics);
    if(coupled.success) {
      const auto error=advance(coupled);if(!error.empty()) return finish(error);
      parking_done=true;
    } else if(request.config.parallel_policy=="coupled") return finish("parallel_coupled_failed:"+coupled.reason);
    else after_parallel_failure=true;
    }
  }
  if(!parking_done) {
    if(request.config.enable_lane) {
      const auto inherited_lane_seconds=lane_seconds_used;
      const auto inherited_lane_expansions=lane_expansions_used;
      auto lane=lane_attempt(approaches);
      const bool recoverable=lane.reason=="open_list_exhausted"||lane.reason=="start_not_connected_to_approach_region";
      if(!lane.success && recoverable && request.config.start_recovery!="off" && (!cancellation_requested()&&Clock::now()<deadline)) {
        auto recovery=search_recovery(request,current,steering,direction,history,approaches,deadline);
        out.stages.push_back(recovery.metrics);
        if(recovery.success) {
          const auto error=advance(recovery);if(!error.empty()) return finish(error);
          lane_seconds_used=inherited_lane_seconds;lane_expansions_used=inherited_lane_expansions;
          lane=lane_attempt(approaches);
        }
      }
      if(!lane.success) {
        if(request.config.lane_failure_policy=="fail"||after_parallel_failure)
          return finish("lane_failed:"+lane.reason);
        // No losing lane/recovery controls are part of an accepted reference.
        // The source plan_from_start policy restarts parking at the exact
        // original state, steering, incoming gear and carried switch history.
        out.trajectory.controls.clear();out.trajectory.states.assign(1,request.start);
        current=request.start;steering=request.initial_steering;
        direction=request.start_direction;history=request.initial_distance_since_switch;
      } else {
        const auto error=advance(lane);if(!error.empty()) return finish(error);
      }
    }
    SearchResult suffix;
    if(request.config.enable_direct && (!cancellation_requested()&&Clock::now()<deadline)) {
      suffix=direct_connect(request,current,steering,direction,history,bounded(deadline,request.config.direct_seconds),approaches);
      out.stages.push_back(suffix.metrics);
    }
    if(!suffix.success && request.config.enable_fallback && !after_parallel_failure && (!cancellation_requested()&&Clock::now()<deadline)) {
      suffix=search_parking(request,current,steering,direction,history,bounded(deadline,request.config.fallback_seconds));
      out.stages.push_back(suffix.metrics);
    }
    if(!suffix.success) return finish("parking_failed:"+(suffix.reason.empty()?std::string("no_enabled_solver"):suffix.reason));
    const auto error=advance(suffix);if(!error.empty()) return finish(error);
  }
  const auto final_validation_started=Clock::now();
  out.replay=replay(out.trajectory,request.geometry,request.physical_grid,request.limits,&request.goal,
                    &request.transit_grid,&request.parking_grid);
  if(!out.replay.valid) return finish("final_replay_failed:"+out.replay.reason);
  const double replay_seconds=std::max(1e-6,elapsed(final_validation_started));
  if(request.config.enable_refinement && (!cancellation_requested()&&Clock::now()<deadline)) {
    StageMetrics metrics;
    metrics.name="refinement";
    const double remaining=std::chrono::duration<double>(deadline-Clock::now()).count();
    const double allocation=std::min({5.0,.15*remaining,remaining-1.25*replay_seconds});
    metrics.counters["validation_reserve_microseconds"]=static_cast<std::uint64_t>(1.25e6*replay_seconds);
    if(allocation>1.25*replay_seconds)
      refine(request,out.trajectory,bounded(deadline,allocation),replay_seconds,metrics);
    else metrics.reason="insufficient_validation_reserve";
    out.stages.push_back(metrics);
  }
  out.replay=replay(out.trajectory,request.geometry,request.physical_grid,request.limits,&request.goal,
                    &request.transit_grid,&request.parking_grid);
  if(!out.replay.valid) return finish("post_refinement_replay_failed:"+out.replay.reason);
  try {
    out.reference=time_parameterize(out.trajectory,request.geometry,request.timing);
    const auto violations=timing_violations(out.reference,request.timing);
    if(!violations.empty()) return finish("timing_failed:"+violations.front());
  } catch(const std::exception& e) { return finish(std::string("timing_failed:")+e.what()); }
  if((cancellation_requested()||Clock::now()>deadline)) return finish("mission_deadline_exceeded");
  return finish("");
}
}  // namespace

PlanResult plan(const Request& request) {
  struct CancelScope {
    const std::function<bool()>* previous;
    explicit CancelScope(const std::function<bool()>* current):previous(active_cancel){active_cancel=current;}
    ~CancelScope(){active_cancel=previous;}
  } scope(&request.cancel_requested);
  if(cancellation_requested()) {PlanResult out;out.reason="cancelled";return out;}
  auto out=plan_with_deadline(request,Deadline::max());
  if(cancellation_requested()) {out.success=false;out.reason="cancelled";}
  return out;
}
}  // namespace v5
