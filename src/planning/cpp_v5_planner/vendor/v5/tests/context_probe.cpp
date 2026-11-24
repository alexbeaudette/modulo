// Development-only context capture. This deliberately omits coupled parking;
// its files are solver diagnostics, never accepted mission/reference artifacts.
#include "v5/planner.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace v5;
Deadline bounded(Deadline outer,double seconds) {
  return std::min(outer,Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds)));
}
void state(std::ostream& out,const State& s) { out<<s.x1<<' '<<s.y1<<' '<<s.psi1<<' '<<s.psi2; }
double error(const State& a,const State& b) {
  return std::max({std::hypot(a.x1-b.x1,a.y1-b.y1),std::abs(wrap_to_pi(a.psi1-b.psi1)),
                   std::abs(wrap_to_pi(a.psi2-b.psi2))});
}
void metric(std::ostream& out,const std::string& name,const StageMetrics& m) {
  out<<"STAGE "<<std::quoted(name)<<' '<<std::quoted(m.reason)<<' '<<m.seconds<<' '
     <<m.expansions<<' '<<m.evaluations<<' '<<m.generated<<' '<<m.rejected<<'\n';
  for(const auto& counter:m.counters)
    out<<"COUNTER "<<std::quoted(name)<<' '<<std::quoted(counter.first)<<' '<<counter.second<<'\n';
  out.flush();
}
void direct_diagnostics(std::ostream& out,const SearchResult& result) {
  out<<"DIRECT_DIAGNOSTIC_COUNT "<<result.direct_diagnostics.size()<<'\n';
  out<<"DIRECT_SOLVE_TRACE_MODEL \"native_undamped_Gauss_Newton_diagnostic_not_SciPy_TRF_counterfactual\"\n";
  out<<"DIRECT_SOLVE_ZERO_FIRST_HIT \"criterion_not_met\"\n";
  for(std::size_t i=0;i<result.direct_diagnostics.size();++i) {
    const auto& d=result.direct_diagnostics[i];
    out<<"DIRECT_CANDIDATE "<<i<<' '<<std::quoted(d.family)<<' '<<std::quoted(d.phase)<<' '
       <<d.seed_rank<<" accepted:false\nDIRECT_GOAL "<<i<<' ';state(out,d.goal_state);
    out<<' '<<d.arrival_direction<<"\nDIRECT_PARAMETERS "<<i<<' '<<d.parameters.size();
    for(double value:d.parameters) out<<' '<<value;
    out<<"\nDIRECT_SOLVE_CREDIT "<<i<<' '<<d.coarse_nfev<<' '<<d.polish_nfev<<' '
       <<d.coarse_remaining<<' '<<d.polish_remaining<<"\nDIRECT_SEAM "<<i<<' '
       <<d.seam_position_error<<' '<<d.seam_yaw_error<<'\n';
    const auto& r=d.rejection;
    out<<"DIRECT_REJECTION "<<i<<' '<<r.valid<<' '<<std::quoted(r.reason)<<' '<<r.interval<<' ';
    state(out,r.terminal);out<<' '<<r.steering<<' '<<r.direction<<' '<<r.distance_since_switch<<' '
       <<r.length<<' '<<r.peak_articulation<<"\nDIRECT_PREDECESSOR "<<i<<' ';state(out,d.predecessor);
    out<<"\nDIRECT_FAILING_CONTROL "<<i<<' '<<d.has_failing_control;
    if(d.has_failing_control) {
      const auto& control=d.failing_control;
      out<<' '<<control.signed_distance<<' '<<control.steering<<' '<<control.stationary_seconds<<' '
         <<control.direction<<' '<<std::quoted(control.stage);
    }
    out<<'\n';
    out<<"DIRECT_SOLVE_COUNT "<<i<<' '<<d.solve_diagnostics.size()<<'\n';
    for(std::size_t j=0;j<d.solve_diagnostics.size();++j) {
      const auto& solve=d.solve_diagnostics[j];
      out<<"DIRECT_SOLVE "<<i<<' '<<j<<' '<<std::quoted(solve.phase)<<' '
         <<solve.nfev<<' '<<solve.maximum_nfev<<' '<<solve.first_ftol_nfev<<' '
         <<solve.first_xtol_nfev<<' '<<solve.first_gtol_nfev<<' '
         <<solve.last_relative_reduction<<' '<<solve.last_reduction_ratio<<' '
         <<solve.last_step_norm<<' '<<solve.last_x_norm<<' '<<solve.last_scaled_gradient<<'\n';
    }
  }
  out.flush();
}
void trajectory(std::ostream& out,const Trajectory& t) {
  out<<"V5_DIAGNOSTIC_PREFIX_NOT_ACCEPTED 1\nROOT ";state(out,t.start);
  out<<' '<<t.initial_steering<<' '<<t.start_direction<<' '<<t.initial_distance_since_switch<<'\n';
  out<<"CONTROL_COUNT "<<t.controls.size()<<"\nSTATE_COUNT "<<t.states.size()<<'\n';
  for(std::size_t i=0;i<t.controls.size();++i) {
    const auto& c=t.controls[i];out<<"CONTROL "<<i<<' '<<c.signed_distance<<' '<<c.steering<<' '
      <<c.stationary_seconds<<' '<<c.direction<<' '<<std::quoted(c.stage)<<'\n';
  }
  for(std::size_t i=0;i<t.states.size();++i) { out<<"STATE "<<i<<' ';state(out,t.states[i]);out<<'\n'; }
}
void approaches(std::ostream& out,const std::vector<Approach>& values) {
  out<<"APPROACH_COUNT "<<values.size()<<'\n';
  for(std::size_t i=0;i<values.size();++i) {
    const auto& a=values[i];out<<"APPROACH "<<i<<' '<<a.lane_setup<<' ';state(out,a.state);
    out<<' '<<a.steering<<' '<<a.length<<' '<<a.backoff<<' '<<a.longitudinal_tolerance<<' '
       <<a.lateral_tolerance<<' '<<a.yaw_tolerance<<' '<<a.max_articulation<<' '<<a.arrival_direction<<' ';
    state(out,a.goal_state);out<<' '<<a.source_anchor_explicit<<' ';state(out,a.source_anchor);
    out<<' '<<a.bucket_m<<' '<<a.bucket_rad<<' '<<a.excluded_buckets.size()<<' '<<a.exit_controls.size()<<'\n';
    for(const auto& b:a.excluded_buckets) out<<"EXCLUDED "<<i<<' '<<b[0]<<' '<<b[1]<<' '<<b[2]<<' '<<b[3]<<'\n';
    for(const auto& c:a.exit_controls) out<<"EXIT_CONTROL "<<i<<' '<<c.signed_distance<<' '<<c.steering<<' '
      <<c.stationary_seconds<<' '<<c.direction<<' '<<std::quoted(c.stage)<<'\n';
  }
}
}  // namespace

int main(int argc,char** argv) {
  if(argc<3) {
    std::cerr<<"usage: v5_context_probe request.v5 output_context.txt [--seconds N] [--prefix-controls FILE] [--skip-neighbourhood] [--skip-direct] [--fallback-seconds N] [--matched-articulation]\n";
    return 2;
  }
  std::ofstream output;
  try {
    double seconds=10,fallback_seconds=0;std::string prefix_path;bool skip_neighbourhood=false,skip_direct=false;
    bool matched_articulation=false;
    for(int i=3;i<argc;++i) {
      const std::string arg=argv[i];
      if(arg=="--seconds"&&i+1<argc) {
        std::size_t used=0;const std::string number=argv[++i];seconds=std::stod(number,&used);
        if(used!=number.size()||!std::isfinite(seconds)||seconds<=0||seconds>90)
          throw std::invalid_argument("probe seconds must be in (0,90]");
      } else if(arg=="--fallback-seconds"&&i+1<argc) {
        std::size_t used=0;const std::string number=argv[++i];fallback_seconds=std::stod(number,&used);
        if(used!=number.size()||!std::isfinite(fallback_seconds)||fallback_seconds<0||fallback_seconds>4)
          throw std::invalid_argument("diagnostic fallback seconds must be in [0,4]");
      } else if(arg=="--prefix-controls"&&i+1<argc) prefix_path=argv[++i];
      else if(arg=="--skip-neighbourhood") skip_neighbourhood=true;
      else if(arg=="--skip-direct") skip_direct=true;
      else if(arg=="--matched-articulation") matched_articulation=true;
      else throw std::invalid_argument("unknown or incomplete option:"+arg);
    }
    const auto source=std::filesystem::absolute(argv[1]).lexically_normal();
    const auto target=std::filesystem::absolute(argv[2]).lexically_normal();
    if(source==target||(!prefix_path.empty()&&(std::filesystem::absolute(prefix_path).lexically_normal()==source||
       std::filesystem::absolute(prefix_path).lexically_normal()==target)))
      throw std::invalid_argument("request, context and diagnostic prefix must be distinct files");
    const Request request=read_request(source.string());validate_request(request);
    output.open(target);if(!output) throw std::runtime_error("cannot open context output");
    output<<std::setprecision(17)<<"V5_CONTEXT_PROBE 1\nREQUEST "<<std::quoted(source.string())
      <<"\nCASE "<<std::quoted(request.case_id)<<"\nCOUPLED_SKIPPED 1\nPROBE_SECONDS "<<seconds
      <<"\nSKIP_NEIGHBOURHOOD "<<skip_neighbourhood<<"\nSKIP_DIRECT "<<skip_direct
      <<"\nDIAGNOSTIC_FALLBACK_SECONDS "<<fallback_seconds
      <<"\nMATCHED_ARTICULATION "<<matched_articulation<<'\n';
    const auto& g=request.geometry;const auto& l=request.limits;const auto& c=request.config;const auto& p=request.goal;
    output<<"GEOMETRY "<<g.truck_wheelbase<<' '<<g.hitch_offset<<' '<<g.trailer_wheelbase<<' '
      <<g.truck_width<<' '<<g.truck_front_overhang<<' '<<g.truck_rear_overhang<<' '<<g.trailer_width<<' '
      <<g.trailer_front_overhang<<' '<<g.trailer_rear_overhang<<' '<<g.collision_margin<<'\n';
    output<<"LIMITS "<<l.steering<<' '<<l.articulation<<' '<<l.steering_per_metre<<' '
      <<l.stationary_steering_rate<<' '<<l.minimum_switch_distance<<' '<<l.replay_resolution<<' '
      <<l.body_sample_resolution<<' '<<l.obstacle_threshold<<'\n';
    output<<"GOAL "<<p.origin_x<<' '<<p.origin_y<<' '<<p.yaw<<' '<<p.min_longitudinal<<' '<<p.max_longitudinal<<' '
      <<p.min_lateral<<' '<<p.max_lateral<<' '<<p.max_articulation<<' '<<p.yaw_tolerance<<' '<<p.max_steering<<' '
      <<p.nominal_orientation<<' '<<p.require_yaw<<' '<<p.either_yaw<<' '<<p.arrival_direction<<'\n';
    output<<"CONFIG "<<std::quoted(c.circulation_strategy)<<' '<<std::quoted(c.bay_kind)<<' '
      <<std::quoted(c.start_recovery)<<' '<<std::quoted(c.lane_failure_policy)<<' '<<c.lane_seconds<<' '
      <<c.lane_expansions<<' '<<c.direct_seconds<<' '<<c.direct_max_evaluations<<' '
      <<c.direct_evaluations_per_seed<<' '<<c.seed<<'\n';
    output<<"SOURCE_POLICY "<<std::quoted(c.parallel_policy)<<' '<<std::quoted(c.parallel_schedule)<<' '
      <<c.enable_lane<<' '<<c.enable_direct<<' '<<c.enable_fallback<<' '<<request.final_manoeuvre_radius_m
      <<"\nINITIAL_ROOT ";state(output,request.start);
    output<<' '<<request.initial_steering<<' '<<request.start_direction<<' '
      <<request.initial_distance_since_switch<<'\n';
    const auto begun=Clock::now();const auto deadline=bounded(Deadline::max(),std::min(seconds,c.total_seconds));
    StageMetrics generated;auto entries=generate_approaches(request,deadline,generated);metric(output,"approach",generated);
    approaches(output,entries);output.flush();
    if(Clock::now()>=deadline) throw std::runtime_error("probe_deadline_after_approaches");
    Trajectory prefix;prefix.start=request.start;prefix.initial_steering=request.initial_steering;
    prefix.start_direction=request.start_direction;prefix.initial_distance_since_switch=request.initial_distance_since_switch;
    prefix.states.push_back(request.start);
    ReplayResult root=replay(prefix,g,request.physical_grid,l,nullptr,&request.transit_grid,&request.parking_grid);
    if(!root.valid) throw std::runtime_error("invalid_original_root:"+root.reason);
    double lane_seconds=0;std::uint64_t lane_expansions=0;
    auto advance=[&](const SearchResult& stage) {
      const auto& part=stage.trajectory;
      if(error(root.terminal,part.start)>1e-9||std::abs(root.steering-part.initial_steering)>1e-9||
         root.direction!=part.start_direction||std::abs(root.distance_since_switch-part.initial_distance_since_switch)>1e-9)
        throw std::runtime_error("diagnostic_stage_boundary_discontinuity");
      if(part.states.size()!=part.controls.size()+1) throw std::runtime_error("diagnostic_stage_missing_expected_states");
      prefix.controls.insert(prefix.controls.end(),part.controls.begin(),part.controls.end());
      prefix.states.insert(prefix.states.end(),part.states.begin()+1,part.states.end());
      root=replay(prefix,g,request.physical_grid,l,nullptr,&request.transit_grid,&request.parking_grid);
      if(!root.valid) throw std::runtime_error("diagnostic_prefix_replay_failed:"+root.reason);
    };
    auto lane=[&](const std::vector<Approach>& goals,const std::string& name) {
      if(lane_seconds>=c.lane_seconds||lane_expansions>=c.lane_expansions)
        throw std::runtime_error("diagnostic_shared_lane_pool_exhausted");
      Request limited=request;limited.config.lane_seconds=c.lane_seconds-lane_seconds;
      limited.config.lane_expansions=c.lane_expansions-lane_expansions;
      const auto stop=bounded(deadline,limited.config.lane_seconds);
      const bool regional=c.circulation_strategy=="regional"||(c.circulation_strategy=="auto"&&!request.roads.empty());
      auto result=regional?search_regional_lane(limited,root.terminal,root.steering,root.direction,root.distance_since_switch,goals,stop):
        search_lane(limited,root.terminal,root.steering,root.direction,root.distance_since_switch,goals,stop);
      lane_seconds+=result.metrics.seconds;lane_expansions+=result.metrics.expansions;metric(output,name,result.metrics);return result;
    };
    const bool coupled=c.bay_kind=="parallel"&&c.enable_lane&&c.enable_direct&&c.enable_fallback;
    if(!skip_neighbourhood&&coupled&&c.circulation_strategy!="global"&&!request.roads.empty()&&request.final_manoeuvre_radius_m>0) {
      const auto neighbours=parallel_circulation_approaches(request,deadline);std::string failure;
      output<<"NEIGHBOURHOOD_COUNT "<<neighbours.size()<<'\n';
      if(neighbours.empty()) failure="parallel_circulation_region_unavailable";
      else { const auto part=lane(neighbours,"neighbourhood_lane");if(part.success) advance(part);else failure=part.reason; }
      if(!failure.empty()) {
        if(c.lane_failure_policy=="fail") throw std::runtime_error("neighbourhood_failed:"+failure);
        output<<"NEIGHBOURHOOD_PLAN_FROM_START "<<std::quoted(failure)<<'\n';
        prefix.controls.clear();prefix.states.assign(1,request.start);
        root=replay(prefix,g,request.physical_grid,l,nullptr,&request.transit_grid,&request.parking_grid);
        if(!root.valid) throw std::runtime_error("restored_original_root_invalid:"+root.reason);
      }
    }
    // Apply only after the optional source neighbourhood prefix. Regional
    // neighbour targets and direct-only goal-out seeds retain their defaults.
    if(matched_articulation) for(std::size_t i=0;i<entries.size();++i) if(entries[i].lane_setup) {
      entries[i].articulation_tolerance=entries[i].yaw_tolerance;
      output<<"APPROACH_ARTICULATION_TOLERANCE "<<i<<' '<<entries[i].articulation_tolerance<<'\n';
    }
    if(c.enable_lane) {
      const double inherited_seconds=lane_seconds;const auto inherited_expansions=lane_expansions;
      auto part=lane(entries,"ordinary_lane");
      const bool recoverable=part.reason=="open_list_exhausted"||part.reason=="start_not_connected_to_approach_region";
      if(!part.success&&recoverable&&c.start_recovery!="off"&&Clock::now()<deadline) {
        const auto recovery=search_recovery(request,root.terminal,root.steering,root.direction,root.distance_since_switch,entries,deadline);
        metric(output,"recovery",recovery.metrics);
        if(recovery.success) {
          advance(recovery);lane_seconds=inherited_seconds;lane_expansions=inherited_expansions;
          part=lane(entries,"ordinary_lane_after_recovery");
        }
      }
      if(!part.success) throw std::runtime_error("ordinary_lane_failed:"+part.reason);
      advance(part);
    }
    output<<"ROOT ";state(output,root.terminal);
    output<<' '<<root.steering<<' '<<root.direction<<' '<<root.distance_since_switch<<'\n';
    const auto axle=trailer_axle(root.terminal,g);output<<"TRAILER_AXLE "<<axle.first<<' '<<axle.second<<'\n';
    output<<"PREFIX_REPLAY_VALID "<<root.valid<<"\nPREFIX_CONTROLS "<<prefix.controls.size()
      <<"\nPREFIX_LENGTH "<<root.length<<"\nLANE_POOL_USED "<<lane_seconds<<' '<<lane_expansions<<'\n';
    if(!prefix_path.empty()) {
      std::ofstream saved(prefix_path);if(!saved) throw std::runtime_error("cannot open diagnostic prefix output");
      saved<<std::setprecision(17);trajectory(saved,prefix);if(!saved) throw std::runtime_error("cannot write diagnostic prefix output");
      output<<"DIAGNOSTIC_PREFIX "<<std::quoted(std::filesystem::absolute(prefix_path).string())<<'\n';
    }
    output.flush();
    const ReplayResult captured_root=root;
    Trajectory captured_prefix;if(fallback_seconds>0) captured_prefix=prefix;
    if(!skip_direct&&c.enable_direct) {
      if(Clock::now()>=deadline) throw std::runtime_error("probe_deadline_before_direct");
      auto direct=direct_connect(request,root.terminal,root.steering,root.direction,root.distance_since_switch,
        bounded(deadline,c.direct_seconds),entries);
      metric(output,"direct",direct.metrics);
      output<<"DIRECT_RESULT "<<direct.success<<' '<<std::quoted(direct.reason)<<'\n';
      direct_diagnostics(output,direct);
      if(direct.success) {
        advance(direct);
        const auto final=replay(prefix,g,request.physical_grid,l,&request.goal,&request.transit_grid,&request.parking_grid);
        output<<"DIRECT_STITCHED_REPLAY "<<final.valid<<' '<<std::quoted(final.reason)<<'\n';
        if(!final.valid) throw std::runtime_error("direct_stitched_replay_failed:"+final.reason);
      }
    }
    if(fallback_seconds>0) {
      if(Clock::now()>=deadline) output<<"FALLBACK_SKIPPED \"probe_deadline\"\n";
      else {
        auto fallback=search_parking(request,captured_root.terminal,captured_root.steering,
          captured_root.direction,captured_root.distance_since_switch,bounded(deadline,fallback_seconds));
        metric(output,"diagnostic_fallback",fallback.metrics);
        output<<"FALLBACK_RESULT "<<fallback.success<<' '<<std::quoted(fallback.reason)<<'\n';
        if(fallback.success) {
          const auto local=replay(fallback.trajectory,g,request.physical_grid,l,&request.goal,
            nullptr,&request.parking_grid);
          output<<"FALLBACK_LOCAL_REPLAY "<<local.valid<<' '<<std::quoted(local.reason)<<' '<<local.interval<<'\n';
          if(!local.valid) throw std::runtime_error("fallback_local_replay_failed:"+local.reason);
          // This independent diagnostic always starts from the captured lane
          // root, even if the earlier direct diagnostic happened to succeed.
          prefix=std::move(captured_prefix);root=captured_root;advance(fallback);
          const auto joined=replay(prefix,g,request.physical_grid,l,&request.goal,&request.transit_grid,&request.parking_grid);
          output<<"FALLBACK_STITCHED_REPLAY "<<joined.valid<<' '<<std::quoted(joined.reason)<<' '<<joined.interval<<'\n';
          if(!joined.valid) throw std::runtime_error("fallback_stitched_replay_failed:"+joined.reason);
        }
      }
    }
    output<<"PROBE_WALL_SECONDS "<<std::chrono::duration<double>(Clock::now()-begun).count()
      <<"\nCONTEXT_CAPTURED 1\nNOT_AN_ACCEPTED_REFERENCE 1\n";
    if(!output) throw std::runtime_error("context output write failed");
    return 0;
  } catch(const std::exception& e) {
    if(output) output<<"ERROR "<<std::quoted(e.what())<<"\nCONTEXT_CAPTURED 0\nNOT_AN_ACCEPTED_REFERENCE 1\n";
    std::cerr<<"context probe failed: "<<e.what()<<'\n';return 1;
  }
}
