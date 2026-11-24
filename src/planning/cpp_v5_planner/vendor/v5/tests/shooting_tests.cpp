#include "v5/planner.hpp"
#include <algorithm>
#include "../src/parallel_connector.hpp"
#include "../src/shooting_internal.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
v5::Request open_request() {
  v5::Request r;
  r.physical_grid.width=320;r.physical_grid.height=320;r.physical_grid.resolution=0.5;
  r.physical_grid.origin_x=-80;r.physical_grid.origin_y=-80;
  r.physical_grid.cells.assign(320*320,0);
  r.transit_grid=r.parking_grid=r.physical_grid;
  r.goal.origin_x=0;r.goal.origin_y=0;r.goal.yaw=0;
  r.goal.min_longitudinal=-1.11;r.goal.max_longitudinal=12.773;
  r.goal.min_lateral=-1.87;r.goal.max_lateral=1.87;
  r.goal.arrival_direction=-1;
  r.start={17.873,0,0,0};
  r.config.direct_seconds=5;r.config.direct_max_evaluations=8000;
  return r;
}
void test_temporal_anchor_saved_source_witness() {
  auto r=open_request();
  r.geometry.trailer_wheelbase=13.868;r.geometry.trailer_width=2.591;
  r.geometry.trailer_front_overhang=.914;r.geometry.trailer_rear_overhang=1.372;r.geometry.collision_margin=.2;
  r.physical_grid={400,400,.25,40,-60,0,std::vector<std::int8_t>(160000,0)};
  r.parking_grid=r.transit_grid=r.physical_grid;
  // Compact obstacle preserving the existing blocked front-right sample from
  // source-validated P06 coarse candidate2. No yard file/search is required.
  const auto ix=static_cast<std::size_t>((87.25184180730506-40)/.25);
  for(std::size_t iy=216;iy<240;++iy)r.parking_grid.cells[iy*400+ix]=100;
  r.start={84.785011261730887,-7.13324638562713,1.3373583173474559,.98969432673060742};
  r.initial_steering=-.43633231299858233;
  const v5::State goal{60.473,-37.75,-v5::pi,-v5::pi};
  const std::vector<double> parameters{7.9626233885881028,24.29975593922012,18.788651895317766,
      -.52359877559829882,-.19422299504974896,.21445520810140997};
  v5::Trajectory failed;failed.start=r.start;failed.initial_steering=r.initial_steering;
  failed.start_direction=1;failed.initial_distance_since_switch=.5;
  std::vector<v5::Control> out;
  for(std::size_t section=0;section<3;++section) {
    const int count=static_cast<int>(std::ceil(parameters[section]/.1));
    const double step=parameters[section]/count;
    for(int k=0;k<count;++k)out.push_back({step,parameters[section+3],0,1,"direct_R"});
  }
  double steering=r.initial_steering;
  for(auto it=out.rbegin();it!=out.rend();++it) {
    if(std::abs(steering-it->steering)>1e-12)
      failed.controls.push_back({0,it->steering,std::abs(steering-it->steering)/r.limits.stationary_steering_rate,-1,"direct_R"});
    failed.controls.push_back({-it->signed_distance,it->steering,0,-1,"direct_R"});steering=it->steering;
  }
  const auto rejection=v5::replay(failed,r.geometry,r.physical_grid,r.limits,nullptr,nullptr,&r.parking_grid);
  require(!rejection.valid&&rejection.reason=="parking_restriction:truck_collision_or_map_bounds",
    "saved candidate must retain its actual authoritative footprint rejection");
  const auto stop=v5::Clock::now()+std::chrono::seconds(2);
  const auto positive=v5::detail::probe_temporal_anchor(r,goal,-1,parameters,rejection,2,46.0/47,62,2,stop);
  require(positive.eligible&&!positive.duplicate_eligible&&positive.section==2&&positive.point==1&&
      positive.residual>0&&positive.parameter_rows==2,
    "existing source front-right point must yield one unique hinge and charge each existential probe");
  const auto no_credit=v5::detail::probe_temporal_anchor(r,goal,-1,parameters,rejection,2,46.0/47,0,0,stop);
  require(!no_credit.eligible&&no_credit.parameter_rows==0,"exhausted coarse credit cannot manufacture an anchor repair");
  bool global_stopped=false;
  try {
    v5::detail::probe_temporal_anchor(r,goal,-1,parameters,rejection,2,46.0/47,62,0,stop);
  } catch(const std::runtime_error& error) {global_stopped=std::string(error.what())=="evaluation_budget";}
  require(global_stopped,"an existential anchor observation cannot exceed the shared parameter-row pool");
  auto articulation=rejection;articulation.reason="articulation_limit_exceeded";
  const auto no_art=v5::detail::probe_temporal_anchor(r,goal,-1,parameters,articulation,2,46.0/47,62,2,stop);
  require(!no_art.eligible&&no_art.parameter_rows==0,"source collision anchors must not repair articulation violations");
  auto invisible=parameters;
  invisible={7.8652305040953161,24.688022937778864,18.578626015058429,
      -.52359877559829882,-.19375806544647931,.21723828461958311};
  auto invisible_rejection=rejection;
  invisible_rejection.terminal={84.686792392273532,-7.5205107048216622,1.3074643854682275,.97989189872793292};
  const auto no_hinge=v5::detail::probe_temporal_anchor(r,goal,-1,invisible,invisible_rejection,2,182.0/186,62,2,stop);
  require(!no_hinge.eligible&&no_hinge.parameter_rows==1,
    "an actual blocked point without an observed goal-out clearance hinge must retain ordinary rejection");
}
void test_bounded_quadratic_steps() {
  const auto stop=v5::Clock::now()+std::chrono::seconds(1);
  const auto corrected=v5::detail::bounded_quadratic_step({2,1,1,1},{2,.1},{-1,-2},{0,2},stop);
  require(corrected.valid&&std::abs(corrected.step[0])<1e-12&&std::abs(corrected.step[1]-.1)<1e-12,
    "clipping an unconstrained coupled answer must be replaced by the true feasible free-system optimum");
  const double clipped_objective=.5*1.8*1.8+.1*1.8;
  const double corrected_objective=.5*corrected.step[1]*corrected.step[1]-.1*corrected.step[1];
  require(clipped_objective>0&&corrected_objective<0,"bounded step must restore descent in the clipped uphill witness");
  const auto release=v5::detail::bounded_quadratic_step({2,1,1,2},{1,4},{-10,-10},{0,10},stop);
  require(release.valid&&release.releases>0&&std::abs(release.step[0]+2.0/3)<1e-12&&
      std::abs(release.step[1]-7.0/3)<1e-12,
    "initially outward active variables must be released when coupling reverses their KKT multiplier");
  const auto unbounded=v5::detail::bounded_quadratic_step({4,1,1,3},{1,2},{-10,-10},{10,10},stop);
  require(unbounded.valid&&std::abs(unbounded.step[0]-1.0/11)<1e-12&&std::abs(unbounded.step[1]-7.0/11)<1e-12,
    "inactive bounds must retain the ordinary coupled linear solution");
  const auto fixed=v5::detail::bounded_quadratic_step({2,1,1,2},{1,4},{.5,-10},{.5,10},stop);
  require(fixed.valid&&fixed.step[0]==.5&&std::abs(fixed.step[1]-1.75)<1e-12,
    "fixed coordinates must contribute to the free-system right-hand side");
  const auto hit=v5::detail::bounded_quadratic_step({2,1,1,2},{1,4},{-10,-10},{10,.5},stop);
  require(hit.valid&&hit.bound_hits>0&&std::abs(hit.step[0]-.25)<1e-12&&hit.step[1]==.5,
    "a newly reached bound must trigger a feasible re-solve of the remaining coordinates");
  const auto singular=v5::detail::bounded_quadratic_step({1,1,1,1},{1,2},{-1,-1},{1,1},stop);
  require(!singular.valid,"a singular quadratic must not publish a claimed minimizing step");
  const auto expired=v5::detail::bounded_quadratic_step({1},{1},{-1},{1},v5::Clock::now());
  require(!expired.valid&&expired.reason=="deadline","bounded subproblem cannot renew an expired mission deadline");
}
}
int main() {
  try {
    test_temporal_anchor_saved_source_witness();
    test_bounded_quadratic_steps();
    auto r=open_request();
    v5::StageMetrics metrics;
    auto deadline=v5::Clock::now()+std::chrono::seconds(5);
    auto approaches=v5::generate_approaches(r,deadline,metrics);
    require(!approaches.empty(),"open goal should generate exits");
    bool lane=false,direct=false;
    for(const auto& a:approaches){lane|=a.lane_setup;direct|=!a.lane_setup;}
    require(lane&&direct,"ramped lane setups and independent stop direct exits must both survive");
    auto result=v5::direct_connect(r,r.start,0,1,0.5,v5::Clock::now()+std::chrono::seconds(5),approaches);
    require(result.success,"aligned reverse goal-out connector must solve");
    auto verdict=v5::replay(result.trajectory,r.geometry,r.physical_grid,r.limits,&r.goal,nullptr,&r.parking_grid);
    require(verdict.valid,"direct candidate must pass independent physical replay");
    require(verdict.direction==-1,"reverse connector must explicitly arrive in reverse");
    require(std::abs(result.trajectory.start.x1-r.start.x1)<1e-12,"start cannot teleport to goal-out seam");
    require(result.metrics.counters.at("phase_A_seed_attempts")>0&&
        result.metrics.counters.find("phase_B_generated")==result.metrics.counters.end()&&
        result.metrics.counters.find("phase_C_generated")==result.metrics.counters.end(),
      "an accepted deterministic seed must not generate later Gaussian/random phases");
    // A side-on arrival derived from a real, physically screened goal-out
    // turn exercises the articulated inverse and nonlinear seam adjustment.
    const v5::Approach* turn=nullptr;
    for(const auto& a:approaches)
      if(!a.lane_setup && std::abs(v5::wrap_to_pi(a.state.psi1-r.goal.yaw))>v5::radians(60) &&
         std::abs(v5::wrap_to_pi(a.state.psi1-a.state.psi2))<v5::radians(25) && a.length<45) {
        turn=&a;break;
      }
    require(turn!=nullptr,"open dock must retain a side-on goal-out turn");
    auto turning=r;turning.start=turn->state;
    turning.start.x1+=0.6;turning.start.psi1=v5::wrap_to_pi(turning.start.psi1+0.015);
    auto turn_result=v5::direct_connect(turning,turning.start,turn->steering,1,0.5,
      v5::Clock::now()+std::chrono::seconds(5),approaches);
    require(turn_result.success,"side-on goal-out connector must close its perturbed articulated seam");
    auto turn_verdict=v5::replay(turn_result.trajectory,turning.geometry,turning.physical_grid,
      turning.limits,&turning.goal,nullptr,&turning.parking_grid);
    require(turn_verdict.valid,"side-on manoeuvre must replay into the physical parking envelope");
    bool stationary=false;
    for(const auto& c:turn_result.trajectory.controls)
      stationary|=c.signed_distance==0&&c.stationary_seconds>0;
    require(stationary,"constant-section steering changes must be explicit timed stops");
    require(turn_result.metrics.counters.at("maximum_coarse_solve_non_jacobian_evaluations")<=
        turning.config.direct_evaluations_per_seed,
      "normal direct coarse solve exceeded source non-Jacobian credit");
    const auto polish_max=turn_result.metrics.counters.find("maximum_polish_solve_non_jacobian_evaluations");
    require(polish_max==turn_result.metrics.counters.end()||polish_max->second<=12,
      "normal direct polish exceeded source non-Jacobian credit");
    // A deliberately tiny per-solve allowance must stop only that solve. Both
    // gear families retain their next seeds and share the same global row cap;
    // Jacobian rows still consume the global pool, not the per-solve allowance.
    auto capped=r;capped.start.y1=10;
    capped.config.direct_evaluations_per_seed=1;capped.config.direct_max_evaluations=1500;
    auto continued=v5::direct_connect(capped,capped.start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(2),approaches);
    require(continued.metrics.counters.at("coarse_solves_nfev_limited")>=2&&
        continued.metrics.counters.at("seed_attempts_R")>0&&continued.metrics.counters.at("seed_attempts_FR")>0,
      "one exhausted normal-direct solve must not abort the remaining seed/family schedule");
    require(continued.metrics.counters.at("maximum_coarse_solve_non_jacobian_evaluations")<=1,
      "normal-direct per-solve credit must exclude Jacobian rows without renewing residual calls");
    require(continued.metrics.counters.at("jacobian_parameter_rows")>0&&
        continued.metrics.evaluations<=capped.config.direct_max_evaluations&&continued.reason!="seed_nfev_budget",
      "per-solve termination must preserve global row accounting and remain local to its seed");
    if(continued.success)require(v5::replay(continued.trajectory,capped.geometry,capped.physical_grid,
      capped.limits,&capped.goal,nullptr,&capped.parking_grid).valid,
      "a capped accepted candidate still needs independent physical parking replay");
    auto phased=capped;
    std::fill(phased.parking_grid.cells.begin(),phased.parking_grid.cells.end(),100);
    phased.config.direct_max_evaluations=8000;
    const auto transitions=v5::direct_connect(phased,phased.start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(2),approaches);
    require(!transitions.success&&transitions.reason=="no_valid_direct_manoeuvre",
      "bounded blocked phase fixture must exhaust candidates without accepting collision");
    require(transitions.metrics.counters.at("phase_A_exhausted")==1&&
        transitions.metrics.counters.at("phase_B_exhausted")==1&&
        transitions.metrics.counters.at("phase_C_exhausted")==1&&
        transitions.metrics.counters.at("phase_B_generated")==24&&
        transitions.metrics.counters.at("phase_C_generated")==16,
      "normal direct phases must retain source counts and advance only after prior phases exhaust");
    require(transitions.metrics.counters.at("phase_B_optimized_outcome_problems")==2&&
        transitions.metrics.counters.find("phase_B_initial_fallback_problems")==transitions.metrics.counters.end(),
      "Gaussian bases must come from completed optimized outcomes of each target/family");
    auto stopped=phased;stopped.config.direct_max_evaluations=1;
    const auto phase_budget=v5::direct_connect(stopped,stopped.start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(1),approaches);
    require(!phase_budget.success&&phase_budget.reason=="evaluation_budget"&&phase_budget.metrics.evaluations==1&&
        phase_budget.metrics.counters.at("interrupted_schedule_phase_A_evaluation_budget")==1&&
        phase_budget.metrics.counters.find("phase_B_generated")==phase_budget.metrics.counters.end(),
      "global exhaustion in phase A must classify later phases as never generated without renewing credit");
    auto long_vehicle=r;
    long_vehicle.geometry.trailer_wheelbase=10;
    long_vehicle.goal.max_longitudinal=14.773;
    long_vehicle.start={19.873,0,0,0};
    auto long_result=v5::direct_connect(long_vehicle,long_vehicle.start,0.1,1,0.5,
      v5::Clock::now()+std::chrono::seconds(2),{});
    require(long_result.success,"selected longer trailer geometry must reach its own goal");
    require(std::abs(long_result.trajectory.initial_steering-0.1)<1e-12,
      "direct connector must preserve the measured incoming steering");
    require(!long_result.trajectory.controls.empty()&&long_result.trajectory.controls.front().signed_distance==0,
      "incoming steering changes need an explicit stationary interval");
    auto forward=r;forward.goal.arrival_direction=1;forward.start={-2.127,0,0,0};
    auto forward_result=v5::direct_connect(forward,forward.start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(2),{});
    require(forward_result.success,"forward arrival must preserve explicit forward gear");
    auto forward_verdict=v5::replay(forward_result.trajectory,forward.geometry,forward.physical_grid,
      forward.limits,&forward.goal,nullptr,&forward.parking_grid);
    require(forward_verdict.valid&&forward_verdict.direction==1,"forward goal-out reversal has wrong direction");
    auto flexible=r;flexible.goal.arrival_direction=0;
    flexible.goal.nominal_orientation=false;flexible.goal.either_yaw=true;
    const auto& g=flexible.geometry;
    const double offset=g.trailer_wheelbase-g.hitch_offset;
    const double span_min=std::min(offset-g.truck_rear_overhang-g.collision_margin,
                                  -g.trailer_rear_overhang-g.collision_margin);
    const double span_max=std::max(offset+g.truck_wheelbase+g.truck_front_overhang+g.collision_margin,
                                   g.trailer_wheelbase+g.trailer_front_overhang+g.collision_margin);
    const double mirrored_truck=span_min+span_max-offset;
    flexible.start={mirrored_truck-10,0,-v5::pi,-v5::pi};
    auto mirrored_result=v5::direct_connect(flexible,flexible.start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(3),{});
    require(mirrored_result.success,"opposite-facing flexible goal must mirror the entire rig within the same bay");
    auto mirrored_verdict=v5::replay(mirrored_result.trajectory,flexible.geometry,flexible.physical_grid,
      flexible.limits,&flexible.goal,nullptr,&flexible.parking_grid);
    require(mirrored_verdict.valid&&std::abs(std::abs(v5::wrap_to_pi(mirrored_verdict.terminal.psi2))-v5::pi)<1e-6,
      "flexible goal cannot retain nominal trailer axle while flipping an asymmetric rig");
    auto blocked=r;
    for(auto& c:blocked.physical_grid.cells)c=100;
    blocked.parking_grid=blocked.physical_grid;
    auto rejected=v5::direct_connect(blocked,r.start,0,1,0.5,
      v5::Clock::now()+std::chrono::milliseconds(50),approaches);
    require(!rejected.success,"collision-blocked direct connector must not publish a trajectory");
    auto expired=v5::direct_connect(r,r.start,0,1,0.5,v5::Clock::now(),approaches);
    require(!expired.success&&expired.reason=="deadline","expired direct deadline must fail explicitly");
    auto tiny=r;tiny.config.direct_max_evaluations=0;
    auto exhausted=v5::direct_connect(tiny,r.start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(1),approaches);
    require(!exhausted.success&&exhausted.reason=="evaluation_budget","evaluation pool cannot renew");
    auto dense=r;dense.limits.replay_resolution=1e-100;
    auto unrepresentable=v5::direct_connect(dense,r.start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(1),approaches);
    require(!unrepresentable.success&&unrepresentable.reason=="integration_step_count_unrepresentable",
      "unrepresentable integration counts must fail before floating-to-integer conversion");
    auto parallel=r;parallel.config.direct_max_evaluations=0;
    v5::Approach selected;
    selected.goal_state={7.873,0,0,0};selected.state=r.start;selected.arrival_direction=-1;
    for(int section=0;section<3;++section)
      selected.exit_controls.push_back({10.0/3,0,0,1,"exit_seed"});
    auto selected_reverse=v5::detail::parallel_direct_connect(parallel,r.start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(2),{selected},false,30);
    require(selected_reverse.success,"selected parallel R seed must not consume V5's disabled global row pool");
    require(selected_reverse.metrics.counters.at("selected_prefix_family")==0,
      "selected parallel family cannot silently change from R to FR");
    for(const auto& control:selected_reverse.trajectory.controls)
      require(control.signed_distance<0&&control.stationary_seconds==0,
        "parallel ramp connector cannot repair itself with unrequested stationary steering");
    auto selected_forward_reverse=v5::detail::parallel_direct_connect(parallel,{10.873,0,0,0},0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(2),{selected},true,30);
    require(selected_forward_reverse.success,"selected parallel FR geometric prefix must retain the chosen family");
    require(selected_forward_reverse.metrics.counters.at("selected_prefix_family")==1,
      "parallel FR selection was lost");
    auto offset_start=r.start;offset_start.y1=0.2;
    const std::vector<v5::Approach> selected_exits{selected,selected,selected,selected};
    auto limited=v5::detail::parallel_direct_connect(parallel,offset_start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(2),selected_exits,false,1);
    require(!limited.success&&limited.metrics.counters.at("seed_attempts")==3,
      "parallel attempt must solve only three selected exit seeds");
    require(limited.metrics.counters.at("maximum_seed_nfev")<=1&&limited.metrics.counters.at("solver_nfev")<=3,
      "each selected parallel seed needs its own bounded non-Jacobian credit");
    require(limited.metrics.counters.at("parameter_rows")>limited.metrics.counters.at("solver_nfev"),
      "Jacobian parameter rows must be diagnosed separately from solver nfev credit");
    // The straight zero-steering +0.2 m lateral fixture does not converge in
    // the source SciPy R-S solver's same 30-nfev allowance (scaled seam0.699).
    // It is a bounded attempt, not an assumed feasible positive regression.
    auto lateral_attempt=v5::detail::parallel_direct_connect(parallel,offset_start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(3),{selected},false,30);
    require(lateral_attempt.metrics.counters.at("maximum_seed_nfev")<=30,
      "difficult selected parallel attempt exceeded source per-seed credit");
    if(lateral_attempt.success)require(v5::replay(lateral_attempt.trajectory,parallel.geometry,
      parallel.physical_grid,parallel.limits,&parallel.goal,nullptr,&parallel.parking_grid).valid,
      "a difficult accepted R-S attempt still needs independent physical replay");
    // This curved, locally perturbed fixture is source-validated: the same
    // source R-S solver accepts within30nfev/162parameterrows, with no goal,
    // articulation, steering or seam tolerance changes.
    auto curved=selected;curved.exit_controls.clear();curved.state=curved.goal_state;
    double applied=0;
    for(double target:{0.1,-0.15,0.05}) {
      const int count=static_cast<int>(std::ceil(3.4/0.1));const double ds=3.4/count;
      for(int step=0;step<count;++step) {
        applied+=std::clamp(target-applied,-parallel.limits.steering_per_metre*ds,parallel.limits.steering_per_metre*ds);
        curved.state=v5::propagate(curved.state,applied,ds,parallel.geometry);
      }
      curved.exit_controls.push_back({3.4,target,0,1,"exit_seed"});
    }
    auto curved_start=curved.state;curved_start.x1+=0.1;curved_start.y1+=0.1;
    curved_start.psi1+=0.001;curved_start.psi2+=0.0005;
    auto selected_optimized=v5::detail::parallel_direct_connect(parallel,curved_start,applied,1,0.5,
      v5::Clock::now()+std::chrono::seconds(3),{curved},false,30);
    if(!selected_optimized.success) {
      std::cerr<<"selected offset reason="<<selected_optimized.reason;
      for(const auto& counter:selected_optimized.metrics.counters)std::cerr<<' '<<counter.first<<'='<<counter.second;
      std::cerr<<'\n';
    }
    require(selected_optimized.success,"source-validated curved parallel R seed must refine its perturbed seam");
    require(selected_optimized.metrics.counters.at("solver_nfev")>0,"curved fixture must exercise nonlinear seam refinement");
    require(selected_optimized.metrics.counters.at("maximum_seed_nfev")<=30,
      "parallel optimizer exceeded source per-seed nfev credit");
    auto single=selected;single.exit_controls={{10,0,0,1,"single_arc"}};
    auto single_result=v5::detail::parallel_variant_connect(parallel,r.start,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(2),{{single,{},{}}},"r_straight_1",30);
    require(single_result.success&&single_result.metrics.counters.at("selected_section_count")==1,
      "source single-section reverse variant must be generated and independently accepted");
    // Genuine curved RFR/FRFR witnesses checked against the source fast solver:
    // 75/95parameterrows respectively, both accepted within30nfev and seam.5.
    // The known prefix is supplied as an RS-fit-style selected seed, exercising
    // exact actual gear phases and nonzero steering across every cusp.
    for(bool four_gears:{false,true}) {
      const std::string variant=four_gears?"frfr_2x2x2x3":"rfr_2x2x3";
      const std::vector<double> prefix=four_gears?std::vector<double>{2,2,3,3,4,4}:std::vector<double>{2,2,3,3};
      const double net=four_gears?6:2;
      auto begin=curved.state;
      for(int step=0;step<static_cast<int>(std::llround(net/0.1));++step)
        begin=v5::propagate(begin,0.05,-0.1,parallel.geometry);
      v5::detail::ParallelEntrySeed seed{curved,prefix,std::vector<double>(prefix.size(),0.05)};
      auto multi=v5::detail::parallel_variant_connect(parallel,begin,0.05,four_gears?1:-1,0.5,
        v5::Clock::now()+std::chrono::seconds(3),{seed},variant,30);
      if(!multi.success) {
        std::cerr<<variant<<" failed: "<<multi.reason;
        for(const auto& counter:multi.metrics.counters)std::cerr<<' '<<counter.first<<'='<<counter.second;
        std::cerr<<'\n';
      }
      require(multi.success,"source-validated curved multi-cusp seed must retain its full articulated gear sequence");
      require(multi.metrics.counters.at("selected_section_count")==static_cast<std::uint64_t>(four_gears?9:7),
        "selected multi-cusp section count was silently replaced by FR");
      require(multi.metrics.counters.at("rs_prefix_seed_count")==1,"explicit selected prefix seed was discarded");
      require(std::abs(multi.trajectory.initial_steering-0.05)<1e-12&&
          multi.trajectory.start_direction==(four_gears?1:-1),"multi-cusp connector reset its measured initial steering/gear");
      std::string sequence;
      for(const auto& control:multi.trajectory.controls) {
        const char gear=control.direction>0?'F':'R';
        if(sequence.empty()||sequence.back()!=gear)sequence.push_back(gear);
        require(control.signed_distance!=0&&control.stationary_seconds==0,
          "ramped multi-cusp connector cannot insert stationary steering to repair continuity");
      }
      require(sequence==(four_gears?"FRFR":"RFR"),"multi-cusp propagation lost an explicitly selected direction phase");
      require(v5::replay(multi.trajectory,parallel.geometry,parallel.physical_grid,parallel.limits,
          &parallel.goal,nullptr,&parallel.parking_grid).valid,"multi-cusp candidate failed independent whole-path replay");
    }
    auto far=r.start;far.y1=10;
    std::vector<v5::detail::ParallelEntrySeed> three_windows(4,{selected,{},{}});
    auto window_fr=v5::detail::parallel_variant_connect(parallel,far,0,1,0.5,
      v5::Clock::now()+std::chrono::seconds(3),three_windows,"fr_3x3",1);
    require(!window_fr.success&&window_fr.metrics.counters.at("matched_exit_count")==3&&
        window_fr.metrics.counters.at("window_geometry_seed_count")==6&&window_fr.metrics.counters.at("seed_attempts")==6,
        "source window FR must retain two deterministic prefix seeds per each of three matched exits");
    require(window_fr.metrics.counters.at("maximum_seed_nfev")<=1,
      "expanded source window FR seeds cannot renew any individual seed's nfev credit");
    std::cout<<"goal-out shooting tests passed\n";
    return 0;
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
