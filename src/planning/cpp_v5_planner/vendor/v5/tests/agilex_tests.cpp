
#include "v5/planner.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void check(bool value,const char* message){if(!value)throw std::runtime_error(message);}
void near(double value,double expected){check(std::abs(value-expected)<3e-12,"rear-hitch propagation disagrees with Python golden");}
v5::Request fixture(int arrival) {
  v5::Request r;
  r.geometry={.65,-.28,2.75,.74,.30,.15,.62,.395,.51,.10};
  r.limits.steering=v5::radians(25);r.limits.body_sample_resolution=.05;
  r.physical_grid={300,300,.1,-15,-15,0,std::vector<std::int8_t>(90000,0)};
  r.transit_grid=r.parking_grid=r.physical_grid;
  r.start={2,0,0,0};r.start_direction=arrival;
  const auto terminal=v5::propagate(r.start,0,arrival*2.,r.geometry);
  const auto axle=v5::trailer_axle(terminal,r.geometry);
  const auto& g=r.geometry;
  r.goal={axle.first,axle.second,0,-g.trailer_rear_overhang-g.collision_margin-.15,
    g.trailer_wheelbase-g.hitch_offset+g.truck_wheelbase+g.truck_front_overhang+g.collision_margin+.15,
    -g.truck_width/2-g.collision_margin-.1,g.truck_width/2+g.collision_margin+.1,
    v5::radians(8),v5::radians(3),r.limits.steering,true,true,false,arrival};
  r.config.enable_lane=false;r.config.enable_refinement=false;r.config.enable_fallback=false;
  r.config.agilex_direct_policy=true;r.config.direct_longer_seconds=0;
  r.config.direct_residual_step=.35;r.config.direct_clearance_samples=12;
  r.config.direct_seed_steering_deg={25,15};r.config.direct_max_evaluations=20000;
  r.config.total_seconds=3;r.config.direct_seconds=2;
  r.timing.lateral_acceleration=0;
  return r;
}
void check_golden() {
  const auto r=fixture(1);
  const auto forward=v5::propagate({2,-.3,.2,-.1},.3,.1,r.geometry);
  near(forward.x1,2.0974970209285546);near(forward.y1,-.27780892753371667);
  near(forward.psi1,.24759019224763446);near(forward.psi2,-.09314748744201418);
  const auto reverse=v5::propagate({2,-.3,.2,-.1},-.3,-.1,r.geometry);
  near(reverse.x1,1.9025029790714452);near(reverse.y1,-.3221910724662833);
  near(reverse.psi1,.24759019224763446);near(reverse.psi2,-.11643349374730086);
  auto grid=r.physical_grid;
  check(v5::state_valid(r.start,r.geometry,grid,r.limits),"rear hitch footprint rejected");
  auto invalid=r.geometry;invalid.hitch_offset=std::numeric_limits<double>::quiet_NaN();
  check(!v5::state_valid(r.start,invalid,grid,r.limits),"nonfinite hitch accepted");
  invalid=r.geometry;invalid.trailer_wheelbase=-2;
  check(!v5::state_valid(r.start,invalid,grid,r.limits),"negative physical length accepted");
}
void check_native_plans() {
  for(int direction:{-1,1}) {
    auto r=fixture(direction);v5::validate_request(r);
    auto result=v5::plan(r);
    if(!result.success)std::cerr<<"AgileX direction "<<direction<<": "<<result.reason<<'\n';
    check(result.success&&result.replay.valid,"native rear-hitch direct plan failed");
    check(result.stages.back().name=="direct","no-lane mode invoked lane/recovery search");
    check(result.stages.back().counters.at("primary_tier_started")==1,"primary tier missing");
    for(const auto& control:result.trajectory.controls)
      check(std::abs(control.steering)<=r.limits.steering+1e-12,"native steering exceeds robot limit");
    check(result.reference.velocity.front()==0&&result.reference.velocity.back()==0,"native timing not stopped");
    r.goal.arrival_direction=0;
    result=v5::plan(r);
    check(result.success,"either-gear nominal-facing goal failed");
    check(result.stages.back().reason==(direction>0?"direct_F":"direct_R"),
          "either-arrival search chose a shunt before a valid single-gear path");
    check(result.stages.back().counters.at("single_gear_started")==1&&
          result.stages.back().counters.count("two_gear_started")==0&&
          result.stages.back().counters.count("generated_FR")==0&&
          result.stages.back().counters.count("generated_RF")==0,
          "mixed-gear candidates were generated before the single-gear pass finished");
    r.cancel_requested=[](){return true;};result=v5::plan(r);
    check(!result.success&&result.reason=="cancelled","cancelled request accepted");
  }
  auto r=fixture(-1);int polls=0;
  r.start.psi1=.4;r.start.psi2=.2;
  r.cancel_requested=[&](){return ++polls>10;};
  auto cancelled=v5::plan(r);
  check(!cancelled.success&&cancelled.reason=="cancelled","in-flight cancellation not propagated");
  // A cancelled mission must not leak cancellation into the next call on the
  // same thread (scope restoration also applies to nested mission calls).
  r=fixture(-1);check(v5::plan(r).success,"cancellation leaked across requests");
}
void check_recorded_forward_starts() {
  // December 2 forward goals: the old R/FR/F/RF first-valid search accepted
  // FR without attempting F. These starts also exercise nonzero articulation.
  const std::array<std::array<double,7>,3> cases{{
    {{3.7169218919,.7358028748,.0164031096,-.1043218449,11.1545416297,1.0381326196,.0391956019}},
    {{3.8371110716,.2976433094,-.2327053825,-.2531811595,10.1126254621,.7746595657,.0403820756}},
    {{3.1989601960,-.7543240840,.1303130818,.0593419895,9.4671213418,.7902648920,.1304033079}}
  }};
  for(const auto& c:cases) {
    auto r=fixture(1);r.geometry.trailer_wheelbase=2.82;r.geometry.trailer_rear_overhang=.46;
    r.physical_grid={600,400,.1,-20,-20,0,std::vector<std::int8_t>(240000,0)};
    r.transit_grid=r.parking_grid=r.physical_grid;
    r.limits.steering=v5::radians(21);r.config.direct_seed_steering_deg={21,15};
    r.goal.max_steering=r.limits.steering;
    r.start={c[0],c[1],c[2],c[2]-c[3]};
    r.goal.origin_x=c[4];r.goal.origin_y=c[5];r.goal.yaw=c[6];r.goal.arrival_direction=0;
    auto result=v5::plan(r);
    if(!result.success||result.stages.back().reason!="direct_F") {
      std::cerr<<"Recorded forward start "<<c[0]<<": "<<result.reason<<'\n';
      for(const auto& stage:result.stages)std::cerr<<stage.name<<": "<<stage.reason<<'\n';
    }
    check(result.success&&result.stages.back().reason=="direct_F"&&result.replay.valid,
          "recorded forward goal failed the single-gear-first search");
    check(result.stages.back().counters.count("two_gear_started")==0,
          "recorded forward goal unnecessarily tried two gears");
  }
}
void check_shunt_after_single_gear_pass() {
  auto r=fixture(1);
  // The goal is ahead but explicitly requires reverse arrival. A shunt must
  // remain available after the bounded single-gear pass finds no solution.
  r.goal.arrival_direction=-1;
  const auto result=v5::plan(r);
  check(result.success&&result.replay.valid&&result.stages.back().reason=="direct_FR",
        "single-gear priority prevented a required reverse-arrival shunt");
  const auto& counters=result.stages.back().counters;
  check(counters.at("single_gear_started")==1&&counters.at("two_gear_started")==1&&
        counters.count("generated_F")==0&&counters.count("accepted_R")==0,
        "shunt search ignored the single-gear pass or explicit arrival restriction");
}
void check_longer_tier() {
  for(int arrival:{-1,1}) {
    auto r=fixture(arrival);
    // Simulate a shortened remaining mission budget after the primary tier's
    // reserved allocation has elapsed; no expensive nonlinear search is needed.
    r.config.direct_longer_seconds=3;
    auto result=v5::direct_connect(r,r.start,0,arrival,.5,v5::Clock::now()+std::chrono::seconds(2),{});
    check(result.success&&result.reason==(arrival<0?"direct_RFR":"direct_FRF"),
          "normal longer tier did not reconstruct its explicit three-gear family");
    check(result.metrics.counters.count("primary_tier_started")==0&&
          result.metrics.counters.at("longer_tier_started")==1,"reserved primary deadline was reset");
    std::string gears;
    for(const auto& control:result.trajectory.controls) {
      const char gear=control.direction>0?'F':'R';
      if(gears.empty()||gears.back()!=gear)gears.push_back(gear);
    }
    check(gears==(arrival<0?"RFR":"FRF"),"three-gear controls were collapsed to a short family");
    const auto audit=v5::replay(result.trajectory,r.geometry,r.physical_grid,r.limits,&r.goal);
    check(audit.valid,"three-gear family failed full physical/goal/switch-history replay");
  }
  auto r=fixture(-1);r.config.direct_longer_seconds=.25;
  auto short_result=v5::direct_connect(r,r.start,0,-1,.5,v5::Clock::now()+std::chrono::seconds(2),{});
  check(short_result.success&&short_result.metrics.counters.at("primary_tier_started")==1&&
        short_result.metrics.counters.count("longer_tier_started")==0,
        "an accepted short-family plan incorrectly invoked the longer tier");
  r.start.psi1=.3;r.start.psi2=.2;r.config.direct_max_evaluations=1;
  const auto exhausted=v5::direct_connect(r,r.start,0,-1,.5,v5::Clock::now()+std::chrono::seconds(2),{});
  check(!exhausted.success&&exhausted.metrics.counters.at("primary_parameter_rows")==1&&
        exhausted.metrics.counters.at("longer_parameter_rows")==1&&exhausted.metrics.evaluations==2,
        "longer tier did not receive exactly one fresh independent evaluation allowance");
}
}
int main(){try{check_golden();check_native_plans();check_recorded_forward_starts();check_shunt_after_single_gear_pass();check_longer_tier();std::cout<<"AgileX native contracts passed\n";return 0;}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
