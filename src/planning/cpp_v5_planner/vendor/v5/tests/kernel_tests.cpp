#include "v5/planner.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
void check(bool condition,const std::string& message) {
  if(!condition) throw std::runtime_error(message);
}
void near(double actual,double expected,double tolerance,const std::string& message) {
  check(std::isfinite(actual) && std::abs(actual-expected)<=tolerance,message+
    " actual="+std::to_string(actual)+" expected="+std::to_string(expected));
}
v5::Grid free_grid() {
  v5::Grid grid;grid.width=500;grid.height=500;grid.resolution=0.2;
  grid.cells.resize(static_cast<std::size_t>(grid.width)*grid.height,0);return grid;
}
void set_cell(v5::Grid& grid,double x,double y,int value=100) {
  const int gx=static_cast<int>(std::floor((x-grid.origin_x)/grid.resolution));
  const int gy=static_cast<int>(std::floor((y-grid.origin_y)/grid.resolution));
  grid.cells.at(static_cast<std::size_t>(gy)*grid.width+gx)=static_cast<std::int8_t>(value);
}
void check_state(const v5::State& actual,const v5::State& expected,double tolerance,const std::string& name) {
  near(actual.x1,expected.x1,tolerance,name+" x");near(actual.y1,expected.y1,tolerance,name+" y");
  near(v5::wrap_to_pi(actual.psi1-expected.psi1),0,tolerance,name+" truck yaw");
  near(v5::wrap_to_pi(actual.psi2-expected.psi2),0,tolerance,name+" trailer yaw");
}
void test_propagation() {
  const v5::Geometry g;
  // Generated with the installed shared common.propagate_steering, not with
  // the native RK4 search implementation. Cover both gears and angle wrap.
  check_state(v5::propagate({13.2,-8.1,2.9,2.4},.31,.15,g),
    {13.054070457234719,-8.065300271946107,2.9162878392412503,2.40927336376367},2e-13,"forward golden");
  check_state(v5::propagate({13.2,-8.1,2.9,2.4},-.42,-.1,g),
    {13.2972731931205,-8.123189112410973,2.9151380524164274,2.3941018070384907},2e-13,"reverse golden");
  check_state(v5::propagate({2,-3,v5::pi-.001,-v5::pi+.002},.2,.1,g),
    {1.900000493387455,-3.000243575611303,-3.1357211269623804,-3.1394788324532072},2e-13,"wrap golden");
  for(const double wheelbase:{8.0,10.0,15.0}) {
    auto geometry=g;geometry.trailer_wheelbase=wheelbase;
    const v5::State start{20,30,.9,.2};auto state=start;
    for(int i=0;i<100;++i) state=v5::propagate(state,.3,.1,geometry);
    for(int i=0;i<100;++i) state=v5::propagate(state,.3,-.1,geometry);
    check_state(state,start,4e-12,"self-adjoint propagation");
  }
  near(v5::wrap_to_pi(v5::pi),-v5::pi,0,"pi wrap");
  near(v5::trailer_axle({20,20,0,0},g).first,12.127,1e-12,"front hitch axle");
}
void test_grid_and_collision() {
  auto grid=free_grid();grid.validate();
  check(!grid.occupied(10,10,100),"free cell");
  check(grid.occupied(-.001,10,100),"outside occupied");
  check(grid.occupied(std::numeric_limits<double>::quiet_NaN(),10,100),"nan occupied");
  set_cell(grid,10,10,-1);check(grid.occupied(10,10,100),"unknown occupied");
  set_cell(grid,10,10,99);check(!grid.occupied(10,10,100),"threshold exact");
  check(grid.occupied(10,10,99),"configured threshold");
  auto rotated=grid;rotated.origin_x=5;rotated.origin_y=-3;rotated.origin_yaw=v5::pi/2;
  check(rotated.occupied(5-10.01,-3+10.01,99),"rotated grid occupancy");
  auto invalid=grid;invalid.cells.pop_back();bool threw=false;
  try{invalid.validate();}catch(const std::invalid_argument&){threw=true;}
  check(threw,"grid shape rejected");
  v5::Geometry geometry;v5::Limits limits;v5::State state{30,30,0,0};
  check(invalid.occupied(30,30,100),"malformed grid fails closed before a valid early cell");
  check(!v5::state_valid(state,geometry,invalid,limits),"malformed footprint grid fails closed");
  for(int coordinate=0;coordinate<3;++coordinate) {
    auto nonfinite=grid;
    if(coordinate==0) nonfinite.origin_x=std::numeric_limits<double>::quiet_NaN();
    if(coordinate==1) nonfinite.origin_y=std::numeric_limits<double>::infinity();
    if(coordinate==2) nonfinite.origin_yaw=std::numeric_limits<double>::quiet_NaN();
    check(nonfinite.occupied(30,30,100),"nonfinite map origin occupied");
    std::string invalid_reason;
    check(!v5::state_valid(state,geometry,nonfinite,limits,&invalid_reason) &&
          invalid_reason=="invalid_collision_configuration","nonfinite map origin rejects footprint");
  }
  auto overflowing=grid;overflowing.origin_x=-1e308;overflowing.origin_yaw=v5::pi/4;
  check(overflowing.occupied(1e308,1e308,100),"nonfinite derived grid coordinate fails closed");
  check(v5::state_valid(state,geometry,grid,limits),"free articulated footprint");
  // Query, mutate the map, and query again: cached geometry must never cache
  // an earlier map answer. The point is in the truck interior.
  set_cell(grid,30,30,100);
  std::string reason;check(!v5::state_valid(state,geometry,grid,limits,&reason),"interior obstacle rejected");
  check(reason=="truck_collision_or_map_bounds","truck diagnostic");
  set_cell(grid,30,30,0);check(v5::state_valid(state,geometry,grid,limits),"map edit current");
  const auto axle=v5::trailer_axle(state,geometry);
  set_cell(grid,axle.first,axle.second,100);
  check(!v5::state_valid(state,geometry,grid,limits,&reason),"trailer obstacle rejected");
  check(reason=="trailer_collision_or_map_bounds","trailer diagnostic");
  set_cell(grid,axle.first,axle.second,0);
  state.psi2=-limits.articulation-.01;
  check(!v5::state_valid(state,geometry,grid,limits,&reason) && reason=="articulation_limit_exceeded","articulation rejected");
}
v5::ParkingGoal goal_at(const v5::State& state,const v5::Geometry& g) {
  v5::ParkingGoal goal;const auto axle=v5::trailer_axle(state,g);
  goal.origin_x=axle.first;goal.origin_y=axle.second;goal.yaw=state.psi2;
  goal.min_longitudinal=-g.trailer_rear_overhang-g.collision_margin-.5;
  goal.max_longitudinal=g.trailer_wheelbase-g.hitch_offset+g.truck_wheelbase+g.truck_front_overhang+g.collision_margin+.5;
  goal.min_lateral=-g.trailer_width/2-g.collision_margin-.5;
  goal.max_lateral=-goal.min_lateral;return goal;
}
void test_goal() {
  const v5::Geometry g;const v5::State nominal{30,30,0,0};auto goal=goal_at(nominal,g);
  check(v5::goal_contains(nominal,0,-1,g,goal),"nominal goal accepted");
  check(!v5::goal_contains(nominal,0,1,g,goal),"arrival gear required");
  auto shifted=nominal;shifted.x1+=.6;
  check(!v5::goal_contains(shifted,0,-1,g,goal),"truck front outside envelope rejected");
  shifted=nominal;shifted.y1+=.6;
  check(!v5::goal_contains(shifted,0,-1,g,goal),"whole body lateral containment");
  check(!v5::goal_contains(nominal,goal.max_steering+.01,-1,g,goal),"parking physical steering");
  goal.arrival_direction=0;check(v5::goal_contains(nominal,0,1,g,goal),"flexible arrival");
  goal.min_longitudinal=-30;goal.max_longitudinal=30;goal.min_lateral=-30;goal.max_lateral=30;
  auto yawed=nominal;yawed.psi1=yawed.psi2=.2;
  check(!v5::goal_contains(yawed,0,1,g,goal),"directed trailer yaw tolerance mandatory");
  goal.require_yaw=false;
  check(v5::goal_contains(yawed,0,1,g,goal),"optional trailer yaw tolerance disabled explicitly");
  goal.require_yaw=true;
  auto reversed=nominal;reversed.psi1=v5::pi;reversed.psi2=v5::pi;
  check(!v5::goal_contains(reversed,0,1,g,goal),"nominal polarity mandatory");
  goal.nominal_orientation=false;goal.either_yaw=true;
  check(v5::goal_contains(reversed,0,1,g,goal),"flexible polarity with folded yaw");
}
v5::Trajectory straight_trajectory() {
  v5::Trajectory t;t.start={30,30,0,0};
  for(int i=0;i<20;++i) t.controls.push_back({.1,0,0,1,"lane"});
  return t;
}
void test_replay() {
  const auto grid=free_grid();const v5::Geometry g;const v5::Limits limits;
  auto t=straight_trajectory();auto result=v5::replay(t,g,grid,limits);
  check(result.valid,"straight replay");near(result.terminal.x1,32,1e-12,"straight endpoint");
  check(t.states.size()==t.controls.size()+1,"one state per interval");
  check(v5::replay(t,g,grid,limits).valid,"replay compares equal states");
  auto nonfinite_limits=limits;nonfinite_limits.steering=std::numeric_limits<double>::quiet_NaN();
  check(v5::replay(t,g,grid,nonfinite_limits).reason=="invalid_replay_limits","public replay rejects NaN steering limit");
  t.states.back().x1+=1e-5;
  check(v5::replay(t,g,grid,limits).reason=="kinematic_replay_disagreement","endpoint reset rejected");
  t=straight_trajectory();t.controls[0].signed_distance=-.1;
  check(v5::replay(t,g,grid,limits).reason=="signed_distance_direction_mismatch","direction explicit");
  t=straight_trajectory();t.start_direction=-1;t.initial_distance_since_switch=.1;
  check(v5::replay(t,g,grid,limits).reason=="minimum_switch_distance_not_met","incoming cusp history");
  t=straight_trajectory();t.controls[0].steering=.1;
  check(v5::replay(t,g,grid,limits).reason=="steering_rate_limit_exceeded","moving steering rate enforced");
  t=straight_trajectory();t.controls.insert(t.controls.begin(),{0,.1,0,1,"direct"});
  check(v5::replay(t,g,grid,limits).reason=="invalid_stationary_steering_transition","stationary duration enforced");
  t=straight_trajectory();t.controls.clear();t.controls.push_back({0,.1,.4,1,"direct"});
  auto stationary=v5::replay(t,g,grid,limits);check(stationary.valid,"stationary steering accepted");
  check_state(stationary.terminal,t.start,0,"stationary holds body pose");
  t=straight_trajectory();t.controls.clear();t.controls.push_back({1,.1,0,1,"lane"});
  result=v5::replay(t,g,grid,limits);check(result.valid,"ramped control replay");
  auto expected=t.start;double steering=0;
  for(int i=0;i<10;++i){steering=std::min(.1,steering+.035);expected=v5::propagate(expected,steering,.1,g);}
  check_state(result.terminal,expected,1e-12,"moving target is spatial ramp");
  auto transit=grid;set_cell(transit,30,30,100);t=straight_trajectory();
  check(v5::replay(t,g,grid,limits,nullptr,&transit).reason.find("transit_restriction:")==0,"lane transit restriction");
  t=straight_trajectory();auto parking=grid;set_cell(parking,30,30,100);
  check(v5::replay(t,g,grid,limits,nullptr,nullptr,&parking).reason.find("parking_restriction:")==0,"parking restriction");
}
void test_timing() {
  const auto grid=free_grid();const v5::Geometry g;const v5::Limits limits;v5::TimingConfig cfg;
  auto t=straight_trajectory();
  t.controls.push_back({0,.1,.4,-1,"direct"});
  for(int i=0;i<20;++i)t.controls.push_back({-.1,.1,0,-1,"direct"});
  check(v5::replay(t,g,grid,limits).valid,"timing source replay");
  auto ref=v5::time_parameterize(t,g,cfg);
  check(v5::timing_violations(ref,cfg).empty(),"timing independent audit");
  near(ref.velocity.front(),0,0,"start stopped");near(ref.velocity.back(),0,0,"end stopped");
  near(ref.velocity[20],0,0,"cusp stopped");near(ref.velocity[21],0,0,"stationary interval end stopped");
  check(ref.velocity[25]<0,"reverse speed signed");
  check(ref.time.back()>0 && ref.station.back()>0,"time and station advance");
  ref.velocity.back()=.1;check(!v5::timing_violations(ref,cfg).empty(),"audit rejects moving terminal");
  ref=v5::time_parameterize(t,g,cfg);ref.steering_rate[0]=100;
  check(!v5::timing_violations(ref,cfg).empty(),"audit rejects steering slew");
  ref=v5::time_parameterize(t,g,cfg);ref.time[1]=std::numeric_limits<double>::quiet_NaN();
  check(!v5::timing_violations(ref,cfg).empty(),"audit rejects nonfinite");
  t.controls.clear();t.states={t.start};
  ref=v5::time_parameterize(t,g,cfg);
  check(ref.time.size()==1 && ref.time[0]==0 && v5::timing_violations(ref,cfg).empty(),"empty parked trajectory timing");
}
void test_recovery_restrictions() {
  const v5::Geometry geometry;const v5::Limits limits;const auto physical=free_grid();
  auto transit=physical,parking=physical;
  set_cell(parking,30,30,100);
  v5::Trajectory trajectory;trajectory.start={30,30,0,0};
  for(int i=0;i<200;++i) trajectory.controls.push_back({.1,0,0,1,"recovery_empty_spaces"});
  for(int i=0;i<20;++i) trajectory.controls.push_back({.1,0,0,1,"lane"});
  auto goal=goal_at({52,30,0,0},geometry);goal.arrival_direction=1;
  auto result=v5::replay(trajectory,geometry,physical,limits,&goal,&transit,&parking);
  check(result.valid,"empty-space recovery may leave a remote parking-map bay then rejoin lane");
  auto zero_lane=trajectory;zero_lane.states.clear();
  for(std::size_t i=200;i<zero_lane.controls.size();++i) zero_lane.controls[i].stage="direct_F";
  check(v5::replay(zero_lane,geometry,physical,limits,&goal,&transit,&parking).valid,
        "forward transit-valid recovery can rejoin a zero-control lane before direct motion");
  auto occupied=physical;set_cell(occupied,30,30,100);
  auto candidate=trajectory;candidate.states.clear();
  check(!v5::replay(candidate,geometry,occupied,limits,&goal,&transit,&parking).valid,
        "recovery cannot bypass occupied physical bodies");
  candidate=trajectory;candidate.states.clear();
  for(std::size_t i=0;i<200;++i)candidate.controls[i].stage="recovery_aisles";
  set_cell(transit,30,30,100);
  check(v5::replay(candidate,geometry,physical,limits,&goal,&transit,&parking).reason.find("transit_restriction:")==0,
        "aisle recovery retains the transit restriction");
  candidate=trajectory;candidate.states.clear();candidate.controls.front().stage="lane";
  check(v5::replay(candidate,geometry,physical,limits,&goal,nullptr,&parking).reason=="recovery_after_other_stage",
        "late recovery label cannot bypass parking restriction");
  candidate=trajectory;candidate.states.clear();candidate.controls[100].stage="recovery_aisles";
  check(v5::replay(candidate,geometry,physical,limits,&goal,nullptr,&parking).reason=="recovery_tier_label_mismatch",
        "mixed recovery tier labels rejected");
  auto coupled=straight_trajectory();
  for(auto& control:coupled.controls) control.stage="parallel";
  auto coupled_goal=goal_at({32,30,0,0},geometry);coupled_goal.arrival_direction=1;
  check(v5::replay(coupled,geometry,physical,limits,&coupled_goal,&transit,&parking).valid,
        "coupled parallel retains physical-only empty-bay traversal contract");
  coupled.states.clear();
  check(!v5::replay(coupled,geometry,occupied,limits,&coupled_goal,&transit,&parking).valid,
        "coupled parallel never bypasses an occupied physical body");
  v5::Trajectory reverse_recovery;reverse_recovery.start={30,30,0,0};
  for(int i=0;i<200;++i) reverse_recovery.controls.push_back({-.1,0,0,-1,"recovery_empty_spaces"});
  for(int i=0;i<20;++i) reverse_recovery.controls.push_back({.1,0,0,1,"lane"});
  auto reverse_goal=goal_at({12,30,0,0},geometry);reverse_goal.arrival_direction=1;
  check(v5::replay(reverse_recovery,geometry,physical,limits,&reverse_goal,&physical,&parking).valid,
        "mature reverse-ending recovery can switch into a forward lane without resetting gear");
  reverse_recovery.controls.erase(reverse_recovery.controls.begin()+1,reverse_recovery.controls.begin()+200);
  reverse_recovery.states.clear();
  check(v5::replay(reverse_recovery,geometry,physical,limits,nullptr,&physical,nullptr).reason=="minimum_switch_distance_not_met",
        "immature reverse-ending recovery still fails at the actual forward gear switch");
}
} // namespace

int main() {
  try {test_propagation();test_grid_and_collision();test_goal();test_replay();test_timing();test_recovery_restrictions();}
  catch(const std::exception& e){std::cerr<<"kernel test failure: "<<e.what()<<'\n';return 1;}
  std::cout<<"standalone physical kernel tests passed\n";return 0;
}
