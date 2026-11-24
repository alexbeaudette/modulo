#pragma once
#include "v5/planner.hpp"
#include <array>
#include <cmath>

namespace v5::detail {
struct ParallelVariantGate {
  const char* id;
  std::size_t exit_sections;
  bool prefix,wheelbase_units;
  double min_along,max_along,lateral,lateral_per_along,yaw,articulation,distance;
};
inline const std::array<ParallelVariantGate,5>& parallel_variant_gates() {
  static const std::array<ParallelVariantGate,5> gates{{
    {"r_straight_1",1,false,false,-1.5,1.5,.5,0,radians(5),radians(5),2},
    {"r_s_3",3,false,false,-6,6,2.5,0,radians(15),radians(20),7},
    {"fr_3x3",3,true,true,-2.5,-.25,.2,.35,radians(45),radians(30),2.5},
    {"rfr_2x2x3",3,true,true,-1,1,.75,0,radians(75),radians(40),1},
    {"frfr_2x2x2x3",3,true,true,-1.25,1.25,1,0,radians(100),radians(45),1.25}}};
  return gates;
}
inline bool parallel_gate_match(const ParallelVariantGate& gate,const State& state,const Approach& exit,
    const Geometry& geometry,double& score) {
  if(exit.exit_controls.size()!=gate.exit_sections) return false;
  const double dx=state.x1-exit.state.x1,dy=state.y1-exit.state.y1;
  const double c=std::cos(exit.state.psi1),s=std::sin(exit.state.psi1);
  const double along=c*dx+s*dy,lateral=-s*dx+c*dy;
  const double yaw=wrap_to_pi(state.psi1-exit.state.psi1);
  const double gamma=wrap_to_pi(state.psi1-state.psi2),exit_gamma=wrap_to_pi(exit.state.psi1-exit.state.psi2);
  const double relative=gamma-exit_gamma,articulation=gate.prefix?gamma:relative;
  const double unit=gate.wheelbase_units?geometry.trailer_wheelbase:1;
  if(along<unit*gate.min_along||along>unit*gate.max_along||
     std::abs(lateral)>unit*gate.lateral+gate.lateral_per_along*std::abs(along)||
     std::abs(yaw)>gate.yaw||std::abs(articulation)>gate.articulation||std::hypot(along,lateral)>unit*gate.distance) return false;
  score=std::pow(lateral/5,2)+std::pow(yaw/radians(15),2)+std::pow(relative/radians(15),2);
  if(!gate.prefix) score+=std::pow(along/5,2);
  return true;
}
}
