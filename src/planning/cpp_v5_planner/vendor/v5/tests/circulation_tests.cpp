#include "v5/planner.hpp"
#include "../src/circulation_internal.hpp"
#include "../src/point_route.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
v5::State aligned(double x,double y,double heading,const v5::Geometry& g) {
  const double offset=g.trailer_wheelbase-g.hitch_offset;
  return {x+offset*std::cos(heading),y+offset*std::sin(heading),heading,heading};
}
double error(const v5::State& a,const v5::State& b) {
  return std::max({std::hypot(a.x1-b.x1,a.y1-b.y1),std::abs(v5::wrap_to_pi(a.psi1-b.psi1)),
                   std::abs(v5::wrap_to_pi(a.psi2-b.psi2))});
}
v5::Request open_request() {
  v5::Request r;r.physical_grid={320,240,0.5,-50,-50,0,std::vector<std::int8_t>(320*240,0)};
  r.transit_grid=r.parking_grid=r.physical_grid;
  r.config.lane_seconds=4;r.config.lane_expansions=100;r.config.circulation_strategy="regional";
  r.roads={{"entry","gate","x",-40,0,15,25},
           {"side","corridor","y",-10,10,-30,30},
           {"court","court","x",-10,70,-30,-10}};
  return r;
}
std::vector<v5::Approach> final_region(const v5::Request& r,double x=50,double y=-20) {
  v5::Approach a;a.state=aligned(x,y,0,r.geometry);a.goal_state=a.state;
  a.backoff=0;a.lateral_tolerance=10;a.yaw_tolerance=v5::radians(20);
  return {a};
}
v5::detail::GuideTrace bent_trace() {
  return {{-25,20,0},{-5,20,0},{0,17,-v5::pi/2},{0,10,-v5::pi/2},
          {0,-5,-v5::pi/2},{0,-15,-v5::pi/2},{6,-20,0},{20,-20,0},{40,-20,0}};
}
void test_road_regions() {
  auto r=open_request();const auto final=final_region(r);
  const auto portals=v5::detail::derive_road_portals(r,bent_trace(),final,v5::Clock::now()+std::chrono::seconds(2));
  require(portals.size()==2,"guide must derive the side and court road legs");
  require(portals[0].road_id=="side"&&portals[1].road_id=="court","road order must follow heading-aware point guide");
  const auto& court=portals[1].approaches;
  require(court.size()>2,"broad road portal needs full-width physical representatives");
  auto late=aligned(38,-20,0,r.geometry);
  require(v5::detail::approaches_contain(late,r.geometry,court),"road portal must accept natural late alignment");
  auto bent=late;bent.psi1+=v5::radians(25);
  require(v5::detail::approaches_contain(bent,r.geometry,court),"permissive road portal must preserve physical articulation");
  require(!v5::detail::approaches_contain(aligned(45,-20,0,r.geometry),r.geometry,court),
      "portal cannot extend beyond the actual outgoing guide leg");
  require(!v5::detail::approaches_contain(aligned(38,-5,0,r.geometry),r.geometry,court),
      "portal cannot extend beyond road slab width");
  const auto centre=v5::trailer_axle(court.front().source_anchor,r.geometry);
  const auto representative=v5::trailer_axle(court.front().state,r.geometry);
  require(std::abs(centre.first-23)<1e-9,"guide source window must center on the full road slab");
  require(std::abs(representative.first-14)<1e-9,"physical representative must remain early guidance");
  for(const auto& a:court)require(v5::state_valid(a.state,r.geometry,r.transit_grid,r.limits),"unvalidated road representative");
  auto excluded=court;
  const auto axle=v5::trailer_axle(late,r.geometry);
  const std::array<std::int64_t,4> bucket{{v5::detail::approach_bucket(axle.first),v5::detail::approach_bucket(axle.second),0,0}};
  for(auto& a:excluded)a.excluded_buckets.push_back(bucket);
  require(!v5::detail::approaches_contain(late,r.geometry,excluded),"downstream failed handoff bucket must remain excluded");
  require(v5::detail::approaches_contain(late,r.geometry,excluded,false),"goal exclusions must not turn into guide occupancy");
}

struct LegCall {v5::State state;double steering{},history{};int direction{};std::uint64_t budget{},used_before{};v5::Deadline stop;};
void test_coordinator() {
  auto r=open_request();
  r.roads={{"entry","gate","x",-20,10,-10,10},{"middle","court","x",10,35,-10,10},
           {"outgoing","corridor","x",35,80,-10,10}};
  const auto final=final_region(r,60,0);
  const v5::detail::GuideTrace trace{{0,0,0},{9,0,0},{12,0,0},{28,0,0},{40,0,0},{55,0,0}};
  auto stop=v5::Clock::now()+std::chrono::seconds(4);
  const auto portals=v5::detail::derive_road_portals(r,trace,final,stop);
  require(portals.size()==2,"long drive must retain both semantic outgoing legs");
  const auto start=aligned(0,0,0,r.geometry);
  std::vector<LegCall> calls;std::uint64_t used=0;bool failed_final=false;
  v5::detail::RegionalHooks hooks;
  hooks.search=[&](const v5::Request& leg,const v5::State& state,double steering,int direction,double history,
      const std::vector<v5::Approach>& target,v5::Deadline deadline) {
    require(deadline<=stop,"regional child received renewed mission deadline");
    require(leg.config.lane_expansions<=r.config.lane_expansions-used,"regional child received renewed expansion pool");
    calls.push_back({state,steering,history,direction,leg.config.lane_expansions,used,deadline});
    v5::SearchResult out;out.metrics.expansions=std::min<std::uint64_t>(7,leg.config.lane_expansions);
    used+=out.metrics.expansions;out.metrics.generated=9;
    const bool is_final=&target==&final;
    if(is_final&&!failed_final){failed_final=true;out.reason="time_limit_exceeded";return out;}
    out.trajectory.start=state;out.trajectory.initial_steering=steering;
    out.trajectory.start_direction=direction;out.trajectory.initial_distance_since_switch=history;
    out.trajectory.states.push_back(state);
    const double destination=v5::trailer_axle(target.front().state,r.geometry).first+
      (target.front().excluded_buckets.empty()?0:4);
    auto current=state;double current_steering=steering;
    while(v5::trailer_axle(current,r.geometry).first<destination) {
      current_steering+=std::clamp(0.01-current_steering,-0.035,0.035);
      current=v5::propagate(current,current_steering,0.1,r.geometry);
      out.trajectory.controls.push_back({0.1,current_steering,0,1,"lane"});
      out.trajectory.states.push_back(current);
      require(out.trajectory.controls.size()<1000,"test leg did not converge");
    }
    out.success=true;return out;
  };
  const auto result=v5::detail::coordinate_regional_lane(r,start,0,1,0.2,final,portals,stop,hooks);
  require(result.success,result.reason.c_str());
  require(failed_final&&calls.size()==5,"one downstream failure must trigger a bounded predecessor retry");
  require(result.metrics.expansions==used&&used<=r.config.lane_expansions,"aggregated work lost shared expansion accounting");
  require(error(calls[1].state,calls[3].state)<1e-12&&calls[1].steering==calls[3].steering&&
      calls[1].history==calls[3].history&&calls[1].direction==calls[3].direction,
      "backtracking must restore the original predecessor without retaining failed suffix controls");
  require(calls[1].steering!=0&&calls[1].history>0.2,"regional seam must carry actual steering and switch history");
  auto trajectory=result.trajectory;
  const auto audited=v5::replay(trajectory,r.geometry,r.physical_grid,r.limits,nullptr,&r.transit_grid,&r.parking_grid);
  require(audited.valid,"stitched regional controls must independently replay without teleporting");
  require(v5::detail::approaches_contain(audited.terminal,r.geometry,final),"regional mission must reach the original final approach");
  r.config.lane_expansions=1;used=0;failed_final=false;calls.clear();
  const auto exhausted=v5::detail::coordinate_regional_lane(r,start,0,1,0.2,final,portals,stop,hooks);
  require(!exhausted.success&&exhausted.metrics.expansions==1,"expansion exhaustion must not grant another per-leg pool");
  calls.clear();
  const auto expired=v5::detail::coordinate_regional_lane(r,start,0,1,0.2,final,portals,v5::Clock::now(),hooks);
  require(!expired.success&&calls.empty(),"expired regional mission must not start a leg");
  r.config.lane_expansions=100;used=0;failed_final=true;
  const auto physical_leg=hooks.search;int attempts=0;v5::State first_root;
  hooks.search=[&](const v5::Request& leg,const v5::State& state,double steering,int direction,double history,
      const std::vector<v5::Approach>& target,v5::Deadline deadline) {
    if(attempts++==0) {
      require(target.front().max_articulation<=v5::radians(20),"normal portal must try settled handoff first");
      first_root=state;used+=3;v5::SearchResult lost;lost.metrics.expansions=3;lost.reason="open_list_exhausted";return lost;
    }
    if(attempts==2)require(target.front().max_articulation>v5::radians(20)&&error(state,first_root)<1e-12,
      "settled failure must retry permissive region from original predecessor");
    return physical_leg(leg,state,steering,direction,history,target,deadline);
  };
  stop=v5::Clock::now()+std::chrono::seconds(4);
  const auto permissive=v5::detail::coordinate_regional_lane(r,start,0,1,0.2,final,portals,stop,hooks);
  require(permissive.success,permissive.reason.c_str());
  require(permissive.metrics.expansions==used,"settled failure must consume the same original expansion pool");
}

void test_parallel_neighbourhood() {
  auto r=open_request();
  r.roads={{"aisle","corridor","x",-20,20,3,15},{"other_axis","corridor","y",-15,-3,-20,20},
           {"ignored_gate","gate","x",-20,20,-3,3}};
  r.spaces={{"target","parallel",{{-2,-2},{2,-2},{2,2},{-2,2}},false}};
  r.target_space="target";r.final_manoeuvre_radius_m=10;r.goal.yaw=0;
  // Block the geometric source anchor; nearby representatives must still
  // retain that exact source window centre and both road-axis flow choices.
  for(int y=113;y<=116;++y)for(int x=99;x<=101;++x)
    r.transit_grid.cells[static_cast<std::size_t>(y)*r.transit_grid.width+x]=100;
  const auto windows=v5::parallel_circulation_approaches(r,v5::Clock::now()+std::chrono::seconds(2));
  require(windows.size()==2,"equidistant roads must prefer bay-aligned axis and retain both directions");
  bool east=false,west=false,separate=false;
  for(const auto& a:windows) {
    const auto anchor=v5::trailer_axle(a.source_anchor,r.geometry),actual=v5::trailer_axle(a.state,r.geometry);
    require(std::abs(anchor.first)<1e-9&&std::abs(anchor.second-7.5)<1e-9,"parallel window must center on clipped road AABB");
    require(std::abs(a.longitudinal_tolerance-12)<1e-9&&std::abs(a.lateral_tolerance-4.5)<1e-9,
        "parallel window must preserve road/radius intersection extent");
    require(v5::state_valid(a.state,r.geometry,r.transit_grid,r.limits),"parallel witness must be independently physical");
    east|=std::abs(v5::wrap_to_pi(a.source_anchor.psi2))<1e-9;
    west|=std::abs(std::abs(v5::wrap_to_pi(a.source_anchor.psi2))-v5::pi)<1e-9;
    separate|=std::hypot(anchor.first-actual.first,anchor.second-actual.second)>0.01;
    auto member=aligned(10,8,a.source_anchor.psi2,r.geometry);
    require(v5::detail::approaches_contain(member,r.geometry,windows),"broad parallel neighbourhood collapsed onto its representative");
  }
  require(east&&west&&separate,"physical witnesses cannot prescribe a facing or move the geometric centre");
  r.final_manoeuvre_radius_m=-1;
  require(v5::parallel_circulation_approaches(r,v5::Clock::now()+std::chrono::seconds(1)).empty(),
      "disabled final neighbourhood radius must not silently select 1.5 rig lengths");
}
} // namespace
int main() {
  try {test_road_regions();test_coordinator();test_parallel_neighbourhood();
    std::cout<<"regional circulation tests passed\n";return 0;
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
