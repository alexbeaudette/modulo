// Map-derived regional coordination and parallel circulation windows. Physical
// execution remains the shared articulated lane search and independent replay.
#include "v5/planner.hpp"
#include "circulation_internal.hpp"
#include "point_route.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>

namespace v5 {
namespace {
using Point=std::pair<double,double>;
using Polygon=std::vector<Point>;
using Bucket=std::array<std::int64_t,4>;
double seconds_since(Deadline start) {return std::chrono::duration<double>(Clock::now()-start).count();}
void require_time(Deadline deadline) {
  if(cancellation_requested()||Clock::now()>=deadline)throw std::runtime_error("time_limit_exceeded");
}
Deadline at_most(Deadline deadline,double seconds) {
  return std::min(deadline,Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds)));
}
State state_at(double x,double y,double heading,double gamma,const Geometry& geometry) {
  const double psi1=heading+gamma;
  return {x+geometry.trailer_wheelbase*std::cos(heading)-geometry.hitch_offset*std::cos(psi1),
          y+geometry.trailer_wheelbase*std::sin(heading)-geometry.hitch_offset*std::sin(psi1),psi1,heading};
}
bool physical_transit(const State& state,const Request& request) {
  return state_valid(state,request.geometry,request.transit_grid,request.limits);
}
bool inside_road(const RoadRegion& road,double x,double y) {
  return x>=road.min_x&&x<=road.max_x&&y>=road.min_y&&y<=road.max_y;
}
double region_articulation(const std::vector<Approach>& region) {
  double value=0;for(const auto& a:region)if(a.lane_setup)value=std::max(value,a.max_articulation);
  return value;
}
double region_yaw(const std::vector<Approach>& region) {
  double value=0;for(const auto& a:region)if(a.lane_setup)value=std::max(value,a.yaw_tolerance);
  return value;
}
double state_error(const State& a,const State& b) {
  return std::max({std::hypot(a.x1-b.x1,a.y1-b.y1),std::abs(wrap_to_pi(a.psi1-b.psi1)),
                   std::abs(wrap_to_pi(a.psi2-b.psi2))});
}
bool append_exact(Trajectory& into,const Trajectory& suffix) {
  const auto& terminal=into.states.empty()?into.start:into.states.back();
  const double steering=into.controls.empty()?into.initial_steering:into.controls.back().steering;
  const int direction=into.controls.empty()?into.start_direction:into.controls.back().direction;
  if(suffix.states.size()!=suffix.controls.size()+1||state_error(terminal,suffix.start)>1e-9||
     std::abs(steering-suffix.initial_steering)>1e-9||direction!=suffix.start_direction)return false;
  into.controls.insert(into.controls.end(),suffix.controls.begin(),suffix.controls.end());
  into.states.insert(into.states.end(),suffix.states.begin()+1,suffix.states.end());
  return true;
}
Bucket bucket(const State& state,const Geometry& geometry,const Approach& goal) {
  const auto axle=trailer_axle(state,geometry);
  return {{detail::approach_bucket(axle.first/goal.bucket_m),detail::approach_bucket(axle.second/goal.bucket_m),
           detail::approach_bucket(wrap_to_pi(state.psi2)/goal.bucket_rad),
           detail::approach_bucket(wrap_to_pi(state.psi1-state.psi2)/goal.bucket_rad)}};
}
double point_segment_distance(Point a,Point b,Point point) {
  const double dx=b.first-a.first,dy=b.second-a.second,squared=dx*dx+dy*dy;
  const double t=squared==0?0:std::clamp(((point.first-a.first)*dx+(point.second-a.second)*dy)/squared,0.0,1.0);
  return std::hypot(a.first+t*dx-point.first,a.second+t*dy-point.second);
}
bool overlap(const Polygon& a,const Polygon& b) {
  for(const auto* polygon:{&a,&b})for(std::size_t i=0;i<polygon->size();++i) {
    const auto p=(*polygon)[i],q=(*polygon)[(i+1)%polygon->size()];
    const double nx=p.second-q.second,ny=q.first-p.first;
    double amin=std::numeric_limits<double>::infinity(),amax=-amin,bmin=amin,bmax=-amin;
    for(const auto& point:a){const double v=nx*point.first+ny*point.second;amin=std::min(amin,v);amax=std::max(amax,v);}
    for(const auto& point:b){const double v=nx*point.first+ny*point.second;bmin=std::min(bmin,v);bmax=std::max(bmax,v);}
    if(amax<bmin||bmax<amin)return false;
  }
  return true;
}
double polygon_distance(const Polygon& a,const Polygon& b) {
  if(overlap(a,b))return 0;
  double best=std::numeric_limits<double>::infinity();
  for(int side=0;side<2;++side) {
    const auto& polygon=side?a:b;const auto& other=side?b:a;
    for(std::size_t i=0;i<polygon.size();++i)for(const auto& p:other)
      best=std::min(best,point_segment_distance(polygon[i],polygon[(i+1)%polygon.size()],p));
  }
  return best;
}
} // namespace

namespace detail {
std::vector<RoadPortal> derive_road_portals(const Request& request,const GuideTrace& route,
    const std::vector<Approach>& final_region,Deadline deadline) {
  struct Group {const RoadRegion* road;GuideTrace points;};
  std::vector<Group> groups;
  for(const auto& point:route) {
    require_time(deadline);
    const RoadRegion* selected=nullptr;double alignment=-1;
    for(const auto& road:request.roads) {
      if((road.axis!="x"&&road.axis!="y")||!inside_road(road,point[0],point[1]))continue;
      const double score=std::abs(road.axis=="x"?std::cos(point[2]):std::sin(point[2]));
      if(!selected||score>alignment||(score==alignment&&road.id<selected->id)){selected=&road;alignment=score;}
    }
    if(!selected)continue;
    if(groups.empty()||groups.back().road!=selected)groups.push_back({selected,{point}});
    else groups.back().points.push_back(point);
  }
  std::vector<RoadPortal> portals;
  const double yaw_tolerance=region_yaw(final_region);
  for(std::size_t index=1;index<groups.size();++index) {
    require_time(deadline);
    const auto& group=groups[index];const auto& road=*group.road;
    const int axis=road.axis=="x"?0:1;
    const double start=group.points.front()[axis],end=group.points.back()[axis],length=std::abs(end-start);
    if(length<request.geometry.trailer_wheelbase)continue;
    const int sign=end>start?1:-1;
    const double heading=axis==0?(sign>0?0:pi):sign*pi/2;
    const double progress=start+sign*std::min(request.geometry.trailer_wheelbase,length/2);
    const double cross_min=axis==0?road.min_y:road.min_x,cross_max=axis==0?road.max_y:road.max_x;
    const double guide_cross=group.points[group.points.size()/2][1-axis];
    std::vector<std::pair<double,Approach>> representatives;
    for(double cross=cross_min+0.5;cross<cross_max;cross+=1.0) {
      require_time(deadline);
      const auto state=state_at(axis==0?progress:cross,axis==0?cross:progress,heading,0,request.geometry);
      if(!physical_transit(state,request))continue;
      Approach approach;approach.state=state;approach.backoff=0;approach.goal_state=state;approach.arrival_direction=1;
      approach.source_anchor_explicit=true;
      approach.source_anchor=state_at(axis==0?(start+end)/2:(cross_min+cross_max)/2,
          axis==0?(cross_min+cross_max)/2:(start+end)/2,heading,0,request.geometry);
      approach.longitudinal_tolerance=length/2;approach.lateral_tolerance=(cross_max-cross_min)/2;
      approach.yaw_tolerance=yaw_tolerance;approach.max_articulation=request.limits.articulation;
      representatives.push_back({std::abs(cross-guide_cross),std::move(approach)});
    }
    if(representatives.empty())continue;
    std::stable_sort(representatives.begin(),representatives.end(),[](const auto& a,const auto& b){return a.first<b.first;});
    RoadPortal portal;portal.road_id=road.id;
    for(auto& item:representatives)portal.approaches.push_back(std::move(item.second));
    portals.push_back(std::move(portal));
  }
  return portals;
}

SearchResult coordinate_regional_lane(const Request& request,const State& start,double steering,int direction,
    double history,const std::vector<Approach>& final_region,const std::vector<RoadPortal>& portals,
    Deadline deadline,const RegionalHooks& hooks) {
  const auto begun=Clock::now();const auto stop=at_most(deadline,request.config.lane_seconds);
  SearchResult result;result.metrics.name="lane";
  result.trajectory.start=start;result.trajectory.initial_steering=steering;
  result.trajectory.start_direction=direction;result.trajectory.initial_distance_since_switch=history;
  result.trajectory.states.push_back(start);
  std::string reason="regional_search_failed";
  std::uint64_t expanded=0,generated=0,rejected=0;int retries=0;bool fatal=false;
  auto finish=[&](bool success,const Trajectory* trajectory=nullptr) {
    result.success=success;result.reason=success?"success":reason;
    if(trajectory)result.trajectory=*trajectory;
    result.metrics.reason=result.reason;result.metrics.expansions=expanded;
    result.metrics.generated=generated;result.metrics.rejected=rejected;
    result.metrics.seconds=seconds_since(begun);return result;
  };
  if(!hooks.search){reason="regional_search_callback_missing";return finish(false);}
  if(final_region.empty()||std::none_of(final_region.begin(),final_region.end(),[](const auto& a){return a.lane_setup;})) {
    reason="approach_region_empty";return finish(false);
  }
  if(Clock::now()>=stop){reason="time_limit_exceeded";return finish(false);}
  if(direction==1&&approaches_contain(start,request.geometry,final_region)) {
    auto trajectory=result.trajectory;
    const auto checked=replay(trajectory,request.geometry,request.physical_grid,request.limits,
        nullptr,&request.transit_grid,&request.parking_grid);
    if(checked.valid)return finish(true,&trajectory);
    reason="regional_start_replay_failed:"+checked.reason;return finish(false);
  }
  struct Views {std::vector<Approach> permissive,settled;std::vector<Bucket> excluded;};
  std::vector<Views> goals;goals.reserve(portals.size());
  const double settle_limit=std::min(region_articulation(final_region),request.limits.articulation);
  for(const auto& portal:portals) {
    Views views;views.permissive=portal.approaches;views.settled=portal.approaches;
    for(auto& a:views.settled)a.max_articulation=std::min(a.max_articulation,settle_limit);
    goals.push_back(std::move(views));
  }
  auto resources=[&] {return Clock::now()<stop&&expanded<request.config.lane_expansions;};
  std::function<bool(std::size_t,const State&,double,int,double,const Trajectory&,Trajectory&)> solve;
  solve=[&](std::size_t index,const State& predecessor,double predecessor_steering,int predecessor_direction,
      double predecessor_history,const Trajectory& prefix,Trajectory& accepted) {
    const bool portal=index<goals.size();bool settled=portal;
    for(;;) {
      if(!resources()) {reason=Clock::now()>=stop?"time_limit_exceeded":"maximum_expansions_reached";return false;}
      auto* mutable_target=portal?(settled?&goals[index].settled:&goals[index].permissive):nullptr;
      if(mutable_target)for(auto& a:*mutable_target)a.excluded_buckets=goals[index].excluded;
      const auto& target=portal?*mutable_target:final_region;
      if(hooks.prepare)hooks.prepare(target);
      if(!resources()){reason=Clock::now()>=stop?"time_limit_exceeded":"maximum_expansions_reached";return false;}
      const double remaining=std::chrono::duration<double>(stop-Clock::now()).count();
      if(remaining<=0){reason="time_limit_exceeded";return false;}
      const auto left=request.config.lane_expansions-expanded;
      if(remaining<=0||left==0){reason=remaining<=0?"time_limit_exceeded":"maximum_expansions_reached";return false;}
      std::size_t slots=goals.size()+1-index;
      if(!portal&&index>0&&retries<2)++slots;
      Request leg_request=request;leg_request.config.lane_expansions=std::max<std::uint64_t>(1,left/slots);
      const auto attempt_stop=at_most(stop,remaining/slots);
      auto leg=hooks.search(leg_request,predecessor,predecessor_steering,predecessor_direction,
          predecessor_history,target,attempt_stop);
      if(leg.metrics.expansions>leg_request.config.lane_expansions||leg.metrics.expansions>left) {
        fatal=true;reason="regional_expansion_budget_overrun";return false;
      }
      expanded+=leg.metrics.expansions;generated+=leg.metrics.generated;rejected+=leg.metrics.rejected;
      reason=leg.reason.empty()?"regional_search_failed":leg.reason;
      if(!leg.success) {
        if(reason=="cancelled"||reason=="search_cancelled"){fatal=true;return false;}
        const bool ordinary=reason=="time_limit_exceeded"||reason=="maximum_expansions_exceeded"||
            reason=="maximum_expansions_reached"||reason=="open_list_exhausted"||reason=="time_limit"||
            reason=="maximum_expansions"||reason=="lane_route_deadline"||reason=="deadline"||
            reason=="deadline_during_map_preparation";
        if(portal&&settled&&ordinary&&retries<2&&resources()) {
          ++retries;settled=false;
          for(std::size_t j=index+1;j<goals.size();++j)goals[j].excluded.clear();
          continue;
        }
        return false;
      }
      // A successful solver cannot change the root or silently reset steering,
      // incoming gear or switch history at a road boundary.
      if(state_error(leg.trajectory.start,predecessor)>1e-9||
          std::abs(leg.trajectory.initial_steering-predecessor_steering)>1e-9||
          leg.trajectory.start_direction!=predecessor_direction||
          std::abs(leg.trajectory.initial_distance_since_switch-predecessor_history)>1e-9) {
        fatal=true;reason="regional_root_discontinuity";return false;
      }
      if(std::any_of(leg.trajectory.controls.begin(),leg.trajectory.controls.end(),[](const auto& control) {
          return control.direction!=1||control.signed_distance<=0||control.stage!="lane";
        })) {fatal=true;reason="regional_leg_replay_failed:lane_control_contract";return false;}
      const auto audit=replay(leg.trajectory,request.geometry,request.physical_grid,request.limits,
          nullptr,&request.transit_grid,&request.parking_grid);
      if(!audit.valid||audit.direction!=1||!approaches_contain(audit.terminal,request.geometry,target)) {
        fatal=true;reason="regional_leg_replay_failed"+(audit.reason.empty()?std::string{}:":"+audit.reason);return false;
      }
      if(Clock::now()>=stop){reason="time_limit_exceeded";return false;}
      Trajectory next=prefix;
      if(!append_exact(next,leg.trajectory)){fatal=true;reason="regional_stitch_discontinuity";return false;}
      if(!portal){accepted=std::move(next);return true;}
      if(solve(index+1,audit.terminal,audit.steering,audit.direction,audit.distance_since_switch,next,accepted))return true;
      if(fatal||retries>=2||!resources())return false;
      goals[index].excluded.push_back(bucket(audit.terminal,request.geometry,target.front()));
      for(std::size_t j=index+1;j<goals.size();++j)goals[j].excluded.clear();
      ++retries;settled=false;
      // Always restore this exact original predecessor. Failed descendants and
      // the preceding portal's losing controls remain outside the next prefix.
    }
  };
  try {
    Trajectory accepted;
    if(solve(0,start,steering,direction,history,result.trajectory,accepted))return finish(true,&accepted);
  }catch(const std::runtime_error& error){reason=error.what();}
  return finish(false);
}
} // namespace detail

SearchResult search_regional_lane(const Request& request,const State& start,double steering,int direction,
    double history,const std::vector<Approach>& region,Deadline deadline) {
  const auto begun=Clock::now();const auto stop=at_most(deadline,request.config.lane_seconds);
  SearchResult failed;failed.metrics.name="lane";
  auto failure=[&](const std::string& reason){failed.reason=failed.metrics.reason=reason;
      failed.metrics.seconds=seconds_since(begun);return failed;};
  if(request.roads.empty())return failure("regional_road_metadata_missing");
  if(Clock::now()>=stop)return failure("time_limit_exceeded");
  if(std::none_of(region.begin(),region.end(),[](const auto& a){return a.lane_setup;}))return failure("approach_region_empty");
  if(direction==1&&detail::approaches_contain(start,request.geometry,region)) {
    detail::RegionalHooks hooks;hooks.search=search_lane;
    return detail::coordinate_regional_lane(request,start,steering,direction,history,region,{},stop,hooks);
  }
  try {
    auto global=std::make_unique<detail::PointRouteField>(request,region,stop);
    const auto axle=trailer_axle(start,request.geometry);
    if(!std::isfinite(global->query(axle.first,axle.second,start.psi2)))return failure("start_not_connected_to_approach_region");
    const auto route=global->trace_points(axle.first,axle.second,start.psi2);
    const auto portals=detail::derive_road_portals(request,route,region,stop);
    std::map<const std::vector<Approach>*,std::unique_ptr<detail::PointRouteField>> fields;
    fields.emplace(&region,std::move(global));
    detail::RegionalHooks hooks;
    hooks.prepare=[&](const std::vector<Approach>& target) {
      if(fields.find(&target)==fields.end())
        fields.emplace(&target,std::make_unique<detail::PointRouteField>(request,target,stop));
    };
    hooks.search=[&](const Request& leg,const State& state,double applied,int incoming,double distance,
        const std::vector<Approach>& target,Deadline leg_stop) {
      return detail::search_lane_prepared(leg,state,applied,incoming,distance,target,leg_stop,*fields.at(&target));
    };
    auto result=detail::coordinate_regional_lane(request,start,steering,direction,history,region,portals,stop,hooks);
    result.metrics.seconds=seconds_since(begun);return result;
  }catch(const std::runtime_error& error){return failure(error.what());}
}

std::vector<Approach> parallel_circulation_approaches(const Request& request,Deadline deadline) {
  std::vector<Approach> windows;
  if(request.final_manoeuvre_radius_m==-1||request.roads.empty())return windows;
  if(!std::isfinite(request.final_manoeuvre_radius_m)||request.final_manoeuvre_radius_m<=0)
    throw std::invalid_argument("parallel_neighbourhood_radius_must_be_positive_or_disabled");
  require_time(deadline);
  const auto target=std::find_if(request.spaces.begin(),request.spaces.end(),[&](const auto& s){return s.id==request.target_space;});
  if(target==request.spaces.end()||target->polygon.size()<3)return windows;
  double min_x=std::numeric_limits<double>::infinity(),min_y=min_x,max_x=-min_x,max_y=-min_x;
  for(const auto& p:target->polygon){min_x=std::min(min_x,p.first);max_x=std::max(max_x,p.first);
      min_y=std::min(min_y,p.second);max_y=std::max(max_y,p.second);}
  const double radius=request.final_manoeuvre_radius_m;
  min_x-=radius;max_x+=radius;min_y-=radius;max_y+=radius;
  struct Choice {const RoadRegion* road;double distance,alignment;};
  std::vector<Choice> choices;double nearest=std::numeric_limits<double>::infinity();
  for(const auto& road:request.roads) {
    require_time(deadline);
    if(road.kind=="gate"||(road.axis!="x"&&road.axis!="y"))continue;
    const Polygon rectangle{{road.min_x,road.min_y},{road.max_x,road.min_y},{road.max_x,road.max_y},{road.min_x,road.max_y}};
    const double distance=polygon_distance(target->polygon,rectangle);
    choices.push_back({&road,distance,std::abs(road.axis=="x"?std::cos(request.goal.yaw):std::sin(request.goal.yaw))});
    nearest=std::min(nearest,distance);
  }
  double alignment=-1;
  for(const auto& c:choices)if(std::abs(c.distance-nearest)<=1e-9)alignment=std::max(alignment,c.alignment);
  const double gamma_limit=std::min(radians(20),request.limits.articulation);
  const double reserve=std::min(1e-8,gamma_limit/2);
  std::vector<State> representatives;
  for(const auto& choice:choices) {
    if(std::abs(choice.distance-nearest)>1e-9||std::abs(choice.alignment-alignment)>1e-12)continue;
    const auto& road=*choice.road;
    const double x0=std::max(road.min_x,min_x),x1=std::min(road.max_x,max_x);
    const double y0=std::max(road.min_y,min_y),y1=std::min(road.max_y,max_y);
    if(x0>=x1||y0>=y1)continue;
    const double cx=(x0+x1)/2,cy=(y0+y1)/2;
    const double count_x=std::ceil(x1-x0),count_y=std::ceil(y1-y0);
    if(!std::isfinite(count_x)||!std::isfinite(count_y)||count_x>std::numeric_limits<int>::max()||
        count_y>std::numeric_limits<int>::max())throw std::runtime_error("parallel_window_sample_count_unrepresentable");
    const int nx=static_cast<int>(count_x),ny=static_cast<int>(count_y);
    for(double heading:road.axis=="x"?std::array<double,2>{{0,pi}}:std::array<double,2>{{pi/2,-pi/2}}) {
      require_time(deadline);
      Approach window;window.source_anchor_explicit=true;
      window.source_anchor=state_at(cx,cy,heading,0,request.geometry);
      window.state=window.source_anchor;window.goal_state=window.source_anchor;window.arrival_direction=1;window.backoff=0;
      window.longitudinal_tolerance=(road.axis=="x"?x1-x0:y1-y0)/2;
      window.lateral_tolerance=(road.axis=="x"?y1-y0:x1-x0)/2;
      window.yaw_tolerance=radians(10);window.max_articulation=gamma_limit;
      const std::vector<Approach> source_window{window};
      auto witness=[&](double x,double y) {
        for(double gamma:{0.0,-gamma_limit+reserve,gamma_limit-reserve}) {
          require_time(deadline);const auto state=state_at(x,y,heading,gamma,request.geometry);
          if(detail::approaches_contain(state,request.geometry,source_window,false)&&physical_transit(state,request)) {
            window.state=state;representatives.push_back(state);return true;
          }
        }
        return false;
      };
      bool found=witness(cx,cy);
      for(int j=0;j<ny&&!found;++j)for(int i=0;i<nx&&!found;++i) {
        const double x=x0+(i+0.5)*(x1-x0)/nx,y=y0+(j+0.5)*(y1-y0)/ny;
        if(x==cx&&y==cy)continue;
        found=witness(x,y);
      }
      // Keep source windows independent of representative availability, as in
      // ParallelCirculationRegion. Any surviving physical representative of
      // the union can validate search input for a window lacking its own one.
      window.lane_setup=found;windows.push_back(std::move(window));
    }
  }
  if(representatives.empty())return {};
  for(auto& window:windows)if(!window.lane_setup){window.state=representatives.front();window.lane_setup=true;}
  return windows;
}
} // namespace v5
