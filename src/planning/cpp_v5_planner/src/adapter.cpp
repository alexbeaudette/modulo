#include "cpp_v5_planner/adapter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace cpp_v5_planner {
namespace {
using Clock=std::chrono::steady_clock;
bool finite_state(const v5::State& s) {
  return std::isfinite(s.x1)&&std::isfinite(s.y1)&&std::isfinite(s.psi1)&&std::isfinite(s.psi2);
}
void positive(double value,const char* name) {
  if(!std::isfinite(value)||value<=0)throw std::invalid_argument(std::string(name)+" must be finite and positive");
}
v5::State scale_state(v5::State s,double factor){s.x1*=factor;s.y1*=factor;return s;}
v5::Grid scale_grid(v5::Grid grid,double factor) {
  grid.resolution*=factor;grid.origin_x*=factor;grid.origin_y*=factor;return grid;
}
struct Body {double x,y,yaw,front,rear,width;};
std::vector<Body> bodies(const v5::State& s,const v5::Geometry& g) {
  const auto axle=v5::trailer_axle(s,g);const double m=g.collision_margin;
  return {{s.x1,s.y1,s.psi1,g.truck_wheelbase+g.truck_front_overhang+m,g.truck_rear_overhang+m,g.truck_width+2*m},
          {axle.first,axle.second,s.psi2,g.trailer_wheelbase+g.trailer_front_overhang+m,g.trailer_rear_overhang+m,g.trailer_width+2*m}};
}
Polygon corners(const Body& body) {
  const double c=std::cos(body.yaw),s=std::sin(body.yaw);Polygon result;
  for(const auto& p:Polygon{{body.front,body.width/2},{-body.rear,body.width/2},{-body.rear,-body.width/2},{body.front,-body.width/2}})
    result.emplace_back(body.x+p.first*c-p.second*s,body.y+p.first*s+p.second*c);
  return result;
}
bool overlap(const Polygon& a,const Polygon& b) {
  for(const auto* poly:{&a,&b})for(std::size_t i=0;i<poly->size();++i) {
    const auto& p=(*poly)[i];const auto& q=(*poly)[(i+1)%poly->size()];
    const double nx=-(q.second-p.second),ny=q.first-p.first;
    double alo=std::numeric_limits<double>::infinity(),ahi=-alo,blo=alo,bhi=-alo;
    for(const auto& x:a){const double dot=x.first*nx+x.second*ny;alo=std::min(alo,dot);ahi=std::max(ahi,dot);}
    for(const auto& x:b){const double dot=x.first*nx+x.second*ny;blo=std::min(blo,dot);bhi=std::max(bhi,dot);}
    if(ahi<blo||bhi<alo)return false;
  }
  return true;
}
double segment_distance(const Point& a,const Point& b,const Point& p) {
  const double dx=b.first-a.first,dy=b.second-a.second,squared=dx*dx+dy*dy;
  const double t=squared>0?std::clamp(((p.first-a.first)*dx+(p.second-a.second)*dy)/squared,0.,1.):0.;
  return std::hypot(p.first-a.first-t*dx,p.second-a.second-t*dy);
}
double polygon_distance(const Polygon& a,const Polygon& b) {
  if(overlap(a,b))return 0.;double best=std::numeric_limits<double>::infinity();
  for(std::size_t i=0;i<a.size();++i)for(const auto& p:b)best=std::min(best,segment_distance(a[i],a[(i+1)%a.size()],p));
  for(std::size_t i=0;i<b.size();++i)for(const auto& p:a)best=std::min(best,segment_distance(b[i],b[(i+1)%b.size()],p));
  return best;
}
// The semantic bay mask includes convex-boundary cell centres, matching V5's
// polygon_cell_mask (the physical floor raster uses the separate even-odd rule).
bool convex_contains(double x,double y,const Polygon& p) {
  double area=0.;for(std::size_t i=0;i<p.size();++i)area+=p[i].first*p[(i+1)%p.size()].second-p[(i+1)%p.size()].first*p[i].second;
  const double sign=area>=0?1.:-1.;
  for(std::size_t i=0;i<p.size();++i) {
    const auto& a=p[i];const auto& b=p[(i+1)%p.size()];
    if(sign*((b.first-a.first)*(y-a.second)-(b.second-a.second)*(x-a.first))<0)return false;
  }
  return true;
}
v5::Grid restriction_grid(const v5::Grid& physical,const YardMap& map,const v5::State& start,
                          const v5::Geometry& geometry,const ParkingSpace* target,bool block_target,double radius) {
  auto grid=physical;const auto body=bodies(start,geometry);
  const auto truck=corners(body[0]),trailer=corners(body[1]);
  for(const auto& space:map.parking_spaces) {
    // Tape on open floor adds no transit restriction. Occupancy is already in physical.
    if(space.parking_type=="test" && &space!=target)continue;
    if(target&&space.id==target->id&&!block_target)continue;
    if(overlap(space.polygon,truck)||overlap(space.polygon,trailer))continue;
    if(radius>=0&&target&&polygon_distance(space.polygon,target->polygon)<=radius)continue;
    double xmin=space.polygon[0].first,xmax=xmin,ymin=space.polygon[0].second,ymax=ymin;
    for(const auto& p:space.polygon){xmin=std::min(xmin,p.first);xmax=std::max(xmax,p.first);ymin=std::min(ymin,p.second);ymax=std::max(ymax,p.second);}
    const int c0=std::max(0,static_cast<int>(std::floor((xmin-grid.origin_x)/grid.resolution)));
    const int c1=std::min(grid.width-1,static_cast<int>(std::ceil((xmax-grid.origin_x)/grid.resolution)));
    const int r0=std::max(0,static_cast<int>(std::floor((ymin-grid.origin_y)/grid.resolution)));
    const int r1=std::min(grid.height-1,static_cast<int>(std::ceil((ymax-grid.origin_y)/grid.resolution)));
    for(int row=r0;row<=r1;++row)for(int column=c0;column<=c1;++column)
      if(convex_contains(grid.origin_x+(column+.5)*grid.resolution,grid.origin_y+(row+.5)*grid.resolution,space.polygon))
        grid.cells[static_cast<std::size_t>(row)*grid.width+column]=100;
  }
  return grid;
}
v5::ParkingGoal make_goal(const GoalPose& goal,const v5::Geometry& g,const Settings& settings,int arrival,bool parallel) {
  v5::ParkingGoal p;p.origin_x=goal.x;p.origin_y=goal.y;p.yaw=v5::wrap_to_pi(goal.yaw);
  const double reach=g.trailer_wheelbase-g.hitch_offset,m=g.collision_margin;
  p.min_longitudinal=std::min(reach-g.truck_rear_overhang-m,-g.trailer_rear_overhang-m)-settings.goal_rear_margin_m;
  p.max_longitudinal=std::max(reach+g.truck_wheelbase+g.truck_front_overhang+m,g.trailer_wheelbase+g.trailer_front_overhang+m)+settings.goal_front_margin_m;
  const double half=.5*std::max(g.truck_width,g.trailer_width)+m;
  p.min_lateral=-half-settings.goal_right_margin_m;p.max_lateral=half+settings.goal_left_margin_m;
  p.max_articulation=settings.goal_maximum_articulation_rad;p.max_steering=settings.maximum_steering_rad;
  p.yaw_tolerance=settings.goal_maximum_trailer_yaw_error_rad;p.require_yaw=true;
  p.nominal_orientation=!parallel;p.either_yaw=parallel;
  // Keep legacy either-gear parallel goals unless testing the entry preference.
  // The experiment must respect a forward-only request or bay.
  p.arrival_direction=(parallel&&!settings.prefer_reverse_entry)?0:arrival;
  return p;
}
v5::ParkingGoal scale_goal(v5::ParkingGoal goal,double factor) {
  goal.origin_x*=factor;goal.origin_y*=factor;goal.min_longitudinal*=factor;goal.max_longitudinal*=factor;
  goal.min_lateral*=factor;goal.max_lateral*=factor;return goal;
}
} // namespace

v5::Geometry RobotGeometry::planner_geometry(double scale) const {
  positive(scale,"geometry scale");
  for(const double value:{truck_wheelbase,hitch_behind_rear_axle,trailer_wheelbase,truck_width,
      truck_front_overhang,truck_rear_overhang,trailer_width,trailer_front_overhang,trailer_rear_overhang})positive(value,"vehicle length");
  if(!std::isfinite(collision_margin)||collision_margin<0)throw std::invalid_argument("invalid collision margin");
  v5::Geometry g;g.truck_wheelbase=truck_wheelbase/scale;g.hitch_offset=-hitch_behind_rear_axle/scale;
  g.trailer_wheelbase=trailer_wheelbase/scale;g.truck_width=truck_width/scale;
  g.truck_front_overhang=truck_front_overhang/scale;g.truck_rear_overhang=truck_rear_overhang/scale;
  g.trailer_width=trailer_width/scale;g.trailer_front_overhang=trailer_front_overhang/scale;
  g.trailer_rear_overhang=trailer_rear_overhang/scale;g.collision_margin=collision_margin/scale;return g;
}
void Settings::validate() const {
  for(const double value:{maximum_steering_rad,maximum_articulation_rad,maximum_forward_speed_mps,
      maximum_reverse_speed_mps,maximum_acceleration_mps2,maximum_deceleration_mps2,
      grid_resolution_m,body_sample_resolution_m,goal_front_margin_m,goal_rear_margin_m,
      goal_left_margin_m,goal_right_margin_m,goal_maximum_trailer_yaw_error_rad,
      goal_maximum_articulation_rad,total_seconds,reference_trailer_wheelbase_m,direct_time_budget_s,direct_rollout_step_m})positive(value,"planner setting");
  positive(fallback_time_budget_s,"fallback_time_budget_s");
  if(fallback_expansions<1)throw std::invalid_argument("fallback_expansions must be positive");
  if(maximum_steering_rad>=v5::pi/2||maximum_articulation_rad>=v5::pi||goal_maximum_articulation_rad>maximum_articulation_rad)
    throw std::invalid_argument("inconsistent angular limits");
  if(!std::isfinite(minimum_reference_speed_mps)||minimum_reference_speed_mps<0||
      minimum_reference_speed_mps>std::min(maximum_forward_speed_mps,maximum_reverse_speed_mps))throw std::invalid_argument("invalid reference speed floor");
  if(!std::isfinite(map_padding_m)||map_padding_m<0||!std::isfinite(maximum_lateral_acceleration_mps2)||
      !std::isfinite(direct_three_gear_s)||direct_three_gear_s<0)throw std::invalid_argument("invalid optional planner setting");
  if(arrival_direction!=0&&arrival_direction!=1&&arrival_direction!=-1)throw std::invalid_argument("arrival_direction must be any, forward or reverse");
  if(direct_section_steering!="stop"&&direct_section_steering!="ramp")throw std::invalid_argument("direct_section_steering must be stop or ramp");
  if(direct_clearance_samples<1||direct_evaluations<1||direct_seed_steering_deg.empty()||random_seed<0)throw std::invalid_argument("invalid direct work/seed setting");
  for(double angle:direct_seed_steering_deg)if(!std::isfinite(angle)||angle<=0||angle>=90)throw std::invalid_argument("invalid direct seed steering angle");
}
RobotPlanner::RobotPlanner(YardMap map,RobotGeometry robot,Settings settings)
 :map_(std::move(map)),robot_(robot),settings_(std::move(settings)) {
  settings_.validate();scale_=robot_.trailer_wheelbase/settings_.reference_trailer_wheelbase_m;
  real_geometry_=robot_.planner_geometry();geometry_=robot_.planner_geometry(scale_);
  raster_=rasterize(map_,settings_.grid_resolution_m,settings_.map_padding_m,settings_.occupied_space_ids);
  scaled_grid_=scale_grid(raster_,1./scale_);
}
void RobotPlanner::ignore_map_cells(const std::vector<std::size_t>& cells) {
  for(auto index:cells) {
    if(index>=raster_.cells.size())throw std::invalid_argument("ignored map cell outside raster");
    // Unknown cells retain their original meaning.
    if(raster_.cells[index]>=50)raster_.cells[index]=0;
  }
  scaled_grid_=scale_grid(raster_,1./scale_);
}
void RobotPlanner::block_map_boxes(const std::vector<std::array<double,4>>& boxes) {
  // The lanelet raster is axis-aligned. Any cell touching a person box is
  // occupied, matching the half-cell padding used by the polygon adapter.
  for(const auto& b:boxes) {
    for(double value:b)if(!std::isfinite(value))throw std::invalid_argument("nonfinite obstacle box");
    if(b[0]>b[2]||b[1]>b[3])throw std::invalid_argument("inverted obstacle box");
    const int c0=static_cast<int>(std::clamp(std::floor((b[0]-1e-9-raster_.origin_x)/raster_.resolution),0.,double(raster_.width)));
    const int c1=static_cast<int>(std::clamp(std::floor((b[2]+1e-9-raster_.origin_x)/raster_.resolution),-1.,double(raster_.width-1)));
    const int r0=static_cast<int>(std::clamp(std::floor((b[1]-1e-9-raster_.origin_y)/raster_.resolution),0.,double(raster_.height)));
    const int r1=static_cast<int>(std::clamp(std::floor((b[3]+1e-9-raster_.origin_y)/raster_.resolution),-1.,double(raster_.height-1)));
    for(int row=r0;row<=r1;++row)for(int column=c0;column<=c1;++column)
      raster_.cells[static_cast<std::size_t>(row)*raster_.width+column]=100;
  }
  scaled_grid_=scale_grid(raster_,1./scale_);
}
v5::State RobotPlanner::start_state(const StartState& start) const {
  if(!std::isfinite(start.x)||!std::isfinite(start.y)||!std::isfinite(start.yaw)||!std::isfinite(start.hitch_angle)||!std::isfinite(start.steering))
    throw std::invalid_argument("nonfinite measured start");
  return {start.x,start.y,v5::wrap_to_pi(start.yaw),v5::wrap_to_pi(start.yaw-start.hitch_angle)};
}
v5::State RobotPlanner::goal_state(const GoalPose& goal) const {
  if(!std::isfinite(goal.x)||!std::isfinite(goal.y)||!std::isfinite(goal.yaw))throw std::invalid_argument("nonfinite goal");
  const double yaw=v5::wrap_to_pi(goal.yaw),reach=real_geometry_.trailer_wheelbase-real_geometry_.hitch_offset;
  return {goal.x+reach*std::cos(yaw),goal.y+reach*std::sin(yaw),yaw,yaw};
}
const ParkingSpace* RobotPlanner::target_space(const GoalPose& goal) const {
  const double centre=.5*(real_geometry_.trailer_wheelbase+real_geometry_.trailer_front_overhang-real_geometry_.trailer_rear_overhang);
  for(const auto& space:map_.parking_spaces)if(point_in_polygon(goal.x+centre*std::cos(goal.yaw),goal.y+centre*std::sin(goal.yaw),space.polygon))return &space;
  for(const auto& space:map_.parking_spaces)if(point_in_polygon(goal.x,goal.y,space.polygon))return &space;
  return nullptr;
}
v5::Request RobotPlanner::request(const StartState& start,const GoalPose& goal,std::function<bool()> cancel) const {
  const auto real_start=start_state(start);const auto nominal=goal_state(goal);(void)nominal;
  const auto* target=target_space(goal);
  int arrival=settings_.arrival_direction;if(target&&target->arrival_direction)arrival=target->arrival_direction;
  if(target && target->entry_yaw_rad) {
    // Align final travel with the bay entrance for either parked orientation.
    arrival=std::cos(goal.yaw-*target->entry_yaw_rad)>0 ? 1 : -1;
  }
  const bool parallel=target&&target->parking_type=="parallel";
  v5::Request r;r.geometry=geometry_;r.physical_grid=scaled_grid_;r.start=scale_state(real_start,1./scale_);
  r.initial_steering=std::clamp(start.steering,-settings_.maximum_steering_rad,settings_.maximum_steering_rad);
  r.start_direction=start.arrived_in_reverse?-1:1;r.case_id="agilex:"+(target?target->id:std::string("placed_goal"));
  r.goal=scale_goal(make_goal(goal,real_geometry_,settings_,arrival,parallel),1./scale_);
  r.limits.steering=settings_.maximum_steering_rad;
  // Retain V5's normal planning margin. A bent start can straighten out
  // without giving the search permission to bend farther than it started.
  const double bend=std::abs(v5::wrap_to_pi(r.start.psi1-r.start.psi2));
  r.limits.articulation=std::min(settings_.maximum_articulation_rad,
                                 std::max(v5::Limits{}.articulation,bend));
  r.limits.body_sample_resolution=settings_.body_sample_resolution_m/scale_;r.limits.obstacle_threshold=50;
  r.initial_distance_since_switch=r.limits.minimum_switch_distance;
  r.timing.forward_speed=settings_.maximum_forward_speed_mps/scale_;
  r.timing.reverse_speed=settings_.maximum_reverse_speed_mps/scale_;
  r.timing.acceleration=settings_.maximum_acceleration_mps2/scale_;
  r.timing.deceleration=settings_.maximum_deceleration_mps2/scale_;
  r.timing.lateral_acceleration=std::max(0.,settings_.maximum_lateral_acceleration_mps2)/scale_;
  auto& c=r.config;c.total_seconds=settings_.total_seconds;c.direct_seconds=settings_.direct_time_budget_s;
  c.fallback_seconds=settings_.fallback_time_budget_s;
  c.fallback_expansions=settings_.fallback_expansions;
  c.seed=static_cast<std::uint32_t>(settings_.random_seed);c.enable_lane=settings_.lane_stage;
  c.start_recovery=settings_.lane_stage?"aisles_then_empty_spaces":"off";
  c.lane_failure_policy="plan_from_start";c.bay_kind="directed";c.circulation_strategy="global";
  c.direct_max_evaluations=static_cast<std::size_t>(settings_.direct_evaluations);
  c.prefer_reverse_entry=settings_.prefer_reverse_entry;
  c.agilex_direct_policy=true;c.direct_longer_seconds=settings_.direct_three_gear_s;
  c.direct_residual_step=settings_.direct_rollout_step_m/scale_;c.direct_clearance_samples=settings_.direct_clearance_samples;
  c.direct_seed_steering_deg=settings_.direct_seed_steering_deg;c.direct_section_steering=settings_.direct_section_steering;
  r.cancel_requested=std::move(cancel);
  const double rig=real_geometry_.truck_wheelbase+real_geometry_.truck_front_overhang+
      real_geometry_.trailer_wheelbase-real_geometry_.hitch_offset+real_geometry_.trailer_rear_overhang;
  const double radius=1.5*rig;
  r.transit_grid=settings_.lane_stage?scale_grid(restriction_grid(raster_,map_,real_start,real_geometry_,target,true,-1.),1./scale_):scaled_grid_;
  r.parking_grid=scale_grid(restriction_grid(raster_,map_,real_start,real_geometry_,target,false,radius),1./scale_);
  r.final_manoeuvre_radius_m=radius/scale_;r.target_space=target?target->id:"";
  for(const auto& s:map_.parking_spaces) {
    if(s.parking_type=="test" && &s!=target)continue;
    Polygon polygon=s.polygon;for(auto& p:polygon){p.first/=scale_;p.second/=scale_;}
    const bool occupied=s.occupied||std::find(settings_.occupied_space_ids.begin(),settings_.occupied_space_ids.end(),s.id)!=settings_.occupied_space_ids.end();
    r.spaces.push_back({s.id,s.parking_type=="parallel"?"parallel":"",std::move(polygon),occupied});
  }
  return r;
}
RobotPlan RobotPlanner::plan(const StartState& start,const GoalPose& goal,std::function<bool()> cancel) const {
  const auto began=Clock::now();RobotPlan out;
  try {
    auto r=request(start,goal,cancel);out.target_space_id=r.target_space;out.arrival_direction=r.goal.arrival_direction;
    if(cancel&&cancel())throw std::runtime_error("planning_cancelled");
    auto native=v5::plan(r);
    out.native_result=std::move(native);
    if(!out.native_result.success||!out.native_result.replay.valid){out.failure_reason=out.native_result.reason;}
    else {
      if(cancel&&cancel())throw std::runtime_error("planning_cancelled");
      auto real=out.native_result.trajectory;
      real.start=scale_state(real.start,scale_);real.initial_distance_since_switch*=scale_;
      for(auto& c:real.controls)c.signed_distance*=scale_;
      for(auto& s:real.states)s=scale_state(s,scale_);
      auto limits=r.limits;limits.steering_per_metre/=scale_;limits.minimum_switch_distance*=scale_;
      limits.replay_resolution*=scale_;limits.body_sample_resolution=settings_.body_sample_resolution_m;
      const auto physical_goal=scale_goal(r.goal,scale_);
      const auto transit=scale_grid(r.transit_grid,scale_),parking=scale_grid(r.parking_grid,scale_);
      const auto audit=v5::replay(real,real_geometry_,raster_,limits,&physical_goal,
          settings_.lane_stage?&transit:nullptr,&parking);
      if(!audit.valid)throw std::runtime_error("real_world_check_failed:"+audit.reason);
      out.states=real.states;out.directions=out.native_result.reference.direction;
      for(double value:out.native_result.reference.velocity)out.velocity_mps.push_back(value*scale_);
      if(real.controls.empty()) {
        out.success=true;out.already_at_goal=true;out.solved_by="preflight";
      } else {
        out.arrival_direction=real.controls.back().direction;
        if(out.directions.size()!=out.states.size()||out.velocity_mps.size()!=out.states.size())throw std::runtime_error("timed_reference_shape_mismatch");
        out.segments=build_segments(out.states,out.directions,out.velocity_mps,real_geometry_,
            settings_.minimum_reference_speed_mps,std::max(settings_.maximum_forward_speed_mps,settings_.maximum_reverse_speed_mps));
        if(out.segments.empty())throw std::runtime_error("reference_too_short");
        for(const auto& control:real.controls)if(control.stage!="lane"&&control.stage.find("recovery")!=0){out.solved_by=control.stage;break;}
        if(out.solved_by.empty())out.solved_by="native";
        out.success=true;
      }
    }
  } catch(const std::exception& error) {
    out.success=false;out.already_at_goal=false;out.failure_reason=error.what();out.segments.clear();
  }
  out.runtime_seconds=std::chrono::duration<double>(Clock::now()-began).count();return out;
}
std::string RobotPlan::summary() const {
  std::ostringstream out;out<<std::fixed<<std::setprecision(1);
  if(!success)out<<"C++ V5 failed after "<<runtime_seconds<<" s: "<<failure_reason;
  else if(already_at_goal)out<<"C++ V5: the vehicle is already inside the goal region";
  else {
    double length=0.;std::string gears;
    for(const auto& segment:segments){gears+=segment.front().velocity_mps>0?'F':'R';for(std::size_t i=1;i<segment.size();++i)length+=std::hypot(segment[i].trailer_x-segment[i-1].trailer_x,segment[i].trailer_y-segment[i-1].trailer_y);}
    out<<"C++ V5 solved by "<<solved_by<<" in "<<runtime_seconds<<" s: "<<segments.size()<<" segment(s) "<<gears<<", trailer path "<<std::setprecision(2)<<length<<" m, target bay "<<(target_space_id.empty()?"none":target_space_id);
  }
  return out.str();
}
std::vector<Segment> build_segments(const std::vector<v5::State>& states,const std::vector<int>& directions,
    const std::vector<double>& velocity,const v5::Geometry& geometry,double minimum_speed,double maximum_speed,double minimum_step) {
  if(states.size()!=directions.size()||states.size()!=velocity.size())throw std::invalid_argument("reference sample shape mismatch");
  std::vector<std::size_t> kept;std::vector<Point> trailer;
  for(std::size_t i=0;i<states.size();++i) {
    if(!finite_state(states[i])||!std::isfinite(velocity[i])||(directions[i]!=1&&directions[i]!=-1))throw std::invalid_argument("invalid reference state");
    const auto axle=v5::trailer_axle(states[i],geometry);
    if(!trailer.empty()&&std::hypot(axle.first-trailer.back().first,axle.second-trailer.back().second)<=minimum_step)continue;
    kept.push_back(i);trailer.push_back(axle);
  }
  if(kept.size()<2)return {};
  std::vector<Segment> result;std::size_t begin=0;
  for(std::size_t j=1;j<=kept.size();++j) {
    if(j<kept.size()&&directions[kept[j]]==directions[kept[begin+1]])continue;
    const auto end=j-1;const auto gear=directions[kept[begin+1]];Segment segment;
    for(std::size_t k=begin;k<=end;++k) {
      const auto& state=states[kept[k]];
      const double speed=k==end?0.:gear*std::min(maximum_speed,std::max(minimum_speed,std::abs(velocity[kept[k]])));
      segment.push_back({state.x1,state.y1,state.psi1,trailer[k].first,trailer[k].second,state.psi2,speed});
    }
    if(segment.size()<2)throw std::invalid_argument("gear segment has fewer than two moving reference points");
    result.push_back(std::move(segment));begin=end;
  }
  return result;
}
bool SegmentProgress::at_end(double tolerance) const {
  return to_end_m<to_start_m&&(to_end_m<=tolerance||along_to_end_m<=.10);
}
SegmentProgress segment_progress(const Segment& segment,double x,double y,double chord_minimum) {
  if(segment.size()<2)throw std::invalid_argument("segment requires two reference points");
  const auto& first=segment.front();const auto& end=segment.back();double dx=0,dy=0;
  for(auto it=segment.rbegin()+1;it!=segment.rend();++it){dx=end.trailer_x-it->trailer_x;dy=end.trailer_y-it->trailer_y;if(std::hypot(dx,dy)>=chord_minimum)break;}
  const double chord=std::hypot(dx,dy),distance=std::hypot(end.trailer_x-x,end.trailer_y-y);
  return {distance,std::hypot(first.trailer_x-x,first.trailer_y-y),chord<=0?distance:((end.trailer_x-x)*dx+(end.trailer_y-y)*dy)/chord};
}
double path_deviation(const Segment& segment,double x,double y) {
  if(segment.size()<2)throw std::invalid_argument("segment requires two points");
  double best=std::numeric_limits<double>::infinity();
  for(std::size_t i=1;i<segment.size();++i)best=std::min(best,segment_distance({segment[i-1].trailer_x,segment[i-1].trailer_y},{segment[i].trailer_x,segment[i].trailer_y},{x,y}));
  return best;
}
std::vector<v5::State> predicted_states(const v5::State& start,double steering,double travel,const v5::Geometry& geometry,double step) {
  positive(step,"prediction step");if(!std::isfinite(travel)||!std::isfinite(steering)||!finite_state(start))throw std::invalid_argument("nonfinite prediction");
  const auto count=static_cast<std::size_t>(std::ceil(std::abs(travel)/step));
  if(count>100000)throw std::invalid_argument("prediction is too long");
  std::vector<v5::State> result{start};
  for(std::size_t i=0;i<count;++i)result.push_back(v5::propagate(result.back(),steering,travel/static_cast<double>(count),geometry));
  return result;
}
std::pair<int,int> footprint_point_counts(const v5::State& state,const v5::Geometry& geometry,const std::vector<Point>& points) {
  int counts[2]={0,0};const auto body=bodies(state,geometry);
  for(int i=0;i<2;++i){const double c=std::cos(body[i].yaw),s=std::sin(body[i].yaw);for(const auto& p:points){const double dx=p.first-body[i].x,dy=p.second-body[i].y;const double along=dx*c+dy*s,across=-dx*s+dy*c;if(along<=body[i].front&&along>=-body[i].rear&&std::abs(across)<=body[i].width/2)++counts[i];}}
  return {counts[0],counts[1]};
}
std::map<std::string,CollisionHit> collisions_ahead(const std::vector<v5::State>& states,const v5::Geometry& geometry,const v5::Grid* checker,const std::vector<Point>* points,int min_points) {
  if(min_points<1)throw std::invalid_argument("min_points must be positive");
  std::map<std::string,CollisionHit> found;double travelled=0.;v5::Limits limits;limits.articulation=v5::pi;limits.body_sample_resolution=.05;limits.obstacle_threshold=50;
  for(std::size_t i=0;i<states.size();++i) {
    if(i)travelled+=std::hypot(states[i].x1-states[i-1].x1,states[i].y1-states[i-1].y1);
    if(checker&&!found.count("map")){std::string reason;if(!v5::state_valid(states[i],geometry,*checker,limits,&reason))found["map"]={travelled,reason.find("trailer")==0?"trailer":"truck"};}
    if(points&&!points->empty()&&!found.count("lidar")){const auto count=footprint_point_counts(states[i],geometry,*points);if(std::max(count.first,count.second)>=min_points)found["lidar"]={travelled,count.first>=count.second?"truck":"trailer"};}
    if((!checker||found.count("map"))&&(!points||points->empty()||found.count("lidar")))break;
  }
  return found;
}
bool CollisionException::advance(double now,Point position) {
  travelled_m+=std::hypot(position.first-previous_position.first,position.second-previous_position.second);
  previous_position=position;
  return !empty() && std::isfinite(now) && now<expires_at && travelled_m<1.;
}
void CollisionException::filter(std::vector<Point>& points) const {
  points.erase(std::remove_if(points.begin(),points.end(),[this](const Point& p){
    return std::any_of(lidar_points.begin(),lidar_points.end(),[&](const Point& seed){
      return std::hypot(p.first-seed.first,p.second-seed.second)<=.10;
    });
  }),points.end());
}
CollisionException capture_collision(const std::vector<v5::State>& states,const v5::Geometry& geometry,
    const v5::Grid& grid,const std::vector<Point>& points,const std::string& source,double now,Point position) {
  CollisionException result;
  if(source!="map"&&source!="lidar")return result;
  // Capture the first affected body only, at its first collision. The mask
  // stays in map coordinates and never follows the vehicle or expands.
  for(const auto& state:states) {
    const auto hit=collisions_ahead({state},geometry,source=="map"?&grid:nullptr,
      source=="lidar"?&points:nullptr);
    if(!hit.count(source))continue;
    const auto body=bodies(state,geometry)[hit.at(source).body=="truck"?0:1];
    const double c=std::cos(body.yaw),s=std::sin(body.yaw);
    auto inside=[&](const Point& p,double pad){
      const double dx=p.first-body.x,dy=p.second-body.y;
      const double along=dx*c+dy*s,across=-dx*s+dy*c;
      return along<=body.front+pad&&along>=-body.rear-pad&&std::abs(across)<=body.width/2+pad;
    };
    if(source=="lidar") {
      for(const auto& p:points)if(inside(p,0.))result.lidar_points.push_back(p);
    } else {
      // Include a cell intersecting the outline even when its centre is just
      // outside it. Out-of-map space and unknown cells cannot be overridden.
      const double gc=std::cos(grid.origin_yaw),gs=std::sin(grid.origin_yaw);
      for(int row=0;row<grid.height;++row)for(int column=0;column<grid.width;++column) {
        const auto index=static_cast<std::size_t>(row)*grid.width+column;
        if(grid.cells[index]<50)continue;
        const double x=(column+.5)*grid.resolution,y=(row+.5)*grid.resolution;
        if(inside({grid.origin_x+gc*x-gs*y,grid.origin_y+gs*x+gc*y},grid.resolution/std::sqrt(2.)))
          result.map_cells.push_back(index);
      }
    }
    if(!result.empty()) {
      result.source=source;result.expires_at=now+30.;result.previous_position=position;
    }
    break;
  }
  return result;
}
Segment stop_reference(const Segment& segment,double x,double y,int samples) {
  if(segment.size()<2||samples<2)throw std::invalid_argument("invalid stopped reference request");
  std::size_t nearest=0;double best=std::numeric_limits<double>::infinity();
  for(std::size_t i=0;i<segment.size();++i){const double distance=std::hypot(segment[i].trailer_x-x,segment[i].trailer_y-y);if(distance<best){best=distance;nearest=i;}}
  const auto end=std::max<std::size_t>(nearest,1);const auto begin=end+1>static_cast<std::size_t>(samples)?end+1-samples:0;
  Segment out(segment.begin()+static_cast<std::ptrdiff_t>(begin),segment.begin()+static_cast<std::ptrdiff_t>(end+1));out.back().velocity_mps=0.;return out;
}
std::pair<double,double> goal_error(const GoalPose& goal,double x,double y,double yaw) {
  return {std::hypot(x-goal.x,y-goal.y),std::abs(v5::wrap_to_pi(yaw-goal.yaw))};
}
std::string stopped_action(const SegmentProgress& progress,bool last,double tolerance,bool stalled,bool within) {
  if(!progress.at_end(tolerance))return stalled?"stalled":"wait";
  if(last)return within?"goal_reached":"goal_missed";
  return progress.to_end_m<=tolerance?"advance":"segment_missed";
}
} // namespace cpp_v5_planner
