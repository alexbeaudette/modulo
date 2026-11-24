#include "v5/planner.hpp"
#include "v5/collision_samples.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace v5 {
namespace {
bool finite_state(const State& s) {
  return std::isfinite(s.x1) && std::isfinite(s.y1) &&
         std::isfinite(s.psi1) && std::isfinite(s.psi2);
}
bool valid_grid_layout(const Grid& grid) {
  if(grid.width<=0 || grid.height<=0 || !std::isfinite(grid.resolution) || grid.resolution<=0 ||
     !std::isfinite(grid.origin_x) || !std::isfinite(grid.origin_y) || !std::isfinite(grid.origin_yaw)) return false;
  const auto width=static_cast<std::size_t>(grid.width),height=static_cast<std::size_t>(grid.height);
  return width<=std::numeric_limits<std::size_t>::max()/height && grid.cells.size()==width*height;
}
struct Rectangle { double x, y, yaw, front, rear, width; };
struct Samples {
  double front{},rear{},width{},step{};
  std::vector<std::pair<double,double>> points;
};
const Samples& body_samples(const Rectangle& r,double requested_step) {
  // Only immutable local geometry is cached. Occupancy answers and vehicle
  // states are never retained across requests, so live map edits are current.
  thread_local std::array<Samples,8> cache;
  thread_local std::size_t next=0;
  const double step=std::max(requested_step,0.05);
  for(const auto& item:cache)
    if(!item.points.empty() && item.front==r.front && item.rear==r.rear &&
       item.width==r.width && item.step==step) return item;
  auto& item=cache[next++%cache.size()];
  item.front=r.front;item.rear=r.rear;item.width=r.width;item.step=step;
  const auto nx=static_cast<std::size_t>(std::max(1.0,std::ceil((r.front+r.rear)/step)));
  const auto ny=static_cast<std::size_t>(std::max(1.0,std::ceil(r.width/step)));
  const double dx=(r.front+r.rear)/static_cast<double>(nx),dy=r.width/static_cast<double>(ny);
  item.points.clear();item.points.reserve((nx+1)*(ny+1));
  for(std::size_t ix=0;ix<=nx;++ix) {
    const double x=ix==nx?r.front:-r.rear+ix*dx;
    for(std::size_t iy=0;iy<=ny;++iy)
      item.points.emplace_back(x,iy==ny?r.width/2:-r.width/2+iy*dy);
  }
  return item;
}
std::array<Rectangle, 2> rectangles(const State& s, const Geometry& g) {
  const auto axle = trailer_axle(s, g);
  const double m = g.collision_margin;
  return {{{s.x1, s.y1, s.psi1, g.truck_wheelbase + g.truck_front_overhang + m,
             g.truck_rear_overhang + m, g.truck_width + 2 * m},
           {axle.first, axle.second, s.psi2, g.trailer_wheelbase + g.trailer_front_overhang + m,
             g.trailer_rear_overhang + m, g.trailer_width + 2 * m}}};
}
bool footprint_collides(const Rectangle& r, const Grid& grid, const Limits& limits) {
  const auto& samples=body_sample_offsets(r.front,r.rear,r.width,limits.body_sample_resolution);
  const double cosine = std::cos(r.yaw), sine = std::sin(r.yaw);
  const double map_cosine=std::cos(grid.origin_yaw),map_sine=std::sin(grid.origin_yaw);
  // Identical filled-rectangle sample locations to numpy.linspace/meshgrid,
  // including both extreme edges; exact endpoints avoid round-off drift.
  for(const auto& point:samples) {
    const double x=point.first,y=point.second;
    const double dx=r.x+x*cosine-y*sine-grid.origin_x,dy=r.y+x*sine+y*cosine-grid.origin_y;
    const double gx=std::floor((map_cosine*dx+map_sine*dy)/grid.resolution);
    const double gy=std::floor((-map_sine*dx+map_cosine*dy)/grid.resolution);
    if(!(gx>=0 && gy>=0 && gx<grid.width && gy<grid.height)) return true;
    const auto index=static_cast<std::size_t>(gy)*static_cast<std::size_t>(grid.width)+static_cast<std::size_t>(gx);
    if(index>=grid.cells.size() || grid.cells[index]<0 || grid.cells[index]>=limits.obstacle_threshold) return true;
  }
  return false;
}
double state_error(const State& a, const State& b) {
  if(!finite_state(a) || !finite_state(b)) return std::numeric_limits<double>::infinity();
  return std::max({std::hypot(a.x1-b.x1,a.y1-b.y1),
    std::abs(wrap_to_pi(a.psi1-b.psi1)), std::abs(wrap_to_pi(a.psi2-b.psi2))});
}
double lateral_factor(const State& s, double steering, const Geometry& g) {
  const double curvature = std::tan(steering)/g.truck_wheelbase;
  const double gamma = wrap_to_pi(s.psi1-s.psi2);
  const double ratio = std::cos(gamma)-g.hitch_offset*curvature*std::sin(gamma);
  const double yaw_rate = (std::sin(gamma)+g.hitch_offset*curvature*std::cos(gamma))/g.trailer_wheelbase;
  return std::max(std::abs(curvature), std::abs(ratio*yaw_rate));
}
}  // namespace

const std::vector<std::pair<double,double>>& body_sample_offsets(
  double front,double rear,double width,double requested_resolution) {
  return body_samples({0,0,0,front,rear,width},requested_resolution).points;
}

double wrap_to_pi(double value) {
  // Python's (angle + pi) % (2*pi) - pi uses a nonnegative modulus.
  double wrapped = std::fmod(value+pi, 2*pi);
  if (wrapped < 0) wrapped += 2*pi;
  return wrapped-pi;
}

std::pair<double,double> trailer_axle(const State& s, const Geometry& g) {
  return {s.x1+g.hitch_offset*std::cos(s.psi1)-g.trailer_wheelbase*std::cos(s.psi2),
          s.y1+g.hitch_offset*std::sin(s.psi1)-g.trailer_wheelbase*std::sin(s.psi2)};
}

State propagate(const State& s, double steering, double distance, const Geometry& g) {
  const double curvature = std::tan(steering)/g.truck_wheelbase;
  State result;
  if (std::abs(curvature) > 1e-9) {
    result.psi1 = wrap_to_pi(s.psi1+distance*curvature);
    result.x1 = s.x1+(std::sin(result.psi1)-std::sin(s.psi1))/curvature;
    result.y1 = s.y1-(std::cos(result.psi1)-std::cos(s.psi1))/curvature;
  } else {
    result.psi1 = s.psi1;
    result.x1 = s.x1+distance*std::cos(s.psi1);
    result.y1 = s.y1+distance*std::sin(s.psi1);
  }
  const double gamma = wrap_to_pi(s.psi1-s.psi2);
  const double wheelbase = std::max(g.trailer_wheelbase,1e-6);
  const auto rate = [&](double value) {
    return curvature-(std::sin(value)+g.hitch_offset*curvature*std::cos(value))/wheelbase;
  };
  double midpoint = gamma+0.5*distance*rate(gamma);
  for (int i=0; i<4; ++i) {
    const double sine = std::sin(midpoint), cosine = std::cos(midpoint);
    const double residual = midpoint-gamma-0.5*distance*(curvature-(sine+g.hitch_offset*curvature*cosine)/wheelbase);
    const double derivative = -(cosine-g.hitch_offset*curvature*sine)/wheelbase;
    midpoint -= residual/(1-0.5*distance*derivative);
  }
  const double trailer_yaw_rate = (std::sin(midpoint)+g.hitch_offset*curvature*std::cos(midpoint))/wheelbase;
  const double unwrapped = s.psi2+distance*trailer_yaw_rate;
  result.psi2 = unwrapped >= -pi && unwrapped < pi ? unwrapped : wrap_to_pi(unwrapped);
  return result;
}

void Grid::validate() const {
  if (width<=0 || height<=0 || !std::isfinite(resolution) || resolution<=0 ||
      !std::isfinite(origin_x) || !std::isfinite(origin_y) || !std::isfinite(origin_yaw))
    throw std::invalid_argument("invalid occupancy grid dimensions/resolution/origin");
  const auto w=static_cast<std::size_t>(width), h=static_cast<std::size_t>(height);
  if (w > std::numeric_limits<std::size_t>::max()/h || cells.size()!=w*h)
    throw std::invalid_argument("occupancy grid cell count mismatch");
}

bool Grid::occupied(double x, double y, int threshold) const {
  if (!std::isfinite(x) || !std::isfinite(y) || !valid_grid_layout(*this)) return true;
  const double dx=x-origin_x, dy=y-origin_y, c=std::cos(origin_yaw), s=std::sin(origin_yaw);
  const double gx=std::floor((c*dx+s*dy)/resolution), gy=std::floor((-s*dx+c*dy)/resolution);
  if (!(gx>=0 && gy>=0 && gx<width && gy<height)) return true;
  const auto index=static_cast<std::size_t>(gy)*static_cast<std::size_t>(width)+static_cast<std::size_t>(gx);
  if (index>=cells.size()) return true;
  const auto value=cells[index];
  return value<0 || value>=threshold;
}

bool state_valid(const State& s,const Geometry& g,const Grid& grid,const Limits& l,std::string* reason) {
  const auto fail=[&](const char* r) { if(reason) *reason=r; return false; };
  if(!valid_grid_layout(grid) ||
     !std::isfinite(l.body_sample_resolution) || l.body_sample_resolution<=0 ||
     !std::isfinite(l.articulation) || l.articulation<=0 ||
     !std::isfinite(g.collision_margin) || g.collision_margin<0)
    return fail("invalid_collision_configuration");
  for(const double length:{g.truck_wheelbase,g.trailer_wheelbase,g.truck_width,
      g.truck_front_overhang,g.truck_rear_overhang,g.trailer_width,g.trailer_front_overhang,g.trailer_rear_overhang})
    if(!std::isfinite(length) || length<=0) return fail("invalid_collision_geometry");
  if(!std::isfinite(g.hitch_offset)) return fail("invalid_collision_geometry");
  if(!finite_state(s)) return fail("nonfinite_state");
  if(std::abs(wrap_to_pi(s.psi1-s.psi2))>l.articulation) return fail("articulation_limit_exceeded");
  const auto bodies=rectangles(s,g);
  if(footprint_collides(bodies[0],grid,l)) return fail("truck_collision_or_map_bounds");
  if(footprint_collides(bodies[1],grid,l)) return fail("trailer_collision_or_map_bounds");
  if(reason) reason->clear();
  return true;
}

bool goal_contains(const State& s,double steering,int direction,const Geometry& g,const ParkingGoal& goal) {
  if(!finite_state(s) || !std::isfinite(steering) || (direction!=1 && direction!=-1)) return false;
  if(goal.arrival_direction!=0 && direction!=goal.arrival_direction) return false;
  if(std::abs(wrap_to_pi(s.psi1-s.psi2))>goal.max_articulation+1e-12 ||
     std::abs(steering)>goal.max_steering+1e-12) return false;
  double truck_error=wrap_to_pi(s.psi1-goal.yaw), trailer_error=wrap_to_pi(s.psi2-goal.yaw);
  if(goal.nominal_orientation && (std::abs(truck_error)>=pi/2 || std::abs(trailer_error)>=pi/2)) return false;
  if(goal.either_yaw && std::abs(trailer_error)>pi/2) trailer_error=wrap_to_pi(trailer_error-pi);
  if(goal.require_yaw && std::abs(trailer_error)>goal.yaw_tolerance) return false;
  const double c=std::cos(goal.yaw), sn=std::sin(goal.yaw);
  for(const auto& body:rectangles(s,g)) {
    const double bc=std::cos(body.yaw), bs=std::sin(body.yaw);
    for(double lx:{body.front,-body.rear}) for(double ly:{body.width/2,-body.width/2}) {
      const double dx=body.x+lx*bc-ly*bs-goal.origin_x;
      const double dy=body.y+lx*bs+ly*bc-goal.origin_y;
      const double x=c*dx+sn*dy, y=-sn*dx+c*dy;
      if(x<goal.min_longitudinal-1e-9 || x>goal.max_longitudinal+1e-9 ||
         y<goal.min_lateral-1e-9 || y>goal.max_lateral+1e-9) return false;
    }
  }
  return true;
}

ReplayResult replay(Trajectory& trajectory,const Geometry& g,const Grid& grid,const Limits& l,
                    const ParkingGoal* goal,const Grid* transit,const Grid* parking) {
  ReplayResult out;
  out.terminal=trajectory.start; out.steering=trajectory.initial_steering;
  out.direction=trajectory.start_direction; out.distance_since_switch=trajectory.initial_distance_since_switch;
  out.peak_articulation=std::abs(wrap_to_pi(out.terminal.psi1-out.terminal.psi2));
  const auto fail=[&](const std::string& reason,std::size_t index) { out.reason=reason;out.interval=index;return out; };
  const auto recovery=[](const std::string& stage) {
    return stage=="recovery" || stage=="recovery_aisles" || stage=="recovery_empty_spaces";
  };
  std::size_t restricted_from=0;
  while(restricted_from<trajectory.controls.size() && recovery(trajectory.controls[restricted_from].stage)) {
    if(trajectory.controls[restricted_from].stage!=trajectory.controls.front().stage)
      return fail("recovery_tier_label_mismatch",restricted_from);
    ++restricted_from;
  }
  for(std::size_t i=restricted_from;i<trajectory.controls.size();++i)
    if(recovery(trajectory.controls[i].stage)) return fail("recovery_after_other_stage",i);
  if(goal && restricted_from && restricted_from==trajectory.controls.size())
    return fail("recovery_only_is_not_complete_mission",restricted_from);
  if(!std::isfinite(l.replay_resolution) || l.replay_resolution<=0 ||
     !std::isfinite(l.steering) || l.steering<=0 ||
     !std::isfinite(l.minimum_switch_distance) || l.minimum_switch_distance<0 ||
     !std::isfinite(l.steering_per_metre) || l.steering_per_metre<=0 ||
     !std::isfinite(l.stationary_steering_rate) || l.stationary_steering_rate<=0)
    return fail("invalid_replay_limits",0);
  if(out.direction!=1 && out.direction!=-1) return fail("invalid_initial_direction",0);
  if(!std::isfinite(out.steering) || std::abs(out.steering)>l.steering+1e-6)
    return fail("initial_steering_limit_exceeded",0);
  if(!std::isfinite(out.distance_since_switch) || out.distance_since_switch<0)
    return fail("invalid_initial_switch_history",0);
  std::string invalid;
  if(!state_valid(out.terminal,g,grid,l,&invalid)) return fail("initial_"+invalid,0);
  const bool initial_parallel=!trajectory.controls.empty() && trajectory.controls.front().stage=="parallel";
  if(parking && restricted_from==0 && !initial_parallel && !state_valid(out.terminal,g,*parking,l,&invalid))
    return fail("parking_restriction:"+invalid,0);
  const auto expected=trajectory.states;
  if(!expected.empty() && expected.size()!=trajectory.controls.size()+1)
    return fail("expected_state_count_mismatch",0);
  if(!expected.empty() && state_error(expected[0],trajectory.start)>1e-9)
    return fail("initial_replay_disagreement",0);
  trajectory.states.clear(); trajectory.states.push_back(trajectory.start);
  for(std::size_t i=0;i<trajectory.controls.size();++i) {
    if(cancellation_requested()) return fail("cancelled",i);
    const auto& control=trajectory.controls[i];
    const bool transit_required=control.stage=="lane" || control.stage=="recovery_aisles";
    const bool parking_required=i>=restricted_from && control.stage!="parallel";
    if(restricted_from && i==restricted_from) {
      const bool zero_lane_rejoin=control.stage!="lane" && control.stage!="parallel";
      if(!transit || (zero_lane_rejoin && out.direction!=1) || !state_valid(out.terminal,g,*transit,l,&invalid))
        return fail("recovery_rejoin_not_forward_transit_valid",i);
    }
    const double distance=std::abs(control.signed_distance);
    if(!std::isfinite(control.signed_distance)) return fail("invalid_travel_increment",i);
    if(control.direction!=1 && control.direction!=-1) return fail("invalid_direction",i);
    if(distance>0 && ((control.signed_distance>0)!=(control.direction>0)))
      return fail("signed_distance_direction_mismatch",i);
    if(!std::isfinite(control.steering) || std::abs(control.steering)>l.steering+1e-6)
      return fail("steering_limit_exceeded",i);
    if(!std::isfinite(control.stationary_seconds) || control.stationary_seconds<0)
      return fail("invalid_stationary_duration",i);
    if(control.direction!=out.direction) {
      if(out.distance_since_switch+1e-12<l.minimum_switch_distance)
        return fail("minimum_switch_distance_not_met",i);
      out.distance_since_switch=0;
    }
    if(parking && parking_required && !state_valid(out.terminal,g,*parking,l,&invalid))
      return fail("parking_restriction:"+invalid,i);
    if(transit && transit_required && !state_valid(out.terminal,g,*transit,l,&invalid))
      return fail("transit_restriction:"+invalid,i);
    if(distance==0) {
      if(control.stationary_seconds<=0 ||
         std::abs(control.steering-out.steering)>l.stationary_steering_rate*control.stationary_seconds+1e-12)
        return fail("invalid_stationary_steering_transition",i);
      out.steering=control.steering;
    } else {
      if(std::abs(control.steering-out.steering)/distance>l.steering_per_metre+1e-12)
        return fail("steering_rate_limit_exceeded",i);
      const auto count=static_cast<std::size_t>(std::max(1.0,std::ceil(distance/l.replay_resolution)));
      const double ds=distance/static_cast<double>(count);
      for(std::size_t j=0;j<count;++j) {
        out.steering+=std::clamp(control.steering-out.steering,-l.steering_per_metre*ds,l.steering_per_metre*ds);
        out.terminal=propagate(out.terminal,out.steering,control.direction*ds,g);
        out.peak_articulation=std::max(out.peak_articulation,std::abs(wrap_to_pi(out.terminal.psi1-out.terminal.psi2)));
        if(!state_valid(out.terminal,g,grid,l,&invalid)) return fail(invalid,i);
        if(parking && parking_required && !state_valid(out.terminal,g,*parking,l,&invalid)) return fail("parking_restriction:"+invalid,i);
        if(transit && transit_required && !state_valid(out.terminal,g,*transit,l,&invalid))
          return fail("transit_restriction:"+invalid,i);
      }
      out.length+=distance; out.distance_since_switch+=distance;
    }
    out.direction=control.direction;
    trajectory.states.push_back(out.terminal);
    if(!expected.empty() && state_error(out.terminal,expected[i+1])>1e-9)
      return fail("kinematic_replay_disagreement",i);
  }
  if(goal && !goal_contains(out.terminal,out.steering,out.direction,g,*goal))
    return fail("terminal_parking_region_not_reached",trajectory.controls.size());
  out.valid=true;out.interval=trajectory.controls.size();return out;
}

TimedReference time_parameterize(const Trajectory& t,const Geometry& g,const TimingConfig& cfg) {
  if(t.states.size()!=t.controls.size()+1) throw std::invalid_argument("timing requires replayed states");
  for(double value:{cfg.forward_speed,cfg.reverse_speed,cfg.acceleration,cfg.deceleration,cfg.steering_rate})
    if(!std::isfinite(value) || value<=0) throw std::invalid_argument("invalid timing configuration");
  if(!std::isfinite(cfg.lateral_acceleration) || cfg.lateral_acceleration<0)
    throw std::invalid_argument("invalid lateral acceleration configuration");
  const std::size_t count=t.controls.size();
  TimedReference ref;
  ref.steering.push_back(t.initial_steering); ref.direction.push_back(t.start_direction);
  std::vector<double> distances(count), caps(count), speed(count+1,std::numeric_limits<double>::infinity());
  std::vector<bool> stops(count+1,false); stops.front()=true;stops.back()=true;
  int previous=t.start_direction;
  for(std::size_t i=0;i<count;++i) {
    const auto& control=t.controls[i];distances[i]=std::abs(control.signed_distance);
    ref.steering.push_back(control.steering);ref.direction.push_back(control.direction);
    if(distances[i]==0) stops[i]=stops[i+1]=true;
    if(control.direction!=previous) stops[i]=true;
    previous=control.direction;
    double cap=control.direction>0?cfg.forward_speed:cfg.reverse_speed;
    const double change=std::abs(ref.steering[i+1]-ref.steering[i]);
    if(distances[i]>0 && change>1e-12) cap=std::min(cap,cfg.steering_rate*distances[i]/change);
    if(cfg.lateral_acceleration>0 && distances[i]>0) {
      const double factor=std::max({lateral_factor(t.states[i],control.steering,g),
        lateral_factor(t.states[i+1],control.steering,g),std::abs(std::tan(ref.steering[i]))/g.truck_wheelbase});
      if(factor>1e-9) cap=std::min(cap,std::sqrt(cfg.lateral_acceleration/factor));
    }
    caps[i]=cap;
  }
  for(std::size_t i=0;i<=count;++i) {
    const double left=i>0?caps[i-1]:std::numeric_limits<double>::infinity();
    const double right=i<count?caps[i]:std::numeric_limits<double>::infinity();
    speed[i]=stops[i]?0:std::min(left,right);
    if(stops[i]) ref.stop_samples.push_back(i);
  }
  for(std::size_t i=0;i<count;++i)
    speed[i+1]=std::min(speed[i+1],std::sqrt(speed[i]*speed[i]+2*cfg.acceleration*distances[i]));
  for(std::size_t i=count;i-->0;)
    speed[i]=std::min(speed[i],std::sqrt(speed[i+1]*speed[i+1]+2*cfg.deceleration*distances[i]));
  ref.time.push_back(0);ref.station.push_back(0);
  for(std::size_t i=0;i<count;++i) {
    const double ds=distances[i],change=ref.steering[i+1]-ref.steering[i];
    double dt=0,acceleration=0;
    if(ds==0) {
      dt=t.controls[i].stationary_seconds;
      if(dt<=0) dt=std::abs(change)/cfg.steering_rate;
    } else {
      const double total=speed[i]+speed[i+1];
      if(total<=1e-12) dt=std::sqrt(2*ds*(1/cfg.acceleration+1/cfg.deceleration));
      else {
        dt=2*ds/total;
        acceleration=t.controls[i].direction*(speed[i+1]*speed[i+1]-speed[i]*speed[i])/(2*ds);
      }
      dt=std::max(dt,std::abs(change)/cfg.steering_rate);
    }
    ref.interval_duration.push_back(dt);ref.acceleration.push_back(acceleration);
    ref.steering_rate.push_back(dt>0?change/dt:0);
    ref.time.push_back(ref.time.back()+dt);ref.station.push_back(ref.station.back()+ds);
  }
  for(std::size_t i=0;i<=count;++i) ref.velocity.push_back(ref.direction[i]*speed[i]);
  return ref;
}

std::vector<std::string> timing_violations(const TimedReference& ref,const TimingConfig& cfg) {
  std::vector<std::string> result;
  const auto fail=[&](const std::string& reason,std::size_t i) {result.push_back(reason+"@"+std::to_string(i));};
  const std::size_t n=ref.time.size();
  if(n==0 || ref.station.size()!=n || ref.velocity.size()!=n || ref.steering.size()!=n ||
     ref.direction.size()!=n || ref.interval_duration.size()!=n-1 || ref.acceleration.size()!=n-1 ||
     ref.steering_rate.size()!=n-1) { result.push_back("timing_shape_mismatch");return result; }
  constexpr double tolerance=1e-6;
  for(std::size_t i=0;i<n;++i) {
    if(!std::isfinite(ref.time[i]) || !std::isfinite(ref.station[i]) || !std::isfinite(ref.velocity[i]) ||
       !std::isfinite(ref.steering[i])) {fail("nonfinite_reference",i);break;}
    if(ref.direction[i]!=1 && ref.direction[i]!=-1) {fail("invalid_direction",i);break;}
    if(i>0 && ref.time[i]<ref.time[i-1]) {fail("time_not_monotone",i);break;}
    if(i>0 && ref.station[i]<ref.station[i-1]) {fail("station_not_monotone",i);break;}
    const double cap=ref.direction[i]>0?cfg.forward_speed:cfg.reverse_speed;
    if(std::abs(ref.velocity[i])>cap+tolerance) {fail("speed_limit_exceeded",i);break;}
  }
  for(auto i:ref.stop_samples) if(i>=n || std::abs(ref.velocity[i])>tolerance) {fail("nonzero_speed_at_stop",i);break;}
  for(std::size_t i=0;i+1<n;++i) {
    const double dt=ref.interval_duration[i];
    if(!std::isfinite(dt) || dt<0 || !std::isfinite(ref.steering_rate[i]) || !std::isfinite(ref.acceleration[i]))
      {fail("invalid_interval_timing",i);break;}
    if(dt>0) {
      const double change=(std::abs(ref.velocity[i+1])-std::abs(ref.velocity[i]))/dt;
      if(change>cfg.acceleration+tolerance) {fail("acceleration_limit_exceeded",i);break;}
      if(-change>cfg.deceleration+tolerance) {fail("deceleration_limit_exceeded",i);break;}
    }
    if(std::abs(ref.steering_rate[i])>cfg.steering_rate*(1+1e-9)+tolerance)
      {fail("steering_rate_limit_exceeded",i);break;}
    if(ref.direction[i+1]!=ref.direction[i] && std::abs(ref.velocity[i])>tolerance)
      {fail("gear_change_without_stop",i);break;}
  }
  return result;
}
} // namespace v5
