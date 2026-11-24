#pragma once
// Included in search.cpp's private namespace, sharing native adapters. No
// baseline endpoint fitter is used for the goal-out or latch connectors.
struct ParallelLatch {
  State state;
  double steering{},length{};
  std::vector<Control> tail;
  std::size_t attempts{};
};

// Record elapsed wall time even when a phase exits through a deadline or an
// exception. Resolve the counter before starting so destruction never allocates.
struct ParallelPhaseTimer {
  std::uint64_t& elapsed;
  Clock::time_point started;
  ParallelPhaseTimer(std::map<std::string,std::uint64_t>& counters,const std::string& key)
    : elapsed(counters[key]),started(Clock::now()) {}
  ~ParallelPhaseTimer() {
    elapsed+=static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-started).count());
  }
};

native::HybridAstarParam parallel_parameters(const Request& request,double steering,int direction,double since) {
  auto out=parameters(request,steering,direction,since,false);
  // Source report_fallback_config(), as selected by V4 _configuration().
  out.xy_resolution=.35;out.theta_size=120;out.trailer_theta_size=120;out.turning_steps=8;
  out.steering_targets_rad.clear();
  for(int i=0;i<17;++i) out.steering_targets_rad.push_back(std::clamp(radians(-30+3.75*i),
      -request.limits.steering,request.limits.steering));
  out.step_length=1;out.primitive_far_length_m=5;out.primitive_medium_length_m=2;out.primitive_near_length_m=1;
  out.primitive_far_distance_m=60;out.primitive_near_distance_m=25;
  out.adaptive_clearance_threshold_m=1;out.adaptive_articulation_threshold_rad=radians(66.75);
  out.distance_heuristic_weight=1;out.curve_weight=.08;out.reverse_weight=.15;
  out.steering_change_weight=.12;out.trailer_yaw_weight=.25;out.direction_change_weight=8;
  out.use_articulated_heuristic_guidance=true;out.trailer_position_heuristic_weight=2;
  out.truck_yaw_heuristic_weight=0;out.trailer_goal_yaw_heuristic_weight=8;
  out.terminal_direction_heuristic_weight=.5;
  out.use_reeds_shepp_shot=false;out.rs_heuristic_cache=false;out.rs_prefilter_enabled=false;
  out.multi_radius_rs_connectors=false;out.use_straight_shot=true;out.reeds_shepp_shot_interval=25;
  out.lateral_goal_range=.75;out.longitudinal_goal_range=.75;
  out.angle_goal_range=radians(7.5);out.trailer_angle_goal_range=request.goal.require_yaw?request.goal.yaw_tolerance:radians(7.5);
  return out;
}

Deadline parallel_bound(Deadline outer,double seconds) {
  return std::min(outer,Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds)));
}
bool inside_polygon(double x,double y,const std::vector<std::pair<double,double>>& polygon) {
  if(polygon.size()<3) return false;
  double area=0;for(std::size_t i=0;i<polygon.size();++i)
    area+=polygon[i].first*polygon[(i+1)%polygon.size()].second-polygon[(i+1)%polygon.size()].first*polygon[i].second;
  const double sign=area>=0?1.0:-1.0;
  for(std::size_t i=0;i<polygon.size();++i) {
    const auto& a=polygon[i];const auto& b=polygon[(i+1)%polygon.size()];
    if(sign*((b.first-a.first)*(y-a.second)-(b.second-a.second)*(x-a.first))<0) return false;
  }
  return true;
}
std::vector<float> parallel_costs(const Request& request,Deadline deadline) {
  const auto& grid=request.parking_grid;
  const int radius=static_cast<int>(std::ceil(0.5*std::max(request.geometry.truck_width,request.geometry.trailer_width)/grid.resolution));
  const int width=grid.width+2*radius,height=grid.height+2*radius;
  std::vector<unsigned char> mask(static_cast<std::size_t>(width)*height,0);
  const double c=std::cos(grid.origin_yaw),s=std::sin(grid.origin_yaw);
  for(int j=0;j<grid.height;++j) {
    if(Clock::now()>=deadline) throw std::runtime_error("parallel_cost_deadline");
    for(int i=0;i<grid.width;++i) {
      const double x=grid.origin_x+c*(i+0.5)*grid.resolution-s*(j+0.5)*grid.resolution;
      const double y=grid.origin_y+s*(i+0.5)*grid.resolution+c*(j+0.5)*grid.resolution;
      for(const auto& space:request.spaces) if(space.id!=request.target_space&&inside_polygon(x,y,space.polygon)) {
        mask[static_cast<std::size_t>(j+radius)*width+i+radius]=1;break;
      }
    }
  }
  std::vector<std::pair<int,int>> disk;
  for(int dj=-radius;dj<=radius;++dj) for(int di=-radius;di<=radius;++di)
    if(di*di+dj*dj<=radius*radius) disk.emplace_back(di,dj);
  std::vector<unsigned char> dilated(mask.size(),0),closed(mask.size(),0);
  for(int j=0;j<height;++j) {
    if(Clock::now()>=deadline) throw std::runtime_error("parallel_cost_deadline");
    for(int i=0;i<width;++i) if(mask[static_cast<std::size_t>(j)*width+i])
      for(const auto& offset:disk) {
        const int ii=i+offset.first,jj=j+offset.second;
        if(ii>=0&&ii<width&&jj>=0&&jj<height) dilated[static_cast<std::size_t>(jj)*width+ii]=1;
      }
  }
  for(int j=0;j<height;++j) {
    if(Clock::now()>=deadline) throw std::runtime_error("parallel_cost_deadline");
    for(int i=0;i<width;++i) if(dilated[static_cast<std::size_t>(j)*width+i]) {
      bool all=true;
      for(const auto& offset:disk) {
        const int ii=i+offset.first,jj=j+offset.second;
        if(ii<0||ii>=width||jj<0||jj>=height||!dilated[static_cast<std::size_t>(jj)*width+ii]) { all=false;break; }
      }
      if(all) closed[static_cast<std::size_t>(j)*width+i]=1;
    }
  }
  std::vector<float> cost(grid.cells.size(),0);
  const ParkingSpace* target=nullptr;
  for(const auto& space:request.spaces) if(space.id==request.target_space) target=&space;
  for(int j=0;j<grid.height;++j) for(int i=0;i<grid.width;++i) {
    if(!closed[static_cast<std::size_t>(j+radius)*width+i+radius]) continue;
    const double x=grid.origin_x+c*(i+0.5)*grid.resolution-s*(j+0.5)*grid.resolution;
    const double y=grid.origin_y+s*(i+0.5)*grid.resolution+c*(j+0.5)*grid.resolution;
    if(!target||!inside_polygon(x,y,target->polygon)) cost[static_cast<std::size_t>(j)*grid.width+i]=5.0f;
  }
  return cost;
}

void add_escape_latches(const Request& request,const Trajectory& escape,std::vector<ParallelLatch>& latches,
    Deadline deadline) {
  const std::size_t count=escape.controls.size();
  if(!count||escape.states.size()!=count+1||escape.controls.back().signed_distance<=0) return;
  std::size_t begin=count-1;
  while(begin>0&&escape.controls[begin-1].signed_distance>0) --begin;
  double leg=0;for(std::size_t i=begin;i<count;++i) leg+=escape.controls[i].signed_distance;
  if(leg<4.0) return;
  const double average=leg/(count-begin);
  const std::size_t spacing=static_cast<std::size_t>(std::max<std::int64_t>(1,detail::approach_bucket(2.0/average)));
  const std::size_t minimum=static_cast<std::size_t>(std::max<std::int64_t>(1,detail::approach_bucket(4.0/average)));
  std::size_t taken=0;
  for(std::size_t index=count;index>=begin+minimum&&taken<8;) {
    if(Clock::now()>=deadline) return;
    Trajectory tail;tail.start=escape.states[index];tail.start_direction=1;
    tail.initial_distance_since_switch=request.limits.minimum_switch_distance;
    tail.initial_steering=escape.controls[index-1].steering;
    double applied=tail.initial_steering,length=0;
    for(std::size_t i=index;i>0;--i) {
      const auto& old=escape.controls[i-1];
      if(old.signed_distance==0) continue;
      const double distance=-old.signed_distance;
      const double change=request.limits.steering_per_metre*std::abs(distance);
      applied+=std::clamp(old.steering-applied,-change,change);
      tail.controls.push_back({distance,applied,0,distance<0?-1:1,"parallel"});length+=std::abs(distance);
    }
    const auto audit=replay(tail,request.geometry,request.physical_grid,request.limits,&request.goal,nullptr,&request.parking_grid);
    if(audit.valid) {
      bool duplicate=false;
      for(const auto& latch:latches)
        if(std::hypot(latch.state.x1-tail.start.x1,latch.state.y1-tail.start.y1)<0.5&&
           std::abs(wrap_to_pi(latch.state.psi1-tail.start.psi1))<radians(5)) { duplicate=true;break; }
      if(!duplicate) { latches.push_back({tail.start,tail.initial_steering,length,std::move(tail.controls),0});++taken; }
    }
    if(index<spacing) break;index-=spacing;
  }
}

Trajectory replay_exit_seed(const Request& request,const Approach& setup,Deadline deadline) {
  Trajectory escape;escape.start=setup.goal_state;escape.start_direction=-setup.arrival_direction;
  escape.initial_distance_since_switch=request.limits.minimum_switch_distance;
  State current=escape.start;double applied=0;
  if(!state_valid(current,request.geometry,request.parking_grid,request.limits)||
     !goal_contains(current,0,setup.arrival_direction,request.geometry,request.goal)) return {};
  for(const auto& section:setup.exit_controls) {
    const double distance=std::abs(section.signed_distance);
    const int gear=section.signed_distance<0?-1:1;
    const int count=std::max(1,static_cast<int>(std::ceil(distance/request.limits.replay_resolution)));
    const double ds=distance/count;
    for(int i=0;i<count;++i) {
      if(Clock::now()>=deadline) return {};
      applied+=std::clamp(section.steering-applied,-request.limits.steering_per_metre*ds,request.limits.steering_per_metre*ds);
      current=propagate(current,applied,gear*ds,request.geometry);
      if(!state_valid(current,request.geometry,request.parking_grid,request.limits)) return {};
      escape.controls.push_back({gear*ds,applied,0,gear,"escape"});
    }
  }
  const auto audit=replay(escape,request.geometry,request.parking_grid,request.limits);
  return audit.valid?escape:Trajectory{};
}

std::vector<Approach> v4_entry_library(const Request& request,const std::vector<Approach>& hints,
    Deadline deadline,std::map<std::string,std::uint64_t>& counters) {
  std::vector<State> parked;
  for(const auto& hint:hints) {
    if(hint.arrival_direction!=-1) continue;
    bool duplicate=false;for(const auto& state:parked)
      if(std::hypot(state.x1-hint.goal_state.x1,state.y1-hint.goal_state.y1)<1e-9&&
         std::abs(wrap_to_pi(state.psi1-hint.goal_state.psi1))<1e-9) duplicate=true;
    if(!duplicate) parked.push_back(hint.goal_state);
  }
  if(parked.empty()) {
    const double yaw=request.goal.yaw,L=request.geometry.trailer_wheelbase,h=request.geometry.hitch_offset;
    State nominal{request.goal.origin_x+(L-h)*std::cos(yaw),request.goal.origin_y+(L-h)*std::sin(yaw),yaw,yaw};
    parked.push_back(nominal);
    if(!request.goal.nominal_orientation) {
      const auto& g=request.geometry;
      const double low=-g.trailer_rear_overhang-g.collision_margin;
      const double high=L-h+g.truck_wheelbase+g.truck_front_overhang+g.collision_margin;
      const double reversed=wrap_to_pi(yaw+pi);
      parked.push_back({request.goal.origin_x+(low+high)*std::cos(yaw)+(L-h)*std::cos(reversed),
                        request.goal.origin_y+(low+high)*std::sin(yaw)+(L-h)*std::sin(reversed),reversed,reversed});
    }
  }
  std::vector<std::vector<Control>> templates;
  const double L=request.geometry.trailer_wheelbase;
  const auto emit=[&](std::vector<double> lengths,std::vector<double> steering) {
    std::vector<Control> controls;
    for(std::size_t i=0;i<lengths.size();++i) {
      if(std::abs(steering[i])>request.limits.steering+1e-12) return;
      controls.push_back({lengths[i],steering[i],0,1,"exit_seed"});
    }
    templates.push_back(std::move(controls));
  };
  for(double length:{.25,.5,.75,1.0,1.5,2.0}) for(double steering:{0.,7.5,-7.5,15.,-15.,30.,-30.})
    emit({length*L},{radians(steering)});
  for(double first:{.4,.8,1.2}) for(double turn:{.4,.8}) for(double steering:{15.,-15.,30.,-30.})
    for(double last:{.3,.7}) for(double fraction:{0.,.5,-.5,-1.})
      emit({first*L,turn*L,last*L},{0,radians(steering),fraction*radians(steering)});
  for(double side:{1.,-1.}) for(double turn:{.25,.5}) for(double steering:{20.,30.})
    for(double middle:{.5,1.,1.75}) for(double counter:{.25,.5}) for(double counter_steering:{20.,30.})
      emit({turn*L,middle*L,counter*L},{side*radians(steering),0,-side*radians(counter_steering)});
  for(double side:{1.,-1.}) for(double first:{.4,.8,1.2}) for(double heading:{45.,70.,90.})
    for(double steering:{20.,30.}) for(double last:{.5,1.,2.})
      emit({first*L,radians(heading)*request.geometry.truck_wheelbase/std::tan(radians(steering)),last*L},
           {0,side*radians(steering),0});
  std::vector<Approach> result;
  for(auto state:parked) {
    state.x1+=.05*std::cos(state.psi2);state.y1+=.05*std::sin(state.psi2);
    if(!state_valid(state,request.geometry,request.physical_grid,request.limits))
      { ++counters["entry_parked_pose_physical_rejected"];continue; }
    for(const auto& controls:templates) {
      if(Clock::now()>=deadline) { ++counters["entry_exits_deadline_truncated"];return result; }
      const std::string group=controls.size()==1?"entry_single_":"entry_three_";
      ++counters[group+"generated"];
      Approach seed;seed.goal_state=state;seed.arrival_direction=-1;seed.lane_setup=false;seed.exit_controls=controls;
      for(const auto& control:controls) seed.length+=control.signed_distance;
      auto escape=replay_exit_seed(request,seed,deadline);
      if(escape.controls.empty()) { ++counters[group+"physical_rejected"];continue; }
      seed.state=escape.states.back();seed.steering=escape.controls.back().steering;
      if(std::abs(wrap_to_pi(seed.state.psi1-seed.state.psi2))>radians(35))
        { ++counters[group+"end_articulation_screened"];continue; }
      result.push_back(std::move(seed));++counters[group+"valid"];
    }
  }
  std::stable_sort(result.begin(),result.end(),[](const Approach& a,const Approach& b) {
    return a.exit_controls.size()<b.exit_controls.size();
  });
  return result;
}

std::vector<Approach> v4_guidance_entries(const Request& request,const std::vector<Approach>& library,
    const std::vector<float>& cost,Deadline deadline,std::map<std::string,std::uint64_t>& counters) {
  std::vector<std::pair<Approach,bool>> candidates;
  for(const auto& entry:library) {
    if(std::abs(wrap_to_pi(entry.state.psi1-entry.state.psi2))<=radians(20)) candidates.emplace_back(entry,false);
    if(entry.exit_controls.size()!=3) continue;
    for(double back:{.5,1.0}) {
      auto shifted=entry;const double distance=back*request.geometry.trailer_wheelbase;
      shifted.state.x1-=distance*std::cos(entry.state.psi1);shifted.state.y1-=distance*std::sin(entry.state.psi1);
      shifted.length+=distance;
      if(state_valid(shifted.state,request.geometry,request.physical_grid,request.limits)) candidates.emplace_back(shifted,true);
    }
  }
  const auto open=[&](State state) {
    const auto& grid=request.physical_grid;const double gc=std::cos(grid.origin_yaw),gs=std::sin(grid.origin_yaw);
    const double pc=std::cos(request.goal.yaw),ps=std::sin(request.goal.yaw);
    for(double back:{.5,1.0}) {
      State shifted=state;shifted.x1-=back*request.geometry.trailer_wheelbase*std::cos(state.psi1);
      shifted.y1-=back*request.geometry.trailer_wheelbase*std::sin(state.psi1);
      if(!state_valid(shifted,request.geometry,request.physical_grid,request.limits)) return false;
      const auto axle=trailer_axle(shifted,request.geometry);
      const std::array<std::pair<double,double>,3> points{{{shifted.x1,shifted.y1},
        {shifted.x1+request.geometry.hitch_offset*std::cos(shifted.psi1),
         shifted.y1+request.geometry.hitch_offset*std::sin(shifted.psi1)},axle}};
      for(const auto& point:points) {
        const double px=point.first-request.goal.origin_x,py=point.second-request.goal.origin_y;
        const double along=pc*px+ps*py,lateral=-ps*px+pc*py;
        if(along>=request.goal.min_longitudinal&&along<request.goal.max_longitudinal&&
           lateral>=request.goal.min_lateral&&lateral<request.goal.max_lateral) return false;
        const double dx=point.first-grid.origin_x,dy=point.second-grid.origin_y;
        const int i=static_cast<int>(std::floor((gc*dx+gs*dy)/grid.resolution));
        const int j=static_cast<int>(std::floor((-gs*dx+gc*dy)/grid.resolution));
        if(i<0||j<0||i>=grid.width||j>=grid.height||cost[static_cast<std::size_t>(j)*grid.width+i]>0) return false;
      }
    }
    return true;
  };
  std::vector<std::pair<Approach,bool>> filtered;
  for(const auto& candidate:candidates) {
    if(Clock::now()>=deadline) throw std::runtime_error("parallel_guidance_deadline");
    State state=candidate.first.state;if(candidate.second) state.psi2=state.psi1;
    if(open(state)) filtered.push_back(candidate);
  }
  counters["guidance_open_candidates"]=filtered.size();
  if(!filtered.empty()) candidates=std::move(filtered);
  std::stable_sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b) { return a.first.length<b.first.length; });
  std::set<std::array<std::int64_t,3>> seen;std::vector<Approach> out;
  for(const auto& candidate:candidates) {
    const auto& entry=candidate.first;const std::array<std::int64_t,3> key{{detail::approach_bucket(entry.state.x1),
      detail::approach_bucket(entry.state.y1),detail::approach_bucket(std::remainder(entry.state.psi1,2*pi)/radians(10))}};
    if(!seen.insert(key).second) continue;
    out.push_back(entry);if(out.size()>=400) break;
  }
  counters["guidance_poses"]=out.size();return out;
}

using LatchVector=std::array<double,6>;
struct LatchRollout { State end;double steering{},peak{};std::vector<Control> controls; };
LatchRollout forward_latch_rollout(const Request& request,const State& start,double initial,
    const LatchVector& values,bool record,Deadline deadline) {
  LatchRollout out;out.end=start;out.steering=initial;
  for(int section=0;section<3;++section) {
    const int count=std::max(1,static_cast<int>(std::ceil(values[section]/request.limits.replay_resolution)));
    const double ds=values[section]/count;
    for(int i=0;i<count;++i) {
      if(Clock::now()>=deadline) throw std::runtime_error("parallel_connector_deadline");
      out.steering+=std::clamp(values[3+section]-out.steering,-request.limits.steering_per_metre*ds,
                               request.limits.steering_per_metre*ds);
      out.end=propagate(out.end,out.steering,ds,request.geometry);
      out.peak=std::max(out.peak,std::abs(wrap_to_pi(out.end.psi1-out.end.psi2)));
      if(record) out.controls.push_back({ds,out.steering,0,1,"parallel"});
    }
  }
  return out;
}
bool latch_linear(std::array<std::array<double,6>,6> matrix,LatchVector rhs,LatchVector& solution) {
  for(int col=0;col<6;++col) {
    int pivot=col;for(int row=col+1;row<6;++row) if(std::abs(matrix[row][col])>std::abs(matrix[pivot][col])) pivot=row;
    if(std::abs(matrix[pivot][col])<1e-14) return false;
    std::swap(matrix[pivot],matrix[col]);std::swap(rhs[pivot],rhs[col]);
    for(int row=col+1;row<6;++row) {
      const double multiplier=matrix[row][col]/matrix[col][col];
      for(int j=col;j<6;++j) matrix[row][j]-=multiplier*matrix[col][j];
      rhs[row]-=multiplier*rhs[col];
    }
  }
  for(int row=5;row>=0;--row) {
    double value=rhs[row];for(int j=row+1;j<6;++j) value-=matrix[row][j]*solution[j];
    solution[row]=value/matrix[row][row];
  }
  return true;
}
bool join_latch(const Request& request,const State& start,double steering,int direction,double since,
    const ParallelLatch& latch,Deadline deadline,std::size_t& evaluations,
    std::map<std::string,std::uint64_t>& counters,Trajectory& suffix) {
  const double distance=std::hypot(latch.state.x1-start.x1,latch.state.y1-start.y1);
  if(direction<0&&since+1e-12<request.limits.minimum_switch_distance) return false;
  struct SeedCreditExhausted {};
  std::size_t seed_nfev=0;
  auto residual=[&](const LatchVector& values,bool jacobian=false) {
    if(Clock::now()>=deadline) throw std::runtime_error("parallel_connector_deadline");
    if(!jacobian&&seed_nfev>=30) throw SeedCreditExhausted{};
    if(jacobian) ++counters["latch_jacobian_rows"];
    else { ++seed_nfev;++counters["latch_nfev"];counters["latch_max_seed_nfev"]=std::max<std::uint64_t>(counters["latch_max_seed_nfev"],seed_nfev); }
    ++evaluations;const auto rollout=forward_latch_rollout(request,start,steering,values,false,deadline);
    return LatchVector{{rollout.end.x1-latch.state.x1,rollout.end.y1-latch.state.y1,
      3.0*wrap_to_pi(rollout.end.psi1-latch.state.psi1),3.0*wrap_to_pi(rollout.end.psi2-latch.state.psi2),
      3.0*(rollout.steering-latch.steering),5.0*std::max(0.0,rollout.peak-request.limits.articulation+radians(2))}};
  };
  auto squared=[](const LatchVector& values) { double sum=0;for(double value:values) sum+=value*value;return sum; };
  const double turn=wrap_to_pi(latch.state.psi1-start.psi1);
  const double initial=std::clamp(std::atan(turn*request.geometry.truck_wheelbase/std::max(distance,0.3)),
                                  -request.limits.steering,request.limits.steering);
  const std::array<std::array<double,3>,3> seeds{{
    {{initial,initial,initial}},{{initial,-.5*initial,latch.steering}},{{.5*initial,initial,latch.steering}}}};
  for(const auto& seed:seeds) {
    seed_nfev=0;++counters["latch_seeds_tried"];
    try {
    LatchVector values{{std::max(.1,distance/3),std::max(.1,distance/3),std::max(.1,distance/3),
                       seed[0],seed[1],seed[2]}};
    auto current=residual(values);double damping=1e-3;
    for(int iteration=0;iteration<32;++iteration) {
      if(std::sqrt(squared(current))<0.15) {
        auto prefix=forward_latch_rollout(request,start,steering,values,true,deadline);
        if(std::hypot(prefix.end.x1-latch.state.x1,prefix.end.y1-latch.state.y1)<=.2&&
           std::max(std::abs(wrap_to_pi(prefix.end.psi1-latch.state.psi1)),
                    std::abs(wrap_to_pi(prefix.end.psi2-latch.state.psi2)))<=.03) {
          suffix={};suffix.start=start;suffix.initial_steering=steering;suffix.start_direction=direction;
          suffix.initial_distance_since_switch=since;suffix.controls=std::move(prefix.controls);
          if(std::abs(prefix.steering-latch.steering)>1e-12)
            suffix.controls.push_back({0,latch.steering,std::abs(prefix.steering-latch.steering)/
                                      request.limits.stationary_steering_rate,1,"parallel"});
          suffix.controls.insert(suffix.controls.end(),latch.tail.begin(),latch.tail.end());
          if(replay(suffix,request.geometry,request.physical_grid,request.limits,&request.goal,
                    nullptr,&request.parking_grid).valid) { ++counters["latch_suffix_replay_accepted"];return true; }
          ++counters["latch_suffix_replay_rejected"];
        }
      }
      std::array<LatchVector,6> jacobian;
      for(int col=0;col<6;++col) {
        auto shifted=values;const double epsilon=col<3?1e-4:1e-5;shifted[col]+=epsilon;
        const auto next=residual(shifted,true);
        for(int row=0;row<6;++row) jacobian[row][col]=(next[row]-current[row])/epsilon;
      }
      std::array<std::array<double,6>,6> normal{};LatchVector rhs{},step{};
      for(int i=0;i<6;++i) for(int row=0;row<6;++row) {
        rhs[i]-=jacobian[row][i]*current[row];
        for(int j=0;j<6;++j) normal[i][j]+=jacobian[row][i]*jacobian[row][j];
      }
      for(int i=0;i<6;++i) normal[i][i]+=damping*(1.0+normal[i][i]);
      if(!latch_linear(normal,rhs,step)) break;
      auto proposal=values;
      for(int i=0;i<6;++i) proposal[i]=std::clamp(values[i]+step[i],i<3?.1:-request.limits.steering,
                                                  i<3?2*request.geometry.trailer_wheelbase:request.limits.steering);
      const auto next=residual(proposal);
      if(squared(next)<squared(current)) { values=proposal;current=next;damping=std::max(1e-8,damping*.3); }
      else damping=std::min(1e8,damping*10);
    }
    } catch(const SeedCreditExhausted&) { ++counters["latch_seed_nfev_exhausted"]; }
  }
  return false;
}

void native_escape_latches(const Request& request,const std::vector<Approach>& approaches,
    const std::vector<float>& cost,std::vector<ParallelLatch>& latches,Deadline deadline,StageMetrics& metrics) {
  std::vector<State> parked;
  for(const auto& setup:approaches) {
    if(!goal_contains(setup.goal_state,0,setup.arrival_direction,request.geometry,request.goal)) continue;
    bool duplicate=false;for(const auto& state:parked)
      if(std::hypot(state.x1-setup.goal_state.x1,state.y1-setup.goal_state.y1)<1e-8&&
         std::abs(wrap_to_pi(state.psi1-setup.goal_state.psi1))<1e-8) duplicate=true;
    if(!duplicate) parked.push_back(setup.goal_state);
  }
  if(parked.empty()) {
    const auto state=nominal_goal(request);
    if(goal_contains(state,0,request.goal.arrival_direction==0?-1:request.goal.arrival_direction,
                     request.geometry,request.goal)) parked.push_back(state);
  }
  std::vector<Approach> targets=approaches;
  if(targets.empty()&&!request.roads.empty()) targets=parallel_circulation_approaches(request,deadline);
  std::stable_sort(targets.begin(),targets.end(),[](const Approach& a,const Approach& b) { return a.length<b.length; });
  std::vector<Approach> selected;
  std::vector<std::pair<int,int>> headings;
  for(const auto& target:targets) {
    if(!state_valid(target.state,request.geometry,request.physical_grid,request.limits)) continue;
    const int facing=std::cos(target.goal_state.psi1-request.goal.yaw)>=0?1:-1;
    const std::pair<int,int> key{(static_cast<int>(detail::approach_bucket(std::remainder(target.state.psi1,2*pi)/(pi/4)))%8+8)%8,facing};
    if(std::find(headings.begin(),headings.end(),key)!=headings.end()) continue;
    headings.push_back(key);selected.push_back(target);if(selected.size()==4) break;
  }
  metrics.counters["native_escape_parked_poses"]=parked.size();
  metrics.counters["native_escape_selected_targets"]=selected.size();
  for(const auto& target:selected) {
    const State start=target.goal_state;
    if(Clock::now()+std::chrono::milliseconds(200)>=deadline) return;
    const double c=std::cos(target.state.psi1),s=std::sin(target.state.psi1),L=request.geometry.trailer_wheelbase;
    double ahead=2*L;State nominal;bool found=false;
    for(;ahead>=-L;ahead-=1.0) {
      nominal={target.state.x1+ahead*c,target.state.y1+ahead*s,target.state.psi1,target.state.psi1};
      if(state_valid(nominal,request.geometry,request.physical_grid,request.limits)) { found=true;break; }
    }
    if(!found) continue;
    ++metrics.counters["native_escape_attempts"];
    const auto attempt_key="native_escape_attempt_"+std::to_string(metrics.counters["native_escape_attempts"]);
    ParallelPhaseTimer attempt_timer(metrics.counters,attempt_key+"_microseconds");
    Request escape_request=request;const auto axle=trailer_axle(nominal,request.geometry);
    auto& goal=escape_request.goal;goal.origin_x=axle.first;goal.origin_y=axle.second;goal.yaw=nominal.psi1;
    const auto& g=request.geometry;const double margin=g.collision_margin;
    goal.min_longitudinal=-g.trailer_rear_overhang-margin-ahead-L;
    goal.max_longitudinal=g.trailer_wheelbase-g.hitch_offset+g.truck_wheelbase+g.truck_front_overhang+margin+2;
    goal.min_lateral=-.5*std::max(g.truck_width,g.trailer_width)-margin-2.5;goal.max_lateral=-goal.min_lateral;
    goal.max_articulation=std::min(request.limits.articulation,radians(35));goal.yaw_tolerance=radians(35);
    goal.nominal_orientation=true;goal.require_yaw=true;goal.either_yaw=false;goal.arrival_direction=1;
    auto params=parallel_parameters(escape_request,0,1,request.limits.minimum_switch_distance);
    params.first_motion_direction=request.goal.arrival_direction==0?0:-request.goal.arrival_direction;
    params.traversal_cost=cost;params.clearance_gap_m=.75;params.clearance_gap_weight=1.5;
    params.guidance_yaw_weight_m=5;params.guidance_heuristic_weight=2.5;
    for(double distance=-L;distance<=ahead+1e-9;distance+=2.0) {
      const State guide{target.state.x1+distance*c,target.state.y1+distance*s,target.state.psi1,target.state.psi1};
      if(state_valid(guide,request.geometry,request.physical_grid,request.limits))
        params.guidance_poses.push_back({guide.x1,guide.y1,guide.psi1,0});
    }
    if(params.guidance_poses.empty()) params.guidance_poses.push_back({nominal.x1,nominal.y1,nominal.psi1,0});
    params.max_expansions=request.config.parallel_expansions;
    const auto attempt_deadline=parallel_bound(deadline,4.0);
    params.time_limit_ms=std::chrono::duration<double,std::milli>(attempt_deadline-Clock::now()).count();
    native::TruckTrailerHybridAstar planner(params,native_geometry(request.geometry),std::make_shared<v5_native_rclcpp::Clock>());
    planner.setPlanningDeadline(attempt_deadline);
    planner.setGoalPredicate([&](const native::TruckTrailerState& value,double applied) {
      return goal_contains(convert(value),applied,value.is_back?-1:1,request.geometry,goal);
    });
    {
      ParallelPhaseTimer map_timer(metrics.counters,attempt_key+"_map_microseconds");
      planner.setMap(native_grid(request.physical_grid));
    }
    if(Clock::now()>=attempt_deadline) {
      ++metrics.counters["native_escape_preparation_deadline"];
      metrics.counters[attempt_key+"_preparation_deadline"]=1;
      continue;
    }
    planner.setTimeLimitMs(std::chrono::duration<double,std::milli>(attempt_deadline-Clock::now()).count());
    bool success;
    {
      ParallelPhaseTimer search_timer(metrics.counters,attempt_key+"_search_microseconds");
      success=planner.makePlan(pose(start),start.psi2,pose(nominal),nominal.psi2);
    }
    const auto& escape_work=planner.getMetrics();
    export_collision_metrics(metrics.counters,escape_work,attempt_key+"_");
    export_collision_metrics(metrics.counters,escape_work,"native_escape_",true);
    metrics.expansions+=escape_work.processed_expansions;
    metrics.counters[attempt_key+"_expansions"]=escape_work.processed_expansions;
    metrics.counters[attempt_key+"_search_success"]=success?1:0;
    metrics.counters[attempt_key+"_search_deadline"]=escape_work.deadline_terminated?1:0;
    metrics.counters[attempt_key+"_search_expansion_limit"]=escape_work.expansion_limit_terminated?1:0;
    metrics.counters["native_escape_search_deadlines"]+=escape_work.deadline_terminated?1:0;
    metrics.counters["native_escape_search_expansion_limits"]+=escape_work.expansion_limit_terminated?1:0;
    if(!success) { ++metrics.counters["native_escape_failed"];continue; }
    ++metrics.counters["native_escape_search_successes"];
    Trajectory escape;escape.start=start;escape.start_direction=1;
    escape.initial_distance_since_switch=request.limits.minimum_switch_distance;
    for(const auto& control:planner.getControls())
      escape.controls.push_back({control.signed_distance,control.steering,control.stationary_seconds,
                                 control.signed_distance<0?-1:1,"escape"});
    for(const auto& state:planner.getStates()) escape.states.push_back(convert(state));
    const auto previous_latches=latches.size();
    if(replay(escape,request.geometry,request.physical_grid,request.limits).valid)
      add_escape_latches(request,escape,latches,deadline);
    else ++metrics.counters["native_escape_independent_replay_rejected"];
    metrics.counters["native_escape_latches_generated"]+=latches.size()-previous_latches;
  }
}

SearchResult run_parallel(const Request& original,const State& start,double steering,int direction,
    double since,const std::vector<Approach>& approaches,Deadline deadline,double allocation_seconds) {
  const auto started=Clock::now();SearchResult output;output.metrics.name="parallel";
  const auto finish=[&](const std::string& reason) {
    output.reason=reason;output.metrics.reason=reason;
    output.metrics.seconds=std::chrono::duration<double>(Clock::now()-started).count();return output;
  };
  if(Clock::now()>=deadline) return finish("parallel_deadline");
  // The coupled V4 policy uses the physical map, with empty-bay soft costs.
  // The target-radius parking mask belongs only to staged V5 parking.
  Request request=original;request.parking_grid=request.physical_grid;
  const double wall=std::max(.1,std::chrono::duration<double>(deadline-started).count());
  const double total=allocation_seconds>0?allocation_seconds:wall;
  std::vector<ParallelLatch> latches;
  std::vector<Approach> entry_exits;
  std::vector<Approach> guidance_entries;
  std::vector<float> cost;
  try {
    {
      ParallelPhaseTimer phase(output.metrics.counters,"phase_costs_microseconds");
      cost=parallel_costs(request,deadline);
    }
    output.metrics.counters["entry_seed_input_count"]=approaches.size();
    {
      ParallelPhaseTimer phase(output.metrics.counters,"phase_entry_library_microseconds");
      entry_exits=v4_entry_library(request,approaches,deadline,output.metrics.counters);
    }
    {
      ParallelPhaseTimer phase(output.metrics.counters,"phase_guidance_entries_microseconds");
      guidance_entries=v4_guidance_entries(request,entry_exits,cost,deadline,output.metrics.counters);
    }
    const auto escape_deadline=parallel_bound(deadline,12.0);
    // Difficult adjacent occupancy may have no simple goal-out template.
    // Generate real F/R escapes and retain validated reverse tails as latches.
    {
      ParallelPhaseTimer phase(output.metrics.counters,"phase_native_escapes_microseconds");
      if(!guidance_entries.empty()) native_escape_latches(request,guidance_entries,cost,latches,escape_deadline,output.metrics);
    }
  } catch(const std::runtime_error& error) { return finish(error.what()); }
  if(Clock::now()>=deadline) return finish("parallel_deadline_during_goal_out");
  output.metrics.counters["latches_generated"]=latches.size();
  output.metrics.counters["latches_generated"]=latches.size();
  auto params=parallel_parameters(request,steering,direction,since);
  params.max_expansions=request.config.parallel_expansions;
  params.traversal_cost=std::move(cost);params.clearance_gap_m=.75;params.clearance_gap_weight=1.5;
  params.direct_goal_gate_enabled=true;params.direct_goal_dijkstra_distance_m=1000;
  params.candidate_min_expansion_interval=10;params.candidate_fallback_expansion_interval=20000;
  params.candidate_max_attempts=1000000;
  params.candidate_attempt_time_limit_ms=1000*std::min(5.0,.25*total);
  params.candidate_total_time_limit_ms=1000*std::min(45.0,.4*total);
  params.ordinary_search_reserve_ms=1000*std::min(6.0,.2*total);
  if(wall<total) params.candidate_total_time_limit_ms=std::min(params.candidate_total_time_limit_ms,
      std::max(100.0,1000*wall-params.ordinary_search_reserve_ms));
  params.guidance_turn_radius_m=std::max(1.3*request.geometry.trailer_wheelbase,
      request.geometry.truck_wheelbase/std::tan(request.limits.steering));
  params.guidance_cell_m=1.0;params.guidance_heuristic_weight=2.5;params.guidance_yaw_weight_m=5;
  for(const auto& latch:latches) {
    params.guidance_poses.push_back({latch.state.x1,latch.state.y1,latch.state.psi1,latch.length});
    for(double multiple:{.5,1.0}) {
      State behind=latch.state;behind.x1-=multiple*request.geometry.trailer_wheelbase*std::cos(behind.psi1);
      behind.y1-=multiple*request.geometry.trailer_wheelbase*std::sin(behind.psi1);
      if(state_valid(behind,request.geometry,request.physical_grid,request.limits))
        params.guidance_poses.push_back({behind.x1,behind.y1,behind.psi1,latch.length+multiple*request.geometry.trailer_wheelbase});
    }
    if(params.guidance_poses.size()>=400) break;
  }
  if(params.guidance_poses.empty()) for(const auto& setup:guidance_entries) {
    params.guidance_poses.push_back({setup.state.x1,setup.state.y1,setup.state.psi1,setup.length});
    if(params.guidance_poses.size()>=400) break;
  }
  params.time_limit_ms=std::chrono::duration<double,std::milli>(deadline-Clock::now()).count();
  native::TruckTrailerHybridAstar planner(params,native_geometry(request.geometry),std::make_shared<v5_native_rclcpp::Clock>());
  planner.setPlanningDeadline(deadline);
  planner.setGoalPredicate([&](const native::TruckTrailerState& value,double applied) {
    return goal_contains(convert(value),applied,value.is_back?-1:1,request.geometry,request.goal);
  });
  std::size_t rows=0,connector_attempts=0;
  detail::ParallelOpportunityLedger ledger(std::min(30.0,.25*total));
  auto& counters=output.metrics.counters;
  counters["supported_entry_variants"]=5;
  for(const auto& gate:detail::parallel_variant_gates()) counters["variant_attempts_"+std::string(gate.id)]=0;
  for(const auto& gate:detail::parallel_variant_gates()) {
    counters["variant_attempts_"+std::string(gate.id)]=0;counters["window_hits_"+std::string(gate.id)]=0;
  }
  planner.setCandidateCallback([&](const native::CandidateAttempt& candidate,std::vector<native::AppliedControl>& controls) {
    ++counters["callback_calls"];
    if(rows>=8000) ++counters["callback_calls_after_8000_rows"];
    const double candidate_seconds=candidate.remaining_ms/1000;
    if(Clock::now()>=deadline||ledger.allowance(candidate_seconds,5.0)<=0) {
      ++counters["callback_solver_time_exhausted"];return 0;
    }
    const State state=convert(candidate.state);
    const detail::ParallelOpportunityLedger::Region region{{detail::approach_bucket(state.x1/3.0),detail::approach_bucket(state.y1/3.0),
      detail::approach_bucket(wrap_to_pi(state.psi1)/radians(15))}};
    std::vector<std::pair<double,std::size_t>> matches;
    if(!ledger.region_used("latch",region)) for(std::size_t i=0;i<latches.size();++i) {
      const auto& latch=latches[i];if(latch.attempts>=2) continue;
      const double dx=state.x1-latch.state.x1,dy=state.y1-latch.state.y1;
      const double along=std::cos(latch.state.psi1)*dx+std::sin(latch.state.psi1)*dy;
      const double lateral=-std::sin(latch.state.psi1)*dx+std::cos(latch.state.psi1)*dy;
      const double yaw=wrap_to_pi(state.psi1-latch.state.psi1);
      if(along>=-3*request.geometry.trailer_wheelbase&&along<=-.4*request.geometry.trailer_wheelbase&&
         std::abs(lateral)<=1+.3*std::abs(along)&&std::abs(yaw)<=radians(45)&&
         std::abs(wrap_to_pi(state.psi1-state.psi2))<=radians(30))
        matches.emplace_back(std::pow(lateral/3,2)+std::pow(yaw/.3,2),i);
    }
    if(!matches.empty()) {
      ++counters["latch_window_hits"];++counters["latch_attempts"];++connector_attempts;ledger.begin_latch(region);
      const auto callback_start=Clock::now();const std::size_t before=rows;
      const auto callback_deadline=parallel_bound(deadline,ledger.allowance(candidate_seconds,5.0));
      Trajectory suffix;bool success=false;
      try {
        std::stable_sort(matches.begin(),matches.end());
        for(std::size_t i=0;i<std::min<std::size_t>(matches.size(),2);++i) {
          auto& latch=latches[matches[i].second];++latch.attempts;
          if(join_latch(request,state,candidate.incoming_steering,candidate.incoming_direction,
              candidate.distance_since_switch,latch,callback_deadline,rows,counters,suffix)) { success=true;break; }
          if(Clock::now()>=callback_deadline) break;
        }
      } catch(const std::runtime_error&) { ++counters["latch_deadline_interruptions"]; }
      ledger.complete(std::chrono::duration<double>(Clock::now()-callback_start).count(),false,rows-before);
      counters["latch_rows"]+=rows-before;
      if(!success) { ++counters["latch_attempts_failed"];return 0; }
      ++counters["latch_attempts_accepted"];
      for(const auto& control:suffix.controls)
        controls.push_back({control.signed_distance,control.steering,control.stationary_seconds,control.direction});
      return 1;
    }
    const auto& gates=detail::parallel_variant_gates();
    std::array<std::vector<std::pair<double,std::size_t>>,5> gated;
    for(std::size_t index=0;index<entry_exits.size();++index) {
      const auto& setup=entry_exits[index];
      for(std::size_t family=0;family<gates.size();++family) {
        double score=0;
        if(detail::parallel_gate_match(gates[family],state,setup,request.geometry,score)) gated[family].emplace_back(score,index);
      }
    }
    struct Selection { std::size_t family{};std::vector<std::size_t> indices;std::vector<detail::ParallelEntrySeed> seeds; };
    std::optional<Selection> selected;
    bool any_window=false;
    for(std::size_t family=0;family<gates.size();++family) if(!gated[family].empty()) {
      any_window=true;++counters["window_hits_"+std::string(gates[family].id)];std::stable_sort(gated[family].begin(),gated[family].end());
    }
    const auto same_facing=[](const Approach& a,const Approach& b) {
      return std::abs(wrap_to_pi(a.goal_state.psi1-b.goal_state.psi1))<=1e-9;
    };
    const auto select_window=[&](std::size_t first,std::size_t last) {
      for(std::size_t family=first;family<last&&!selected;++family) {
        const std::string variant=gates[family].id;if(gated[family].empty()) continue;
        if(!ledger.variant_available(variant,region)) { ++counters["variant_or_region_exhausted_"+variant];continue; }
        if(ledger.allowance(candidate_seconds,5.0,gates[family].prefix)<=0) { ++counters["multi_leg_time_exhausted"];continue; }
        Selection choice;choice.family=family;
        for(const auto& option:gated[family]) {
          if(!ledger.exit_available(variant,option.second)) { ++counters["exit_attempts_exhausted_"+variant];continue; }
          const auto& exit=entry_exits[option.second];
          if(!choice.seeds.empty()&&!same_facing(exit,choice.seeds.front().exit)) continue;
          choice.indices.push_back(option.second);choice.seeds.push_back({exit,{},{}});
          if(choice.seeds.size()==3) break;
        }
        if(!choice.seeds.empty()) selected=std::move(choice);
      }
    };
    select_window(0,2);
    if(!selected&&ledger.allowance(candidate_seconds,5.0,true)>0) {
      std::vector<std::string> allowed;std::vector<std::size_t> candidate_exits;
      for(std::size_t family=2;family<gates.size();++family) {
        const std::string variant=gates[family].id;
        if(gated[family].empty()||!ledger.variant_available(variant,region)) continue;
        allowed.push_back(variant);
        for(std::size_t i=0;i<std::min<std::size_t>(6,gated[family].size());++i) {
          const auto index=gated[family][i].second;
          if(std::find(candidate_exits.begin(),candidate_exits.end(),index)==candidate_exits.end()) candidate_exits.push_back(index);
        }
      }
      struct Option { double cost{};std::size_t family{},index{};detail::RsPrefixOption prefix; };
      std::vector<Option> options;
      for(auto index:candidate_exits) {
        if(Clock::now()>=deadline) return 0;
        const auto& exit=entry_exits[index];
        for(auto prefix:detail::rs_prefix_options(state,exit.state,request.geometry,allowed)) {
          ++counters["rs_prefix_options_generated"];
          if(prefix.length>5*request.geometry.trailer_wheelbase) { ++counters["rs_prefix_options_length_rejected"];continue; }
          if(!ledger.exit_available(prefix.variant,index)) continue;
          std::size_t family=2;while(family<gates.size()&&prefix.variant!=gates[family].id) ++family;
          if(family<gates.size()) options.push_back({prefix.length+exit.length,family,index,std::move(prefix)});
        }
      }
      std::stable_sort(options.begin(),options.end(),[](const Option& a,const Option& b) { return a.cost<b.cost; });
      if(!options.empty()) {
        Selection choice;choice.family=options.front().family;
        for(const auto& option:options) {
          if(option.family!=choice.family||!same_facing(entry_exits[option.index],entry_exits[options.front().index])) continue;
          choice.indices.push_back(option.index);
          choice.seeds.push_back({entry_exits[option.index],option.prefix.lengths,option.prefix.steering});
          if(choice.seeds.size()==3) break;
        }
        selected=std::move(choice);++counters["rs_prefix_opportunities_selected"];
      }
    }
    if(!selected) select_window(2,gates.size());
    if(selected) {
      const auto family=selected->family;const bool prefix=gates[family].prefix;const std::string variant=gates[family].id;
      if(!ledger.begin_variant(variant,region,selected->indices)) return 0;
      ++connector_attempts;++counters["direct_attempts_"+variant];
      if(rows>=8000) ++counters["solver_attempts_after_8000_rows"];
      const auto callback_start=Clock::now();
      const auto callback_deadline=parallel_bound(deadline,ledger.allowance(candidate_seconds,5.0,prefix));
      const auto direct=detail::parallel_variant_connect(request,state,candidate.incoming_steering,
          candidate.incoming_direction,candidate.distance_since_switch,callback_deadline,selected->seeds,variant,30);
      rows+=direct.metrics.evaluations;counters["direct_rows"]+=direct.metrics.evaluations;
      for(const auto& counter:direct.metrics.counters) {
        if(counter.first.find("maximum")!=std::string::npos)
          counters["direct_"+counter.first]=std::max(counters["direct_"+counter.first],counter.second);
        else counters["direct_"+counter.first]+=counter.second;
      }
      ledger.complete(std::chrono::duration<double>(Clock::now()-callback_start).count(),prefix,direct.metrics.evaluations);
      if(!direct.success) { ++counters["direct_attempts_failed_"+variant];return 0; }
      ++counters["direct_attempts_accepted_"+variant];
      for(const auto& control:direct.trajectory.controls)
        controls.push_back({control.signed_distance,control.steering,control.stationary_seconds,control.direction});
      return 1;
    }
    if(!any_window) ++counters["callback_no_variant_window"];
    return 0;
  });
  {
    ParallelPhaseTimer phase(counters,"phase_main_map_microseconds");
    planner.setMap(native_grid(request.physical_grid));
  }
  if(Clock::now()>=deadline) return finish("parallel_deadline_during_preparation");
  planner.setTimeLimitMs(std::chrono::duration<double,std::milli>(deadline-Clock::now()).count());
  const State target=nominal_goal(request);
  bool solved;
  {
    ParallelPhaseTimer phase(counters,"phase_main_search_microseconds");
    solved=planner.makePlan(pose(start),start.psi2,pose(target),target.psi2);
  }
  const auto& work=planner.getMetrics();output.metrics.expansions+=work.processed_expansions;
  export_collision_metrics(counters,work,"main_");
  output.metrics.evaluations=rows;output.metrics.generated=work.generated_actions+connector_attempts;
  output.metrics.rejected=work.generated_actions-std::min(work.generated_actions,work.valid_successors)+work.candidate_suffix_invalid;
  counters["global_parameter_row_credit_enabled"]=0;
  counters["solver_parameter_rows"]=rows;
  counters["solver_spent_microseconds"]=static_cast<std::uint64_t>(1e6*ledger.spent_seconds());
  counters["multi_leg_spent_microseconds"]=static_cast<std::uint64_t>(1e6*ledger.multi_spent_seconds());
  for(const auto& item:ledger.variant_attempts()) counters["variant_attempts_"+item.first]=item.second;
  counters["search_queue_pops"]=work.queue_pops;counters["search_stale_pops"]=work.stale_pops;
  counters["search_hard_rejected_actions"]=work.hard_rejected_actions;
  counters["search_budget_interrupted_actions"]=work.budget_interrupted_actions;
  counters["search_dominance_pruned_successors"]=work.dominated_successors;
  counters["search_admitted_nodes"]=work.admitted_nodes;counters["search_peak_open_entries"]=work.peak_open_size;
  counters["search_open_entries_at_termination"]=work.final_open_entries;
  counters["search_deadline_terminated"]=work.deadline_terminated?1:0;
  counters["search_expansion_limit_terminated"]=work.expansion_limit_terminated?1:0;
  counters["search_live_at_deadline"]=work.deadline_terminated&&work.final_open_entries>0?1:0;
  counters["native_gate_queries"]=work.gate_queries;counters["native_gate_reachable"]=work.gate_reachable;
  counters["native_gate_unreachable"]=work.gate_unreachable;counters["native_gate_goal_blocked"]=work.gate_goal_blocked;
  counters["native_callbacks_generated"]=work.candidate_callbacks;
  counters["native_callback_suffixes_rejected"]=work.candidate_callback_rejected;
  counters["native_callback_prefix_replay_invalid"]=work.candidate_suffix_invalid;
  counters["native_callback_suffixes_accepted"]=work.candidate_suffix_accepted;
  counters["native_replay_physical_rejections"]=work.replay_physical_rejections;
  counters["native_replay_terminal_rejections"]=work.replay_terminal_rejections;
  if(!solved) return finish("parallel:"+planner.getLastError());
  auto& trajectory=output.trajectory;trajectory.start=start;trajectory.initial_steering=steering;
  trajectory.start_direction=direction;trajectory.initial_distance_since_switch=since;
  int gear=direction;
  for(const auto& control:planner.getControls()) {
    if(control.direction!=0) gear=control.direction;
    else if(control.signed_distance!=0) gear=control.signed_distance<0?-1:1;
    trajectory.controls.push_back({control.signed_distance,control.steering,control.stationary_seconds,gear,"parallel"});
  }
  for(const auto& state:planner.getStates()) trajectory.states.push_back(convert(state));
  const auto audit=replay(trajectory,request.geometry,request.physical_grid,request.limits,&request.goal);
  if(!audit.valid) return finish("parallel:independent_replay:"+audit.reason);
  output.success=true;return finish("success");
}
