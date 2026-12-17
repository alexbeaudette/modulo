#include "cpp_v5_planner/adapter.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace cpp_v5_planner;
namespace {
void check(bool condition,const std::string& message) {if(!condition)throw std::runtime_error(message);}
void close(double a,double b,const std::string& message,double tolerance=1e-10){check(std::abs(a-b)<=tolerance,message);}
template<class F>void rejects(F f,const std::string& name){bool threw=false;try{f();}catch(const std::exception&){threw=true;}check(threw,"expected rejection: "+name);}
YardMap floor() {YardMap map;map.drivable={{{-15,-15},{30,-15},{30,30},{-15,30}}};return map;}
void geometry_and_contract() {
  RobotGeometry robot;const auto g=robot.planner_geometry();close(g.hitch_offset,-.28,"rear hitch");
  RobotPlanner planner(floor());close(planner.scale(),2.82/8.,"scale");
  const StartState start{10.,10.,.4,.2,.1,true};const GoalPose goal{12.,12.,-.5};
  const auto real=planner.start_state(start);close(real.psi2,.2,"measured trailer heading");
  const auto target=planner.goal_state(goal);const auto axle=v5::trailer_axle(target,g);
  close(axle.first,goal.x,"goal rear axle x");close(axle.second,goal.y,"goal rear axle y");
  const auto r=planner.request(start,goal);
  close(r.config.total_seconds,180.,"mission budget");
  close(r.config.fallback_seconds,150.,"parking search budget");
  check(r.config.fallback_expansions==500000,"parking expansion limit");
  Settings custom;
  custom.fallback_time_budget_s=7.5;
  custom.fallback_expansions=12345;
  const auto tuned=RobotPlanner(floor(),{},custom).request(start,goal);
  close(tuned.config.fallback_seconds,7.5,"configured fallback time");
  check(tuned.config.fallback_expansions==12345,"configured expansion limit");
  custom.fallback_expansions=0;
  rejects([&]{custom.validate();},"zero search work");
  custom.fallback_expansions=1;
  custom.fallback_time_budget_s=-1.;
  rejects([&]{custom.validate();},"negative search time");
  check(!r.config.enable_lane&&r.config.start_recovery=="off","lane and recovery disabled");
  check(r.config.agilex_direct_policy,"AgileX native policy");close(r.config.direct_longer_seconds,60.,"later tier");
  check(r.config.direct_clearance_samples==12&&r.config.direct_seed_steering_deg==std::vector<double>({21.,15.}),"sample and seed settings");
  close(r.config.direct_residual_step,.35/planner.scale(),"coarse residual in scaled units");
  close(r.limits.steering,v5::radians(21),"21 degree cap");check(r.start_direction==-1,"measured gear");
  close(r.limits.articulation,v5::radians(68.75),"normal planning margin");
  for(int sign:{-1,1}) {
    const StartState bent{10,10,-sign*3.,sign*v5::radians(74.5),0,false};
    const auto recovery=planner.request(bent,goal);
    close(recovery.limits.articulation,v5::radians(74.5),"replan from measured angle across yaw wrap");
    check(v5::state_valid(recovery.start,recovery.geometry,recovery.physical_grid,recovery.limits),
          "high articulation start allowed");
    const auto over=planner.request({10,10,0,sign*v5::radians(81),0,false},goal);
    check(!v5::state_valid(over.start,over.geometry,over.physical_grid,over.limits),"physical limit retained");
  }
  check(r.goal.arrival_direction==0&&r.goal.nominal_orientation&&!r.goal.either_yaw,"any gear preserves facing");
  check(v5::goal_contains({target.x1/planner.scale(),target.y1/planner.scale(),target.psi1,target.psi2},0,1,r.geometry,r.goal),"forward goal contained");
  check(v5::goal_contains({target.x1/planner.scale(),target.y1/planner.scale(),target.psi1,target.psi2},0,-1,r.geometry,r.goal),"reverse goal contained");
  Settings disabled;disabled.maximum_lateral_acceleration_mps2=0.;RobotPlanner no_lateral(floor(),{},disabled);
  check(no_lateral.request(start,goal).timing.lateral_acceleration==0.,"disable lateral cap");
  rejects([]{Settings s;s.direct_rollout_step_m=0;s.validate();},"invalid rollout");
  rejects([]{Settings s;s.direct_section_steering="typo";s.validate();},"invalid steering policy");
  rejects([]{RobotGeometry g;g.hitch_behind_rear_axle=0;g.planner_geometry();},"zero robot hitch");
  // Independent rigid-body integration: the hitch lies behind the truck rear
  // axle, so its yaw contribution has the opposite sign to a front hitch.
  const double steering=v5::radians(20),curvature=std::tan(steering)/g.truck_wheelbase;
  v5::State actual{0,0,0,v5::radians(-10)},truth=actual;
  auto derivative=[&](const v5::State& q){const double gamma=q.psi1-q.psi2;return v5::State{std::cos(q.psi1),std::sin(q.psi1),curvature,
      (std::sin(gamma)-robot.hitch_behind_rear_axle*curvature*std::cos(gamma))/g.trailer_wheelbase};};
  auto advance=[](v5::State q,const v5::State& k,double ds){q.x1+=ds*k.x1;q.y1+=ds*k.y1;q.psi1+=ds*k.psi1;q.psi2+=ds*k.psi2;return q;};
  for(int i=0;i<150;++i)actual=v5::propagate(actual,steering,.01,g);
  for(int i=0;i<1500;++i) {
    const auto a=derivative(truth),b=derivative(advance(truth,a,.0005));
    const auto c=derivative(advance(truth,b,.0005)),d=derivative(advance(truth,c,.001));
    truth.x1+=.001*(a.x1+2*b.x1+2*c.x1+d.x1)/6.;truth.y1+=.001*(a.y1+2*b.y1+2*c.y1+d.y1)/6.;
    truth.psi1+=.001*(a.psi1+2*b.psi1+2*c.psi1+d.psi1)/6.;truth.psi2+=.001*(a.psi2+2*b.psi2+2*c.psi2+d.psi2)/6.;
  }
  close(actual.x1,truth.x1,"rigid body truck x",1e-6);close(actual.y1,truth.y1,"rigid body truck y",1e-6);
  close(actual.psi2,truth.psi2,"rear-hitch rigid body trailer yaw",1e-6);
}
void maps() {
  const std::string xml=R"(<?xml version='1.0'?><osm><!-- floor -->
    <node id='1'><tag k='local_x' v='0'/><tag k='local_y' v='0'/></node>
    <node id='2'><tag k='local_x' v='10'/><tag k='local_y' v='0'/></node>
    <node id='3'><tag k='local_x' v='10'/><tag k='local_y' v='10'/></node>
    <node id='4'><tag k='local_x' v='0'/><tag k='local_y' v='10'/></node>
    <node id='5'><tag k='local_x' v='4'/><tag k='local_y' v='10'/></node>
    <node id='6'><tag k='local_x' v='4'/><tag k='local_y' v='14'/></node>
    <way id='100'><nd ref='1'/><nd ref='2'/><nd ref='3'/><nd ref='4'/><nd ref='1'/><tag k='type' v='parking_lot'/></way>
    <way id='101'><nd ref='5'/><nd ref='6'/><tag k='type' v='parking_space'/><tag k='width' v='2'/><tag k='parking_type' v='parallel'/><tag k='arrival_direction' v='forward'/></way>
    </osm>)";
  const auto map=parse_lanelet2_osm(xml);check(map.drivable.size()==1&&map.parking_spaces.size()==1,"OSM primitives");
  const auto& bay=map.parking_spaces[0];check(bay.arrival_direction==1&&bay.parking_type=="parallel","bay semantics");
  Settings preference;
  preference.prefer_reverse_entry=true;
  const auto tagged=RobotPlanner(map,{},preference).request({4,5,0,0,0,false},{4,11,v5::pi/2});
  check(tagged.goal.arrival_direction==1,"reverse entry respects forward-only bay");
  close(bay.polygon[0].first,3.,"centreline width left");
  auto two_way=xml;
  const auto begin=two_way.find("<tag k='parking_type'");
  two_way.replace(begin,two_way.find("</way>",begin)-begin,
                  "<tag k='parking_type' v='test'/><tag k='entry_yaw_rad' v='1.57079632679'/>");
  RobotPlanner bays(parse_lanelet2_osm(two_way));
  for(int direction:{-1,1}) {
    const auto request=bays.request({4,5,0,0,0,false},{4,12.-direction, direction*v5::pi/2});
    check(request.target_space=="101" && request.goal.arrival_direction==direction,"bay entry gear");
    check(request.goal.nominal_orientation && !request.goal.either_yaw,"fixed parked orientation");
  }
  const auto other=bays.request({4,5,0,0,0,false},{2,2,0});
  check(other.goal.arrival_direction==0,"unmarked goal unchanged");
  check(other.parking_grid.cells==other.physical_grid.cells,"empty test box permits manoeuvring");
  Settings occupied;occupied.occupied_space_ids={"101"};
  RobotPlanner blocked_bays(parse_lanelet2_osm(two_way),{},occupied);
  const auto blocked_request=blocked_bays.request({4,5,0,0,0,false},{2,2,0});
  check(blocked_request.parking_grid.occupied(4./blocked_bays.scale(),12./blocked_bays.scale(),50),
        "occupied test box still blocks manoeuvring");
  const auto grid=rasterize(map,.05);
  check(!grid.occupied(5.,5.,50)&&!grid.occupied(4.,12.,50)&&grid.occupied(1.,12.,50),"floor and empty bay");
  const auto blocked=rasterize(map,.05,1.,{"101"});check(blocked.occupied(4.,12.,50),"explicit occupied bay");
  rejects([&]{rasterize(map,.05,1.,{"unknown"});},"unknown bay");
  rejects([]{parse_lanelet2_osm("<osm><node id='1' lat='0' lon='0'/></osm>");},"missing local coordinates");
  rejects([]{parse_lanelet2_osm("<osm><way id='1'><nd ref='99'/></way></osm>");},"missing node");
  rejects([]{parse_lanelet2_osm("<osm><node></osm>");},"mismatched XML");
  rejects([]{parse_lanelet2_osm("<!DOCTYPE osm SYSTEM 'file:///etc/passwd'><osm/>");},"external XML entity");
  YardMap fractional;fractional.drivable={{{-.93,-.92},{-.78,-.92},{-.78,.23},{-.93,.23}}};
  const auto fractional_grid=rasterize(fractional,.05,1.);
  check(fractional_grid.width==44&&fractional_grid.height==63,"fractional bounds preserve Python ceil operation order");
}
void references_and_guards() {
  const auto g=RobotGeometry().planner_geometry();
  std::vector<v5::State> states{{10,10,0,0},{10,10,0,0},{11,10,0,0},{12,10,0,0},{11,10,0,0},{10,10,0,0}};
  const auto segments=build_segments(states,{1,1,1,1,-1,-1},{0,0,.2,0,-.2,0},g,.1,.3);
  check(segments.size()==2&&segments[0].size()==3&&segments[1].size()==3,"split and stationary merge");
  close(segments[0].front().velocity_mps,.1,"forward speed floor");close(segments[1].front().velocity_mps,-.1,"reverse speed floor");
  close(segments[0].back().velocity_mps,0.,"cusp stop");close(segments[1].back().velocity_mps,0.,"final stop");
  const auto& end=segments[0].back();const auto progress=segment_progress(segments[0],end.trailer_x+.2,end.trailer_y+.6);
  check(progress.at_end(.3),"past end tangential arrival");
  check(stopped_action(progress,false,.3,false,false)=="segment_missed","lateral endpoint miss");
  check(stopped_action(segment_progress(segments[0],end.trailer_x,end.trailer_y),true,.3,false,true)=="goal_reached","stopped final acceptance");
  close(path_deviation(segments[0],end.trailer_x,end.trailer_y+.4),.4,"trailer path deviation");
  const auto stop=stop_reference(segments[0],end.trailer_x,end.trailer_y);close(stop.back().velocity_mps,0.,"stop reference");
  const auto prediction=predicted_states({10,10,0,0},0.,.1,g);check(prediction.size()==3,"prediction resolution");
  const std::vector<Point> points{{10,10},{10.1,10},{10.2,10}};
  const auto hits=collisions_ahead(prediction,g,nullptr,&points);check(hits.count("lidar")&&hits.at("lidar").body=="truck","lidar body hit");
  auto map=rasterize(floor(),.05);const auto map_hits=collisions_ahead({{-14.95,0,0,0}},g,&map);
  check(map_hits.count("map"),"map bounds hit");
  check(collisions_ahead({{10,10,0,v5::radians(100)}},g,&map).empty(),"collision supervisor does not impose a separate articulation cap");
  const auto error=goal_error({0,0,v5::radians(179)},0,0,v5::radians(-179));close(error.second,v5::radians(2),"wrapped trailer goal heading");
}
void bounded_native() {
  Settings settings;settings.total_seconds=3.;settings.direct_time_budget_s=2.;settings.direct_three_gear_s=0.;settings.direct_evaluations=800;
  RobotPlanner planner(floor(),{},settings);
  for(int gear:{1,-1}) {
    const StartState start{10,10,0,0,.02,gear<0};
    const auto axle=v5::trailer_axle(planner.start_state(start),planner.real_geometry());
    const GoalPose goal{axle.first+gear*1.,axle.second,0.};
    const auto result=planner.plan(start,goal);
    check(result.success,"native straight goal: "+result.failure_reason);
    check(!result.segments.empty()&&result.native_result.replay.valid,"native accepted replay and segments");
    check(result.segments.front().front().velocity_mps*gear>0,"native gear signed reference");
  }
  const auto recovery=planner.plan({10,10,0,v5::radians(74.5),0,false},{18,10,0});
  check(recovery.success&&recovery.native_result.replay.valid,"high-angle recovery: "+recovery.failure_reason);
  check(recovery.native_result.replay.peak_articulation<=v5::radians(74.5)+1e-10,"no deeper bend");
  const auto cancel=planner.plan({10,10,0,0,0,false},{15,10,0},[]{return true;});
  check(!cancel.success&&cancel.failure_reason=="planning_cancelled","cancel before search");
  const auto current=v5::trailer_axle({10,10,0,0},planner.real_geometry());
  const auto parked=planner.plan({10,10,0,0,0,false},{current.first,current.second,0});
  check(parked.success&&parked.already_at_goal&&parked.segments.empty(),"inside goal preflight");
}
void reverse_entry() {
  Settings settings;
  check(!settings.prefer_reverse_entry,"reverse entry is opt-in");
  settings.prefer_reverse_entry=true;
  settings.total_seconds=8;
  settings.direct_three_gear_s=0;
  RobotPlanner planner(floor(),{},settings);
  const StartState start{0,0,0,0,0,false};
  for(double lateral:{-1.4,1.4}) {
    const GoalPose goal{4,lateral,0};
    const auto result=planner.plan(start,goal);
    check(result.success && result.native_result.replay.valid && result.segments.size()==4,
          "expected replayed reverse entry: "+result.summary());
    const auto& forward=result.segments[0];
    const auto& reverse=result.segments[1];
    check(forward.front().velocity_mps>0 && forward.back().trailer_x>goal.x+1.4 &&
          std::abs(forward.back().trailer_y-lateral)>.6,"trailer passes goal outside bay");
    check(reverse.front().velocity_mps<0 && reverse.back().trailer_x<=goal.x &&
          std::abs(reverse.back().trailer_y-lateral)<.31,"trailer backs into bay");
    check(result.arrival_direction==-1,"finish in reverse");
  }
  const auto straight=planner.plan(start,{4,0,0});
  check(straight.success && straight.segments.size()==1 && straight.arrival_direction==1,
        "aligned goal retains ordinary search");
}
void local_collision_exceptions() {
  const auto g=RobotGeometry().planner_geometry();
  RobotPlanner original(floor());
  const std::vector<v5::State> states{{10,10,0,0}};
  const std::vector<Point> points{{10.5,10},{10.55,10},{10.6,10},{7.,10},{7.1,10},{7.2,10},{15,15}};
  auto captured=capture_collision(states,g,original.raster(),points,"lidar",100.,{10,10});
  check(captured.source=="lidar"&&captured.lidar_points.size()==3,"capture first body only");
  auto filtered=points;captured.filter(filtered);
  check(filtered.size()==4,"other body and distant detections remain");
  const auto other=collisions_ahead(states,g,nullptr,&filtered);
  check(other.count("lidar")&&other.at("lidar").body=="trailer","another detection still stops");
  filtered={{10.51,10.01},{10.8,10},{10.85,10},{10.9,10}};captured.filter(filtered);
  check(filtered.size()==3,"bounded scan noise match, no growing mask");
  check(collisions_ahead(states,g,nullptr,&filtered).count("lidar"),"new nearby obstacle stops");
  check(captured.advance(129.,{10.5,10}),"exception within time and distance");
  check(!captured.advance(129.1,{10,10}),"travel accumulates even returning to start");
  captured=capture_collision(states,g,original.raster(),points,"lidar",100.,{10,10});
  check(!captured.advance(130.,{10,10}),"30 second expiry at rest");
  check(capture_collision(states,g,original.raster(),{},"lidar",100.,{10,10}).empty(),"no blind override");
  auto yard=floor();
  yard.obstacles={{{10.15,9.9},{10.35,9.9},{10.35,10.1},{10.15,10.1}},
                  {{14,9.9},{14.2,9.9},{14.2,10.1},{14,10.1}}};
  RobotPlanner blocked(yard);
  auto map_capture=capture_collision(states,g,blocked.raster(),{},"map",100.,{10,10});
  check(!map_capture.map_cells.empty()&&map_capture.lidar_points.empty(),"capture occupied local map cells");
  RobotPlanner temporary=blocked;temporary.ignore_map_cells(map_capture.map_cells);
  check(collisions_ahead(states,g,&temporary.raster()).empty(),"local map collision cleared");
  check(collisions_ahead(states,g,&blocked.raster()).count("map"),"original map preserved");
  check(temporary.raster().occupied(14.1,10,50),"other mapped obstacle preserved");
  const auto request=temporary.request({10,10,0,0,0,false},{8,10,0});
  check(!request.physical_grid.occupied(10.2/temporary.scale(),10/temporary.scale(),50),
        "planning grid uses same exception as runtime replay");
  temporary.block_map_boxes({{10.15,9.9,10.35,10.1},{1e6,1e6,1e6+1,1e6+1}});
  check(collisions_ahead(states,g,&temporary.raster()).count("map"),
        "person occupancy inside ignored map patch remains blocked");
  const auto protected_request=temporary.request({10,10,0,0,0,false},{8,10,0});
  check(protected_request.physical_grid.occupied(10.2/temporary.scale(),10/temporary.scale(),50),
        "person occupancy survives into planning and replay grids");
  check(capture_collision({{-100,-100,0,0}},g,blocked.raster(),{},"map",100.,{-100,-100}).empty(),
        "out of map cannot be overridden");
}
}
int main(){try{geometry_and_contract();maps();references_and_guards();bounded_native();reverse_entry();local_collision_exceptions();std::cout<<"AgileX C++ adapter checks passed\n";return 0;}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
