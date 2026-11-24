#include "v5/planner.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
void fresh_probe_output(const std::string& input,const std::string& output) {
  if(std::filesystem::exists(output) || std::filesystem::absolute(input).lexically_normal()==
      std::filesystem::absolute(output).lexically_normal()) throw std::runtime_error("probe output must be a new file");
}
v5::Request demo(const std::string& kind) {
  v5::Request r; r.case_id="open_"+kind;
  r.physical_grid.width=r.physical_grid.height=400;
  r.physical_grid.resolution=0.25;
  r.physical_grid.origin_x=r.physical_grid.origin_y=-40;
  r.physical_grid.cells.assign(160000,0);
  r.transit_grid=r.parking_grid=r.physical_grid;
  const auto& g=r.geometry;
  const double aligned=g.trailer_wheelbase-g.hitch_offset;
  r.goal.origin_x=r.goal.origin_y=r.goal.yaw=0;
  r.goal.min_longitudinal=-g.trailer_rear_overhang-g.collision_margin-0.5;
  r.goal.max_longitudinal=aligned+g.truck_wheelbase+g.truck_front_overhang+g.collision_margin+0.5;
  r.goal.min_lateral=-0.5*std::max(g.truck_width,g.trailer_width)-g.collision_margin-0.5;
  r.goal.max_lateral=-r.goal.min_lateral;
  r.config.total_seconds=10; r.config.direct_seconds=4; r.config.fallback_seconds=4;
  r.config.enable_lane=kind=="lane";
  r.config.lane_seconds=4;
  if(kind=="reverse") r.start={aligned+10,0,0,0};
  else if(kind=="turn") r.start={15,-12,v5::pi/2,v5::pi/2};
  else if(kind=="lane") r.start={aligned-25,0,0,0};
  else throw std::invalid_argument("demo must be reverse, turn or lane");
  return r;
}

void propagate_batch(const std::string& input,const std::string& output) {
  fresh_probe_output(input,output);
  std::ifstream in(input); std::ofstream out(output);
  if(!in||!out) throw std::runtime_error("cannot open propagation probe files");
  out<<std::setprecision(17);
  std::string line;
  while(std::getline(in,line)) {
    if(line.empty()) continue;
    std::istringstream row(line); v5::State s; v5::Geometry g; double delta,ds;
    if(!(row>>s.x1>>s.y1>>s.psi1>>s.psi2>>delta>>ds>>g.truck_wheelbase>>g.hitch_offset>>g.trailer_wheelbase))
      throw std::runtime_error("invalid propagation probe row");
    std::string extra; if(row>>extra) throw std::runtime_error("extra propagation probe column");
    for(double value:{s.x1,s.y1,s.psi1,s.psi2,delta,ds,g.truck_wheelbase,g.hitch_offset,g.trailer_wheelbase})
      if(!std::isfinite(value)) throw std::runtime_error("nonfinite propagation probe");
    if(g.truck_wheelbase<=0||g.trailer_wheelbase<=0||g.hitch_offset<=0||std::abs(delta)>=v5::pi/2)
      throw std::runtime_error("invalid propagation geometry or steering");
    const auto next=v5::propagate(s,delta,ds,g);
    out<<next.x1<<' '<<next.y1<<' '<<next.psi1<<' '<<next.psi2<<'\n';
  }
  if(!out) throw std::runtime_error("cannot write propagation probe");
}

void state_probe(const std::string& request,const std::string& input,const std::string& output) {
  const auto r=v5::read_request(request);
  fresh_probe_output(input,output);
  std::ifstream in(input); std::ofstream out(output);
  if(!in||!out) throw std::runtime_error("cannot open state probe files");
  std::string line;
  while(std::getline(in,line)) {
    if(line.empty()) continue;
    std::istringstream row(line); v5::State s; double steering; int direction;
    if(!(row>>s.x1>>s.y1>>s.psi1>>s.psi2>>steering>>direction)) throw std::runtime_error("incomplete state probe row");
    std::string extra; if(row>>extra) throw std::runtime_error("extra state probe column");
    out<<v5::state_valid(s,r.geometry,r.physical_grid,r.limits)<<' '
       <<v5::goal_contains(s,steering,direction,r.geometry,r.goal)<<'\n';
  }
  if(!in.eof()||!out) throw std::runtime_error("malformed state probe or output failure");
}

v5::Trajectory read_csv(const std::string& path,const v5::Request& r,v5::TimedReference& ref) {
  std::ifstream in(path); std::string line;
  if(!in||!std::getline(in,line)||line!="x1,y1,psi1,psi2,time_s,station_m,velocity_mps,steering_rad,direction,signed_distance_m,stationary_seconds,stage")
    throw std::runtime_error("unexpected trajectory CSV header");
  v5::Trajectory t; t.start=r.start; t.initial_steering=r.initial_steering;
  t.start_direction=r.start_direction; t.initial_distance_since_switch=r.initial_distance_since_switch;
  std::size_t index=0;
  bool parking_started=false, lane_started=false, recovery_finished=false;
  std::string recovery_label,parking_label,parking_gears;
  while(std::getline(in,line)) {
    std::vector<std::string> fields; std::istringstream row(line); std::string value;
    while(std::getline(row,value,',')) fields.push_back(value);
    if(fields.size()!=12) throw std::runtime_error("invalid trajectory CSV row");
    for(std::size_t column=0;column<11;++column) {
      std::size_t used=0; const double value=std::stod(fields[column],&used);
      if(used!=fields[column].size()||!std::isfinite(value)) throw std::runtime_error("invalid numeric trajectory value");
    }
    v5::State s{std::stod(fields[0]),std::stod(fields[1]),std::stod(fields[2]),std::stod(fields[3])};
    t.states.push_back(s);
    ref.time.push_back(std::stod(fields[4])); ref.station.push_back(std::stod(fields[5]));
    ref.velocity.push_back(std::stod(fields[6])); ref.steering.push_back(std::stod(fields[7]));
    const double gear=std::stod(fields[8]);
    if(gear!=1&&gear!=-1) throw std::runtime_error("invalid CSV direction");
    ref.direction.push_back(static_cast<int>(gear));
    if(index++) {
      const auto& label=fields[11];
      const bool lane=label=="lane";
      const bool recovery=label=="recovery"||label=="recovery_aisles"||label=="recovery_empty_spaces";
      if(!lane && !recovery && label!="parallel" && label!="fallback" && label!="direct_R" && label!="direct_FR" && label!="direct_F" && label!="direct_RF")
        throw std::runtime_error("unsupported trajectory stage label");
      if(lane && (parking_started||gear!=1||std::stod(fields[9])<=0||std::stod(fields[10])!=0))
        throw std::runtime_error("lane must be a forward moving prefix without stationary steering");
      if(lane&&!r.config.enable_lane) throw std::runtime_error("CSV declares a disabled lane stage");
      if(recovery) {
        if(r.config.start_recovery=="off" || lane_started || parking_started || recovery_finished ||
            (!recovery_label.empty()&&recovery_label!=label)) throw std::runtime_error("invalid recovery stage policy/order");
        if(label=="recovery_empty_spaces"&&r.config.start_recovery!="aisles_then_empty_spaces")
          throw std::runtime_error("empty-space recovery is disabled");
        recovery_label=label;
      } else recovery_finished=true;
      if(lane) lane_started=true;
      if(!lane&&!recovery) {
        parking_started=true;
        if(parking_label.empty())parking_label=label;
        else if(parking_label!=label)throw std::runtime_error("CSV mixes different parking-stage labels");
        if(label=="fallback"&&!r.config.enable_fallback)throw std::runtime_error("CSV declares a disabled fallback stage");
        if(label.rfind("direct_",0)==0&&!r.config.enable_direct)throw std::runtime_error("CSV declares a disabled direct stage");
        if(label=="parallel"&&(r.config.bay_kind!="parallel"||!r.config.enable_lane||
            !r.config.enable_direct||!r.config.enable_fallback))
          throw std::runtime_error("CSV declares a disabled coupled parallel policy");
        const char character=gear>0?'F':'R';
        if(parking_gears.empty()||parking_gears.back()!=character)parking_gears.push_back(character);
      }
      t.controls.push_back({std::stod(fields[9]),std::stod(fields[7]),std::stod(fields[10]),static_cast<int>(gear),label});
    } else if(fields[11]!="start" || std::stod(fields[9])!=0 || std::stod(fields[10])!=0)
      throw std::runtime_error("malformed initial trajectory row");
  }
  if(t.states.empty()) throw std::runtime_error("empty trajectory CSV");
  if(!recovery_label.empty()&&!recovery_finished)
    throw std::runtime_error("recovery-only trajectory is not a complete planning mission");
  if(parking_label.rfind("direct_",0)==0&&parking_label!="direct_"+parking_gears)
    throw std::runtime_error("direct family label disagrees with actual gear sequence");
  if(ref.time.front()!=0||ref.station.front()!=0||ref.direction.front()!=r.start_direction||
      ref.steering.front()!=r.initial_steering) throw std::runtime_error("CSV initial reference differs from request");
  return t;
}
}  // namespace

int main(int argc,char** argv) {
  try {
    if(argc==4&&std::string(argv[1])=="--propagate-batch") { propagate_batch(argv[2],argv[3]); return 0; }
    if(argc==5&&std::string(argv[1])=="--state-probe") { state_probe(argv[2],argv[3],argv[4]); return 0; }
    if(argc==5&&std::string(argv[1])=="--audit") {
      const auto r=v5::read_request(argv[2]); v5::PlanResult p;
      auto t=read_csv(argv[3],r,p.reference);
      p.replay=v5::replay(t,r.geometry,r.physical_grid,r.limits,&r.goal,&r.transit_grid,&r.parking_grid);
      p.trajectory=std::move(t); p.success=p.replay.valid; p.reason=p.replay.reason;
      if(p.success) {
        const auto expected=v5::time_parameterize(p.trajectory,r.geometry,r.timing);
        for(std::size_t i=0;i<expected.time.size();++i) {
          if(std::abs(expected.time[i]-p.reference.time[i])>1e-6 ||
              std::abs(expected.station[i]-p.reference.station[i])>1e-6 ||
              std::abs(expected.velocity[i]-p.reference.velocity[i])>1e-6 ||
              std::abs(expected.steering[i]-p.reference.steering[i])>1e-9 ||
              expected.direction[i]!=p.reference.direction[i]) {
            p.success=false; p.reason="supplied_timing_differs_from_reference"; break;
          }
        }
        // Preserve and check the supplied values, deriving only interval data
        // absent from the CSV. Never repair a failing reference during audit.
        p.reference.stop_samples=expected.stop_samples;
        for(std::size_t i=0;i+1<p.reference.time.size();++i) {
          const double dt=p.reference.time[i+1]-p.reference.time[i];
          p.reference.interval_duration.push_back(dt);
          p.reference.acceleration.push_back(dt>0?(p.reference.velocity[i+1]-p.reference.velocity[i])/dt:0);
          p.reference.steering_rate.push_back(dt>0?(p.reference.steering[i+1]-p.reference.steering[i])/dt:0);
        }
        const auto violations=v5::timing_violations(p.reference,r.timing);
        if(!violations.empty()) {p.success=false; p.reason=violations.front();}
      }
      v5::write_result(argv[4],r,p); return p.success?0:1;
    }
    std::string source,kind,output="v5_plan",parallel_schedule="source";
    for(int i=1;i<argc;++i) {
      const std::string arg=argv[i];
      if((arg=="--request"||arg=="--demo"||arg=="--output"||arg=="--parallel-schedule")&&i+1<argc) {
        if(arg=="--request") source=argv[++i];
        else if(arg=="--demo") kind=argv[++i];
        else if(arg=="--parallel-schedule") parallel_schedule=argv[++i];
        else output=argv[++i];
      } else if(arg=="--help") {
        std::cout<<"v5_plan --request mission.v5 --output result_prefix\n"
                 <<"         [--parallel-schedule source|staged-first]\n"
                 <<"v5_plan --demo reverse|turn|lane --output result_prefix\n"
                 <<"v5_plan --audit mission.v5 trajectory.csv result_prefix\n"
                 <<"v5_plan --propagate-batch input.txt output.txt\n"
                 <<"v5_plan --state-probe mission.v5 states.txt output.txt\n";
        return 0;
      } else throw std::invalid_argument("unknown or incomplete argument: "+arg);
    }
    if(source.empty()==kind.empty()) throw std::invalid_argument("select exactly one --request or --demo");
    if(parallel_schedule!="source"&&parallel_schedule!="staged-first")
      throw std::invalid_argument("unsupported parallel schedule: "+parallel_schedule);
    auto r=source.empty()?demo(kind):v5::read_request(source);
    r.config.parallel_schedule=parallel_schedule;
    const auto p=v5::plan(r); v5::write_result(output,r,p);
    std::cout<<(p.success?"Accepted":"Failed")<<" "<<r.case_id<<" in "<<p.seconds<<" s";
    if(!p.reason.empty()) std::cout<<": "<<p.reason;
    std::cout<<"\nV5 parity qualification: pending\n";
    return p.success?0:1;
  } catch(const std::exception& e) { std::cerr<<"v5_plan: "<<e.what()<<'\n'; return 2; }
}
