#include "cpp_v5_planner/adapter.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
std::string quote(const std::string& value) {
  std::ostringstream out;out<<'"';
  for(unsigned char c:value){if(c=='"'||c=='\\')out<<'\\'<<c;else if(c=='\n')out<<"\\n";else if(c=='\r')out<<"\\r";else if(c=='\t')out<<"\\t";else if(c<32)out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<static_cast<int>(c)<<std::dec;else out<<c;}
  out<<'"';return out.str();
}
double number(const std::string& value) {
  std::size_t used=0;const double x=std::stod(value,&used);
  if(used!=value.size()||!std::isfinite(x))throw std::invalid_argument("invalid finite number: "+value);
  return x;
}
std::ofstream fresh_file(const std::filesystem::path& path) {
  if(std::filesystem::exists(path))throw std::invalid_argument("output already exists: "+path.string());
  if(!path.parent_path().empty())std::filesystem::create_directories(path.parent_path());
  std::ofstream stream(path);if(!stream)throw std::runtime_error("cannot write output: "+path.string());
  stream<<std::setprecision(17);return stream;
}
void dump_map(const std::string& path,const cpp_v5_planner::RobotPlanner& planner) {
  auto stream=fresh_file(path);const auto& g=planner.raster();
  stream<<"{\"schema\":\"cpp_v5_map/1\",\"width\":"<<g.width<<",\"height\":"<<g.height
    <<",\"resolution\":"<<g.resolution<<",\"origin_x\":"<<g.origin_x<<",\"origin_y\":"<<g.origin_y
    <<",\"scale\":"<<planner.scale()<<",\"data\":[";
  for(std::size_t i=0;i<g.cells.size();++i){if(i)stream<<',';stream<<static_cast<int>(g.cells[i]);}
  stream<<"],\"spaces\":[";bool first=true;
  for(const auto& space:planner.yard_map().parking_spaces){if(!first)stream<<',';first=false;stream<<"{\"id\":"<<quote(space.id)<<",\"occupied\":"<<(space.occupied?"true":"false")<<",\"parking_type\":"<<quote(space.parking_type)<<",\"arrival_direction\":"<<space.arrival_direction<<",\"polygon\":[";for(std::size_t i=0;i<space.polygon.size();++i){if(i)stream<<',';stream<<'['<<space.polygon[i].first<<','<<space.polygon[i].second<<']';}stream<<"]}";}
  stream<<"]}\n";
}
void write_robot(const std::string& prefix,const cpp_v5_planner::RobotPlan& plan,double scale) {
  auto report=fresh_file(prefix+".robot.json");
  report<<"{\"schema\":\"cpp_v5_robot_result/1\",\"success\":"<<(plan.success?"true":"false")
    <<",\"already_at_goal\":"<<(plan.already_at_goal?"true":"false")<<",\"failure_reason\":"<<quote(plan.failure_reason)
    <<",\"solved_by\":"<<quote(plan.solved_by)<<",\"runtime_seconds\":"<<plan.runtime_seconds
    <<",\"planning_scale\":"<<scale<<",\"target_space\":"<<quote(plan.target_space_id)
    <<",\"arrival_direction\":"<<plan.arrival_direction<<",\"segment_count\":"<<plan.segments.size()<<"}\n";
  if(!plan.success)return;
  auto csv=fresh_file(prefix+".reference.csv");
  csv<<"segment,truck_x,truck_y,truck_yaw,trailer_x,trailer_y,trailer_yaw,velocity_mps\n";
  for(std::size_t segment=0;segment<plan.segments.size();++segment)for(const auto& p:plan.segments[segment])
    csv<<segment<<','<<p.truck_x<<','<<p.truck_y<<','<<p.truck_yaw<<','<<p.trailer_x<<','<<p.trailer_y<<','<<p.trailer_yaw<<','<<p.velocity_mps<<'\n';
}
}
int main(int argc,char** argv) {
  using namespace cpp_v5_planner;
  try {
    std::string map,output,dump;StartState start;GoalPose goal;Settings settings;bool have_start=false,have_goal=false,list=false;
    auto take=[&](int& i){if(++i>=argc)throw std::invalid_argument("missing argument value");return std::string(argv[i]);};
    for(int i=1;i<argc;++i) {
      const std::string arg=argv[i];
      if(arg=="--help"||arg=="-h") {
        std::cout<<"C++ V5 AgileX offline planner (angles in degrees)\n"
          <<"--map lanelet2_map.osm --start X Y YAW --goal X Y YAW [--output PREFIX]\n"
          <<"--hitch-deg A --steering-deg A --arrived-in-reverse --arrival any|forward|reverse [--prefer-reverse-entry]\n"
          <<"--seconds 180 --direct-seconds 80 --three-gear-seconds 60\n"
          <<"--fallback-seconds 150 --fallback-expansions 500000 --list-spaces --dump-map FILE\n";
        return 0;
      } else if(arg=="--map")map=take(i);
      else if(arg=="--output")output=take(i);
      else if(arg=="--dump-map")dump=take(i);
      else if(arg=="--list-spaces")list=true;
      else if(arg=="--start"){start.x=number(take(i));start.y=number(take(i));start.yaw=v5::radians(number(take(i)));have_start=true;}
      else if(arg=="--goal"){goal.x=number(take(i));goal.y=number(take(i));goal.yaw=v5::radians(number(take(i)));have_goal=true;}
      else if(arg=="--hitch-deg")start.hitch_angle=v5::radians(number(take(i)));
      else if(arg=="--steering-deg")start.steering=v5::radians(number(take(i)));
      else if(arg=="--arrived-in-reverse")start.arrived_in_reverse=true;
      else if(arg=="--seconds")settings.total_seconds=number(take(i));
      else if(arg=="--fallback-seconds")settings.fallback_time_budget_s=number(take(i));
      else if(arg=="--fallback-expansions"){
        const double value=number(take(i));
        if(value<1||value>std::numeric_limits<int>::max()||value!=std::floor(value))
          throw std::invalid_argument("--fallback-expansions must be a positive integer");
        settings.fallback_expansions=static_cast<int>(value);
      }
      else if(arg=="--direct-seconds")settings.direct_time_budget_s=number(take(i));
      else if(arg=="--three-gear-seconds")settings.direct_three_gear_s=number(take(i));
      else if(arg=="--prefer-reverse-entry")settings.prefer_reverse_entry=true;
      else if(arg=="--arrival"){const auto value=take(i);if(value=="any")settings.arrival_direction=0;else if(value=="forward")settings.arrival_direction=1;else if(value=="reverse")settings.arrival_direction=-1;else throw std::invalid_argument("arrival must be any, forward or reverse");}
      else if(arg=="--occupied")settings.occupied_space_ids.push_back(take(i));
      else throw std::invalid_argument("unknown argument: "+arg);
    }
    if(map.empty())throw std::invalid_argument("--map is required");
    RobotPlanner planner(load_lanelet2_map(map),{},settings);
    if(!dump.empty())dump_map(dump,planner);
    if(list)for(const auto& space:planner.yard_map().parking_spaces)std::cout<<space.id<<(space.occupied?" occupied":" free")<<'\n';
    if(!have_start&&!have_goal&&(list||!dump.empty()))return 0;
    if(!have_start||!have_goal)throw std::invalid_argument("--start and --goal are required for planning");
    if(!output.empty())for(const auto& suffix:{".json",".csv",".robot.json",".reference.csv"})
      if(std::filesystem::exists(output+suffix))throw std::invalid_argument("output already exists: "+output+suffix);
    const auto plan=planner.plan(start,goal);std::cout<<plan.summary()<<'\n';
    if(!output.empty()) {
      if(!std::filesystem::path(output).parent_path().empty())std::filesystem::create_directories(std::filesystem::path(output).parent_path());
      auto accepted=plan.native_result;
      if(!plan.success){accepted.success=false;accepted.reason=plan.failure_reason;accepted.replay.valid=false;}
      v5::write_result(output,planner.request(start,goal),accepted);write_robot(output,plan,planner.scale());
    }
    return plan.success?0:1;
  } catch(const std::exception& error) {std::cerr<<"cpp_v5_plan_offline: "<<error.what()<<'\n';return 2;}
}
