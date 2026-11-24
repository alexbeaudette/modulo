#include "v5/planner.hpp"

#include <filesystem>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

namespace v5 {
namespace {
struct Reader {
  std::ifstream stream;
  explicit Reader(const std::string& path):stream(path) { if(!stream) throw std::runtime_error("cannot open request: "+path); }
  void tag(const char* expected) {
    std::string actual;
    if(!(stream>>actual) || actual!=expected) throw std::runtime_error(std::string("expected request section ")+expected);
  }
  template<class T> void read(T& value) {
    if constexpr(std::is_unsigned_v<T>) {
      stream>>std::ws;
      if(stream.peek()=='-') throw std::runtime_error("negative unsigned request value");
    }
    if(!(stream>>value)) throw std::runtime_error("invalid or truncated request value");
  }
  template<class... T> void values(T&... args) { (read(args),...); }
  void boolean(bool& value) {
    int raw; read(raw); if(raw!=0&&raw!=1) throw std::runtime_error("boolean must be 0 or 1"); value=raw!=0;
  }
  void quoted(std::string& value) {
    stream>>std::ws;
    if(stream.peek()!='"' || !(stream>>std::quoted(value)) || value.size()>4096)
      throw std::runtime_error("invalid quoted metadata string");
    for(unsigned char c:value) if(c<32) throw std::runtime_error("control character in metadata string");
  }
  void semantic_metadata(Request& r) {
    auto& c=r.config;
    tag("POLICY"); values(c.start_recovery,c.recovery_seconds,c.recovery_expansions,
                           c.parallel_policy,c.parallel_coupled_seconds,c.parallel_expansions,c.lane_failure_policy);
    if(!std::isfinite(c.recovery_seconds) || c.recovery_seconds<=0 || !c.recovery_expansions ||
       !std::isfinite(c.parallel_coupled_seconds) || c.parallel_coupled_seconds<=0 || !c.parallel_expansions)
      throw std::runtime_error("invalid semantic policy budgets");
    if((c.start_recovery!="off" && c.start_recovery!="aisles" && c.start_recovery!="aisles_then_empty_spaces") ||
       (c.parallel_policy!="coupled" && c.parallel_policy!="coupled_then_staged") ||
       (c.lane_failure_policy!="fail" && c.lane_failure_policy!="plan_from_start"))
      throw std::runtime_error("unsupported recovery or parallel policy identifier");
    std::size_t count=0; tag("ROADS"); read(count);
    if(count>10000) throw std::runtime_error("too many road regions");
    std::unordered_set<std::string> ids;
    r.roads.reserve(count);
    for(std::size_t i=0;i<count;++i) {
      tag("ROAD"); RoadRegion road;
      quoted(road.id); quoted(road.kind); quoted(road.axis);
      values(road.min_x,road.max_x,road.min_y,road.max_y);
      if(road.id.empty() || road.kind.empty() || (road.axis!="x" && road.axis!="y") ||
         !ids.insert(road.id).second || !std::isfinite(road.min_x) || !std::isfinite(road.max_x) ||
         !std::isfinite(road.min_y) || !std::isfinite(road.max_y) || road.min_x>=road.max_x || road.min_y>=road.max_y)
        throw std::runtime_error("invalid or duplicate road region");
      r.roads.push_back(std::move(road));
    }
    tag("SPACES"); read(count);
    if(count>100000) throw std::runtime_error("too many parking spaces");
    ids.clear(); r.spaces.reserve(count);
    std::size_t total_vertices=0;
    for(std::size_t i=0;i<count;++i) {
      tag("SPACE"); ParkingSpace space; std::size_t vertices=0;
      quoted(space.id); quoted(space.family); boolean(space.occupied); read(vertices);
      if(space.id.empty() || !ids.insert(space.id).second || vertices<3 || vertices>10000 ||
         total_vertices>1000000-vertices) throw std::runtime_error("invalid parking space or polygon size");
      total_vertices+=vertices; space.polygon.reserve(vertices);
      for(std::size_t j=0;j<vertices;++j) {
        double x=0,y=0; values(x,y);
        if(!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("nonfinite parking polygon");
        space.polygon.emplace_back(x,y);
      }
      r.spaces.push_back(std::move(space));
    }
    tag("TARGET"); quoted(r.target_space);
    if((r.target_space.empty() && !r.spaces.empty()) || (!r.target_space.empty() && ids.count(r.target_space)!=1))
      throw std::runtime_error("target parking space missing from registry");
    tag("NEIGHBOURHOOD"); read(r.final_manoeuvre_radius_m);
    if(!std::isfinite(r.final_manoeuvre_radius_m) || r.final_manoeuvre_radius_m==0 ||
       (r.final_manoeuvre_radius_m<0 && r.final_manoeuvre_radius_m!=-1))
      throw std::runtime_error("invalid final manoeuvre neighbourhood radius");
    tag("LANE_POLICY"); boolean(r.lane_policy.enabled);
    if(r.lane_policy.enabled) {
      auto& policy=r.lane_policy;
      values(policy.min_x,policy.max_x,policy.min_y,policy.max_y);
      if(!std::isfinite(policy.min_x) || !std::isfinite(policy.max_x) ||
         !std::isfinite(policy.min_y) || !std::isfinite(policy.max_y) ||
         policy.min_x>=policy.max_x || policy.min_y>=policy.max_y)
        throw std::runtime_error("invalid advisory lane bounds");
      read(count);
      if(count>10000) throw std::runtime_error("too many advisory junction ranges");
      double previous=policy.min_y;
      for(std::size_t i=0;i<count;++i) {
        double low=0,high=0; values(low,high);
        if(!std::isfinite(low) || !std::isfinite(high) || low>high || low<policy.min_y ||
           high>policy.max_y || (i && low<=previous))
          throw std::runtime_error("invalid or unmerged advisory junction ranges");
        policy.junction_y_ranges.emplace_back(low,high); previous=high;
      }
    }
  }
  void grid(const char* name,Grid& g) {
    tag("GRID"); tag(name); values(g.width,g.height,g.resolution,g.origin_x,g.origin_y,g.origin_yaw);
    if(g.width<=0||g.height<=0||g.width>100000||g.height>100000 ||
        static_cast<std::uint64_t>(g.width)*g.height>100000000) throw std::runtime_error("invalid grid size");
    g.cells.resize(static_cast<std::size_t>(g.width)*g.height);
    for(auto& cell:g.cells) {
      int raw; read(raw); if(raw< -1||raw>100) throw std::runtime_error("occupancy outside [-1,100]");
      cell=static_cast<std::int8_t>(raw);
    }
    g.validate();
  }
};
std::string json_string(const std::string& value) {
  std::ostringstream out; out<<'"';
  for(unsigned char c:value) {
    if(c=='"'||c=='\\') out<<'\\'<<c;
    else if(c=='\n') out<<"\\n";
    else if(c=='\r') out<<"\\r";
    else if(c=='\t') out<<"\\t";
    else if(c<32) out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<static_cast<int>(c)<<std::dec;
    else out<<c;
  }
  out<<'"'; return out.str();
}
void checked_output(const std::ofstream& stream,const std::string& path) {
  if(!stream) throw std::runtime_error("cannot write output: "+path);
}
}  // namespace

Request read_request(const std::string& path) {
  Reader in(path); Request r;
  in.tag("V5_REQUEST"); int version; in.read(version);
  if(version!=1 && version!=2) throw std::runtime_error("unsupported request version");
  in.tag("CASE"); if(!(in.stream>>std::quoted(r.case_id))) throw std::runtime_error("invalid case identifier");
  auto& g=r.geometry; in.tag("GEOMETRY");
  in.values(g.truck_wheelbase,g.hitch_offset,g.trailer_wheelbase,g.truck_width,g.truck_front_overhang,
             g.truck_rear_overhang,g.trailer_width,g.trailer_front_overhang,g.trailer_rear_overhang,g.collision_margin);
  auto& l=r.limits; in.tag("LIMITS");
  in.values(l.steering,l.articulation,l.steering_per_metre,l.stationary_steering_rate,l.minimum_switch_distance,
            l.replay_resolution,l.body_sample_resolution,l.obstacle_threshold);
  in.tag("START"); in.values(r.start.x1,r.start.y1,r.start.psi1,r.start.psi2,r.initial_steering,r.start_direction,r.initial_distance_since_switch);
  auto& p=r.goal; in.tag("GOAL");
  in.values(p.origin_x,p.origin_y,p.yaw,p.min_longitudinal,p.max_longitudinal,p.min_lateral,p.max_lateral,
            p.max_articulation,p.yaw_tolerance,p.max_steering);
  in.boolean(p.nominal_orientation); in.boolean(p.require_yaw); in.boolean(p.either_yaw); in.read(p.arrival_direction);
  auto& c=r.config; in.tag("CONFIG");
  in.values(c.total_seconds,c.lane_seconds,c.direct_seconds,c.fallback_seconds,c.lane_expansions,c.fallback_expansions,c.seed);
  in.boolean(c.enable_lane); in.boolean(c.enable_direct); in.boolean(c.enable_fallback); in.boolean(c.enable_refinement);
  in.values(c.lane_heuristic_weight,c.lane_steering_magnitude_weight,c.circulation_strategy,c.bay_kind,
            c.direct_max_evaluations,c.direct_evaluations_per_seed);
  auto& t=r.timing; in.tag("TIMING");
  in.values(t.forward_speed,t.reverse_speed,t.acceleration,t.deceleration,t.steering_rate,t.lateral_acceleration);
  if(version==2) in.semantic_metadata(r);
  in.grid("physical",r.physical_grid); in.grid("transit",r.transit_grid); in.grid("parking",r.parking_grid);
  in.tag("END"); std::string extra; if(in.stream>>extra) throw std::runtime_error("unexpected data after END");
  validate_request(r);
  return r;
}

void write_result(const std::string& prefix,const Request& r,const PlanResult& p) {
  if(p.success) {
    const auto samples=p.trajectory.states.size();
    if(!p.replay.valid || samples!=p.trajectory.controls.size()+1 || samples!=p.reference.time.size() ||
        samples!=p.reference.station.size() || samples!=p.reference.velocity.size() ||
        samples!=p.reference.steering.size() || samples!=p.reference.direction.size())
      throw std::runtime_error("cannot export malformed or unvalidated accepted reference");
  }
  for(double value:{p.seconds,p.replay.length,p.replay.peak_articulation})
    if(!std::isfinite(value)) throw std::runtime_error("nonfinite result summary");
  const std::filesystem::path path(prefix);
  if(std::filesystem::exists(prefix+".json") || std::filesystem::exists(prefix+".csv"))
    throw std::runtime_error("output prefix already exists; use a new prefix: "+prefix);
  if(path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  auto write_report=[&]() {
  std::ofstream report(prefix+".json");
  report<<std::setprecision(17)<<"{\n  \"schema\": \"v5_standalone_result/1\",\n  \"case_id\": "<<json_string(r.case_id)
        <<",\n  \"implementation\": "<<json_string(p.implementation)
        <<",\n  \"parallel_schedule\": "<<json_string(r.config.parallel_schedule)
        <<",\n  \"v5_parity_qualified\": "<<(p.v5_parity_qualified?"true":"false")
        <<",\n  \"success\": "<<(p.success?"true":"false")<<",\n  \"reason\": "<<json_string(p.reason)
        <<",\n  \"planning_seconds\": "<<p.seconds
        <<",\n  \"replay_valid\": "<<(p.replay.valid?"true":"false")
        <<",\n  \"path_length_m\": "<<p.replay.length
        <<",\n  \"peak_articulation_deg\": "<<p.replay.peak_articulation*180/pi
        <<",\n  \"request_policy\": {\"circulation_strategy\": "<<json_string(r.config.circulation_strategy)
        <<", \"bay_kind\": "<<json_string(r.config.bay_kind)
        <<", \"start_recovery\": "<<json_string(r.config.start_recovery)
        <<", \"recovery_seconds\": "<<r.config.recovery_seconds
        <<", \"recovery_expansions\": "<<r.config.recovery_expansions
        <<", \"parallel_policy\": "<<json_string(r.config.parallel_policy)
        <<", \"parallel_coupled_seconds\": "<<r.config.parallel_coupled_seconds
        <<", \"parallel_expansions\": "<<r.config.parallel_expansions
        <<", \"lane_failure_policy\": "<<json_string(r.config.lane_failure_policy)<<'}'
        <<",\n  \"semantic_input\": {\"target_space\": "<<json_string(r.target_space)
        <<", \"road_count\": "<<r.roads.size()<<", \"parking_space_count\": "<<r.spaces.size()
        <<", \"final_manoeuvre_radius_m\": "<<r.final_manoeuvre_radius_m
        <<", \"advisory_lane_policy_enabled\": "<<(r.lane_policy.enabled?"true":"false")<<'}'
        <<",\n  \"stages\": [";
  for(std::size_t i=0;i<p.stages.size();++i) {
    const auto& s=p.stages[i]; if(i) report<<',';
    report<<"\n    {\"name\": "<<json_string(s.name)<<", \"seconds\": "<<s.seconds
          <<", \"reason\": "<<json_string(s.reason)<<", \"expansions\": "<<s.expansions
          <<", \"evaluations\": "<<s.evaluations<<", \"generated\": "<<s.generated<<", \"rejected\": "<<s.rejected
          <<", \"counters\": {";
    std::size_t counter_index=0;
    for(const auto& entry:s.counters) {
      if(counter_index++) report<<", ";
      report<<json_string(entry.first)<<": "<<entry.second;
    }
    report<<"}}";
  }
  report<<"\n  ]\n}\n"; report.close(); checked_output(report,prefix+".json");
  };
  // Failed/partial search data is deliberately absent from the accepted CSV.
  if(!p.success) { write_report(); return; }
  std::ofstream csv(prefix+".csv");
  csv<<"x1,y1,psi1,psi2,time_s,station_m,velocity_mps,steering_rad,direction,signed_distance_m,stationary_seconds,stage\n"<<std::setprecision(17);
  for(std::size_t i=0;i<p.trajectory.states.size();++i) {
    const auto& s=p.trajectory.states[i];
    csv<<s.x1<<','<<s.y1<<','<<s.psi1<<','<<s.psi2<<','<<p.reference.time[i]<<','<<p.reference.station[i]<<','
       <<p.reference.velocity[i]<<','<<p.reference.steering[i]<<','<<p.reference.direction[i]<<',';
    if(i) { const auto& c=p.trajectory.controls[i-1]; csv<<c.signed_distance<<','<<c.stationary_seconds<<','<<c.stage; }
    else csv<<"0,0,start";
    csv<<'\n';
  }
  csv.close(); checked_output(csv,prefix+".csv");
  write_report();
}
}  // namespace v5
