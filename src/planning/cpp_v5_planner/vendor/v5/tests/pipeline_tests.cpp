#include "v5/planner.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <filesystem>
#include <stdexcept>

namespace {
void require(bool value,const char* message) { if(!value) throw std::runtime_error(message); }
v5::Request fixture() {
  v5::Request r;
  r.physical_grid={200,200,0.5,-40,-40,0,std::vector<std::int8_t>(40000,0)};
  r.transit_grid=r.parking_grid=r.physical_grid;
  r.goal={0,0,0,-1.11,12.773,-1.87,1.87,v5::radians(10),v5::radians(7.5),v5::radians(30),true,true,false,-1};
  r.config.enable_lane=false; r.config.enable_refinement=false;
  r.config.total_seconds=3; r.config.direct_seconds=2; r.config.fallback_seconds=0.5;
  r.start={17.873,0,0,0};
  return r;
}
v5::Request parallel_fixture() {
  auto r=fixture();
  r.config.bay_kind="parallel";r.config.enable_lane=true;
  r.target_space="parallel_test";
  r.spaces.push_back({r.target_space,"parallel",{{-1.11,-1.87},{12.773,-1.87},
      {12.773,1.87},{-1.11,1.87}},false});
  return r;
}
const v5::StageMetrics* stage(const v5::PlanResult& result,const std::string& name) {
  const auto found=std::find_if(result.stages.begin(),result.stages.end(),
    [&](const auto& value){return value.name==name;});
  return found==result.stages.end()?nullptr:&*found;
}
void require_original_root(const v5::PlanResult& result,const v5::Request& r) {
  const auto& t=result.trajectory;
  require(t.start.x1==r.start.x1&&t.start.y1==r.start.y1&&t.start.psi1==r.start.psi1&&
    t.start.psi2==r.start.psi2&&t.initial_steering==r.initial_steering&&
    t.start_direction==r.start_direction&&t.initial_distance_since_switch==r.initial_distance_since_switch,
    "a rejected attempt changed the exact incoming physical root");
}
void test_staged_first_schedule() {
  auto r=parallel_fixture();r.config.parallel_schedule="staged-first";
  const auto fast=v5::plan(r);
  require(fast.success,fast.reason.c_str());
  const auto prepass=stage(fast,"staged_prepass");
  require(prepass&&prepass->reason=="accepted"&&prepass->counters.at("accepted")==1,
    "eligible staged-first request must accept its cheap staged path");
  require(stage(fast,"prepass_lane")&&stage(fast,"prepass_direct"),"prepass diagnostics lost child stages");
  require(!stage(fast,"parallel"),"successful prepass ran the coupled solver");
  require(fast.replay.valid,"prepass bypassed complete physical parking replay");
  require_original_root(fast,r);

  // The fast schedule must retain the parallel road-neighbourhood handoff
  // before its ordinary approach lane, even when that first handoff is already
  // satisfied at the root. Both stages must remain visible in diagnostics.
  auto regional=r;
  regional.config.circulation_strategy="auto";
  regional.final_manoeuvre_radius_m=8;
  regional.roads.push_back({"aisle","aisle","x",-20,30,-10,10});
  const auto regional_fast=v5::plan(regional);
  require(regional_fast.success,regional_fast.reason.c_str());
  require(std::count_if(regional_fast.stages.begin(),regional_fast.stages.end(),
    [](const auto& value){return value.name=="prepass_lane";})==2,
    "staged-first bypassed the parallel-specific circulation handoff");
  require(regional_fast.replay.valid&&!stage(regional_fast,"parallel"),
    "regional prepass bypassed final replay or ran coupled search");

  // The staged lane map is blocked while the unchanged physical parking map
  // remains free. Coupled parking can still solve from the original root.
  std::fill(r.transit_grid.cells.begin(),r.transit_grid.cells.end(),100);
  const auto fallback=v5::plan(r);
  require(fallback.success,fallback.reason.c_str());
  require(stage(fallback,"staged_prepass")&&stage(fallback,"staged_prepass")->counters.at("accepted")==0,
    "failed prepass was not reported");
  require(stage(fallback,"parallel"),"failed prepass did not continue the source coupled path");
  require(fallback.replay.valid,"coupled fallback lost complete parking acceptance");
  require_original_root(fallback,r);
  for(const auto& control:fallback.trajectory.controls)
    require(control.stage=="parallel","losing staged controls escaped into the accepted fallback");
  require(fallback.seconds<=r.config.total_seconds,"failed prepass renewed the original mission deadline");

  r=parallel_fixture();
  const auto source=v5::plan(r);
  require(source.success&&stage(source,"parallel"),"source schedule changed its coupled-first path");
  require(!stage(source,"staged_prepass"),"default source schedule attempted a prepass");
  r.config.parallel_policy="coupled";r.config.parallel_schedule="staged-first";
  const auto coupled_only=v5::plan(r);
  require(coupled_only.success&&!stage(coupled_only,"staged_prepass"),"coupled-only policy was rescheduled");
  r=fixture();r.config.parallel_schedule="staged-first";
  const auto directed=v5::plan(r);
  require(directed.success&&!stage(directed,"staged_prepass"),"nonparallel schedule treatment must be inert");
  r=parallel_fixture();r.config.parallel_schedule="staged-first";r.config.enable_fallback=false;
  const auto disabled=v5::plan(r);
  require(disabled.success&&!stage(disabled,"staged_prepass"),"disabled coupled stage must not acquire a prepass");
  r.config.parallel_schedule="invented";
  require(v5::plan(r).reason=="unsupported_parallel_schedule:invented","unknown schedule was silently substituted");

  r=parallel_fixture();r.config.parallel_schedule="staged-first";r.config.total_seconds=1e-9;
  const auto expired=v5::plan(r);
  require(!expired.success&&!stage(expired,"parallel"),"exhausted mission deadline acquired a new fallback allowance");
}
void test_parallel_neighbourhood_plan_from_start() {
  auto r=parallel_fixture();r.config.circulation_strategy="auto";
  r.final_manoeuvre_radius_m=8;
  // Valid semantic input, but no non-gate road yields a circulation window.
  r.roads.push_back({"gate_only","gate","x",-20,30,-10,10});
  const auto strict=v5::plan(r);
  require(!strict.success&&strict.reason=="parallel_circulation_region_unavailable"&&!stage(strict,"parallel"),
    "fail policy must reject an unavailable parallel neighbourhood");
  r.config.lane_failure_policy="plan_from_start";
  const auto optional=v5::plan(r);
  require(optional.success&&optional.replay.valid,"plan_from_start did not bypass a well-formed empty neighbourhood");
  require(stage(optional,"parallel_circulation_plan_from_start")&&stage(optional,"parallel"),
    "optional neighbourhood failure needs explicit policy and coupled diagnostics");
  require_original_root(optional,r);
  for(const auto& control:optional.trajectory.controls)
    require(control.stage=="parallel","unavailable neighbourhood fabricated a lane prefix");

  // A small transit-only obstruction invalidates the root while leaving road
  // witnesses available. The actual lane attempt must fail and coupled
  // parking must still receive the original physical state and history.
  r.roads.front().kind="aisle";
  r.roads.front().min_x=-8;r.roads.front().max_x=5;
  r.roads.front().min_y=-3;r.roads.front().max_y=3;
  const auto cell_x=static_cast<std::size_t>((18.1-r.transit_grid.origin_x)/r.transit_grid.resolution);
  const auto cell_y=static_cast<std::size_t>((0.1-r.transit_grid.origin_y)/r.transit_grid.resolution);
  r.transit_grid.cells[cell_y*static_cast<std::size_t>(r.transit_grid.width)+cell_x]=100;
  require(!v5::state_valid(r.start,r.geometry,r.transit_grid,r.limits),
    "failed-prefix fixture must actually invalidate the transit root");
  const auto witnesses=v5::parallel_circulation_approaches(r,v5::Clock::now()+std::chrono::seconds(1));
  require(!witnesses.empty(),"failed-prefix fixture must retain physical road witnesses");
  const auto failed_prefix=v5::plan(r);
  if(!failed_prefix.success||!failed_prefix.replay.valid||!stage(failed_prefix,"lane")||
      !stage(failed_prefix,"parallel_circulation_plan_from_start")) {
    std::cerr<<"Failed-prefix evidence: success="<<failed_prefix.success<<", reason="<<failed_prefix.reason
      <<", replay="<<failed_prefix.replay.valid<<", seconds="<<failed_prefix.seconds<<'\n';
    for(const auto& metric:failed_prefix.stages)
      std::cerr<<"  "<<metric.name<<": "<<metric.reason<<", seconds="<<metric.seconds
        <<", expansions="<<metric.expansions<<'\n';
  }
  require(failed_prefix.success&&failed_prefix.replay.valid&&stage(failed_prefix,"lane")&&
    stage(failed_prefix,"parallel_circulation_plan_from_start"),
    "failed valid circulation prefix did not continue coupled parking");
  require_original_root(failed_prefix,r);
  for(const auto& control:failed_prefix.trajectory.controls)
    require(control.stage=="parallel","rejected prefix controls escaped into reference");

  // A geometric road window with no transit-valid representative is also a
  // well-formed failed prefix, rather than missing/invalid target metadata.
  std::fill(r.transit_grid.cells.begin(),r.transit_grid.cells.end(),100);
  const auto blocked=v5::plan(r);
  require(blocked.success&&blocked.replay.valid&&stage(blocked,"parallel_circulation_plan_from_start"),
    "blocked valid neighbourhood did not preserve plan_from_start parking");
  require_original_root(blocked,r);
  r.spaces.clear();
  require(v5::plan(r).reason=="parallel_target_space_metadata_missing",
    "plan_from_start must not bypass an invalid empty space registry");
  r=parallel_fixture();r.config.circulation_strategy="regional";
  const auto no_roads=v5::plan(r);
  require(no_roads.success&&stage(no_roads,"parallel"),"source coupled parking should skip absent circulation metadata");
}
}  // namespace
int main() {
  try {
    auto r=fixture();
    const auto result=v5::plan(r);
    require(result.success,result.reason.c_str());
    require(result.replay.valid,"accepted plan lacks independent replay");
    require(!result.v5_parity_qualified,"unqualified implementation must not claim V5 parity");
    require(result.trajectory.states.size()==result.trajectory.controls.size()+1,"malformed trajectory");
    require(std::abs(result.reference.velocity.front())<1e-12&&std::abs(result.reference.velocity.back())<1e-12,"reference must start/end stopped");
    const auto output=(std::filesystem::temp_directory_path()/
      ("v5_export_test_"+std::to_string(v5::Clock::now().time_since_epoch().count()))).string();
    auto malformed=result; malformed.reference.velocity.clear();
    bool rejected=false;
    try { v5::write_result(output,r,malformed); } catch(const std::runtime_error&) { rejected=true; }
    require(rejected&&!std::filesystem::exists(output+".json"),"malformed export must fail before a success report");
    v5::write_result(output,r,result);
    rejected=false;
    try { v5::PlanResult failure; v5::write_result(output,r,failure); } catch(const std::runtime_error&) { rejected=true; }
    require(rejected,"an existing accepted result must never be overwritten with a new failure");
    std::filesystem::remove(output+".json"); std::filesystem::remove(output+".csv");
    r.config.circulation_strategy="auto";
    require(v5::plan(r).success,"auto without semantic roads must retain documented global path");
    r.config.circulation_strategy="regional";
    require(!v5::plan(r).success,"explicit regional policy requires semantic road metadata");
    r.config.circulation_strategy="invented";
    require(!v5::plan(r).success,"unknown circulation policy silently substituted");
    r=fixture(); r.config.bay_kind="parallel";
    require(!v5::plan(r).success,"unsupported parallel policy silently substituted");
    r=fixture(); r.config.enable_direct=false; r.config.enable_fallback=false;
    require(!v5::plan(r).success,"disabled parking stages accepted a mission");
    r=fixture(); r.limits.articulation=0;
    require(!v5::plan(r).success,"invalid limits accepted");
    r=fixture(); r.config.total_seconds=1e300;
    require(!v5::plan(r).success,"unrepresentable clock budget accepted");
    r=fixture();r.config.enable_lane=true;r.config.enable_fallback=false;
    std::fill(r.transit_grid.cells.begin(),r.transit_grid.cells.end(),100);
    require(!v5::plan(r).success,"fail policy accepted a missing circulation route");
    r.config.lane_failure_policy="plan_from_start";
    const auto from_start=v5::plan(r);
    require(from_start.success,"explicit plan_from_start must retain parking from original state");
    require(from_start.trajectory.start.x1==r.start.x1&&
      from_start.trajectory.initial_steering==r.initial_steering&&
      from_start.trajectory.start_direction==r.start_direction,"plan_from_start reset the physical root");
    for(const auto& c:from_start.trajectory.controls) require(c.stage!="lane","losing lane controls escaped into reference");
    r=fixture(); r.initial_distance_since_switch=0;
    const auto history=v5::plan(r);
    if(history.success) {
      double travelled=0;
      for(const auto& control:history.trajectory.controls) {
        if(control.direction<0) break;
        travelled+=std::abs(control.signed_distance);
      }
      require(travelled>=r.limits.minimum_switch_distance-1e-12,"fresh gear history ignored");
    }
    test_staged_first_schedule();
    test_parallel_neighbourhood_plan_from_start();
    std::cout<<"pipeline tests passed\n"; return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
