#pragma once
#include "v5/planner.hpp"

#include <array>
#include <functional>

namespace v5::detail {
using GuideTrace = std::vector<std::array<double,3>>;
struct RoadPortal {
  std::string road_id;
  std::vector<Approach> approaches;
};
using RegionalLegSearch = std::function<SearchResult(
    const Request&,const State&,double,int,double,const std::vector<Approach>&,Deadline)>;
struct RegionalHooks {
  // Guide construction consumes the one shared deadline before allocating
  // the remaining per-leg search share. Tests can inject physical leg solves.
  std::function<void(const std::vector<Approach>&)> prepare;
  RegionalLegSearch search;
};
std::vector<RoadPortal> derive_road_portals(const Request&,const GuideTrace&,
    const std::vector<Approach>& final_region,Deadline);
SearchResult coordinate_regional_lane(const Request&,const State&,double steering,int direction,
    double distance_since_switch,const std::vector<Approach>& final_region,
    const std::vector<RoadPortal>&,Deadline,const RegionalHooks&);
}  // namespace v5::detail
