#pragma once
#include "v5/planner.hpp"
#include "autoware/freespace_planning_algorithms/reeds_shepp.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

namespace v5::detail {
struct RsPrefixOption {
  std::string variant;
  std::vector<double> lengths,steering;
  double length{};
};
inline std::pair<std::vector<double>,std::vector<double>> fit_rs_sections(
    std::vector<std::pair<double,double>> sections,std::size_t count,double minimum=.1) {
  if(sections.empty()||count==0) throw std::invalid_argument("empty_rs_section_fit");
  while(sections.size()>count) {
    std::size_t index=0;for(std::size_t i=1;i<sections.size();++i) if(sections[i].first<sections[index].first) index=i;
    std::size_t other=index==0?1:index-1;
    if(index+1<sections.size()&&sections[index+1].first<sections[other].first) other=index+1;
    const double total=sections[index].first+sections[other].first;
    const std::pair<double,double> merged{total,(sections[index].first*sections[index].second+
        sections[other].first*sections[other].second)/std::max(total,1e-9)};
    const auto low=std::min(index,other),high=std::max(index,other);
    sections.erase(sections.begin()+static_cast<std::ptrdiff_t>(low),sections.begin()+static_cast<std::ptrdiff_t>(high+1));
    sections.insert(sections.begin()+static_cast<std::ptrdiff_t>(low),merged);
  }
  while(sections.size()<count) {
    std::size_t index=0;for(std::size_t i=1;i<sections.size();++i) if(sections[i].first>sections[index].first) index=i;
    const std::pair<double,double> half{.5*sections[index].first,sections[index].second};
    sections[index]=half;sections.insert(sections.begin()+static_cast<std::ptrdiff_t>(index+1),half);
  }
  std::vector<double> lengths,steering;
  for(const auto& section:sections) { lengths.push_back(std::max(minimum,section.first));steering.push_back(section.second); }
  return {lengths,steering};
}
inline std::vector<RsPrefixOption> rs_prefix_options(const State& start,const State& target,const Geometry& geometry,
    const std::vector<std::string>& allowed,std::size_t maximum_options=3) {
  namespace rs=autoware::freespace_planning_algorithms;
  const double steer=radians(25),radius=geometry.truck_wheelbase/std::tan(steer);
  std::vector<RsPrefixOption> result;
  rs::ReedsSheppStateSpace space(radius);
  for(const auto& path:space.candidatePaths({start.x1,start.y1,start.psi1},{target.x1,target.y1,target.psi1})) {
    struct Leg { int gear;std::vector<std::pair<double,double>> sections; };
    std::vector<Leg> legs;
    for(int i=0;i<5;++i) {
      if(path.type_[i]==rs::ReedsSheppStateSpace::RS_NOP||std::abs(path.length_[i])<=1e-9) continue;
      const int gear=path.length_[i]>0?1:-1;
      const double turn=path.type_[i]==rs::ReedsSheppStateSpace::RS_LEFT?1:
          path.type_[i]==rs::ReedsSheppStateSpace::RS_RIGHT?-1:0;
      if(legs.empty()||legs.back().gear!=gear) legs.push_back({gear,{}});
      legs.back().sections.emplace_back(std::abs(path.length_[i])*radius,turn*steer);
    }
    std::string variant;
    if(legs.size()==1&&legs[0].gear==1) variant="fr_3x3";
    else if(legs.size()==2&&legs[0].gear==-1&&legs[1].gear==1) variant="rfr_2x2x3";
    else if(legs.size()==3&&legs[0].gear==1&&legs[1].gear==-1&&legs[2].gear==1) variant="frfr_2x2x2x3";
    if(variant.empty()||std::find(allowed.begin(),allowed.end(),variant)==allowed.end()) continue;
    RsPrefixOption option;option.variant=variant;option.length=path.length()*radius;
    for(const auto& leg:legs) {
      const auto fitted=fit_rs_sections(leg.sections,legs.size()==1?3:2);
      option.lengths.insert(option.lengths.end(),fitted.first.begin(),fitted.first.end());
      option.steering.insert(option.steering.end(),fitted.second.begin(),fitted.second.end());
    }
    result.push_back(std::move(option));if(result.size()>=maximum_options) break;
  }
  return result;
}
}
