#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace v5::detail {
// Request-local entry scheduler contract from cpp_hybrid_astar_v4/scheduler.py.
// Residual rows are diagnostic work, never a mission-global solver credit.
class ParallelOpportunityLedger {
 public:
  using Region=std::array<std::int64_t,3>;
  explicit ParallelOpportunityLedger(double solver_seconds):cap_(solver_seconds) {}
  double allowance(double candidate_seconds,double per_attempt,bool multi_leg=false) const {
    double available=std::min({candidate_seconds,per_attempt,cap_-spent_});
    if(multi_leg) available=std::min(available,.6*cap_-multi_spent_);
    return std::max(0.0,available);
  }
  bool region_used(const std::string& variant,const Region& region) const {
    return regions_.count({variant,region})!=0;
  }
  bool variant_available(const std::string& variant,const Region& region) const {
    const auto found=variants_.find(variant);
    return (found==variants_.end()||found->second<4)&&!region_used(variant,region);
  }
  bool exit_available(const std::string& variant,std::size_t exit) const {
    const auto found=exits_.find({variant,exit});return found==exits_.end()||found->second<2;
  }
  void begin_latch(const Region& region) { regions_.insert({"latch",region}); }
  bool begin_variant(const std::string& variant,const Region& region,const std::vector<std::size_t>& exits) {
    if(!variant_available(variant,region)||exits.empty()||exits.size()>3) return false;
    for(auto exit:exits) if(!exit_available(variant,exit)) return false;
    regions_.insert({variant,region});++variants_[variant];
    for(auto exit:exits) ++exits_[{variant,exit}];
    return true;
  }
  void complete(double seconds,bool multi_leg,std::size_t residual_rows) {
    spent_+=std::max(0.0,seconds);if(multi_leg) multi_spent_+=std::max(0.0,seconds);
    rows_+=residual_rows;
  }
  double spent_seconds() const { return spent_; }
  double multi_spent_seconds() const { return multi_spent_; }
  std::uint64_t residual_rows() const { return rows_; }
  const std::map<std::string,std::uint64_t>& variant_attempts() const { return variants_; }
 private:
  double cap_{},spent_{},multi_spent_{};
  std::uint64_t rows_{};
  std::set<std::pair<std::string,Region>> regions_;
  std::map<std::string,std::uint64_t> variants_;
  std::map<std::pair<std::string,std::size_t>,std::uint64_t> exits_;
};
}
