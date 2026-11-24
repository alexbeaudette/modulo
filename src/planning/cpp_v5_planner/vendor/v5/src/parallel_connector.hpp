#pragma once
#include "v5/planner.hpp"

namespace v5::detail {
struct ParallelEntrySeed {
  Approach exit;
  // Optional source Reeds-Shepp fitted prefix. Empty vectors select the
  // source window's deterministic geometry constructors for this variant.
  std::vector<double> prefix_lengths,prefix_steering;
};
SearchResult parallel_variant_connect(const Request&,const State&,double steering,int direction,
    double distance_since_switch,Deadline,const std::vector<ParallelEntrySeed>& matched,
    const std::string& variant_id,std::size_t maximum_nfev=30);
// Compatibility entry point for an already-selected R-S or FR opportunity.
// Three matched exits can produce six actual window-FR seeds; explicit RS
// prefix options above produce one seed per entry. Each actual seed has its
// own non-Jacobian nfev credit; parameter rows are diagnostics only.
SearchResult parallel_direct_connect(const Request&,const State&,double steering,int direction,
    double distance_since_switch,Deadline,const std::vector<Approach>& matched,bool prefix,
    std::size_t maximum_nfev=30);
} // namespace v5::detail
