#pragma once
#include "v5/planner.hpp"

namespace v5 { namespace detail {
struct BoundedQuadraticStep {
  bool valid{};
  std::string reason;
  std::vector<double> step;
  std::size_t iterations{}, bound_hits{}, releases{};
};
// Minimize .5*step^T*matrix*step - rhs^T*step within explicit finite bounds.
BoundedQuadraticStep bounded_quadratic_step(const std::vector<double>& matrix,
    const std::vector<double>& rhs,const std::vector<double>& lower,
    const std::vector<double>& upper,Deadline);
struct TemporalAnchorProbe {
  bool eligible{}, duplicate_eligible{};
  int section{-1};
  double fraction{}, residual{};
  std::size_t point{}, parameter_rows{};
};
// Internal bounded observation of a saved failed endpoint. No solve or
// trajectory acceptance is performed by this diagnostic gate.
TemporalAnchorProbe probe_temporal_anchor(const Request&,const State& goal,int arrival,
    const std::vector<double>& parameters,const ReplayResult&,int section,double fraction,
    std::size_t remaining_coarse,std::size_t maximum_rows,Deadline);
} }
