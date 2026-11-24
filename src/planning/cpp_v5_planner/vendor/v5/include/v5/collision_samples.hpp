#pragma once
#include <utility>
#include <vector>

namespace v5 {
// The authoritative filled-rectangle sample placement used by both independent
// final replay and the copied native candidate search. Only local dimensions
// are cached; occupancy answers are never retained. The reference is scoped to
// a single query (a later query may evict one of eight per-thread entries).
const std::vector<std::pair<double,double>>& body_sample_offsets(
  double front,double rear,double width,double requested_resolution);
}
