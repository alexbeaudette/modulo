#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <utility>
namespace truck_hybrid_astar {
using PedestrianBox = std::array<double, 4>;  // xmin, ymin, xmax, ymax

class PedestrianGate
{
public:
  // Wire layout: [version=1, hold=0|1, generation, box...]. A generation is
  // issued once by the supervisor, never by the planner's normal stall policy.
  bool ingest(const std::vector<double> & values, double received_s)
  {
    valid_ = false;  // malformed input must invalidate an earlier permission
    if (values.size() < 3 || (values.size() - 3) % 4 != 0 || values.size() > 4099 ||
      !std::isfinite(received_s) || values[0] != 1.0 ||
      (values[1] != 0.0 && values[1] != 1.0) || !std::isfinite(values[2]) ||
      values[2] < 0.0 || values[2] > 9007199254740991.0 || std::floor(values[2]) != values[2])
    {return false;}
    const auto generation = static_cast<uint64_t>(values[2]);
    if (generation < generation_ || (generation > generation_ && values[1] != 1.0)) {
      return false;
    }
    std::vector<PedestrianBox> boxes;
    for (size_t k = 3; k < values.size(); k += 4) {
      PedestrianBox b{values[k], values[k + 1], values[k + 2], values[k + 3]};
      for (double v : b) {
        if (!std::isfinite(v) || std::fabs(v) > 1e6) {return false;}
      }
      if (b[0] > b[2] || b[1] > b[3]) {return false;}
      boxes.push_back(b);
    }
    generation_ = generation;
    hold_ = values[1] == 1.0;
    boxes_ = std::move(boxes);
    received_s_ = received_s;
    valid_ = true;
    return true;
  }

  bool fresh(double now_s, double timeout_s = 0.3) const
  {
    const double age = now_s - received_s_;
    return valid_ && std::isfinite(now_s) && age >= 0 && age <= timeout_s;
  }
  bool holding(double now_s, double timeout_s = 0.3) const
  {return !fresh(now_s, timeout_s) || hold_;}
  uint64_t generation() const {return generation_;}
  const std::vector<PedestrianBox> & boxes() const {return boxes_;}

private:
  bool valid_{false}, hold_{true};
  double received_s_{0.0};
  uint64_t generation_{0};
  std::vector<PedestrianBox> boxes_;
};

}
