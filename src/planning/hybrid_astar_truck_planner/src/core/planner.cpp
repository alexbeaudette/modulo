#include "hybrid_astar_truck_planner/planner.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>

#include "hybrid_astar_truck_planner/reeds_shepp.hpp"

namespace hybrid_astar_truck_planner
{
namespace
{

using Clock = std::chrono::steady_clock;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kSweepInflation = 0.015;  // [m], see Context::collides

inline int gear(double length) {return length >= 0.0 ? 1 : -1;}
inline double sq(double v) {return v * v;}
inline double secondsSince(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Body rectangle corners (zero margin) for overlap tests.
Polygon bodyPolygon(const Pose2D & p, const VehicleParams & v)
{
  const double c = std::cos(p.yaw), s = std::sin(p.yaw);
  const double cx = p.x + v.centerOffset() * c, cy = p.y + v.centerOffset() * s;
  const double hl = 0.5 * v.length, hw = 0.5 * v.width;
  Polygon poly;
  for (const auto & k : {std::array<double, 2>{1, 1}, {-1, 1}, {-1, -1}, {1, -1}}) {
    poly.push_back({cx + k[0] * hl * c - k[1] * hw * s, cy + k[0] * hl * s + k[1] * hw * c});
  }
  return poly;
}

// Separating-axis test for two convex polygons.
bool convexOverlap(const Polygon & a, const Polygon & b)
{
  for (const Polygon * poly : {&a, &b}) {
    const size_t n = poly->size();
    for (size_t i = 0; i < n; ++i) {
      const auto & p = (*poly)[i];
      const auto & q = (*poly)[(i + 1) % n];
      const double nx = q[1] - p[1], ny = p[0] - q[0];
      double amin = kInf, amax = -kInf, bmin = kInf, bmax = -kInf;
      for (const auto & v : a) {
        const double d = v[0] * nx + v[1] * ny;
        amin = std::min(amin, d);
        amax = std::max(amax, d);
      }
      for (const auto & v : b) {
        const double d = v[0] * nx + v[1] * ny;
        bmin = std::min(bmin, d);
        bmax = std::max(bmax, d);
      }
      if (amax < bmin || bmax < amin) {return false;}
    }
  }
  return true;
}

double polygonDistance(const Polygon & a, const Polygon & b)
{
  if (convexOverlap(a, b)) {return 0.0;}
  auto point_segment = [](const Point2 & p, const Point2 & u, const Point2 & v) {
      const double dx = v[0] - u[0], dy = v[1] - u[1];
      const double l2 = dx * dx + dy * dy;
      double t = l2 > 0 ? ((p[0] - u[0]) * dx + (p[1] - u[1]) * dy) / l2 : 0.0;
      t = std::clamp(t, 0.0, 1.0);
      return std::hypot(p[0] - u[0] - t * dx, p[1] - u[1] - t * dy);
    };
  double d = kInf;
  for (const Polygon * x : {&a, &b}) {
    const Polygon & y = x == &a ? b : a;
    for (const auto & p : *x) {
      for (size_t i = 0; i < y.size(); ++i) {d = std::min(d, point_segment(p, y[i], y[(i + 1) % y.size()]));}
    }
  }
  return d;
}

void mergePieces(std::vector<Piece> & pieces)
{
  std::vector<Piece> out;
  for (const auto & pc : pieces) {
    if (std::fabs(pc.length) < 1e-9) {continue;}
    if (!out.empty() && gear(out.back().length) == gear(pc.length) &&
      std::fabs(out.back().kappa - pc.kappa) < 1e-9)
    {
      out.back().length += pc.length;
    } else {
      out.push_back(pc);
    }
  }
  pieces.swap(out);
}

}  // namespace

// ------------------------------------------------------------ CollisionChecker

CollisionChecker::CollisionChecker(const GridMap * grid, const VehicleParams & v)
: grid_(grid), offset_(v.centerOffset()), half_len_(0.5 * v.length), half_wid_(0.5 * v.width),
  slack_(0.70711 * grid->resolution())
{
}

bool CollisionChecker::collides(double x, double y, double c, double s, double margin) const
{
  const double cx = x + offset_ * c, cy = y + offset_ * s;
  const double hl = half_len_ + margin, hw = half_wid_ + margin;
  const double d = grid_->clearance(cx, cy);
  // 1. circumscribed disc free, or inscribed disc hit: decided by one lookup.
  if (d - slack_ > std::sqrt(hl * hl + hw * hw)) {return false;}
  if (d + slack_ < std::min(hl, hw)) {return true;}
  // 2. three discs covering the rectangle along its axis (each over-covers the
  //    width by a few cm): if all are free the footprint is free.
  if (hl > hw) {
    const double r = std::sqrt(hl * hl / 9.0 + hw * hw) + slack_;
    const double a = 2.0 * hl / 3.0;
    if (d > r && grid_->clearance(cx + a * c, cy + a * s) > r &&
      grid_->clearance(cx - a * c, cy - a * s) > r)
    {
      return false;
    }
  }
  // 3. exact: any occupied cell centre inside the rectangle.
  return grid_->rectOccupied(cx, cy, c, s, hl, hw);
}

double CollisionChecker::lateralClearance(double x, double y, double c, double s, double margin) const
{
  const double cx = x + offset_ * c, cy = y + offset_ * s;
  return grid_->clearance(cx, cy) - (half_wid_ + margin);
}

// ---------------------------------------------------------- HolonomicHeuristic

void HolonomicHeuristic::compute(
  const GridMap & grid, double gx, double gy, double min_clearance, double resolution)
{
  res_ = std::max(resolution, grid.resolution());
  ox_ = grid.originX();
  oy_ = grid.originY();
  w_ = static_cast<int>(std::ceil(grid.width() * grid.resolution() / res_));
  h_ = static_cast<int>(std::ceil(grid.height() * grid.resolution() / res_));
  const size_t n = static_cast<size_t>(w_) * h_;
  std::vector<uint8_t> free(n);
  const double slack = 0.70711 * (res_ + grid.resolution());
  for (int j = 0; j < h_; ++j) {
    for (int i = 0; i < w_; ++i) {
      const double x = ox_ + (i + 0.5) * res_, y = oy_ + (j + 0.5) * res_;
      free[static_cast<size_t>(j) * w_ + i] = grid.clearance(x, y) + slack >= min_clearance;
    }
  }
  cost_.assign(n, std::numeric_limits<float>::infinity());
  const int gi = std::clamp(static_cast<int>(std::floor((gx - ox_) / res_)), 0, w_ - 1);
  const int gj = std::clamp(static_cast<int>(std::floor((gy - oy_) / res_)), 0, h_ - 1);
  using Item = std::pair<float, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
  const int g = gj * w_ + gi;
  cost_[g] = 0.0f;
  free[g] = 1;
  open.emplace(0.0f, g);
  const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1};
  const int dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  const float dc[8] = {1, 1, 1, 1, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f};
  while (!open.empty()) {
    const auto [c, k] = open.top();
    open.pop();
    if (c > cost_[k]) {continue;}
    const int i = k % w_, j = k / w_;
    for (int m = 0; m < 8; ++m) {
      const int ni = i + di[m], nj = j + dj[m];
      if (ni < 0 || nj < 0 || ni >= w_ || nj >= h_) {continue;}
      const int nk = nj * w_ + ni;
      if (!free[nk]) {continue;}
      const float nc = c + dc[m] * static_cast<float>(res_);
      if (nc < cost_[nk]) {
        cost_[nk] = nc;
        open.emplace(nc, nk);
      }
    }
  }
}

double HolonomicHeuristic::at(double x, double y) const
{
  const int i = static_cast<int>(std::floor((x - ox_) / res_));
  const int j = static_cast<int>(std::floor((y - oy_) / res_));
  if (i < 0 || j < 0 || i >= w_ || j >= h_) {return kInf;}
  const float v = cost_[static_cast<size_t>(j) * w_ + i];
  if (std::isfinite(v)) {return v;}
  // A pose squeezed in under a relaxed margin can sit on a blocked cell.
  double best = kInf;
  for (int dj = -2; dj <= 2; ++dj) {
    for (int di = -2; di <= 2; ++di) {
      const int ni = i + di, nj = j + dj;
      if (ni < 0 || nj < 0 || ni >= w_ || nj >= h_) {continue;}
      const float c = cost_[static_cast<size_t>(nj) * w_ + ni];
      if (std::isfinite(c)) {best = std::min(best, c + res_ * std::hypot(di, dj));}
    }
  }
  return best;
}

// ------------------------------------------------------------------- Planner


struct Planner::Tier
{
  const GridMap * grid;
  double xy_res;
  int yaw_bins;
  double step;
  int steer_samples;
  double margin;
  bool ramp_endpoints;  // margin grows from 1 cm at the start/goal to `margin` at relaxed_margin_radius
  double time_share;    // of the time left when the tier starts
};

// Everything one search (or the smoother) needs. A goal-out search swaps start
// and goal and flips gears: search gear g is real gear gear_sign * g.
struct Planner::Context
{
  const PlannerParams * P{nullptr};
  const GridMap * grid{nullptr};
  std::unique_ptr<CollisionChecker> checker;
  Pose2D start, goal;
  double margin{0.0}, start_margin{0.0}, goal_margin{0.0};  // endpoint margins: floors near them
  double relax_r{0.0};
  int gear_sign{1};
  int first_dir{0};   // required search gear of the first piece (0 = any)
  int last_dir{0};    // required search gear of the last piece (0 = any)
  bool tolerance_goal{true};
  double kmax{1.0}, rmin{1.0};
  HolonomicHeuristic holo;
  Clock::time_point deadline;

  // Near an endpoint that only fits with a smaller margin, the margin stays at
  // that endpoint's value for half the relaxed radius, then ramps back up.
  double rampedMargin(double floor, double d2) const
  {
    if (floor >= margin || d2 >= relax_r * relax_r) {return margin;}
    const double t = std::max(0.0, 2.0 * std::sqrt(d2) / relax_r - 1.0);
    return floor + (margin - floor) * t;
  }
  double marginAt(double x, double y) const
  {
    return std::min(rampedMargin(start_margin, sq(x - start.x) + sq(y - start.y)),
             rampedMargin(goal_margin, sq(x - goal.x) + sq(y - goal.y)));
  }
  // Motions are checked at collision_step samples; between two samples a
  // turning body's corners sweep slivers up to ~1 cm deep that neither sample
  // covers, so sampled checks use a slightly wider footprint (never more than
  // doubling the margin). The final dense check uses the margin itself.
  bool collides(double x, double y, double c, double s) const
  {
    const double m = marginAt(x, y);
    return checker->collides(x, y, c, s, m + std::min(kSweepInflation, m));
  }
  bool collides(const Pose2D & p) const {return collides(p.x, p.y, std::cos(p.yaw), std::sin(p.yaw));}

  // Penalty for one sample spaced ds along the path.
  double clearanceCost(double x, double y, double c, double s, double ds) const
  {
    if (P->clearance_weight <= 0.0 || P->clearance_preferred <= 0.0) {return 0.0;}
    const double lc = checker->lateralClearance(x, y, c, s, marginAt(x, y));
    if (lc >= P->clearance_preferred) {return 0.0;}
    return P->clearance_weight * ds * (1.0 - std::max(0.0, lc) / P->clearance_preferred);
  }

  // Cost of driving L metres in search gear dir after seg_before metres in that gear.
  double motionCost(int dir, double L, double kappa, double seg_before) const
  {
    double c;
    if (gear_sign * dir > 0) {
      c = L;
    } else {
      const double cheap = std::clamp(P->reverse_cheap_length - seg_before, 0.0, L);
      c = cheap * P->reverse_penalty + (L - cheap) * P->reverse_long_penalty;
    }
    return c + P->steer_penalty * L * std::fabs(kappa) / kmax;
  }

  double junctionCost(const Piece * prev, const Piece & next) const
  {
    if (prev == nullptr) {return 0.0;}
    const bool sw = gear(prev->length) != gear(next.length);
    // Steering while stopped at a cusp is cheaper than steering on the move.
    double c = P->steer_change_penalty * std::fabs(next.kappa - prev->kappa) / kmax * (sw ? 0.5 : 1.0);
    if (sw) {c += P->switch_penalty;}
    return c;
  }

  // Motion and junction cost of pieces driven after a state (gear dir0, seg0
  // metres into that gear, incoming piece prev). Clearance is not included.
  double sequenceCost(int dir0, double seg0, const Piece * prev, const std::vector<Piece> & pcs) const
  {
    double c = 0.0, seg = seg0;
    int dir = dir0;
    for (const auto & pc : pcs) {
      const int d = gear(pc.length);
      c += junctionCost(prev, pc);
      if (d != dir) {seg = 0.0;}
      c += motionCost(d, std::fabs(pc.length), pc.kappa, seg);
      seg += std::fabs(pc.length);
      dir = d;
      prev = &pc;
    }
    return c;
  }

  // Collision (when check is set) and clearance cost along a piece.
  bool sweep(const Pose2D & p, const Piece & pc, bool check, double & clear, Pose2D & end) const
  {
    const double L = std::fabs(pc.length);
    const int n = std::max(1, static_cast<int>(std::ceil(L / P->collision_step)));
    const double ds = pc.length / n;
    clear = 0.0;
    for (int i = 1; i <= n; ++i) {
      const Pose2D q = advance(p, pc.kappa, ds * i);
      const double qc = std::cos(q.yaw), qs = std::sin(q.yaw);
      if (check && collides(q.x, q.y, qc, qs)) {return false;}
      clear += clearanceCost(q.x, q.y, qc, qs, std::fabs(ds));
    }
    end = advance(p, pc.kappa, pc.length);
    return true;
  }

  // Gear rules: every segment of a path with a cusp is at least
  // min_segment_length long; first/last gears match when required.
  bool segmentsValid(int dir0, double seg0, int cusps0, const std::vector<Piece> & pieces, bool terminal) const
  {
    if (dir0 == 0 && first_dir != 0 && !pieces.empty() && gear(pieces.front().length) != first_dir) {
      return false;
    }
    int dir = dir0;
    double len = seg0;
    int cusps = cusps0;
    for (const auto & pc : pieces) {
      const int d = gear(pc.length);
      if (dir == 0 || d == dir) {
        len += std::fabs(pc.length);
      } else {
        if (len < P->min_segment_length - 1e-9) {return false;}
        ++cusps;
        len = std::fabs(pc.length);
      }
      dir = d;
    }
    if (!terminal) {return true;}
    if (cusps > 0 && len < P->min_segment_length - 1e-9) {return false;}
    if (last_dir != 0 && dir != 0 && dir != last_dir) {return false;}
    return true;
  }
};

Planner::Planner(const VehicleParams & vehicle, const PlannerParams & params)
: vehicle_(vehicle), params_(params)
{
}

void Planner::setMap(std::shared_ptr<const MapData> map) {map_ = std::move(map);}

bool Planner::poseCollides(const Pose2D & p, double margin) const
{
  if (!map_) {return true;}
  CollisionChecker checker(&map_->grid, vehicle_);
  return checker.collides(p, margin);
}

double Planner::bodyClearance(const Pose2D & p) const
{
  if (!map_) {return 0.0;}
  CollisionChecker checker(&map_->grid, vehicle_);
  return checker.lateralClearance(p.x, p.y, std::cos(p.yaw), std::sin(p.yaw), 0.0);
}

std::string Planner::validate(const Path & path, double margin) const
{
  if (!map_) {return "no map";}
  CollisionChecker checker(&map_->grid, vehicle_);
  Pose2D p = path.start;
  double s = 0.0;
  for (const auto & pc : path.pieces) {
    const int n = std::max(1, static_cast<int>(std::ceil(std::fabs(pc.length) / 0.02)));
    for (int i = 1; i <= n; ++i) {
      const Pose2D q = advance(p, pc.kappa, pc.length * i / n);
      if (checker.collides(q, margin)) {
        return "collision at s = " + std::to_string(s + std::fabs(pc.length) * i / n) + " m";
      }
    }
    if (std::fabs(pc.kappa) > vehicle_.maxCurvature() + 1e-6) {return "curvature above the steering limit";}
    s += std::fabs(pc.length);
    p = advance(p, pc.kappa, pc.length);
  }
  return "";
}

bool Planner::searchTier(
  Context & ctx, const Tier & tier, Path & out, PlanStats & stats, std::string & why, bool & exhausted)
{
  exhausted = false;
  const PlannerParams & P = params_;
  const GridMap & grid = *ctx.grid;

  struct Prim
  {
    int dir;
    double kappa, length;
    double ex, ey;                               // end offset in the node frame
    std::vector<std::array<double, 4>> samples;  // x, y, cos, sin of each check pose
  };
  std::vector<Prim> prims;
  const int ns = std::max(1, tier.steer_samples | 1);
  for (int dir : {1, -1}) {
    if (dir * ctx.gear_sign < 0 && !P.allow_reverse) {continue;}
    for (int k = 0; k < ns; ++k) {
      Prim pr;
      pr.dir = dir;
      pr.kappa = ns == 1 ? 0.0 : -ctx.kmax + 2.0 * ctx.kmax * k / (ns - 1);
      pr.length = dir * tier.step;
      const int n = std::max(1, static_cast<int>(std::ceil(tier.step / P.collision_step)));
      for (int i = 1; i <= n; ++i) {
        const Pose2D q = advance(Pose2D{}, pr.kappa, pr.length * i / n);
        pr.samples.push_back({q.x, q.y, std::cos(q.yaw), std::sin(q.yaw)});
      }
      const Pose2D e = advance(Pose2D{}, pr.kappa, pr.length);
      pr.ex = e.x;
      pr.ey = e.y;
      prims.push_back(std::move(pr));
    }
  }

  struct Node
  {
    double x, y, yaw;
    double g, h, f;
    float seg_len;
    float kappa;
    float len;
    int32_t parent;
    int16_t cusps;
    int8_t dir;
    bool closed;
  };
  std::vector<Node> nodes;
  nodes.reserve(1 << 15);
  std::unordered_map<uint64_t, int32_t> index;
  index.reserve(1 << 15);
  using Item = std::pair<double, int32_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;

  const double ox = grid.originX(), oy = grid.originY();
  const int64_t nx = static_cast<int64_t>(std::ceil(grid.width() * grid.resolution() / tier.xy_res)) + 1;
  const double yaw_bin = kTwoPi / tier.yaw_bins;
  auto key_of = [&](double x, double y, double yaw, int dir) -> uint64_t {
      const int64_t ix = static_cast<int64_t>(std::floor((x - ox) / tier.xy_res));
      const int64_t iy = static_cast<int64_t>(std::floor((y - oy) / tier.xy_res));
      int64_t it = static_cast<int64_t>(std::floor((normalizeAngle(yaw) + kPi) / yaw_bin));
      if (it >= tier.yaw_bins) {it = 0;}
      return ((static_cast<uint64_t>(iy * nx + ix) * tier.yaw_bins + static_cast<uint64_t>(it)) << 1) |
             (dir > 0 ? 1u : 0u);
    };
  const double offset = vehicle_.centerOffset();
  const double gx = ctx.goal.x, gy = ctx.goal.y;
  const double rs_h_range2 = sq(std::max(4.0 * ctx.rmin, 6.0));
  auto heuristic = [&](double x, double y, double yaw) {
      const double c = std::cos(yaw), s = std::sin(yaw);
      double h = ctx.holo.at(x + offset * c, y + offset * s);
      if (!std::isfinite(h)) {return kInf;}
      if (sq(x - gx) + sq(y - gy) < rs_h_range2) {
        h = std::max(h, rs::distance(Pose2D{x, y, yaw}, ctx.goal, ctx.rmin));
      }
      return h;
    };

  {
    Node n{};
    n.x = ctx.start.x;
    n.y = ctx.start.y;
    n.yaw = normalizeAngle(ctx.start.yaw);
    n.h = heuristic(n.x, n.y, n.yaw);
    n.f = P.heuristic_weight * n.h;
    n.parent = -1;
    nodes.push_back(n);
    index[key_of(n.x, n.y, n.yaw, 0)] = 0;
    open.emplace(n.f, 0);
  }

  struct Solution
  {
    int32_t node{-1};
    std::vector<Piece> tail;
    double cost{kInf};
  } best;

  std::vector<rs::RsPath> words;
  struct Cand
  {
    double cost;
    std::vector<Piece> pieces;
  };
  std::vector<Cand> cands;
  auto try_shot = [&](int32_t idx, int max_checks) {
      const Node & n = nodes[idx];
      const Pose2D p{n.x, n.y, n.yaw};
      const Piece incoming{n.kappa, static_cast<double>(n.dir)};
      const Piece * prev = n.dir != 0 ? &incoming : nullptr;
      cands.clear();
      for (double scale : P.rs_radius_scales) {
        const double R = ctx.rmin * scale;
        rs::candidates(p, ctx.goal, R, words);
        for (const auto & w : words) {
          Cand cd;
          rs::appendPieces(w, R, cd.pieces);
          mergePieces(cd.pieces);
          if (cd.pieces.empty()) {continue;}
          bool gears_ok = true;
          for (const auto & pc : cd.pieces) {gears_ok &= P.allow_reverse || ctx.gear_sign * pc.length >= 0.0;}
          if (!gears_ok || !ctx.segmentsValid(n.dir, n.seg_len, n.cusps, cd.pieces, true)) {continue;}
          cd.cost = ctx.sequenceCost(n.dir, n.seg_len, prev, cd.pieces);
          cands.push_back(std::move(cd));
        }
      }
      std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {return a.cost < b.cost;});
      int checks = 0;
      for (auto & cd : cands) {
        if (n.g + cd.cost >= best.cost || checks++ >= max_checks) {break;}
        double total = n.g + cd.cost;
        Pose2D q = p;
        bool ok = true;
        for (const auto & pc : cd.pieces) {
          double clear;
          if (!ctx.sweep(q, pc, true, clear, q)) {
            ok = false;
            break;
          }
          total += clear;
        }
        if (!ok) {continue;}
        if (total < best.cost) {
          best.node = idx;
          best.tail = cd.pieces;
          best.cost = total;
        }
        return true;
      }
      return false;
    };

  int expansions = 0;
  int last_shot = -1000000;
  int stop_at = std::numeric_limits<int>::max();
  bool timed_out = false;
  while (!open.empty()) {
    const auto [f, idx] = open.top();
    open.pop();
    if (nodes[idx].closed || f > nodes[idx].f + 1e-9) {continue;}
    nodes[idx].closed = true;
    const Node n = nodes[idx];
    ++expansions;
    if ((expansions & 63) == 0 && Clock::now() > ctx.deadline) {
      timed_out = true;
      break;
    }
    if (expansions > P.max_expansions || expansions > stop_at) {break;}
    if (best.node >= 0 && n.g + n.h >= best.cost) {break;}

    // Landed on the goal without a shot (forward searches only: a goal-out
    // path must start exactly at the vehicle).
    if (ctx.tolerance_goal && std::hypot(n.x - gx, n.y - gy) < P.goal_tolerance_xy &&
      std::fabs(normalizeAngle(n.yaw - ctx.goal.yaw)) < P.goal_tolerance_yaw &&
      ctx.segmentsValid(n.dir, n.seg_len, n.cusps, {}, true) && n.g < best.cost)
    {
      best.node = idx;
      best.tail.clear();
      best.cost = n.g;
    }

    // Analytic expansion: always from the root, then more often closer to the goal.
    const double d = std::hypot(n.x - gx, n.y - gy);
    if (idx == 0 || (d <= P.rs_shot_max_distance &&
      expansions - last_shot >= std::clamp(static_cast<int>(d), 1, 25)))
    {
      last_shot = expansions;
      const bool had = best.node >= 0;
      try_shot(idx, idx == 0 ? 1000 : P.rs_check_candidates);  // direct to goal: every word
      if (!had && best.node >= 0) {
        stop_at = expansions + std::max(200, static_cast<int>(P.improve_ratio * expansions));
      }
    }

    const double c = std::cos(n.yaw), s = std::sin(n.yaw);
    const Piece incoming{n.kappa, static_cast<double>(n.dir)};
    for (const Prim & pr : prims) {
      if (n.dir == 0 && ctx.first_dir != 0 && pr.dir != ctx.first_dir) {continue;}
      const bool switched = n.dir != 0 && pr.dir != n.dir;
      if (switched && n.seg_len < P.min_segment_length - 1e-9) {continue;}
      const double x = n.x + c * pr.ex - s * pr.ey;
      const double y = n.y + s * pr.ex + c * pr.ey;
      const double yaw = normalizeAngle(n.yaw + pr.kappa * pr.length);
      const uint64_t key = key_of(x, y, yaw, pr.dir);
      auto it = index.find(key);
      if (it != index.end() && (it->second == idx || nodes[it->second].closed)) {continue;}

      const Piece pc{pr.kappa, pr.length};
      double g = n.g + ctx.junctionCost(n.dir != 0 ? &incoming : nullptr, pc) +
        ctx.motionCost(pr.dir, tier.step, pr.kappa, switched || n.dir == 0 ? 0.0 : n.seg_len);
      if (it != index.end() && g >= nodes[it->second].g - 1e-9) {continue;}

      bool hit = false;
      const double ds = tier.step / static_cast<double>(pr.samples.size());
      for (const auto & smp : pr.samples) {
        const double qx = n.x + c * smp[0] - s * smp[1], qy = n.y + s * smp[0] + c * smp[1];
        const double qc = c * smp[2] - s * smp[3], qs = s * smp[2] + c * smp[3];
        if (ctx.collides(qx, qy, qc, qs)) {
          hit = true;
          break;
        }
        g += ctx.clearanceCost(qx, qy, qc, qs, ds);
      }
      if (hit) {continue;}
      if (it != index.end() && g >= nodes[it->second].g - 1e-9) {continue;}
      const double h = heuristic(x, y, yaw);
      if (!std::isfinite(h)) {continue;}

      Node m{};
      m.x = x;
      m.y = y;
      m.yaw = yaw;
      m.g = g;
      m.h = h;
      m.f = g + P.heuristic_weight * h;
      m.parent = idx;
      m.dir = static_cast<int8_t>(pr.dir);
      m.kappa = static_cast<float>(pr.kappa);
      m.len = static_cast<float>(pr.length);
      m.seg_len = static_cast<float>(switched || n.dir == 0 ? tier.step : n.seg_len + tier.step);
      m.cusps = static_cast<int16_t>(n.cusps + (switched ? 1 : 0));
      m.closed = false;
      int32_t target;
      if (it != index.end()) {
        target = it->second;
        nodes[target] = m;
      } else {
        target = static_cast<int32_t>(nodes.size());
        nodes.push_back(m);
        index.emplace(key, target);
      }
      open.emplace(m.f, target);
    }
  }
  stats.expansions += expansions;

  if (best.node < 0) {
    exhausted = !timed_out && expansions <= P.max_expansions;
    why = timed_out ? "time budget exhausted" :
      (exhausted ? "search space exhausted (no path)" : "expansion limit reached");
    return false;
  }
  std::vector<Piece> rev;
  for (int32_t i = best.node; nodes[i].parent >= 0; i = nodes[i].parent) {
    rev.push_back({nodes[i].kappa, nodes[i].len});
  }
  out.start = ctx.start;
  out.pieces.assign(rev.rbegin(), rev.rend());
  out.pieces.insert(out.pieces.end(), best.tail.begin(), best.tail.end());
  mergePieces(out.pieces);
  stats.cost = best.cost;
  return true;
}

// Replaces stretches of the path by cheaper collision-free Reeds-Shepp words.
void Planner::smooth(Context & ctx, Path & path) const
{
  const auto t0 = Clock::now();
  auto & pcs = path.pieces;
  std::vector<Pose2D> wp;
  std::vector<double> clear;
  auto rebuild = [&]() {
      const size_t n = pcs.size();
      wp.assign(n + 1, path.start);
      clear.assign(n, 0.0);
      for (size_t k = 0; k < n; ++k) {ctx.sweep(wp[k], pcs[k], false, clear[k], wp[k + 1]);}
    };
  auto sum = [](const std::vector<double> & v, size_t a, size_t b) {
      double t = 0.0;
      for (size_t k = a; k < b; ++k) {t += v[k];}
      return t;
    };
  rebuild();
  double current = ctx.sequenceCost(0, 0.0, nullptr, pcs) + sum(clear, 0, clear.size());
  std::vector<rs::RsPath> words;
  size_t i = 0;
  while (i + 2 <= pcs.size() && secondsSince(t0) < params_.smooth_time_budget) {
    bool replaced = false;
    for (size_t j = pcs.size(); j >= i + 2 && !replaced; --j) {
      const std::vector<Piece> section(pcs.begin() + i, pcs.begin() + j);
      const double old_section = ctx.sequenceCost(0, 0.0, nullptr, section) + sum(clear, i, j);
      if (rs::distance(wp[i], wp[j], ctx.rmin) >= old_section) {continue;}
      const double clear_rest = sum(clear, 0, i) + sum(clear, j, clear.size());
      for (double scale : params_.rs_radius_scales) {
        const double R = ctx.rmin * scale;
        rs::candidates(wp[i], wp[j], R, words);
        std::sort(words.begin(), words.end(), [](const rs::RsPath & a, const rs::RsPath & b) {
            return a.total < b.total;
          });
        for (size_t w = 0; w < words.size() && w < 3 && !replaced; ++w) {
          std::vector<Piece> q;
          rs::appendPieces(words[w], R, q);
          mergePieces(q);
          if (q.empty()) {continue;}
          bool gears_ok = true;
          for (const auto & pc : q) {gears_ok &= params_.allow_reverse || pc.length >= 0.0;}
          std::vector<Piece> candidate(pcs.begin(), pcs.begin() + i);
          candidate.insert(candidate.end(), q.begin(), q.end());
          candidate.insert(candidate.end(), pcs.begin() + j, pcs.end());
          if (!gears_ok || !ctx.segmentsValid(0, 0.0, 0, candidate, true)) {continue;}
          double total = ctx.sequenceCost(0, 0.0, nullptr, candidate) + clear_rest;
          if (total >= current - 1e-3) {continue;}
          Pose2D p = wp[i];
          bool ok = true;
          for (const auto & pc : q) {
            double c;
            if (!ctx.sweep(p, pc, true, c, p)) {
              ok = false;
              break;
            }
            total += c;
          }
          if (!ok || total >= current - 1e-3) {continue;}
          pcs.swap(candidate);
          mergePieces(pcs);
          rebuild();
          current = ctx.sequenceCost(0, 0.0, nullptr, pcs) + sum(clear, 0, clear.size());
          replaced = true;
        }
        if (replaced) {break;}
      }
    }
    if (!replaced) {++i;}
  }
}

PlanResult Planner::plan(const Pose2D & start_in, const Pose2D & goal_in)
{
  const auto t0 = Clock::now();
  PlanResult result;
  const PlannerParams & P = params_;
  auto finish = [&](bool ok, const std::string & msg) {
      result.success = ok;
      result.message = msg;
      result.stats.time_ms = 1e3 * secondsSince(t0);
      return result;
    };
  if (!map_) {return finish(false, "no map");}
  const Pose2D start{start_in.x, start_in.y, normalizeAngle(start_in.yaw)};
  const Pose2D goal{goal_in.x, goal_in.y, normalizeAngle(goal_in.yaw)};
  const GridMap & base = map_->grid;
  CollisionChecker base_checker(&base, vehicle_);
  if (base_checker.collides(start, 0.0)) {return finish(false, "start pose is in collision");}
  if (base_checker.collides(goal, 0.0)) {return finish(false, "goal pose is in collision");}
  if (std::hypot(goal.x - start.x, goal.y - start.y) < P.goal_tolerance_xy &&
    std::fabs(normalizeAngle(goal.yaw - start.yaw)) < P.goal_tolerance_yaw)
  {
    result.path.start = start;
    result.stats.tier = 0;
    return finish(true, "already at the goal");
  }

  // Parking bays: the bay holding the goal is the target. The first tier keeps
  // out of every other empty bay (except ones the start or goal already
  // overlaps, and ones within bay_unlock_distance of the target); later tiers may use them.
  int arrival = P.arrival_direction;
  GridMap transit;
  bool has_transit = false;
  if (!map_->spaces.empty()) {
    const Polygon start_body = bodyPolygon(start, vehicle_);
    const Polygon goal_body = bodyPolygon(goal, vehicle_);
    const double gcx = goal.x + vehicle_.centerOffset() * std::cos(goal.yaw);
    const double gcy = goal.y + vehicle_.centerOffset() * std::sin(goal.yaw);
    int target = -1;
    for (size_t k = 0; k < map_->spaces.size(); ++k) {
      if (!map_->spaces[k].occupied && pointInPolygon(gcx, gcy, map_->spaces[k].polygon)) {
        target = static_cast<int>(k);
      }
    }
    if (target >= 0 && map_->spaces[target].arrival_direction != 0) {
      arrival = map_->spaces[target].arrival_direction;
    }
    transit = base;
    for (size_t k = 0; k < map_->spaces.size(); ++k) {
      const auto & sp = map_->spaces[k];
      if (sp.occupied || static_cast<int>(k) == target) {continue;}
      if (convexOverlap(sp.polygon, start_body) || convexOverlap(sp.polygon, goal_body)) {continue;}
      if (target >= 0 && polygonDistance(sp.polygon, map_->spaces[target].polygon) < P.bay_unlock_distance) {
        continue;
      }
      transit.fillPolygon(sp.polygon, 1);
      has_transit = true;
    }
    if (has_transit) {transit.finalize();}
  }

  // Fail fast when no body-centre route exists even with zero margin.
  const double hw = 0.5 * vehicle_.width;
  const double off = vehicle_.centerOffset();
  auto centre = [off](const Pose2D & p) {
      return std::array<double, 2>{p.x + off * std::cos(p.yaw), p.y + off * std::sin(p.yaw)};
    };
  {
    HolonomicHeuristic reach;
    const auto gc = centre(goal), sc = centre(start);
    reach.compute(base, gc[0], gc[1], hw, 0.1);
    if (!std::isfinite(reach.at(sc[0], sc[1]))) {
      return finish(false, "goal unreachable: no free corridor wide enough for the truck");
    }
  }

  const double step0 = P.primitive_length > 0.0 ? P.primitive_length :
    std::max({1.5 * P.xy_resolution, 1.05 * vehicle_.minTurningRadius() * kTwoPi / P.yaw_bins, 0.2});
  const double scale = std::clamp(P.fallback_margin_scale, 0.0, 1.0);
  std::vector<Tier> tiers;
  tiers.push_back({has_transit ? &transit : &base, P.xy_resolution, P.yaw_bins, step0, P.steer_samples,
      P.collision_margin, false, 0.4});
  tiers.push_back({&base, 0.5 * P.xy_resolution, 2 * P.yaw_bins, std::max(0.6 * step0, 0.12),
      P.steer_samples + 2, P.collision_margin, false, 0.6});
  if (scale < 1.0) {
    tiers.push_back({&base, 0.5 * P.xy_resolution, 2 * P.yaw_bins, std::max(0.6 * step0, 0.12),
        P.steer_samples + 2, scale * P.collision_margin, true, 1.0});
  }

  // Search from the more constrained end first: Reeds-Shepp shots into open
  // space succeed early, the cramped end gets the systematic search.
  const bool goal_first = base_checker.lateralClearance(goal.x, goal.y, std::cos(goal.yaw),
      std::sin(goal.yaw), 0.0) <
    base_checker.lateralClearance(start.x, start.y, std::cos(start.yaw), std::sin(start.yaw), 0.0);

  auto make_context = [&](Context & ctx, const Tier & tier, bool goal_out) {
      ctx.P = &P;
      ctx.grid = tier.grid;
      ctx.checker = std::make_unique<CollisionChecker>(tier.grid, vehicle_);
      ctx.start = goal_out ? goal : start;
      ctx.goal = goal_out ? start : goal;
      ctx.margin = tier.margin;
      ctx.relax_r = P.relaxed_margin_radius;
      ctx.gear_sign = goal_out ? -1 : 1;
      ctx.first_dir = goal_out ? -arrival : 0;
      ctx.last_dir = goal_out ? 0 : arrival;
      ctx.tolerance_goal = !goal_out;
      ctx.kmax = vehicle_.maxCurvature();
      ctx.rmin = vehicle_.minTurningRadius();
      auto largest_free = [&](const Pose2D & p) {
          for (double m : {tier.margin, 0.75 * tier.margin, 0.5 * tier.margin, 0.25 * tier.margin, 0.01, 0.0}) {
            if (!ctx.checker->collides(p, m)) {return m;}
          }
          return -1.0;
        };
      // The last tier lets the margin fall to 1 cm at the endpoints so a pose
      // that fits the margin but is wedged (no free motion out of it) can be used.
      ctx.start_margin = largest_free(ctx.start);
      ctx.goal_margin = largest_free(ctx.goal);
      if (tier.ramp_endpoints) {
        ctx.start_margin = std::min(ctx.start_margin, 0.01);
        ctx.goal_margin = std::min(ctx.goal_margin, 0.01);
      }
      return ctx.start_margin >= 0.0 && ctx.goal_margin >= 0.0;
    };
  // A pose wedged so tightly that no short motion out of it is free cannot be
  // left (or reached) on this tier.
  auto mobile = [&](const Context & ctx, const Pose2D & p, double step) {
      for (int dir : {1, -1}) {
        for (double k : {-1.0, -0.5, 0.0, 0.5, 1.0}) {
          bool free = true;
          for (int i = 1; i <= 4 && free; ++i) {
            free = !ctx.collides(advance(p, k * ctx.kmax, dir * step * i / 4));
          }
          if (free) {return true;}
        }
      }
      return false;
    };

  std::string last_why;
  for (size_t t = 0; t < tiers.size(); ++t) {
    const Tier & tier = tiers[t];
    const double tier_left = P.time_budget - secondsSince(t0);
    if (tier_left <= 0.0) {
      last_why = "time budget exhausted";
      break;
    }
    const auto tier_end = Clock::now() + std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double>(tier_left * tier.time_share));
    for (int k = 0; k < 2; ++k) {
      const bool goal_out = (k == 0) == goal_first;
      Context ctx;
      if (!make_context(ctx, tier, goal_out)) {
        last_why = "tier " + std::to_string(t) + ": start or goal inside a blocked bay";
        continue;
      }
      if (!mobile(ctx, ctx.start, tier.step) || !mobile(ctx, ctx.goal, tier.step)) {
        last_why = "tier " + std::to_string(t) + ": start or goal is wedged at this margin";
        break;
      }
      const auto root = centre(ctx.goal);
      ctx.holo.compute(*tier.grid, root[0], root[1],
        hw + std::min({ctx.margin, ctx.start_margin, ctx.goal_margin}), 0.1);
      // The first direction gets half of the tier's time, the second the rest.
      ctx.deadline = k == 0 ? Clock::now() + (tier_end - Clock::now()) / 2 : tier_end;

      Path path;
      std::string why;
      bool exhausted = false;
      ++result.stats.attempts;
      const bool found = searchTier(ctx, tier, path, result.stats, why, exhausted);
      if (!found) {
        last_why = "tier " + std::to_string(t) + (goal_out ? " goal-out: " : ": ") + why;
        // Car motions are reversible: if one end's reachable set is exhausted on
        // this lattice, searching from the other end will not succeed either.
        if (exhausted) {break;}
        continue;
      }
      if (goal_out) {
        Path real;
        real.start = start;
        for (auto it = path.pieces.rbegin(); it != path.pieces.rend(); ++it) {
          real.pieces.push_back({it->kappa, -it->length});
        }
        path = real;
      }
      Context fwd;
      make_context(fwd, tier, false);
      const Path raw = path;
      if (P.smooth) {smooth(fwd, path);}
      auto dense_ok = [&](const Path & candidate) {
          Pose2D p = candidate.start;
          for (const auto & pc : candidate.pieces) {
            const int n = std::max(1, static_cast<int>(std::ceil(std::fabs(pc.length) / 0.02)));
            for (int i = 1; i <= n; ++i) {
              const Pose2D q = advance(p, pc.kappa, pc.length * i / n);
              if (fwd.checker->collides(q, fwd.marginAt(q.x, q.y))) {return false;}
            }
            p = advance(p, pc.kappa, pc.length);
          }
          const Pose2D e = candidate.end();
          return std::hypot(e.x - goal.x, e.y - goal.y) < P.goal_tolerance_xy + 1e-6 &&
                 std::fabs(normalizeAngle(e.yaw - goal.yaw)) < P.goal_tolerance_yaw + 1e-6;
        };
      if (!dense_ok(path)) {
        path = raw;
        if (!dense_ok(path)) {
          last_why = "tier " + std::to_string(t) + ": result failed dense validation";
          continue;
        }
      }
      result.path = path;
      result.stats.tier = static_cast<int>(t);
      result.stats.goal_out = goal_out;
      result.stats.margin_used = std::min({fwd.margin, fwd.start_margin, fwd.goal_margin});
      std::string msg = "ok";
      if (t > 0) {msg += " (fallback tier " + std::to_string(t) + ")";}
      if (fwd.margin < P.collision_margin - 1e-9) {
        msg += ", margin " + std::to_string(fwd.margin).substr(0, 4) + " m";
      }
      if (result.stats.margin_used < fwd.margin - 1e-9) {
        msg += ", reduced to " + std::to_string(result.stats.margin_used).substr(0, 4) +
          " m near the start/goal";
      }
      return finish(true, msg);
    }
  }
  return finish(false, last_why.empty() ? "no path" : last_why);
}

}  // namespace hybrid_astar_truck_planner
