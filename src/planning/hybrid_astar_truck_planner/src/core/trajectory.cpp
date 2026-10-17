#include "hybrid_astar_truck_planner/trajectory.hpp"

#include <algorithm>
#include <cmath>

namespace hybrid_astar_truck_planner
{

std::vector<TrajectoryPoint> buildTrajectory(
  const Path & path, const VehicleParams & vehicle, const SpeedParams & sp,
  const std::function<double(const Pose2D &)> & clearance)
{
  std::vector<TrajectoryPoint> out;
  const auto & pcs = path.pieces;
  if (pcs.empty()) {return out;}

  // Group pieces into gear segments and sample each one exactly.
  size_t k = 0;
  Pose2D pose = path.start;
  double s_total = 0.0;
  while (k < pcs.size()) {
    const int dir = pcs[k].length >= 0.0 ? 1 : -1;
    size_t e = k;
    while (e < pcs.size() && (pcs[e].length >= 0.0 ? 1 : -1) == dir) {++e;}

    std::vector<TrajectoryPoint> seg;
    TrajectoryPoint p0;
    p0.x = pose.x;
    p0.y = pose.y;
    p0.yaw = pose.yaw;
    p0.curvature = pcs[k].kappa;
    p0.direction = static_cast<int8_t>(dir);
    p0.s = s_total;
    seg.push_back(p0);
    for (size_t m = k; m < e; ++m) {
      const Piece & pc = pcs[m];
      const double L = std::fabs(pc.length);
      const int n = std::max(1, static_cast<int>(std::ceil(L / sp.resolution - 1e-9)));
      for (int i = 1; i <= n; ++i) {
        const Pose2D q = advance(pose, pc.kappa, pc.length * i / n);
        TrajectoryPoint tp;
        tp.x = q.x;
        tp.y = q.y;
        tp.yaw = q.yaw;
        // A point on a piece boundary takes the curvature of the piece ahead.
        tp.curvature = (i == n && m + 1 < e) ? pcs[m + 1].kappa : pc.kappa;
        tp.direction = static_cast<int8_t>(dir);
        tp.s = seg.back().s + L / n;
        seg.push_back(tp);
      }
      pose = advance(pose, pc.kappa, pc.length);
    }
    s_total = seg.back().s;

    // Speed: caps, then acceleration and braking passes. Zero at the segment end.
    const size_t n = seg.size();
    const double vmax = dir > 0 ? sp.max_speed_forward : sp.max_speed_reverse;
    std::vector<double> cap(n, vmax), delta(n);
    for (size_t i = 0; i < n; ++i) {
      delta[i] = std::atan(vehicle.wheelbase * seg[i].curvature);
      seg[i].steering = delta[i];
      if (std::fabs(seg[i].curvature) > 1e-6) {
        cap[i] = std::min(cap[i], std::sqrt(sp.max_lateral_accel / std::fabs(seg[i].curvature)));
      }
      // Slower near obstacles: tracking error from actuator lag grows with speed.
      if (clearance && sp.slow_clearance > 0.0) {
        const double c = std::max(0.0, clearance(Pose2D{seg[i].x, seg[i].y, seg[i].yaw}));
        if (c < sp.slow_clearance) {
          const double slow = std::min(sp.slow_speed, vmax);
          cap[i] = std::min(cap[i], slow + (vmax - slow) * c / sp.slow_clearance);
        }
      }
    }
    if (sp.max_steer_rate > 0.0 && sp.steer_window > 0.0) {
      // The tire angle may need to change by up to dmax within half a window either
      // side; at speed v that takes (window / 2) / v seconds of travel.
      size_t lo = 0, hi = 0;
      for (size_t i = 0; i < n; ++i) {
        while (seg[i].s - seg[lo].s > 0.5 * sp.steer_window) {++lo;}
        while (hi + 1 < n && seg[hi + 1].s - seg[i].s <= 0.5 * sp.steer_window) {++hi;}
        double dmax = 0.0;
        for (size_t j = lo; j <= hi; ++j) {dmax = std::max(dmax, std::fabs(delta[j] - delta[i]));}
        if (dmax > 1e-6) {cap[i] = std::min(cap[i], sp.max_steer_rate * 0.5 * sp.steer_window / dmax);}
      }
    }
    std::vector<double> v(n, 0.0);
    v[0] = 0.0;
    for (size_t i = 1; i < n; ++i) {
      const double ds = seg[i].s - seg[i - 1].s;
      v[i] = std::min(cap[i], std::sqrt(v[i - 1] * v[i - 1] + 2.0 * sp.max_accel * ds));
    }
    v[n - 1] = 0.0;
    for (size_t i = n - 1; i-- > 0;) {
      const double ds = seg[i + 1].s - seg[i].s;
      v[i] = std::min(v[i], std::sqrt(v[i + 1] * v[i + 1] + 2.0 * sp.max_decel * ds));
    }
    for (size_t i = 0; i + 1 < n; ++i) {v[i] = std::max(v[i], std::min(sp.min_speed, vmax));}
    v[n - 1] = 0.0;
    for (size_t i = 0; i < n; ++i) {seg[i].velocity = dir * v[i];}

    // Append; the first point of a later segment is the previous cusp point.
    const size_t first = out.empty() ? 0 : 1;
    for (size_t i = first; i < n; ++i) {out.push_back(seg[i]);}
    k = e;
  }

  // Time stamps. A stop at a cusp costs the time to brake from and accelerate to min_speed.
  out[0].t = 0.0;
  for (size_t i = 1; i < out.size(); ++i) {
    const double ds = out[i].s - out[i - 1].s;
    const double vm = 0.5 * (std::fabs(out[i].velocity) + std::fabs(out[i - 1].velocity));
    out[i].t = out[i - 1].t + ds / std::max(vm, 0.5 * sp.min_speed);
  }
  return out;
}

std::vector<std::pair<size_t, size_t>> gearSegments(const std::vector<TrajectoryPoint> & traj)
{
  std::vector<std::pair<size_t, size_t>> segs;
  if (traj.empty()) {return segs;}
  size_t first = 0;
  for (size_t i = 1; i < traj.size(); ++i) {
    if (traj[i].direction != traj[i - 1].direction) {
      segs.emplace_back(first, i - 1);
      first = i - 1;
    }
  }
  segs.emplace_back(first, traj.size() - 1);
  return segs;
}

}  // namespace hybrid_astar_truck_planner
