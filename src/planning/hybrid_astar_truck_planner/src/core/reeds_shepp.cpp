// Formulas follow OMPL's ReedsSheppStateSpace (which fixes the typos in the
// paper), restructured to emit every candidate instead of keeping the minimum.
#include "hybrid_astar_truck_planner/reeds_shepp.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hybrid_astar_truck_planner
{
namespace rs
{
namespace
{

constexpr double kZero = 10.0 * std::numeric_limits<double>::epsilon();
constexpr Seg L = Seg::kLeft;
constexpr Seg R = Seg::kRight;
constexpr Seg S = Seg::kStraight;
constexpr Seg N = Seg::kNop;

const Seg kTypes[18][5] = {
  {L, R, L, N, N}, {R, L, R, N, N}, {L, R, L, R, N}, {R, L, R, L, N}, {L, R, S, L, N},
  {R, L, S, R, N}, {L, S, R, L, N}, {R, S, L, R, N}, {L, R, S, R, N}, {R, L, S, L, N},
  {R, S, R, L, N}, {L, S, L, R, N}, {L, S, R, N, N}, {R, S, L, N, N}, {L, S, L, N, N},
  {R, S, R, N, N}, {L, R, S, L, R}, {R, L, S, R, L}};

inline double mod2pi(double x)
{
  double v = std::fmod(x, kTwoPi);
  if (v < -kPi) {
    v += kTwoPi;
  } else if (v > kPi) {
    v -= kTwoPi;
  }
  return v;
}

inline void polar(double x, double y, double & r, double & theta)
{
  r = std::sqrt(x * x + y * y);
  theta = std::atan2(y, x);
}

inline void tauOmega(
  double u, double v, double xi, double eta, double phi, double & tau, double & omega)
{
  const double delta = mod2pi(u - v);
  const double A = std::sin(u) - std::sin(delta);
  const double B = std::cos(u) - std::cos(delta) - 1.0;
  const double t1 = std::atan2(eta * A - xi * B, xi * A + eta * B);
  const double t2 = 2.0 * (std::cos(delta) - std::cos(v) - std::cos(u)) + 3.0;
  tau = (t2 < 0) ? mod2pi(t1 + kPi) : mod2pi(t1);
  omega = mod2pi(tau - u + v - phi);
}

// 8.1
inline bool LpSpLp(double x, double y, double phi, double & t, double & u, double & v)
{
  polar(x - std::sin(phi), y - 1.0 + std::cos(phi), u, t);
  if (t >= -kZero) {
    v = mod2pi(phi - t);
    if (v >= -kZero) {return true;}
  }
  return false;
}

// 8.2
inline bool LpSpRp(double x, double y, double phi, double & t, double & u, double & v)
{
  double t1, u1;
  polar(x + std::sin(phi), y - 1.0 - std::cos(phi), u1, t1);
  u1 = u1 * u1;
  if (u1 >= 4.0) {
    u = std::sqrt(u1 - 4.0);
    const double theta = std::atan2(2.0, u);
    t = mod2pi(t1 + theta);
    v = mod2pi(t - phi);
    return t >= -kZero && v >= -kZero;
  }
  return false;
}

// 8.3 / 8.4
inline bool LpRmL(double x, double y, double phi, double & t, double & u, double & v)
{
  const double xi = x - std::sin(phi), eta = y - 1.0 + std::cos(phi);
  double u1, theta;
  polar(xi, eta, u1, theta);
  if (u1 <= 4.0) {
    u = -2.0 * std::asin(0.25 * u1);
    t = mod2pi(theta + 0.5 * u + kPi);
    v = mod2pi(phi - t + u);
    return t >= -kZero && u <= kZero;
  }
  return false;
}

// 8.7
inline bool LpRupLumRm(double x, double y, double phi, double & t, double & u, double & v)
{
  const double xi = x + std::sin(phi), eta = y - 1.0 - std::cos(phi);
  const double rho = 0.25 * (2.0 + std::sqrt(xi * xi + eta * eta));
  if (rho <= 1.0) {
    u = std::acos(rho);
    tauOmega(u, -u, xi, eta, phi, t, v);
    return t >= -kZero && v <= kZero;
  }
  return false;
}

// 8.8
inline bool LpRumLumRp(double x, double y, double phi, double & t, double & u, double & v)
{
  const double xi = x + std::sin(phi), eta = y - 1.0 - std::cos(phi);
  const double rho = (20.0 - xi * xi - eta * eta) / 16.0;
  if (rho >= 0.0 && rho <= 1.0) {
    u = -std::acos(rho);
    if (u >= -0.5 * kPi) {
      tauOmega(u, u, xi, eta, phi, t, v);
      return t >= -kZero && v >= -kZero;
    }
  }
  return false;
}

// 8.9
inline bool LpRmSmLm(double x, double y, double phi, double & t, double & u, double & v)
{
  const double xi = x - std::sin(phi), eta = y - 1.0 + std::cos(phi);
  double rho, theta;
  polar(xi, eta, rho, theta);
  if (rho >= 2.0) {
    const double r = std::sqrt(rho * rho - 4.0);
    u = 2.0 - r;
    t = mod2pi(theta + std::atan2(r, -2.0));
    v = mod2pi(phi - 0.5 * kPi - t);
    return t >= -kZero && u <= kZero && v <= kZero;
  }
  return false;
}

// 8.10
inline bool LpRmSmRm(double x, double y, double phi, double & t, double & u, double & v)
{
  const double xi = x + std::sin(phi), eta = y - 1.0 - std::cos(phi);
  double rho, theta;
  polar(-eta, xi, rho, theta);
  if (rho >= 2.0) {
    t = theta;
    u = 2.0 - rho;
    v = mod2pi(t + 0.5 * kPi - phi);
    return t >= -kZero && u <= kZero && v <= kZero;
  }
  return false;
}

// 8.11
inline bool LpRmSLmRp(double x, double y, double phi, double & t, double & u, double & v)
{
  const double xi = x + std::sin(phi), eta = y - 1.0 - std::cos(phi);
  double rho, theta;
  polar(xi, eta, rho, theta);
  if (rho >= 2.0) {
    u = 4.0 - std::sqrt(rho * rho - 4.0);
    if (u <= kZero) {
      t = mod2pi(std::atan2((4.0 - u) * xi - 2.0 * eta, -2.0 * xi + (u - 4.0) * eta));
      v = mod2pi(t - phi);
      return t >= -kZero && v >= -kZero;
    }
  }
  return false;
}

// Calls emit(type_index, l0..l4) for every valid word.
template<class Emit>
void enumerate(double x, double y, double phi, Emit && emit)
{
  double t, u, v;
  const double hp = 0.5 * kPi;
  // CSC
  if (LpSpLp(x, y, phi, t, u, v)) {emit(14, t, u, v, 0, 0);}
  if (LpSpLp(-x, y, -phi, t, u, v)) {emit(14, -t, -u, -v, 0, 0);}
  if (LpSpLp(x, -y, -phi, t, u, v)) {emit(15, t, u, v, 0, 0);}
  if (LpSpLp(-x, -y, phi, t, u, v)) {emit(15, -t, -u, -v, 0, 0);}
  if (LpSpRp(x, y, phi, t, u, v)) {emit(12, t, u, v, 0, 0);}
  if (LpSpRp(-x, y, -phi, t, u, v)) {emit(12, -t, -u, -v, 0, 0);}
  if (LpSpRp(x, -y, -phi, t, u, v)) {emit(13, t, u, v, 0, 0);}
  if (LpSpRp(-x, -y, phi, t, u, v)) {emit(13, -t, -u, -v, 0, 0);}
  // CCC
  if (LpRmL(x, y, phi, t, u, v)) {emit(0, t, u, v, 0, 0);}
  if (LpRmL(-x, y, -phi, t, u, v)) {emit(0, -t, -u, -v, 0, 0);}
  if (LpRmL(x, -y, -phi, t, u, v)) {emit(1, t, u, v, 0, 0);}
  if (LpRmL(-x, -y, phi, t, u, v)) {emit(1, -t, -u, -v, 0, 0);}
  const double xb = x * std::cos(phi) + y * std::sin(phi);
  const double yb = x * std::sin(phi) - y * std::cos(phi);
  if (LpRmL(xb, yb, phi, t, u, v)) {emit(0, v, u, t, 0, 0);}
  if (LpRmL(-xb, yb, -phi, t, u, v)) {emit(0, -v, -u, -t, 0, 0);}
  if (LpRmL(xb, -yb, -phi, t, u, v)) {emit(1, v, u, t, 0, 0);}
  if (LpRmL(-xb, -yb, phi, t, u, v)) {emit(1, -v, -u, -t, 0, 0);}
  // CCCC
  if (LpRupLumRm(x, y, phi, t, u, v)) {emit(2, t, u, -u, v, 0);}
  if (LpRupLumRm(-x, y, -phi, t, u, v)) {emit(2, -t, -u, u, -v, 0);}
  if (LpRupLumRm(x, -y, -phi, t, u, v)) {emit(3, t, u, -u, v, 0);}
  if (LpRupLumRm(-x, -y, phi, t, u, v)) {emit(3, -t, -u, u, -v, 0);}
  if (LpRumLumRp(x, y, phi, t, u, v)) {emit(2, t, u, u, v, 0);}
  if (LpRumLumRp(-x, y, -phi, t, u, v)) {emit(2, -t, -u, -u, -v, 0);}
  if (LpRumLumRp(x, -y, -phi, t, u, v)) {emit(3, t, u, u, v, 0);}
  if (LpRumLumRp(-x, -y, phi, t, u, v)) {emit(3, -t, -u, -u, -v, 0);}
  // CCSC
  if (LpRmSmLm(x, y, phi, t, u, v)) {emit(4, t, -hp, u, v, 0);}
  if (LpRmSmLm(-x, y, -phi, t, u, v)) {emit(4, -t, hp, -u, -v, 0);}
  if (LpRmSmLm(x, -y, -phi, t, u, v)) {emit(5, t, -hp, u, v, 0);}
  if (LpRmSmLm(-x, -y, phi, t, u, v)) {emit(5, -t, hp, -u, -v, 0);}
  if (LpRmSmRm(x, y, phi, t, u, v)) {emit(8, t, -hp, u, v, 0);}
  if (LpRmSmRm(-x, y, -phi, t, u, v)) {emit(8, -t, hp, -u, -v, 0);}
  if (LpRmSmRm(x, -y, -phi, t, u, v)) {emit(9, t, -hp, u, v, 0);}
  if (LpRmSmRm(-x, -y, phi, t, u, v)) {emit(9, -t, hp, -u, -v, 0);}
  if (LpRmSmLm(xb, yb, phi, t, u, v)) {emit(6, v, u, -hp, t, 0);}
  if (LpRmSmLm(-xb, yb, -phi, t, u, v)) {emit(6, -v, -u, hp, -t, 0);}
  if (LpRmSmLm(xb, -yb, -phi, t, u, v)) {emit(7, v, u, -hp, t, 0);}
  if (LpRmSmLm(-xb, -yb, phi, t, u, v)) {emit(7, -v, -u, hp, -t, 0);}
  if (LpRmSmRm(xb, yb, phi, t, u, v)) {emit(10, v, u, -hp, t, 0);}
  if (LpRmSmRm(-xb, yb, -phi, t, u, v)) {emit(10, -v, -u, hp, -t, 0);}
  if (LpRmSmRm(xb, -yb, -phi, t, u, v)) {emit(11, v, u, -hp, t, 0);}
  if (LpRmSmRm(-xb, -yb, phi, t, u, v)) {emit(11, -v, -u, hp, -t, 0);}
  // CCSCC
  if (LpRmSLmRp(x, y, phi, t, u, v)) {emit(16, t, -hp, u, -hp, v);}
  if (LpRmSLmRp(-x, y, -phi, t, u, v)) {emit(16, -t, hp, -u, hp, -v);}
  if (LpRmSLmRp(x, -y, -phi, t, u, v)) {emit(17, t, -hp, u, -hp, v);}
  if (LpRmSLmRp(-x, -y, phi, t, u, v)) {emit(17, -t, hp, -u, hp, -v);}
}

inline void toLocal(const Pose2D & a, const Pose2D & b, double radius, double & x, double & y, double & phi)
{
  const double dx = b.x - a.x, dy = b.y - a.y;
  const double c = std::cos(a.yaw), s = std::sin(a.yaw);
  x = (c * dx + s * dy) / radius;
  y = (-s * dx + c * dy) / radius;
  phi = normalizeAngle(b.yaw - a.yaw);
}

}  // namespace

void allPaths(double x, double y, double phi, std::vector<RsPath> & out)
{
  out.clear();
  enumerate(
    x, y, phi, [&out](int type, double a, double b, double c, double d, double e) {
      RsPath p;
      const double l[5] = {a, b, c, d, e};
      for (int i = 0; i < 5; ++i) {
        p.type[i] = kTypes[type][i];
        p.len[i] = p.type[i] == Seg::kNop ? 0.0 : l[i];
        p.total += std::fabs(p.len[i]);
      }
      out.push_back(p);
    });
}

double shortestLength(double x, double y, double phi)
{
  double best = std::numeric_limits<double>::infinity();
  enumerate(
    x, y, phi, [&best](int, double a, double b, double c, double d, double e) {
      best = std::min(best, std::fabs(a) + std::fabs(b) + std::fabs(c) + std::fabs(d) + std::fabs(e));
    });
  return best;
}

void candidates(const Pose2D & from, const Pose2D & to, double radius, std::vector<RsPath> & out)
{
  double x, y, phi;
  toLocal(from, to, radius, x, y, phi);
  allPaths(x, y, phi, out);
}

double distance(const Pose2D & from, const Pose2D & to, double radius)
{
  double x, y, phi;
  toLocal(from, to, radius, x, y, phi);
  return radius * shortestLength(x, y, phi);
}

void appendPieces(const RsPath & path, double radius, std::vector<Piece> & out)
{
  for (int i = 0; i < 5; ++i) {
    if (path.type[i] == Seg::kNop || std::fabs(path.len[i]) < 1e-9) {continue;}
    Piece pc;
    pc.length = path.len[i] * radius;
    pc.kappa = path.type[i] == Seg::kLeft ? 1.0 / radius :
      (path.type[i] == Seg::kRight ? -1.0 / radius : 0.0);
    out.push_back(pc);
  }
}

}  // namespace rs
}  // namespace hybrid_astar_truck_planner
