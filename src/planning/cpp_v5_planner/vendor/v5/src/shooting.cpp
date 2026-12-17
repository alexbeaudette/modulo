// Native goal-out shooting port. The bounded damped least-squares optimizer is
// deliberately identified separately from SciPy TRF; candidate acceptance uses
// the shared authoritative physical replay, never optimizer convergence.
#include "v5/planner.hpp"
#include "parallel_connector.hpp"
#include "shooting_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>

namespace v5 {
namespace {
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
bool alive(Deadline deadline) { return !cancellation_requested() && Clock::now() < deadline; }
double clamp(double x, double a, double b) { return std::max(a, std::min(b, x)); }
int fine_step_count(double length,double maximum_step) {
  if(!std::isfinite(length)||!std::isfinite(maximum_step)||length<0||maximum_step<=0)
    throw std::runtime_error("invalid_integration_interval");
  const double requested=std::ceil(length/maximum_step);
  if(!std::isfinite(requested)||requested>=std::numeric_limits<int>::max())
    throw std::runtime_error("integration_step_count_unrepresentable");
  int count=std::max(1,static_cast<int>(requested));
  if(length/count>maximum_step)++count;
  return count;
}
double gamma(const State& s) { return wrap_to_pi(s.psi1 - s.psi2); }
bool same_goal(const State& a, const State& b) {
  return std::hypot(a.x1-b.x1,a.y1-b.y1)<1e-8 &&
         std::abs(wrap_to_pi(a.psi1-b.psi1))<1e-8 &&
         std::abs(wrap_to_pi(a.psi2-b.psi2))<1e-8;
}
const Grid& parking_grid(const Request& r) {
  return r.parking_grid.cells.empty() ? r.physical_grid : r.parking_grid;
}
const Grid& transit_grid(const Request& r) {
  return r.transit_grid.cells.empty() ? r.physical_grid : r.transit_grid;
}
struct Target { State state; int arrival; };
std::vector<Target> targets(const Request& r) {
  std::vector<Target> result;
  std::vector<int> gears = r.goal.arrival_direction == 0 ?
      std::vector<int>{-1,1} : std::vector<int>{r.goal.arrival_direction};
  const int polarities = (!r.goal.nominal_orientation && r.goal.either_yaw) ? 2 : 1;
  for (int polarity=0; polarity<polarities; ++polarity) {
    const double yaw=wrap_to_pi(r.goal.yaw+polarity*pi);
    // Reflect the whole rig's occupied span, not just its heading at a fixed
    // trailer axle. This is exit_library.mirrored_parked_state's construction.
    const auto& g=r.geometry;const double aligned=g.trailer_wheelbase-g.hitch_offset;
    const double rear=std::min(aligned-g.truck_rear_overhang-g.collision_margin,
                               -g.trailer_rear_overhang-g.collision_margin);
    const double front=std::max(aligned+g.truck_wheelbase+g.truck_front_overhang+g.collision_margin,
                                g.trailer_wheelbase+g.trailer_front_overhang+g.collision_margin);
    const double shift=polarity?(rear+front):0;
    const double axle_x=r.goal.origin_x+shift*std::cos(r.goal.yaw);
    const double axle_y=r.goal.origin_y+shift*std::sin(r.goal.yaw);
    State state{axle_x+aligned*std::cos(yaw),axle_y+aligned*std::sin(yaw),yaw,yaw};
    for (int gear:gears) result.push_back({state,gear});
  }
  return result;
}
struct ExitTemplate { std::array<double,3> lengths, steering; };
std::vector<ExitTemplate> templates(const Request& r) {
  std::vector<ExitTemplate> out;
  const double L=r.geometry.trailer_wheelbase;
  const std::vector<double> turn_angles=r.config.agilex_direct_policy?
      r.config.direct_seed_steering_deg:std::vector<double>{20.0,30.0};
  for (double multiple:{0.75,1.25,1.75,2.5}) {
    const double length=multiple*L/3;
    out.push_back({{length,length,length},{0,0,0}});
  }
  for (double side:{1.0,-1.0}) for (double straight:{0.4,0.8,1.2})
    for (double angle:{45.0,70.0,90.0}) for (double steering:turn_angles)
      for (double last:{0.5,1.0,2.0}) {
        const double delta=radians(steering);
        if (delta>r.limits.steering+1e-12) continue;
        out.push_back({{straight*L,radians(angle)*r.geometry.truck_wheelbase/std::tan(delta),last*L},
                       {0,side*delta,0}});
      }
  std::vector<double> counters{0.25,0.5};
  std::vector<double> counter_steers=turn_angles;
  if (r.config.bay_kind=="parallel") {
    counters={0.25,0.5,0.75,1.0,1.5};
    counter_steers={5,10,20,30};
  }
  for (double side:{1.0,-1.0}) for (double turn:{0.25,0.5})
    for (double turn_steer:turn_angles) for (double straight:{0.5,1.0,1.75})
      for (double counter:counters) for (double counter_steer:counter_steers) {
        if (radians(std::max(turn_steer,counter_steer))>r.limits.steering+1e-12) continue;
        out.push_back({{turn*L,straight*L,counter*L},
                       {side*radians(turn_steer),0,-side*radians(counter_steer)}});
      }
  return out;
}

bool screen_exit(const Request& r, const Target& target, const ExitTemplate& t,
                 bool stop, Deadline deadline, Approach& out) {
  State state=target.state;
  double current=0, previous_step=0, next_check=0.5, distance=0;
  const int gear=-target.arrival;
  if (!state_valid(state,r.geometry,parking_grid(r),r.limits)) return false;
  for (int section=0;section<3;++section) {
    if (!alive(deadline)) return false;
    const int count=fine_step_count(t.lengths[section],0.1);
    const double step=t.lengths[section]/count;
    if (stop) current=t.steering[section];
    for (int k=0;k<count;++k) {
      const double bound=previous_step==0 ? step:std::min(previous_step,step);
      current+=clamp(t.steering[section]-current,-r.limits.steering_per_metre*bound,
                                                r.limits.steering_per_metre*bound);
      state=propagate(state,current,gear*step,r.geometry);
      if (std::abs(gamma(state))>r.limits.articulation+1e-12) return false;
      distance+=step;
      previous_step=step;
      if (distance+1e-12>=next_check || k==count-1) {
        if (!state_valid(state,r.geometry,parking_grid(r),r.limits)) return false;
        next_check=distance+0.5;
        if (!alive(deadline)) return false;
      }
    }
  }
  out.state=state; out.steering=current; out.length=distance;
  out.backoff=r.geometry.trailer_wheelbase;
  out.goal_state=target.state; out.arrival_direction=target.arrival;
  out.exit_controls.clear();
  for (int i=0;i<3;++i)
    out.exit_controls.push_back({gear*t.lengths[i],t.steering[i],0,gear,"exit_seed"});
  return true;
}

// Squared Euclidean distance transform, lower envelope of parabolas. Unlike a
// chamfer/Dijkstra field this preserves the Euclidean optimizer guidance used
// by V5's sixteen-point body sampler. It never replaces collision acceptance.
void edt_line(const std::vector<double>& f, std::vector<double>& d) {
  const int n=static_cast<int>(f.size());
  std::vector<int> sites; sites.reserve(n);
  for (int i=0;i<n;++i) if (f[i]<1e29) sites.push_back(i);
  d.assign(n,1e30);
  if (sites.empty()) return;
  std::vector<int> v(n);
  std::vector<double> z(n+1);
  int k=0; v[0]=sites[0]; z[0]=-1e30; z[1]=1e30;
  for (std::size_t si=1;si<sites.size();++si) {
    const int q=sites[si];
    double crossing=0;
    for (;;) {
      const int p=v[k];
      crossing=((f[q]+double(q)*q)-(f[p]+double(p)*p))/(2.0*(q-p));
      if (crossing>z[k] || k==0) break;
      --k;
    }
    ++k;v[k]=q;z[k]=crossing;z[k+1]=1e30;
  }
  k=0;
  for (int q=0;q<n;++q) {
    while (z[k+1]<q) ++k;
    const double delta=q-v[k];d[q]=delta*delta+f[v[k]];
  }
}
struct ClearanceField {
  const Grid& grid;
  std::vector<double> field;
  double cosine,sine;
  explicit ClearanceField(const Grid& g,int threshold,Deadline deadline):grid(g),
      cosine(std::cos(g.origin_yaw)),sine(std::sin(g.origin_yaw)) {
    const std::size_t count=g.cells.size();
    std::array<std::vector<double>,2> distances;
    for (int occupied_target=0;occupied_target<2;++occupied_target) {
      std::vector<double> pass(count),result(count),line,out;
      for (int y=0;y<g.height;++y) {
        if (!alive(deadline)) throw std::runtime_error("deadline");
        line.resize(g.width);
        for (int x=0;x<g.width;++x) {
          const auto value=g.cells[static_cast<std::size_t>(y)*g.width+x];
          const bool occupied=value<0 || value>=threshold;
          line[x]=occupied==(occupied_target!=0) ? 0.0:1e30;
        }
        edt_line(line,out);
        for (int x=0;x<g.width;++x) pass[static_cast<std::size_t>(y)*g.width+x]=out[x];
      }
      for (int x=0;x<g.width;++x) {
        if (!alive(deadline)) throw std::runtime_error("deadline");
        line.resize(g.height);
        for (int y=0;y<g.height;++y) line[y]=pass[static_cast<std::size_t>(y)*g.width+x];
        edt_line(line,out);
        for (int y=0;y<g.height;++y) result[static_cast<std::size_t>(y)*g.width+x]=out[y];
      }
      distances[occupied_target]=std::move(result);
    }
    field.resize(count);
    for (std::size_t i=0;i<count;++i)
      field[i]=g.resolution*(std::sqrt(distances[1][i])-std::sqrt(distances[0][i]));
  }
  double query(double x,double y) const {
    const double dx=x-grid.origin_x,dy=y-grid.origin_y;
    double gx=(cosine*dx+sine*dy)/grid.resolution-0.5;
    double gy=(-sine*dx+cosine*dy)/grid.resolution-0.5;
    if (gx<0||gy<0||gx>grid.width-1||gy>grid.height-1) return -10;
    const int x0=static_cast<int>(gx),y0=static_cast<int>(gy);
    const int x1=std::min(x0+1,grid.width-1),y1=std::min(y0+1,grid.height-1);
    const double tx=gx-x0,ty=gy-y0;
    auto at=[&](int ix,int iy){return field[static_cast<std::size_t>(iy)*grid.width+ix];};
    return (1-tx)*(1-ty)*at(x0,y0)+tx*(1-ty)*at(x1,y0)+(1-tx)*ty*at(x0,y1)+tx*ty*at(x1,y1);
  }
  std::array<std::pair<double,double>,16> points(const State& s,const Geometry& g) const {
    std::array<std::pair<double,double>,16> result;
    std::size_t index=0;
    const auto axle=trailer_axle(s,g);
    const double margin=g.collision_margin;
    auto rectangle=[&](double x,double y,double yaw,double front,double rear,double width) {
      const double c=std::cos(yaw),sn=std::sin(yaw),half=width/2;
      const std::array<std::pair<double,double>,8> local{{
        {front,half},{front,-half},{-rear,-half},{-rear,half},
        {front,0},{(front-rear)/2,-half},{-rear,0},{(front-rear)/2,half}}};
      for (const auto& p:local) {
        result[index++]={x+c*p.first-sn*p.second,y+sn*p.first+c*p.second};
      }
    };
    rectangle(s.x1,s.y1,s.psi1,g.truck_wheelbase+g.truck_front_overhang+margin,
              g.truck_rear_overhang+margin,g.truck_width+2*margin);
    rectangle(axle.first,axle.second,s.psi2,g.trailer_wheelbase+g.trailer_front_overhang+margin,
              g.trailer_rear_overhang+margin,g.trailer_width+2*margin);
    return result;
  }
  void residual(const State& s,const Geometry& g,std::vector<double>& out) const {
    for(const auto& point:points(s,g))
      out.push_back(5.0*std::max(0.35-query(point.first,point.second),0.0));
  }
};

struct TemporalAnchor {int section;double fraction;std::size_t point;};
struct SectionProgress {int section{-1};double start{},end{};};
struct Problem {
  const Request& request;
  State start,goal;
  double initial_steering{},distance_since_switch{};
  int incoming{},arrival{};
  bool prefix{};
  bool parallel_mode{};
  bool reverse_entry{};
  bool ramped() const {
    return parallel_mode || reverse_entry || request.config.direct_section_steering=="ramp";
  }
  std::vector<int> variant_gears,variant_sections;
  std::vector<TemporalAnchor> anchors;
  int sections() const {return variant_sections.empty()?(prefix?6:3):
      std::accumulate(variant_sections.begin(),variant_sections.end(),0);}
  int arrival_sections() const {return variant_sections.empty()?3:variant_sections.back();}
  int prefix_sections() const {return sections()-arrival_sections();}
  int prefix_gear(int section) const {
    if(variant_sections.empty())return -arrival;
    int begin=0;
    for(std::size_t leg=0;leg+1<variant_sections.size();++leg) {
      if(section<begin+variant_sections[leg])return variant_gears[leg];
      begin+=variant_sections[leg];
    }
    throw std::runtime_error("parallel_prefix_section_out_of_range");
  }
  std::string family() const {
    if(!variant_gears.empty()) {
      std::string value;for(int gear:variant_gears)value.push_back(gear>0?'F':'R');return value;
    }
    return prefix ? (arrival<0?"FR":"RF") : (arrival<0?"R":"F");
  }
  void bound(std::vector<double>& x) const {
    const int n=sections();
    for (int i=0;i<n;++i)
      x[i]=clamp(x[i],parallel_mode?0.1:1.0/3.0,parallel_mode?2*request.geometry.trailer_wheelbase:
          (prefix&&i==0)?std::max(60.0,3*request.geometry.trailer_wheelbase):3*request.geometry.trailer_wheelbase);
    for (int i=n;i<2*n;++i) x[i]=clamp(x[i],-request.limits.steering,request.limits.steering);
  }
};
struct Rollout {
  State prefix_end,out_end;
  double prefix_steering{},out_steering{};
  std::vector<State> samples;
  std::vector<Control> prefix_controls,out_controls;
  std::vector<SectionProgress> prefix_progress,out_progress;
  std::vector<State> observations;
};
Rollout rollout(const Problem& p,const std::vector<double>& x,int samples_per_section,bool controls,Deadline deadline,bool fine_residual=false) {
  Rollout out;
  out.observations.resize(p.anchors.size());
  const int n=p.sections(),prefix=p.prefix_sections();
  out.samples.reserve(static_cast<std::size_t>(n)*samples_per_section);
  if(controls) {
    std::size_t prefix_count=0,out_count=0;
    const double maximum_step=std::min(0.1,p.request.limits.replay_resolution);
    for(int i=0;i<n;++i) {
      const auto count=static_cast<std::size_t>(fine_step_count(x[i],maximum_step));
      if(i<prefix)prefix_count+=count;else out_count+=count;
    }
    // Allocation must not consume an unbounded amount of the deadline before
    // the periodic integration checks can run on unusually dense requests.
    out.prefix_controls.reserve(std::min<std::size_t>(prefix_count,100000));
    out.out_controls.reserve(std::min<std::size_t>(out_count,100000));
  }
  auto run=[&](State state,double current,int offset,int count,int gear,bool reversible,std::vector<Control>& destination) {
    double previous_step=0;
    for (int i=offset;i<offset+count;++i) {
      if (!alive(deadline)) throw std::runtime_error("deadline");
      // Retain the reconstruction partition during independent replay. Tiny
      // floating overshoots above its maximum step would otherwise cause an
      // extra subdivision and alter the discrete midpoint inverse map.
      const double maximum_step=(controls||fine_residual)?std::min(0.1,p.request.limits.replay_resolution):
          p.request.config.agilex_direct_policy?p.request.config.direct_residual_step:std::min(0.1,p.request.limits.replay_resolution);
      const int steps=fine_step_count(x[i],maximum_step);
      const double step=x[i]/steps;
      for(std::size_t anchor=0;anchor<p.anchors.size();++anchor)
        if(p.anchors[anchor].section==i&&std::ceil(p.anchors[anchor].fraction*steps-1e-9)==0)
          out.observations[anchor]=state;
      if(!p.ramped())current=x[n+i];
      int sample=0;
      for (int k=0;k<steps;++k) {
        if(p.ramped()) {
          const double bound=reversible&&previous_step>0?std::min(step,previous_step):step;
          const double change=p.request.limits.steering_per_metre*bound;
          current+=clamp(x[n+i]-current,-change,change);
        }
        const int actual_gear=reversible?gear:p.prefix_gear(i);
        state=propagate(state,current,actual_gear*step,p.request.geometry);
        if (controls) {
          destination.push_back({actual_gear*step,current,0,actual_gear,"direct_"+p.family()});
          (reversible?out.out_progress:out.prefix_progress).push_back({i,double(k)/steps,double(k+1)/steps});
        }
        for(std::size_t anchor=0;anchor<p.anchors.size();++anchor)
          if(p.anchors[anchor].section==i&&std::ceil(p.anchors[anchor].fraction*steps-1e-9)==k+1)
            out.observations[anchor]=state;
        previous_step=step;
        while (sample<samples_per_section && k+1>=static_cast<int>(std::ceil(double(sample+1)*steps/samples_per_section))) {
          out.samples.push_back(state);++sample;
        }
        if ((k&31)==0 && !alive(deadline)) throw std::runtime_error("deadline");
      }
    }
    return std::make_pair(state,current);
  };
  const auto first=run(p.start,p.initial_steering,0,prefix,-p.arrival,false,out.prefix_controls);
  const auto last=run(p.goal,0,prefix,p.arrival_sections(),-p.arrival,true,out.out_controls);
  out.prefix_end=first.first;out.prefix_steering=first.second;
  out.out_end=last.first;out.out_steering=last.second;
  return out;
}
struct Budget {
  std::size_t used{},maximum;
  Deadline deadline;
  std::size_t non_jacobian{},maximum_non_jacobian{std::numeric_limits<std::size_t>::max()};
  void consume(bool jacobian=false) {
    if (!alive(deadline)) throw std::runtime_error("deadline");
    if (used>=maximum) throw std::runtime_error("evaluation_budget");
    if(!jacobian&&non_jacobian>=maximum_non_jacobian)throw std::runtime_error("seed_nfev_budget");
    ++used;
    if(!jacobian)++non_jacobian;
  }
};
struct Evaluated {
  std::vector<double> residual;
  double cost{},position{},yaw{};
};
Evaluated evaluate(const Problem& p,const std::vector<double>& x,const ClearanceField& clearance,
                   Budget& budget,bool polish=false,int samples=4,bool jacobian=false) {
  if(p.request.config.agilex_direct_policy)samples=p.request.config.direct_clearance_samples;
  budget.consume(jacobian);
  const auto r=rollout(p,x,samples,false,budget.deadline,polish);
  const double dx=r.prefix_end.x1-r.out_end.x1,dy=r.prefix_end.y1-r.out_end.y1;
  const double p1=wrap_to_pi(r.prefix_end.psi1-r.out_end.psi1),p2=wrap_to_pi(r.prefix_end.psi2-r.out_end.psi2);
  Evaluated out;
  out.residual.reserve(5+17*r.samples.size());
  out.position=std::hypot(dx,dy);out.yaw=std::max(std::abs(p1),std::abs(p2));
  out.residual={10*dx,10*dy,100*p1,100*p2};
  out.residual.push_back(p.parallel_mode?100*(r.prefix_steering-r.out_steering):
      polish?0:0.1*std::sqrt(std::accumulate(x.begin(),x.begin()+p.sections(),0.0)));
  if(p.reverse_entry) {
    // Guide the optimizer at the two cusps as well as the final pose.
    // Without this, short paths can collapse the entry into a small shunt.
    const auto& g=p.request.geometry;
    const auto goal=trailer_axle(p.goal,g);
    const double c=std::cos(p.goal.psi2),s=std::sin(p.goal.psi2);
    int sections=0;
    for(int leg:{0,1}) {
      sections+=p.variant_sections[leg];
      const auto axle=trailer_axle(r.samples[sections*samples-1],g);
      const double dx=axle.first-goal.first,dy=axle.second-goal.second;
      const double along=c*dx+s*dy,across=std::abs(c*dy-s*dx);
      out.residual.push_back(5*std::max(0.,leg==0?.75*g.trailer_wheelbase-along:along+.1*g.trailer_wheelbase));
      out.residual.push_back(5*std::max(0.,leg==0?1.5*g.trailer_width-across:across-.35*g.trailer_width));
    }
  }
  for (const State& state:r.samples) {
    clearance.residual(state,p.request.geometry,out.residual);
    out.residual.push_back(50*std::max(0.0,std::abs(gamma(state))-(p.request.limits.articulation-radians(2))));
  }
  for(std::size_t anchor=0;anchor<p.anchors.size();++anchor) {
    const auto point=clearance.points(r.observations[anchor],p.request.geometry)[p.anchors[anchor].point];
    out.residual.push_back(5.0*std::max(0.35-clearance.query(point.first,point.second),0.0));
  }
  for (double value:out.residual) out.cost+=value*value;
  return out;
}
bool linear_solve(std::vector<double> matrix,std::vector<double> rhs,std::vector<double>& x) {
  const int n=static_cast<int>(rhs.size());
  for (int k=0;k<n;++k) {
    int pivot=k;
    for (int i=k+1;i<n;++i) if (std::abs(matrix[i*n+k])>std::abs(matrix[pivot*n+k])) pivot=i;
    if (std::abs(matrix[pivot*n+k])<1e-14) return false;
    if (pivot!=k) {
      for (int j=k;j<n;++j) std::swap(matrix[k*n+j],matrix[pivot*n+j]);
      std::swap(rhs[k],rhs[pivot]);
    }
    for (int i=k+1;i<n;++i) {
      const double factor=matrix[i*n+k]/matrix[k*n+k];
      for (int j=k+1;j<n;++j) matrix[i*n+j]-=factor*matrix[k*n+j];
      rhs[i]-=factor*rhs[k];
    }
  }
  x.assign(n,0);
  for (int i=n-1;i>=0;--i) {
    double value=rhs[i];for(int j=i+1;j<n;++j)value-=matrix[i*n+j]*x[j];
    x[i]=value/matrix[i*n+i];
    if (!std::isfinite(x[i])) return false;
  }
  return true;
}
std::vector<double> optimize(const Problem& p,std::vector<double> x,const ClearanceField& field,
                             Budget& budget,std::size_t iterations,bool polish=false,int samples=4,
                             std::vector<double>* retained=nullptr,double* retained_cost=nullptr,
                             DirectSolveDiagnostic* convergence=nullptr,
                             std::map<std::string,std::uint64_t>* counters=nullptr) {
  const auto non_jacobian_before=budget.non_jacobian;
  p.bound(x);
  Evaluated base=evaluate(p,x,field,budget,polish,samples);
  if(retained)*retained=x;
  if(retained_cost)*retained_cost=base.cost;
  if(convergence)convergence->nfev=budget.non_jacobian-non_jacobian_before;
  double lambda=1e-3;
  const int n=static_cast<int>(x.size());
  for (std::size_t iteration=0;iteration<iterations;++iteration) {
    if (base.position<1e-5 && base.yaw<1e-6 && base.cost<0.05) break;
    std::vector<std::vector<double>> columns(n);
    for (int j=0;j<n;++j) {
      auto perturbed=x;
      double epsilon=j<p.sections()?1e-3:1e-4;
      perturbed[j]+=epsilon;p.bound(perturbed);
      if (perturbed[j]==x[j]) {perturbed[j]-=epsilon;p.bound(perturbed);}
      epsilon=perturbed[j]-x[j];
      if (epsilon==0) {columns[j].assign(base.residual.size(),0);continue;}
      auto sample=evaluate(p,perturbed,field,budget,polish,samples,true);
      columns[j].resize(base.residual.size());
      for (std::size_t k=0;k<base.residual.size();++k)
        columns[j][k]=(sample.residual[k]-base.residual[k])/epsilon;
    }
    std::vector<double> h(n*n,0),gradient(n,0);
    for(int i=0;i<n;++i) {
      for(std::size_t k=0;k<base.residual.size();++k) gradient[i]-=columns[i][k]*base.residual[k];
      for(int j=0;j<=i;++j) {
        double v=0;for(std::size_t k=0;k<base.residual.size();++k)v+=columns[i][k]*columns[j][k];
        h[i*n+j]=h[j*n+i]=v;
      }
    }
    if(convergence) {
      double scaled_gradient=0;
      for(int i=0;i<n;++i) {
        const double lower=i<p.sections()?1.0/3.0:-p.request.limits.steering;
        const double upper=i<p.sections()?((p.prefix&&i==0)?std::max(60.0,3*p.request.geometry.trailer_wheelbase):
          3*p.request.geometry.trailer_wheelbase):p.request.limits.steering;
        // native gradient is -J^T f. Coleman-Li uses distance towards the
        // anti-gradient bound; its infinity norm is unchanged by this sign.
        const double distance=gradient[i]>0?upper-x[i]:gradient[i]<0?x[i]-lower:1.0;
        scaled_gradient=std::max(scaled_gradient,std::abs(gradient[i]*distance));
      }
      convergence->last_scaled_gradient=scaled_gradient;
      convergence->nfev=budget.non_jacobian-non_jacobian_before;
      if(scaled_gradient<1e-8&&!convergence->first_gtol_nfev)
        convergence->first_gtol_nfev=convergence->nfev;
    }
    bool accepted=false;
    for(int damping=0;damping<5&&!accepted;++damping) {
      auto a=h;
      for(int i=0;i<n;++i)a[i*n+i]+=lambda*(h[i*n+i]+1);
      std::vector<double> delta;
      if(!p.parallel_mode) {
        auto lower=x,upper=x;
        std::fill(lower.begin(),lower.end(),-std::numeric_limits<double>::infinity());
        std::fill(upper.begin(),upper.end(),std::numeric_limits<double>::infinity());
        p.bound(lower);p.bound(upper);
        for(int j=0;j<n;++j) {
          const double span=j<p.sections()?8.0:0.2;
          lower[j]=std::max(lower[j]-x[j],-span);upper[j]=std::min(upper[j]-x[j],span);
        }
        auto bounded_step=detail::bounded_quadratic_step(a,gradient,lower,upper,budget.deadline);
        if(counters) {
          ++(*counters)["bounded_quadratic_subproblems"];
          (*counters)["bounded_quadratic_iterations"]+=bounded_step.iterations;
          (*counters)["bounded_quadratic_bound_hits"]+=bounded_step.bound_hits;
          (*counters)["bounded_quadratic_releases"]+=bounded_step.releases;
        }
        if(!bounded_step.valid) {
          if(counters)++(*counters)["bounded_quadratic_failed_"+bounded_step.reason];
          if(bounded_step.reason=="deadline")throw std::runtime_error("deadline");
          lambda*=10;continue;
        }
        delta=std::move(bounded_step.step);
      } else {
        if (!linear_solve(a,gradient,delta)) {lambda*=10;continue;}
        for (int j=0;j<n;++j) delta[j]=clamp(delta[j],j<p.sections()?-8.0:-0.2,j<p.sections()?8.0:0.2);
      }
      for(double scale:{1.0,0.5,0.25}) {
        auto trial=x;for(int j=0;j<n;++j)trial[j]+=scale*delta[j];p.bound(trial);
        auto sample=evaluate(p,trial,field,budget,polish,samples);
        if(convergence) {
          std::vector<double> step(n);
          double step_squared=0,x_squared=0,predicted=0;
          for(int j=0;j<n;++j) {
            step[j]=trial[j]-x[j];step_squared+=step[j]*step[j];x_squared+=x[j]*x[j];
            predicted+=gradient[j]*step[j];
          }
          for(int i=0;i<n;++i)for(int j=0;j<n;++j)predicted-=0.5*step[i]*h[i*n+j]*step[j];
          const double actual=0.5*(base.cost-sample.cost),cost=0.5*base.cost;
          const double ratio=predicted>0?actual/predicted:(predicted==0&&actual==0?1.0:0.0);
          const double step_norm=std::sqrt(step_squared),x_norm=std::sqrt(x_squared);
          convergence->nfev=budget.non_jacobian-non_jacobian_before;
          convergence->last_relative_reduction=cost>0?actual/cost:0;
          convergence->last_reduction_ratio=ratio;convergence->last_step_norm=step_norm;
          convergence->last_x_norm=x_norm;
          if(actual<1e-8*cost&&ratio>0.25&&!convergence->first_ftol_nfev)
            convergence->first_ftol_nfev=convergence->nfev;
          if(step_norm<1e-8*(1e-8+x_norm)&&!convergence->first_xtol_nfev)
            convergence->first_xtol_nfev=convergence->nfev;
        }
        if(sample.cost+1e-10<base.cost) {
          x=std::move(trial);base=std::move(sample);lambda=std::max(1e-9,lambda*0.3);accepted=true;break;
        }
      }
      if (!accepted)lambda=std::min(1e10,lambda*10);
    }
    if(retained)*retained=x;
    if(retained_cost)*retained_cost=base.cost;
    if (!accepted)break;
  }
  return x;
}
Trajectory reconstruct(const Problem& p,const std::vector<double>& x,Deadline deadline,
                       std::vector<SectionProgress>* progress=nullptr) {
  auto out=rollout(p,x,0,true,deadline);
  Trajectory t;
  t.start=p.start;t.initial_steering=p.initial_steering;t.start_direction=p.incoming;
  t.initial_distance_since_switch=p.distance_since_switch;
  t.controls.reserve(out.prefix_controls.size()+out.out_controls.size()+2*p.sections());
  double current=p.initial_steering;
  auto append=[&](Control c,SectionProgress section) {
    if (!p.parallel_mode&&std::abs(c.steering-current)>1e-12&&
         (!p.ramped() || c.signed_distance==0 ||
         std::abs(c.steering-current)>p.request.limits.steering_per_metre*std::abs(c.signed_distance)+1e-12)) {
      t.controls.push_back({0,c.steering,std::abs(c.steering-current)/p.request.limits.stationary_steering_rate,c.direction,c.stage});
      if(progress)progress->push_back({});
    }
    current=c.steering;t.controls.push_back(std::move(c));
    if(progress)progress->push_back(section);
  };
  for(std::size_t index=0;index<out.prefix_controls.size();++index)
    append(out.prefix_controls[index],out.prefix_progress[index]);
  for(std::size_t end=out.out_controls.size();end>0;--end) {
    const auto index=end-1;
    auto c=out.out_controls[index];c.signed_distance=-c.signed_distance;c.direction=p.arrival;
    const auto section=out.out_progress[index];append(c,{section.section,section.end,section.start});
  }
  return t;
}
bool add_temporal_collision_anchor(Problem& p,const std::vector<double>& parameters,
    const ReplayResult& rejection,const SectionProgress& progress,const ClearanceField& clearance,Budget& budget) {
  const auto collision=[](const std::string& reason) {
    return reason.find("truck_collision_or_map_bounds")!=std::string::npos||
           reason.find("trailer_collision_or_map_bounds")!=std::string::npos;
  };
  if(progress.section<0||!collision(rejection.reason))return false;
  std::string endpoint_reason;
  if(state_valid(rejection.terminal,p.request.geometry,parking_grid(p.request),p.request.limits,&endpoint_reason)||
      !collision(endpoint_reason))return false;
  const auto actual_points=clearance.points(rejection.terminal,p.request.geometry);
  bool blocked=false;
  for(const auto& point:actual_points)
    blocked|=clearance.grid.occupied(point.first,point.second,p.request.limits.obstacle_threshold);
  if(!blocked)return false;
  // Source charges one existential observation to the shared parameter pool.
  // It does not renew coarse/polish nfev credit or introduce new body points.
  budget.consume();
  auto observed_problem=p;
  observed_problem.anchors={{progress.section,progress.end,0}};
  const auto observed=rollout(observed_problem,parameters,0,false,budget.deadline).observations.front();
  const auto observed_points=clearance.points(observed,p.request.geometry);
  for(std::size_t point=0;point<actual_points.size();++point) {
    if(!clearance.grid.occupied(actual_points[point].first,actual_points[point].second,
        p.request.limits.obstacle_threshold))continue;
    const auto duplicate=std::any_of(p.anchors.begin(),p.anchors.end(),[&](const auto& anchor) {
      return anchor.section==progress.section&&anchor.fraction==progress.end&&anchor.point==point;
    });
    if(!duplicate&&5*std::max(0.35-clearance.query(observed_points[point].first,observed_points[point].second),0.0)>0) {
      p.anchors.push_back({progress.section,progress.end,point});return true;
    }
  }
  return false;
}
using Vector=std::vector<double>;
// Seed a parallel offset in the parked trailer's frame. The truck drives
// past, swings out while backing, then straightens with a short F/R shunt.
// All distances and steering targets remain variables in the optimizer.
std::vector<Vector> reverse_entry_seeds(Problem& p) {
  const auto& g=p.request.geometry;
  const double L=g.trailer_wheelbase;
  const double dx=p.goal.x1-p.start.x1,dy=p.goal.y1-p.start.y1;
  const double c=std::cos(p.goal.psi2),s=std::sin(p.goal.psi2);
  const double lateral=c*dy-s*dx;
  if(p.arrival!=-1 || c*dx+s*dy<L || std::abs(lateral)<g.trailer_width ||
     std::abs(lateral)>L || std::abs(wrap_to_pi(p.start.psi2-p.goal.psi2))>radians(20))return {};
  p.reverse_entry=true;
  p.variant_gears={1,-1,1,-1};
  p.variant_sections={3,4,1,1};
  const double turn=std::copysign(p.request.limits.steering,lateral);
  std::vector<Vector> seeds;
  for(double extra:{.5,.65,.4}) {
    Vector x{std::hypot(dx,dy)+extra*L,.64*L,.28*L,
             .28*L,.35*L,1.24*L,.50*L,.53*L,.20*L,
             0,-.05*turn,.48*turn,-.71*turn,.19*turn,.95*turn,-.95*turn,turn,-.57*turn};
    p.bound(x);
    seeds.push_back(std::move(x));
  }
  return seeds;
}

// A reverse finish alone can be a tiny correction to a forward entry.
// Check the actual trailer axle at the first two gear changes after replay.
bool backed_into_bay(const Problem& p,const Trajectory& t) {
  const auto& g=p.request.geometry;
  const auto goal=trailer_axle(p.goal,g);
  const double c=std::cos(p.goal.psi2),s=std::sin(p.goal.psi2);
  bool passed=false;
  for(std::size_t i=1;i<t.controls.size();++i) {
    if(t.controls[i].direction==t.controls[i-1].direction)continue;
    const auto axle=trailer_axle(t.states[i],g);
    const double dx=axle.first-goal.first,dy=axle.second-goal.second;
    const double along=c*dx+s*dy,across=std::abs(c*dy-s*dx);
    if(!passed) {
      if(along<.5*g.trailer_wheelbase || across<g.trailer_width)return false;
      passed=true;
    } else {
      return along<=0 && across<.5*g.trailer_width;
    }
  }
  return false;
}

std::vector<Vector> deterministic_seeds(const Problem& p,const std::vector<Approach>& approaches) {
  std::vector<Vector> out;
  const double L=p.request.geometry.trailer_wheelbase,maximum=p.request.limits.steering;
  const double gap=std::hypot(p.start.x1-p.goal.x1,p.start.y1-p.goal.y1);
  auto add=[&](std::vector<double> lengths,std::vector<double> steering) {
    lengths.insert(lengths.end(),steering.begin(),steering.end());p.bound(lengths);out.push_back(std::move(lengths));
  };
  if(p.variant_gears.size()==3) {
    // The aligned witness retains all three requested physical phases. The
    // first two equal straight phases cancel geometrically, but never in the
    // executable controls or switch-history ledger.
    const double reserve=std::max(1.0/3.0,L/6.0),arrival=std::max(1.0/3.0,gap/3.0);
    add({reserve,reserve,reserve,reserve,reserve,reserve,arrival,arrival,arrival},
        {0,0,0,0,0,0,0,0,0});
    // Three physical gear phases; unlike the parallel-only 2x2x3 variants,
    // AgileX uses the same three sections per phase as its Python connector.
    for(double angle:p.request.config.direct_seed_steering_deg)for(double side:{1.0,-1.0})
      for(double distance:{0.4,0.75,1.2}) {
        const double steer=std::min(radians(angle),maximum)*side;
        const double section=std::max(1.0/3.0,distance*L/3.0);
        add({section,section,section,section,section,section,
             std::max(1.0/3.0,gap/3),std::max(1.0/3.0,gap/3),std::max(1.0/3.0,gap/3)},
            {0,steer,0,-steer,0,steer,0,-steer,0});
      }
    for(const auto& approach:approaches) {
      if(approach.arrival_direction!=p.arrival||!same_goal(approach.goal_state,p.goal)||approach.exit_controls.size()!=3)continue;
      for(double angle:p.request.config.direct_seed_steering_deg)for(double side:{1.0,-1.0}) {
        const double turn=std::min(radians(angle),maximum)*side;
        Vector lengths(6,std::max(1.0/3.0,0.25*L));
        Vector steering{0,turn,0,0,-turn,0};
        for(const auto& control:approach.exit_controls) {
          lengths.push_back(std::abs(control.signed_distance));steering.push_back(control.steering);
        }
        add(lengths,steering);
        if(out.size()>=60)return out;
      }
    }
    return out;
  }
  // The exact straight seed also covers the common already-aligned handoff.
  if (!p.prefix) add({gap/3,gap/3,gap/3},{0,0,0});
  std::vector<const Approach*> ranked;
  for (const auto& a:approaches)
    if (a.arrival_direction==p.arrival&&same_goal(a.goal_state,p.goal)&&a.exit_controls.size()==3)ranked.push_back(&a);
  auto distance=[&](const Approach* a){
    const auto s=trailer_axle(p.start,p.request.geometry),e=trailer_axle(a->state,p.request.geometry);
    return std::hypot(s.first-e.first,s.second-e.second)+L*(std::abs(wrap_to_pi(p.start.psi2-a->state.psi2))+
             0.5*std::abs(wrap_to_pi(gamma(p.start)-gamma(a->state))));
  };
  std::stable_sort(ranked.begin(),ranked.end(),[&](auto a,auto b){return distance(a)<distance(b);});
  for(std::size_t k=0;k<std::min<std::size_t>(ranked.size(),10);++k) {
    Vector lengths,steering;
    if(p.prefix) {
      double d=std::hypot(p.start.x1-ranked[k]->state.x1,p.start.y1-ranked[k]->state.y1);
      lengths={std::max(2.0/3.0,std::min(d,L)/3),std::max(2.0/3.0,std::min(d,L)/3),std::max(2.0/3.0,std::min(d,L)/3)};
      steering={0,0,0};
    }
    for(const auto& c:ranked[k]->exit_controls) {lengths.push_back(std::abs(c.signed_distance));steering.push_back(c.steering);}
    add(lengths,steering);
  }
  if(!p.prefix) {
    const double reverse_distance=std::max(gap,2.0),angle=wrap_to_pi(p.goal.psi1-p.start.psi1);
    const double steer=clamp(std::atan(p.arrival*angle*p.request.geometry.truck_wheelbase/reverse_distance),-0.8*maximum,0.8*maximum);
    for(double scale:{1.0,1.25,1.5})for(double side:{1.0,-1.0})
      add({reverse_distance*scale/3,reverse_distance*scale/3,reverse_distance*scale/3},{steer,steer-side*radians(6),steer+side*radians(6)});
    for(double turn:{-1.0,1.0})
      add({0.35*std::max(gap,L),0.35*std::max(gap,L),0.3*std::max(gap,L)},
          {turn*0.3*maximum,-turn*0.3*maximum,0});
  } else {
    const double heading=wrap_to_pi(p.start.psi1-p.goal.psi1),primary=heading>=0?1.0:-1.0;
    const double lateral=-std::sin(p.goal.psi1)*(p.start.x1-p.goal.x1)+std::cos(p.goal.psi1)*(p.start.y1-p.goal.y1);
    const double radius_min=p.request.geometry.truck_wheelbase/std::tan(maximum);
    for(double side:{primary,-primary})for(double escape:{0.6,0.9,1.2,1.6}) {
      Vector lengths{gap+0.8*L,L,0.75*L,escape*L,0.72*L,2.2*L};
      Vector steering{0,0,0,0,side*std::min(radians(25),maximum),0};
      if(std::abs(heading)<radians(15)) {
        const double radius=std::max(0.75*L,1.5*radius_min);
        const double angle=std::acos(clamp(1-std::abs(lateral)/(2*radius),-0.5,0.999));
        const double delta=std::atan(p.request.geometry.truck_wheelbase/radius)*(lateral>=0?1:-1)*side;
        lengths[3]=lengths[4]=radius*angle;lengths[5]=2*escape*L;
        steering[3]=delta;steering[4]=-delta;
      } else if(std::abs(heading)<radians(75))
        lengths[4]=std::abs(heading)*p.request.geometry.truck_wheelbase/std::tan(std::abs(steering[4]));
      add(lengths,steering);
    }
    for(double turn:{-1.0,1.0})
      add({std::max(gap,L),0.25*L,0.25*L,0.6*L,0.6*L,0.5*L},
          {0,0,0,0.3*turn*maximum,-0.3*turn*maximum,0});
  }
  return out;
}
std::vector<Vector> gaussian_seeds(const Problem& p,const std::vector<Vector>& bases,std::mt19937& rng) {
  std::vector<Vector> out;
  const int n=p.sections();
  std::normal_distribution<double> normal(0,1);
  for(std::size_t k=0;k<12&&!bases.empty();++k) {
    auto x=bases[k%bases.size()];
    for(int j=0;j<n;++j)x[j]+=normal(rng)*std::max(0.2*x[j],0.5);
    for(int j=n;j<2*n;++j)x[j]+=normal(rng)*radians(4);
    p.bound(x);out.push_back(std::move(x));
  }
  return out;
}
std::vector<Vector> random_seeds(const Problem& p,std::mt19937& rng) {
  std::vector<Vector> out;
  const int n=p.sections();
  const double L=p.request.geometry.trailer_wheelbase,maximum=p.request.limits.steering;
  std::uniform_real_distribution<double> unit(0,1);
  for(int k=0;k<8;++k) {
    Vector x(2*n);
    for(int j=0;j<n;++j)x[j]=1.0/3+unit(rng)*(1.5*L-1.0/3);
    for(int j=n;j<2*n;++j)x[j]=(2*unit(rng)-1)*maximum;
    p.bound(x);out.push_back(std::move(x));
  }
  return out;
}
} // namespace

std::vector<Approach> generate_approaches(const Request& request,Deadline deadline,StageMetrics& metrics) {
  const auto begun=Clock::now();metrics.name="approach";
  std::vector<Approach> result;
  const auto definitions=templates(request);
  bool deadline_hit=false;
  for(const auto& target:targets(request)) {
    std::vector<Approach> lane_candidates,direct;
    for(const auto& t:definitions) {
      if(!alive(deadline)){deadline_hit=true;break;}
      ++metrics.generated;
      if(request.config.enable_lane||!request.config.agilex_direct_policy) {
        Approach lane;
        if(screen_exit(request,target,t,false,deadline,lane))lane_candidates.push_back(std::move(lane));
        else ++metrics.rejected;
      }
      if(!alive(deadline)){deadline_hit=true;break;}
      Approach seed;
      if(screen_exit(request,target,t,true,deadline,seed)) {
        seed.lane_setup=false;direct.push_back(std::move(seed));
      }
    }
    std::stable_sort(lane_candidates.begin(),lane_candidates.end(),[](const auto& a,const auto& b) {
      const int ga=static_cast<int>(std::abs(gamma(a.state))/radians(10));
      const int gb=static_cast<int>(std::abs(gamma(b.state))/radians(10));
      return ga==gb?a.length<b.length:ga<gb;
    });
    std::vector<Approach> accepted;
    for(auto& a:lane_candidates) {
      if(!alive(deadline)){deadline_hit=true;break;}
      if(std::abs(gamma(a.state))>radians(20))continue;
      if(!state_valid(a.state,request.geometry,transit_grid(request),request.limits))continue;
      bool open=true;
      for(double fraction:{0.5,1.0}) {
        auto backed=a.state;
        backed.x1-=fraction*request.geometry.trailer_wheelbase*std::cos(backed.psi1);
        backed.y1-=fraction*request.geometry.trailer_wheelbase*std::sin(backed.psi1);
        if(!state_valid(backed,request.geometry,transit_grid(request),request.limits)){open=false;break;}
      }
      if(!open)continue;
      bool duplicate=false;
      for(const auto& existing:accepted)
        if(std::hypot(existing.state.x1-a.state.x1,existing.state.y1-a.state.y1)<=1&&
           std::abs(wrap_to_pi(existing.state.psi2-a.state.psi2))<=radians(10)){duplicate=true;break;}
      if(!duplicate)accepted.push_back(std::move(a));
      if(accepted.size()>=48)break;
    }
    result.insert(result.end(),accepted.begin(),accepted.end());
    result.insert(result.end(),direct.begin(),direct.end());
    if(deadline_hit)break;
  }
  metrics.seconds=elapsed(begun);
  metrics.reason=deadline_hit?"deadline":(result.empty()?"no_valid_exits":"generated");
  return result;
}

namespace { SearchResult agilex_direct_connect(const Request&,const State&,double,int,double,Deadline,const std::vector<Approach>&); }
SearchResult direct_connect(const Request& request,const State& start,double steering,int direction,
                            double distance_since_switch,Deadline deadline,const std::vector<Approach>& approaches) {
  if(request.config.agilex_direct_policy)
    return agilex_direct_connect(request,start,steering,direction,distance_since_switch,deadline,approaches);
  const auto begun=Clock::now();
  SearchResult result;result.metrics.name="direct";
  Budget budget{0,request.config.direct_max_evaluations,deadline};
  result.reason="no_valid_direct_manoeuvre";
  std::string phase="preparation";
  std::size_t phase_before=0,phase_non_jacobian_before=0;
  bool seed_active=false;
  std::string seed_family;
  std::size_t seed_before=0,seed_non_jacobian_before=0;
  std::string schedule_phase="A";
  double best_seam=std::numeric_limits<double>::infinity(),best_position=0,best_yaw=0;
  auto record_phase=[&]() {
    result.metrics.counters[phase+"_parameter_rows"]+=budget.used-phase_before;
    const auto non_jacobian=budget.non_jacobian-phase_non_jacobian_before;
    result.metrics.counters[phase+"_non_jacobian_evaluations"]+=non_jacobian;
    if(phase=="coarse"||phase=="polish") {
      auto& maximum=result.metrics.counters["maximum_"+phase+"_solve_non_jacobian_evaluations"];
      maximum=std::max(maximum,static_cast<std::uint64_t>(non_jacobian));
    }
  };
  auto enter_phase=[&](const std::string& next) {
    record_phase();phase=next;phase_before=budget.used;phase_non_jacobian_before=budget.non_jacobian;
  };
  auto record_seed=[&]() {
    if(!seed_active)return;
    const auto rows=budget.used-seed_before,non_jacobian=budget.non_jacobian-seed_non_jacobian_before;
    result.metrics.counters["seed_parameter_rows_"+seed_family]+=rows;
    result.metrics.counters["seed_non_jacobian_evaluations_"+seed_family]+=non_jacobian;
    auto& maximum_rows=result.metrics.counters["maximum_seed_parameter_rows"];
    auto& maximum_evaluations=result.metrics.counters["maximum_seed_non_jacobian_evaluations"];
    maximum_rows=std::max(maximum_rows,static_cast<std::uint64_t>(rows));
    maximum_evaluations=std::max(maximum_evaluations,static_cast<std::uint64_t>(non_jacobian));
    seed_active=false;
  };
  try {
    ClearanceField field(parking_grid(request),request.limits.obstacle_threshold,deadline);
    std::mt19937 rng(request.config.seed);
    struct NearMiss {double cost;std::string id;Vector parameters;};
    struct Queue {
      Problem problem;
      std::vector<Vector> seeds,initial;
      std::vector<std::string> ids;
      std::vector<NearMiss> near_misses;
    };
    std::vector<Queue> queues;
    auto goal_targets=targets(request);
    std::stable_sort(goal_targets.begin(),goal_targets.end(),[&](const auto& a,const auto& b) {
      auto score=[&](const auto& t){return std::hypot(start.x1-t.state.x1,start.y1-t.state.y1)+
          request.geometry.trailer_wheelbase*std::abs(wrap_to_pi(start.psi2-t.state.psi2));};
      const double first=score(a),second=score(b);
      return first==second?a.arrival<b.arrival:first<second;
    });
    for(const auto& target:goal_targets)for(bool prefix:{false,true}) {
      Problem p{request,start,target.state,steering,distance_since_switch,direction,target.arrival,prefix};
      if(!prefix && direction!=target.arrival && distance_since_switch+1e-12<request.limits.minimum_switch_distance)
        continue;
      Queue queue{p,deterministic_seeds(p,approaches),{},{},{}};
      result.metrics.generated+=queue.seeds.size();
      result.metrics.counters["generated_"+p.family()]+=queue.seeds.size();
      result.metrics.counters["phase_A_generated"]+=queue.seeds.size();
      std::vector<double> costs;
      enter_phase("prescreen");
      for(const auto& x:queue.seeds)costs.push_back(evaluate(p,x,field,budget).cost);
      std::vector<std::size_t> order(queue.seeds.size());std::iota(order.begin(),order.end(),0);
      std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return costs[a]<costs[b];});
      auto original=std::move(queue.seeds);queue.seeds.clear();
      for(auto index:order) {
        queue.seeds.push_back(std::move(original[index]));
        queue.ids.push_back("deterministic_"+std::to_string(index));
      }
      queue.initial=queue.seeds;
      queues.push_back(std::move(queue));
    }
    for(const std::string current_phase:{"A","B","C"}) {
      schedule_phase=current_phase;
      if(!alive(deadline))throw std::runtime_error("deadline");
      if(budget.used>=budget.maximum)throw std::runtime_error("evaluation_budget");
      if(current_phase!="A") {
        for(auto& queue:queues) {
          if(!alive(deadline))throw std::runtime_error("deadline");
          if(current_phase=="B") {
            std::vector<Vector> bases;
            for(const auto& miss:queue.near_misses)bases.push_back(miss.parameters);
            if(bases.empty()) {
              for(std::size_t index=0;index<std::min<std::size_t>(3,queue.initial.size());++index)
                bases.push_back(queue.initial[index]);
              ++result.metrics.counters["phase_B_initial_fallback_problems"];
            } else ++result.metrics.counters["phase_B_optimized_outcome_problems"];
            queue.seeds=gaussian_seeds(queue.problem,bases,rng);
          } else queue.seeds=random_seeds(queue.problem,rng);
          queue.ids.clear();
          for(std::size_t index=0;index<queue.seeds.size();++index)
            queue.ids.push_back(current_phase+"_"+std::to_string(index));
          result.metrics.generated+=queue.seeds.size();
          result.metrics.counters["generated_"+queue.problem.family()]+=queue.seeds.size();
          result.metrics.counters["phase_"+current_phase+"_generated"]+=queue.seeds.size();
        }
      }
      ++result.metrics.counters["phase_"+current_phase+"_started"];
    for(std::size_t seed_index=0;;++seed_index) {
      bool any=false;
      for(auto& queue:queues) {
        if(seed_index>=queue.seeds.size())continue;
        any=true;
        auto p=queue.problem;
        auto x=queue.seeds[seed_index];
        record_seed();seed_active=true;seed_family=p.family();
        seed_before=budget.used;seed_non_jacobian_before=budget.non_jacobian;
        ++result.metrics.counters["seed_attempts"];
        ++result.metrics.counters["seed_attempts_"+p.family()];
        ++result.metrics.counters["phase_"+current_phase+"_seed_attempts"];
        std::size_t coarse_nfev=0,polish_nfev=0;
        double optimized_cost=std::numeric_limits<double>::infinity();
        std::vector<DirectSolveDiagnostic> solve_diagnostics;
        ReplayResult last_rejection;
        SectionProgress last_progress;
        // Always test the raw seed: an exact goal-out exit need not spend an
        // iteration moving away from an already valid physical manoeuvre.
        auto accept=[&](const Vector& candidate,const std::string& candidate_phase) {
          last_progress={};
          enter_phase(candidate_phase+"_acceptance");
          ++result.metrics.counters[candidate_phase+"_candidates_tested"];
          const auto seam=rollout(p,candidate,0,false,deadline);
          const double dx=seam.prefix_end.x1-seam.out_end.x1,dy=seam.prefix_end.y1-seam.out_end.y1;
          const double yaw=std::max(std::abs(wrap_to_pi(seam.prefix_end.psi1-seam.out_end.psi1)),
                                    std::abs(wrap_to_pi(seam.prefix_end.psi2-seam.out_end.psi2)));
          const double position=std::hypot(dx,dy),scaled=std::max({10*std::abs(dx),10*std::abs(dy),100*yaw});
          if(scaled<best_seam) {best_seam=scaled;best_position=position;best_yaw=yaw;}
          if(position>0.5||yaw>radians(5)) {
            ++result.metrics.counters["seam_not_closed"];
            ++result.metrics.counters[candidate_phase+"_seam_not_closed"];
            return false;
          }
          ++result.metrics.counters["closed_seam_candidates"];
          std::vector<SectionProgress> progress;
          auto trajectory=reconstruct(p,candidate,deadline,&progress);
          const auto checked=replay(trajectory,request.geometry,request.physical_grid,request.limits,
                                    &request.goal,nullptr,&parking_grid(request));
          if(!checked.valid){
            last_rejection=checked;
            if(checked.interval<progress.size()&&!trajectory.states.empty()&&
                !same_goal(checked.terminal,trajectory.states.back()))last_progress=progress[checked.interval];
            ++result.metrics.rejected;
            ++result.metrics.counters["hard_replay_rejected"];
            ++result.metrics.counters["hard_reject_"+checked.reason];
            ++result.metrics.counters[candidate_phase+"_hard_replay_rejected"];
            if(result.direct_diagnostics.size()<12) {
              DirectCandidateDiagnostic diagnostic;
              diagnostic.family=p.family();diagnostic.phase=candidate_phase;diagnostic.seed_rank=seed_index;
              diagnostic.goal_state=p.goal;diagnostic.arrival_direction=p.arrival;
              diagnostic.parameters=candidate;
              diagnostic.coarse_nfev=coarse_nfev;diagnostic.polish_nfev=polish_nfev;
              diagnostic.coarse_remaining=request.config.direct_evaluations_per_seed-
                std::min(request.config.direct_evaluations_per_seed,coarse_nfev);
              diagnostic.polish_remaining=12-std::min<std::size_t>(12,polish_nfev);
              diagnostic.seam_position_error=position;diagnostic.seam_yaw_error=yaw;
              diagnostic.rejection=checked;
              diagnostic.solve_diagnostics=solve_diagnostics;
              diagnostic.predecessor=trajectory.states.empty()?p.start:
                trajectory.states[std::min(checked.interval,trajectory.states.size()-1)];
              diagnostic.has_failing_control=checked.interval<trajectory.controls.size();
              if(diagnostic.has_failing_control)diagnostic.failing_control=trajectory.controls[checked.interval];
              result.direct_diagnostics.push_back(std::move(diagnostic));
            } else ++result.metrics.counters["hard_rejection_diagnostics_truncated"];
            return false;
          }
          ++result.metrics.counters["accepted_"+p.family()];
          result.success=true;result.reason="direct_"+p.family();result.trajectory=std::move(trajectory);
          return true;
        };
        if(accept(x,"raw"))break;
        auto solve_limited=[&](std::size_t maximum_nfev,bool polish,int samples) {
          const auto previous_limit=budget.maximum_non_jacobian;
          const auto non_jacobian_before=budget.non_jacobian;
          const auto available=std::numeric_limits<std::size_t>::max()-budget.non_jacobian;
          budget.maximum_non_jacobian=budget.non_jacobian+std::min(maximum_nfev,available);
          auto retained=x;
          DirectSolveDiagnostic convergence;convergence.phase=polish?"polish":"coarse";
          convergence.maximum_nfev=maximum_nfev;
          auto record_convergence=[&]() {
            convergence.nfev=budget.non_jacobian-non_jacobian_before;
            for(const auto& criterion:std::array<std::pair<const char*,std::size_t>,3>{{
                {"ftol",convergence.first_ftol_nfev},{"xtol",convergence.first_xtol_nfev},
                {"gtol",convergence.first_gtol_nfev}}}) {
              if(!criterion.second)continue;
              ++result.metrics.counters["convergence_"+convergence.phase+"_"+criterion.first+"_hit_solves"];
              auto& first=result.metrics.counters["convergence_"+convergence.phase+"_"+criterion.first+"_earliest_nfev"];
              if(!first||criterion.second<first)first=criterion.second;
            }
            solve_diagnostics.push_back(convergence);
          };
          try {
            x=optimize(p,std::move(x),field,budget,maximum_nfev,polish,samples,&retained,&optimized_cost,&convergence,
                       &result.metrics.counters);
          } catch(const std::runtime_error& error) {
            budget.maximum_non_jacobian=previous_limit;
            if(std::string(error.what())!="seed_nfev_budget") {record_convergence();throw;}
            // SciPy's max_nfev limits residual calls outside its numerical
            // Jacobian. Exhausting one solve keeps its best accepted iterate
            // available for hard replay and leaves the shared pool for the
            // next seed. The global parameter-row/deadline stops still throw.
            x=std::move(retained);
            ++result.metrics.counters[polish?"polish_solves_nfev_limited":"coarse_solves_nfev_limited"];
          } catch(...) {
            budget.maximum_non_jacobian=previous_limit;record_convergence();throw;
          }
          budget.maximum_non_jacobian=previous_limit;
          (polish?polish_nfev:coarse_nfev)+=budget.non_jacobian-non_jacobian_before;
          record_convergence();
        };
        enter_phase("coarse");
        ++result.metrics.counters["coarse_solves_started"];
        solve_limited(request.config.direct_evaluations_per_seed,false,4);
        ++result.metrics.counters["coarse_solves_completed"];
        if(accept(x,"coarse"))break;
        auto original_optimized=x;
        double original_cost=optimized_cost;
        bool repaired=false;
        // Unlike the source's auto-polish-before-verdict ordering, this native
        // connector can repair its already-validated coarse rejection first.
        // Every retry uses the same seed's remaining cumulative credits.
        while(coarse_nfev<request.config.direct_evaluations_per_seed&&last_progress.section>=0) {
          enter_phase("anchor_probe");
          ++result.metrics.counters["temporal_anchor_probes"];
          if(!add_temporal_collision_anchor(p,x,last_rejection,last_progress,field,budget))break;
          repaired=true;++result.metrics.counters["temporal_anchors_added"];
          enter_phase("coarse");++result.metrics.counters["coarse_solves_started"];
          solve_limited(request.config.direct_evaluations_per_seed-coarse_nfev,false,4);
          ++result.metrics.counters["coarse_solves_completed"];
          if(accept(x,"repair_coarse"))break;
          // The source solve also spends only remaining polish credit when its
          // repaired seam closes, then replays the new controls authoritatively.
          const auto repaired_seam=rollout(p,x,0,false,deadline);
          const double position=std::hypot(repaired_seam.prefix_end.x1-repaired_seam.out_end.x1,
                                           repaired_seam.prefix_end.y1-repaired_seam.out_end.y1);
          const double yaw=std::max(std::abs(wrap_to_pi(repaired_seam.prefix_end.psi1-repaired_seam.out_end.psi1)),
                                    std::abs(wrap_to_pi(repaired_seam.prefix_end.psi2-repaired_seam.out_end.psi2)));
          if(position<=0.5&&yaw<=radians(5)&&polish_nfev<12) {
            enter_phase("polish");++result.metrics.counters["polish_solves_started"];
            solve_limited(12-polish_nfev,true,8);
            ++result.metrics.counters["polish_solves_completed"];
            if(accept(x,"repair_polish"))break;
          }
        }
        if(result.success)break;
        enter_phase("post_coarse_evaluation");
        auto evaluated=evaluate(p,x,field,budget);
        if(evaluated.position<=0.5&&evaluated.yaw<=radians(5)&&polish_nfev<12) {
          enter_phase("polish");
          ++result.metrics.counters["polish_solves_started"];
          solve_limited(12-polish_nfev,true,8);
          ++result.metrics.counters["polish_solves_completed"];
          if(accept(x,"polish"))break;
        }
        if(!repaired) {original_optimized=x;original_cost=optimized_cost;}
        // Keep the original optimized outcome for a later Gaussian phase.
        // Hard rejection does not replace its parameters with a raw seed, and
        // only the best three outcomes of this exact target/family are bases.
        queue.near_misses.push_back({original_cost,queue.ids[seed_index],original_optimized});
        std::stable_sort(queue.near_misses.begin(),queue.near_misses.end(),[](const auto& a,const auto& b) {
          return a.cost==b.cost?a.id<b.id:a.cost<b.cost;
        });
        if(queue.near_misses.size()>3)queue.near_misses.resize(3);
        ++result.metrics.counters["phase_"+current_phase+"_completed_optimized_outcomes"];
      }
      if(result.success||!any)break;
    }
      if(result.success)break;
      ++result.metrics.counters["phase_"+current_phase+"_exhausted"];
    }
  } catch(const std::runtime_error& e) {
    result.reason=e.what();
    ++result.metrics.counters["interrupted_"+phase+"_"+result.reason];
    ++result.metrics.counters["interrupted_schedule_phase_"+schedule_phase+"_"+result.reason];
  }
  record_phase();record_seed();
  result.metrics.counters["parameter_rows"]=budget.used;
  result.metrics.counters["non_jacobian_evaluations"]=budget.non_jacobian;
  result.metrics.counters["jacobian_parameter_rows"]=budget.used-budget.non_jacobian;
  result.metrics.counters["hard_rejection_diagnostics_captured"]=result.direct_diagnostics.size();
  if(std::isfinite(best_seam)) {
    result.metrics.counters["best_tested_scaled_seam_micro"]=static_cast<std::uint64_t>(std::min(best_seam,1e12)*1e6);
    result.metrics.counters["best_tested_position_error_um"]=static_cast<std::uint64_t>(std::min(best_position,1e12)*1e6);
    result.metrics.counters["best_tested_yaw_error_nrad"]=static_cast<std::uint64_t>(std::min(best_yaw,1e9)*1e9);
  }
  result.metrics.evaluations=budget.used;
  result.metrics.seconds=elapsed(begun);result.metrics.reason=result.reason;
  return result;
}


namespace {
SearchResult agilex_direct_connect(const Request& request,const State& start,double steering,int direction,
    double history,Deadline deadline,const std::vector<Approach>& approaches) {
  const auto started=Clock::now();
  SearchResult result;result.metrics.name="direct";result.reason="no_valid_direct_manoeuvre";
  struct Candidate {Trajectory trajectory;std::string family;double length,effort;int switches;};
  std::vector<Candidate> candidates;
  Deadline quality_stop=Deadline::max();
  auto enough=[&]() {
    return !candidates.empty()&&(candidates.size()>=request.config.direct_max_valid_candidates||Clock::now()>=quality_stop);
  };
  auto accept=[&](const Problem& problem,const Vector& parameters,Deadline stop) {
    auto trajectory=reconstruct(problem,parameters,stop);
    const auto audit=replay(trajectory,request.geometry,request.physical_grid,request.limits,
        &request.goal,nullptr,&parking_grid(request));
    if(!audit.valid) {
      ++result.metrics.rejected;++result.metrics.counters["hard_reject_"+audit.reason];return false;
    }
    if(problem.reverse_entry && !backed_into_bay(problem,trajectory)) {
      ++result.metrics.rejected;++result.metrics.counters["missed_reverse_entry"];return false;
    }
    double effort=0;int switches=0,previous=direction;
    for(const auto& control:trajectory.controls) {
      effort+=std::abs(control.steering)*std::abs(control.signed_distance);
      if(control.direction!=previous)++switches;
      previous=control.direction;
    }
    if(candidates.empty())quality_stop=std::min(stop,Clock::now()+
      std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(request.config.direct_quality_seconds)));
    candidates.push_back({std::move(trajectory),problem.family(),audit.length,effort,switches});
    ++result.metrics.counters["accepted_"+problem.family()];return true;
  };
  auto tier=[&](bool longer,Deadline stop) {
    if(!alive(stop))return;
    ++result.metrics.counters[longer?"longer_tier_started":"primary_tier_started"];
    // A separate ledger is intentional: AgileX starts a fresh evaluation
    // allowance only when the short-family tier found no accepted manoeuvre.
    Budget budget{0,request.config.direct_max_evaluations,stop};
    try {
      ClearanceField field(parking_grid(request),request.limits.obstacle_threshold,stop);
      std::mt19937 generator(request.config.seed+(longer?1:0));
      struct Queue {Problem problem;std::vector<Vector> seeds,initial,bases;double seed_cost;};
      auto search_group=[&](bool prefix,Deadline group_stop,std::size_t group_limit,bool reverse_entry=false) {
        if(!alive(group_stop)||budget.used>=group_limit)return;
        const std::string group=reverse_entry?"reverse_entry":longer?"three_gear":prefix?"two_gear":"single_gear";
        ++result.metrics.counters[group+"_started"];
        budget.deadline=group_stop;budget.maximum=group_limit;
        try {
          std::vector<Queue> queues;
          for(const auto& target:targets(request)) {
            Problem problem{request,start,target.state,steering,history,direction,target.arrival,prefix};
            if(longer) {
              problem.prefix=true;problem.variant_gears={target.arrival,-target.arrival,target.arrival};
              problem.variant_sections={3,3,3};
            }
            auto seeds=reverse_entry?reverse_entry_seeds(problem):deterministic_seeds(problem,approaches);
            if(seeds.empty())continue;
            std::vector<std::pair<double,std::size_t>> costs;
            for(std::size_t i=0;i<seeds.size();++i)costs.emplace_back(evaluate(problem,seeds[i],field,budget).cost,i);
            std::stable_sort(costs.begin(),costs.end());
            std::vector<Vector> ordered;for(const auto& cost:costs)ordered.push_back(std::move(seeds[cost.second]));
            result.metrics.generated+=ordered.size();
            result.metrics.counters["generated_"+problem.family()]+=ordered.size();
            queues.push_back({problem,ordered,ordered,{},costs.front().first});
          }
          // Arrival gear has no special priority. Rank the families within this
          // gear-count pass by their seed residual, and finish each seed rank for
          // all eligible arrivals before applying the first-valid cutoff.
          std::vector<std::size_t> order(queues.size());std::iota(order.begin(),order.end(),0);
          std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return queues[a].seed_cost<queues[b].seed_cost;});
          for(int phase=0;phase<(reverse_entry?1:3)&&!enough();++phase) {
            if(phase)for(auto& queue:queues) {
              auto bases=queue.bases;
              if(bases.empty())for(std::size_t i=0;i<std::min<std::size_t>(3,queue.initial.size());++i)bases.push_back(queue.initial[i]);
              queue.seeds=phase==1?gaussian_seeds(queue.problem,bases,generator):random_seeds(queue.problem,generator);
              result.metrics.generated+=queue.seeds.size();
            }
            for(std::size_t rank=0;!enough();++rank) {
              bool any=false;
              for(auto queue_index:order) {
                auto& queue=queues[queue_index];
                if(rank>=queue.seeds.size())continue;
                any=true;
                if(!alive(group_stop))throw std::runtime_error("deadline");
                auto problem=queue.problem;auto parameters=queue.seeds[rank];
                ++result.metrics.counters["seed_attempts_"+problem.family()];
                if(accept(problem,parameters,group_stop))continue;
                auto solve=[&](bool polish,std::size_t nfev) {
                  const auto previous_limit=budget.maximum_non_jacobian;
                  budget.maximum_non_jacobian=budget.non_jacobian+nfev;
                  Vector retained=parameters;double cost=std::numeric_limits<double>::infinity();
                  try {
                    parameters=optimize(problem,parameters,field,budget,nfev,polish,
                        request.config.direct_clearance_samples,&retained,&cost);
                  } catch(const std::runtime_error& error) {
                    budget.maximum_non_jacobian=previous_limit;
                    parameters=std::move(retained);
                    if(std::string(error.what())!="seed_nfev_budget")throw;
                  }
                  budget.maximum_non_jacobian=previous_limit;
                };
                solve(false,request.config.direct_evaluations_per_seed);
                // Coarse optimizer integration is advisory. All acceptance uses the
                // fine reconstruction and original physical goal; then fine polish.
                if(accept(problem,parameters,group_stop))continue;
                solve(true,reverse_entry?60:12);
                if(accept(problem,parameters,group_stop))continue;
                if(queue.bases.size()<3)queue.bases.push_back(parameters);
              }
              if(!any)break;
            }
          }
        } catch(const std::runtime_error& error) {
          result.reason=error.what();
          ++result.metrics.counters[group+"_interrupted"];
        }
      };
      if(longer)search_group(false,stop,request.config.direct_max_evaluations);
      else {
        // Give F/R a separate bounded pass before constructing any FR/RF
        // seeds. Reserve half the primary time/evaluations for shunts if no
        // single-gear candidate passes full physical replay. Both passes use
        // this same primary ledger; the later three-gear tier is unchanged.
        const auto single_started=Clock::now();
        const auto single_stop=single_started+(stop-single_started)/2;
        const auto single_limit=std::max<std::size_t>(1,request.config.direct_max_evaluations/2);
        // Spend at most a quarter of the primary tier on the preference.
        // Keep the ordinary shunt, longer-family and fallback budgets intact.
        if(request.config.prefer_reverse_entry && request.goal.arrival_direction!=1)
          search_group(true,single_started+(stop-single_started)/4,request.config.direct_max_evaluations/4,true);
        if(candidates.empty()&&!cancellation_requested())
          search_group(false,single_stop,single_limit);
        if(candidates.empty()&&!cancellation_requested())
          search_group(true,stop,request.config.direct_max_evaluations);
      }
    } catch(const std::runtime_error& error) {
      result.reason=error.what();
      ++result.metrics.counters[longer?"longer_tier_interrupted":"primary_tier_interrupted"];
    }
    result.metrics.evaluations+=budget.used;
    result.metrics.counters[longer?"longer_parameter_rows":"primary_parameter_rows"]=budget.used;
  };
  const auto reserved=std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(request.config.direct_longer_seconds));
  const auto primary_stop=deadline-reserved;
  tier(false,primary_stop);
  if(candidates.empty()&&request.config.direct_longer_seconds>0&&!cancellation_requested())tier(true,deadline);
  if(!candidates.empty()&&!cancellation_requested()) {
    const double shortest=std::min_element(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){return a.length<b.length;})->length;
    auto best=candidates.end();
    for(auto it=candidates.begin();it!=candidates.end();++it) {
      if(it->length>shortest+request.config.direct_distance_tolerance)continue;
      if(best==candidates.end()||std::tie(it->switches,it->effort,it->length)<std::tie(best->switches,best->effort,best->length))best=it;
    }
    result.success=true;result.reason="direct_"+best->family;result.trajectory=std::move(best->trajectory);
  } else if(cancellation_requested())result.reason="cancelled";
  result.metrics.seconds=elapsed(started);result.metrics.reason=result.reason;
  return result;
}
}  // namespace

namespace detail {
BoundedQuadraticStep bounded_quadratic_step(const std::vector<double>& matrix,
    const std::vector<double>& rhs,const std::vector<double>& lower,
    const std::vector<double>& upper,Deadline deadline) {
  BoundedQuadraticStep result;
  const auto n=rhs.size();
  auto fail=[&](const std::string& reason) {result.reason=reason;return result;};
  if(!n||n>64||matrix.size()!=n*n||lower.size()!=n||upper.size()!=n)
    return fail("quadratic_dimensions_invalid");
  std::vector<int> active(n,0);
  result.step.resize(n);
  for(std::size_t i=0;i<n;++i) {
    if(!std::isfinite(rhs[i])||!std::isfinite(lower[i])||!std::isfinite(upper[i])||lower[i]>upper[i])
      return fail("quadratic_bounds_invalid");
    result.step[i]=clamp(0,lower[i],upper[i]);
    if(lower[i]==upper[i])active[i]=2;
    for(std::size_t j=0;j<n;++j)
      if(!std::isfinite(matrix[i*n+j])||std::abs(matrix[i*n+j]-matrix[j*n+i])>
          1e-12*std::max({1.0,std::abs(matrix[i*n+j]),std::abs(matrix[j*n+i])}))
        return fail("quadratic_matrix_invalid");
  }
  std::vector<double> cholesky(n*n,0);
  for(std::size_t i=0;i<n;++i) {
    if(!alive(deadline))return fail("deadline");
    for(std::size_t j=0;j<=i;++j) {
      double value=matrix[i*n+j];
      for(std::size_t k=0;k<j;++k)value-=cholesky[i*n+k]*cholesky[j*n+k];
      if(i==j) {
        if(!std::isfinite(value)||value<=0)return fail("quadratic_matrix_not_positive_definite");
        cholesky[i*n+j]=std::sqrt(value);
      } else cholesky[i*n+j]=value/cholesky[j*n+j];
    }
  }
  auto gradient=[&]() {
    auto values=rhs;
    for(std::size_t i=0;i<n;++i) {
      values[i]=-rhs[i];
      for(std::size_t j=0;j<n;++j)values[i]+=matrix[i*n+j]*result.step[j];
    }
    return values;
  };
  const auto initial_gradient=gradient();
  for(std::size_t i=0;i<n;++i)if(active[i]!=2) {
    if(result.step[i]==lower[i]&&initial_gradient[i]>0)active[i]=-1;
    else if(result.step[i]==upper[i]&&initial_gradient[i]<0)active[i]=1;
  }
  // The working-set loop is bounded independently of residual evaluations.
  // Its sole numerical tolerances assess quadratic KKT residuals, never the
  // physical endpoint/clearance/articulation acceptance of a trajectory.
  const auto maximum_iterations=16*n*n+16;
  for(std::size_t iteration=0;iteration<maximum_iterations;++iteration) {
    if(!alive(deadline))return fail("deadline");
    ++result.iterations;
    std::vector<std::size_t> free;
    for(std::size_t i=0;i<n;++i)if(!active[i])free.push_back(i);
    auto target=result.step;
    if(!free.empty()) {
      std::vector<double> reduced(free.size()*free.size()),values(free.size()),solution;
      for(std::size_t i=0;i<free.size();++i) {
        values[i]=rhs[free[i]];
        for(std::size_t j=0;j<n;++j)if(active[j])values[i]-=matrix[free[i]*n+j]*result.step[j];
        for(std::size_t j=0;j<free.size();++j)reduced[i*free.size()+j]=matrix[free[i]*n+free[j]];
      }
      if(!linear_solve(reduced,values,solution))return fail("quadratic_free_system_singular");
      for(std::size_t i=0;i<free.size();++i)target[free[i]]=solution[i];
    }
    double fraction=1;
    std::size_t hit=n;int side=0;
    for(const auto i:free) {
      const double change=target[i]-result.step[i];
      const bool below=target[i]<lower[i],above=target[i]>upper[i];
      if(!below&&!above)continue;
      const double candidate=((below?lower[i]:upper[i])-result.step[i])/change;
      if(candidate<fraction) {fraction=std::max(0.0,candidate);hit=i;side=below?-1:1;}
    }
    if(hit!=n) {
      for(const auto i:free)result.step[i]=clamp(result.step[i]+fraction*(target[i]-result.step[i]),lower[i],upper[i]);
      result.step[hit]=side<0?lower[hit]:upper[hit];active[hit]=side;++result.bound_hits;
      continue;
    }
    result.step=std::move(target);
    const auto residual=gradient();
    double scale=1;
    for(std::size_t i=0;i<n;++i)scale=std::max({scale,std::abs(rhs[i]),std::abs(residual[i]+rhs[i])});
    const double tolerance=1e-10*scale;
    std::size_t release=n;double worst=tolerance;
    for(std::size_t i=0;i<n;++i) {
      if(result.step[i]<lower[i]||result.step[i]>upper[i]||!std::isfinite(result.step[i]))
        return fail("quadratic_step_infeasible");
      if(!active[i]&&std::abs(residual[i])>tolerance)return fail("quadratic_free_stationarity_failed");
      const double violation=active[i]==-1?-residual[i]:active[i]==1?residual[i]:0;
      if(violation>worst) {worst=violation;release=i;}
    }
    if(release==n) {result.valid=true;return result;}
    active[release]=0;++result.releases;
  }
  return fail("quadratic_working_set_limit");
}
TemporalAnchorProbe probe_temporal_anchor(const Request& request,const State& goal,int arrival,
    const std::vector<double>& parameters,const ReplayResult& rejection,int section,double fraction,
    std::size_t remaining_coarse,std::size_t maximum_rows,Deadline deadline) {
  TemporalAnchorProbe result;
  if(!remaining_coarse)return result;
  if((parameters.size()!=6&&parameters.size()!=12)||section<0||
      static_cast<std::size_t>(section)>=parameters.size()/2||!std::isfinite(fraction)||fraction<0||fraction>1)
    throw std::invalid_argument("invalid_temporal_anchor_probe");
  Problem problem{request,request.start,goal,request.initial_steering,
      request.initial_distance_since_switch,request.start_direction,arrival,parameters.size()==12};
  ClearanceField field(parking_grid(request),request.limits.obstacle_threshold,deadline);
  Budget budget{0,maximum_rows,deadline};
  result.eligible=add_temporal_collision_anchor(problem,parameters,rejection,{section,0,fraction},field,budget);
  if(result.eligible) {
    const auto anchor=problem.anchors.back();result.section=anchor.section;
    result.fraction=anchor.fraction;result.point=anchor.point;
    const auto observed=rollout(problem,parameters,0,false,deadline).observations.back();
    const auto point=field.points(observed,request.geometry)[anchor.point];
    result.residual=5*std::max(0.35-field.query(point.first,point.second),0.0);
    result.duplicate_eligible=add_temporal_collision_anchor(problem,parameters,rejection,{section,0,fraction},field,budget);
  }
  result.parameter_rows=budget.used;return result;
}
SearchResult parallel_variant_connect(const Request& request,const State& start,double steering,int direction,
    double distance_since_switch,Deadline deadline,const std::vector<ParallelEntrySeed>& matched,const std::string& variant_id,
    std::size_t maximum_nfev) {
  const auto begun=Clock::now();SearchResult result;result.metrics.name="parallel_entry";
  std::vector<int> gears,sections;
  if(variant_id=="r_straight_1"){gears={-1};sections={1};}
  else if(variant_id=="r_s_3"){gears={-1};sections={3};}
  else if(variant_id=="fr_3x3"){gears={1,-1};sections={3,3};}
  else if(variant_id=="rfr_2x2x3"){gears={-1,1,-1};sections={2,2,3};}
  else if(variant_id=="frfr_2x2x2x3"){gears={1,-1,1,-1};sections={2,2,2,3};}
  const bool prefix=gears.size()>1;
  Budget prescreen{0,std::numeric_limits<std::size_t>::max(),deadline};
  std::size_t rows=0,nfev=0,attempts=0,maximum_used=0,matched_exits=0,rs_seed_count=0,window_seed_count=0;
  double best_seam=std::numeric_limits<double>::infinity(),best_position=0,best_yaw=0,best_steering=0;
  auto finish=[&](const std::string& reason) {
    result.reason=result.metrics.reason=reason;result.metrics.seconds=elapsed(begun);
    result.metrics.evaluations=prescreen.used+rows;
    result.metrics.counters["parameter_rows"]=result.metrics.evaluations;
    result.metrics.counters["prescreen_rows"]=prescreen.used;
    result.metrics.counters["solver_nfev"]=nfev;
    result.metrics.counters["seed_attempts"]=attempts;
    result.metrics.counters["maximum_seed_nfev"]=maximum_used;
    result.metrics.counters["maximum_nfev_per_seed"]=maximum_nfev;
    result.metrics.counters["selected_prefix_family"]=prefix?1:0;
    result.metrics.counters["matched_exit_count"]=matched_exits;
    result.metrics.counters["rs_prefix_seed_count"]=rs_seed_count;
    result.metrics.counters["window_geometry_seed_count"]=window_seed_count;
    result.metrics.counters["selected_variant_"+variant_id]=1;
    result.metrics.counters["selected_section_count"]=std::accumulate(sections.begin(),sections.end(),0);
    if(std::isfinite(best_seam)) {
      result.metrics.counters["best_tested_scaled_seam_micro"]=static_cast<std::uint64_t>(std::min(best_seam,1e12)*1e6);
      result.metrics.counters["best_tested_position_error_um"]=static_cast<std::uint64_t>(std::min(best_position,1e12)*1e6);
      result.metrics.counters["best_tested_yaw_error_nrad"]=static_cast<std::uint64_t>(std::min(best_yaw,1e9)*1e9);
      result.metrics.counters["best_tested_steering_error_nrad"]=static_cast<std::uint64_t>(std::min(best_steering,1e9)*1e9);
    }
    return result;
  };
  if(!alive(deadline))return finish("deadline");
  if(maximum_nfev==0)return finish("parallel_seed_nfev_budget_empty");
  if(gears.empty())return finish("parallel_unknown_variant");
  try {
    ClearanceField field(parking_grid(request),request.limits.obstacle_threshold,deadline);
    struct Seed {Problem problem;Vector values;double cost;};
    std::vector<Seed> selected;selected.reserve(6);
    for(const auto& entry:matched) {
      if(matched_exits>=3)break;
      const auto& exit=entry.exit;
      if(exit.exit_controls.size()!=static_cast<std::size_t>(sections.back())||exit.arrival_direction!=-1||
          !goal_contains(exit.goal_state,0,exit.arrival_direction,request.geometry,request.goal))continue;
      Problem problem{request,start,exit.goal_state,steering,distance_since_switch,direction,
                      exit.arrival_direction,prefix,true};
      problem.variant_gears=gears;problem.variant_sections=sections;
      const int prefix_count=problem.prefix_sections();
      for(const auto& control:exit.exit_controls)
        if(!std::isfinite(control.signed_distance)||control.signed_distance<=0||
           !std::isfinite(control.steering)||std::abs(control.steering)>request.limits.steering+1e-12)
          return finish("parallel_invalid_exit_seed");
      ++matched_exits;
      auto append_seed=[&](Vector lengths,Vector targets,bool supplied_rs) {
        if(lengths.size()!=static_cast<std::size_t>(prefix_count)||targets.size()!=lengths.size())
          throw std::runtime_error("parallel_invalid_prefix_seed_shape");
        for(double value:lengths)if(!std::isfinite(value)||value<=0)throw std::runtime_error("parallel_invalid_prefix_seed");
        for(double value:targets)if(!std::isfinite(value))throw std::runtime_error("parallel_invalid_prefix_seed");
        for(const auto& control:exit.exit_controls) {
          lengths.push_back(control.signed_distance);targets.push_back(control.steering);
        }
        if(!prefix) {
          const double dx=start.x1-exit.state.x1,dy=start.y1-exit.state.y1;
          const double along=std::cos(exit.state.psi1)*dx+std::sin(exit.state.psi1)*dy;
          lengths.back()+=along;
        }
        lengths.insert(lengths.end(),targets.begin(),targets.end());problem.bound(lengths);
        const double cost=evaluate(problem,lengths,field,prescreen,false,8).cost;
        selected.push_back({problem,std::move(lengths),cost});
        if(supplied_rs)++rs_seed_count;else ++window_seed_count;
      };
      const bool supplied=!entry.prefix_lengths.empty()||!entry.prefix_steering.empty();
      if(supplied) {append_seed(entry.prefix_lengths,entry.prefix_steering,true);continue;}
      if(!prefix) {append_seed({}, {},false);continue;}
      if(variant_id=="fr_3x3") {
        // scheduler._seeds: the geometric cusp approach plus the first
        // deterministic maneuver_seeds geometry prefix, for EACH matched exit.
        const double distance=std::max(std::hypot(exit.state.x1-start.x1,exit.state.y1-start.y1),0.3);
        const double turn=wrap_to_pi(exit.state.psi1-start.psi1);
        const double delta=std::atan(turn*request.geometry.truck_wheelbase/distance);
        append_seed({distance/3,distance/3,distance/3},{delta,delta,delta},false);
        const double L=request.geometry.trailer_wheelbase;
        const double approach=std::hypot(start.x1-exit.goal_state.x1,start.y1-exit.goal_state.y1)+0.8*L;
        append_seed({approach,L,0.75*L},{0,0,0},false);
      } else {
        // cascade.maneuver_seeds' first deterministic geometry seed. Its final
        // goal-out phase is replaced by the selected, physically screened exit.
        const double direct=std::max(0.1,std::hypot(start.x1-exit.goal_state.x1,start.y1-exit.goal_state.y1));
        const double base=std::max(0.100001,std::min(direct/gears.size(),request.geometry.trailer_wheelbase));
        const double maximum=std::min(radians(25),request.limits.steering);
        Vector lengths,targets;int section=0;
        for(std::size_t leg=0;leg+1<gears.size();++leg)for(int local=0;local<sections[leg];++local) {
          lengths.push_back(base*(1+0.2*local));
          const int phase=(section+static_cast<int>(leg))%3;
          targets.push_back(phase==0?0:(phase==1?maximum:-maximum));++section;
        }
        append_seed(lengths,targets,false);
      }
    }
    result.metrics.generated=selected.size();
    if(selected.empty())return finish("parallel_no_selected_exit_seed");
    std::vector<std::size_t> order(selected.size());std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return selected[a].cost<selected[b].cost;});
    auto accept=[&](const Problem& problem,const Vector& values) {
      if(!alive(deadline))return false;
      const auto seam=rollout(problem,values,0,false,deadline);
      const double maximum=std::max({
        10*std::abs(seam.prefix_end.x1-seam.out_end.x1),10*std::abs(seam.prefix_end.y1-seam.out_end.y1),
        100*std::abs(wrap_to_pi(seam.prefix_end.psi1-seam.out_end.psi1)),
        100*std::abs(wrap_to_pi(seam.prefix_end.psi2-seam.out_end.psi2)),
        100*std::abs(seam.prefix_steering-seam.out_steering)});
      if(maximum<best_seam) {
        best_seam=maximum;
        best_position=std::hypot(seam.prefix_end.x1-seam.out_end.x1,seam.prefix_end.y1-seam.out_end.y1);
        best_yaw=std::max(std::abs(wrap_to_pi(seam.prefix_end.psi1-seam.out_end.psi1)),
                          std::abs(wrap_to_pi(seam.prefix_end.psi2-seam.out_end.psi2)));
        best_steering=std::abs(seam.prefix_steering-seam.out_steering);
      }
      if(maximum>0.5)return false;
      auto trajectory=reconstruct(problem,values,deadline);
      const auto audit=replay(trajectory,request.geometry,request.physical_grid,request.limits,
                               &request.goal,nullptr,&parking_grid(request));
      if(!audit.valid){++result.metrics.rejected;return false;}
      result.success=true;result.trajectory=std::move(trajectory);return true;
    };
    for(auto index:order) {
      auto& seed=selected[index];++attempts;
      if(accept(seed.problem,seed.values)) {
        result.metrics.counters["raw_seed_accepted"]=1;return finish("parallel_entry_"+seed.problem.family());
      }
      // Source parallel shooting has one SciPy-style non-Jacobian nfev
      // allowance per seed, not V5's mission-wide parameter-row pool. The
      // dependency-free optimizer retains its best iterate at that limit.
      Budget budget{0,std::numeric_limits<std::size_t>::max(),deadline};
      budget.maximum_non_jacobian=maximum_nfev;
      Vector retained=seed.values;
      std::string interrupted;
      try {
        retained=optimize(seed.problem,retained,field,budget,maximum_nfev,false,8,&retained);
      }catch(const std::runtime_error& error){interrupted=error.what();}
      rows+=budget.used;nfev+=budget.non_jacobian;maximum_used=std::max(maximum_used,budget.non_jacobian);
      if(!interrupted.empty()&&interrupted!="seed_nfev_budget")return finish(interrupted);
      if(accept(seed.problem,retained))return finish("parallel_entry_"+seed.problem.family());
    }
    return finish("parallel_selected_seeds_rejected");
  }catch(const std::runtime_error& error){return finish(error.what());}
}
SearchResult parallel_direct_connect(const Request& request,const State& start,double steering,int direction,
    double distance_since_switch,Deadline deadline,const std::vector<Approach>& matched,bool prefix,
    std::size_t maximum_nfev) {
  std::vector<ParallelEntrySeed> entries;entries.reserve(matched.size());
  for(const auto& exit:matched)entries.push_back({exit,{},{}});
  return parallel_variant_connect(request,start,steering,direction,distance_since_switch,deadline,entries,
                                  prefix?"fr_3x3":"r_s_3",maximum_nfev);
}
} // namespace detail
} // namespace v5
