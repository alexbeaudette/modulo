#pragma once

// Dependency-free transcription of v5/circulation.py's default point guide.
// It is advisory only. Every executed articulated state is still checked by
// the authoritative model and both body footprints.
#include "v5/planner.hpp"
#include "v5/distance_field.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace v5::detail {
inline std::int64_t approach_bucket(double value) {
  const double lower=std::floor(value),fraction=value-lower;
  if(fraction<0.5) return static_cast<std::int64_t>(lower);
  if(fraction>0.5) return static_cast<std::int64_t>(lower+1.0);
  return static_cast<std::int64_t>(std::fmod(lower,2.0)==0.0?lower:lower+1.0);
}
inline const State& approach_anchor(const Approach& setup) {
  return setup.source_anchor_explicit?setup.source_anchor:setup.state;
}
inline bool approaches_contain(const State& state,const Geometry& geometry,
    const std::vector<Approach>& setups,bool apply_exclusions=true) {
  const auto axle=trailer_axle(state,geometry);
  for(const auto& setup:setups) {
    if(!setup.lane_setup||std::abs(wrap_to_pi(state.psi1-state.psi2))>setup.max_articulation) continue;
    const auto& anchor=approach_anchor(setup);const auto other=trailer_axle(anchor,geometry);
    if(setup.articulation_tolerance>=0 &&
       std::abs(wrap_to_pi(wrap_to_pi(state.psi1-state.psi2)-wrap_to_pi(anchor.psi1-anchor.psi2)))>
           setup.articulation_tolerance) continue;
    const double dx=axle.first-other.first,dy=axle.second-other.second;
    const double c=std::cos(anchor.psi2),s=std::sin(anchor.psi2);
    const double longitudinal=c*dx+s*dy,lateral=-s*dx+c*dy;
    if(longitudinal < -setup.backoff-setup.longitudinal_tolerance || longitudinal>setup.longitudinal_tolerance ||
       std::abs(lateral)>setup.lateral_tolerance ||
       std::abs(wrap_to_pi(state.psi2-anchor.psi2))>setup.yaw_tolerance) continue;
    if(apply_exclusions&&!setup.excluded_buckets.empty()) {
      const std::array<std::int64_t,4> bucket{{approach_bucket(axle.first/setup.bucket_m),
          approach_bucket(axle.second/setup.bucket_m),approach_bucket(wrap_to_pi(state.psi2)/setup.bucket_rad),
          approach_bucket(wrap_to_pi(state.psi1-state.psi2)/setup.bucket_rad)}};
      if(std::find(setup.excluded_buckets.begin(),setup.excluded_buckets.end(),bucket)!=setup.excluded_buckets.end()) continue;
    }
    return true;
  }
  return false;
}
class PointRouteField {
 public:
  static constexpr int bins = 32;
  static constexpr double cell = 1.0;
  struct Motion {
    int di{}, dj{}, dk{};
    double cost{};
    std::vector<std::pair<int,int>> samples;
  };
  PointRouteField(const Request& request, const std::vector<Approach>& setups, Deadline deadline)
      : request_(request), setups_(setups), deadline_(deadline),
        width_(static_cast<int>(std::ceil(request.transit_grid.width * request.transit_grid.resolution / cell))),
        height_(static_cast<int>(std::ceil(request.transit_grid.height * request.transit_grid.resolution / cell))),
        cosine_(std::cos(request.transit_grid.origin_yaw)), sine_(std::sin(request.transit_grid.origin_yaw)) {
    check_deadline();
    build_free();
    build_motions();
    values_.assign(static_cast<std::size_t>(width_) * height_ * bins, infinity());
    seed_setups();
    seed_windows();
    solve();
  }

  int width() const { return width_; }
  int height() const { return height_; }
  const std::vector<double>& values() const { return values_; }
  const std::vector<unsigned char>& free_cells() const { return free_; }
  const std::array<std::vector<Motion>,bins>& motions() const { return motions_; }
  const std::vector<std::pair<std::size_t,double>>& window_sources() const { return window_sources_; }

  bool goal_contains(const State& state) const { return approaches_contain(state,request_.geometry,setups_); }

  // Poses refer to the trailer rear axle, matching Python RouteField.trace.
  std::vector<std::array<double,3>> trace_points(double x,double y,double yaw,
                                                std::size_t maximum_steps=2000) const {
    int i=0,j=0;if(!index(x,y,i,j)) return {};
    int k=heading(yaw);
    std::vector<std::array<double,3>> points{{x,y,yaw}};
    for(std::size_t step=0;step<maximum_steps;++step) {
      if(Clock::now()>=deadline_) break;
      const double current=values_[node(i,j,k)];if(!std::isfinite(current)) break;
      double best=std::numeric_limits<double>::infinity();int best_i=-1,best_j=-1,best_k=-1;
      for(const auto& motion:motions_[k]) {
        const int ii=i+motion.di,jj=j+motion.dj,kk=(k+motion.dk+bins)%bins;
        if(ii<0||ii>=width_||jj<0||jj>=height_||!free_[static_cast<std::size_t>(jj)*width_+ii]) continue;
        bool valid=true;
        for(const auto& sample:motion.samples) {
          const int si=i+sample.first,sj=j+sample.second;
          if(si<0||si>=width_||sj<0||sj>=height_||!free_[static_cast<std::size_t>(sj)*width_+si]) {
            valid=false;break;
          }
        }
        if(!valid) continue;
        const double value=motion_cost(i,j,k,motion)+values_[node(ii,jj,kk)];
        if(best_i<0||value<best) { best=value;best_i=ii;best_j=jj;best_k=kk; }
      }
      if(best_i<0||!std::isfinite(best)||best>current+1e-9) break;
      i=best_i;j=best_j;k=best_k;
      const double lx=(i+0.5)*cell,ly=(j+0.5)*cell;
      points.push_back({request_.transit_grid.origin_x+cosine_*lx-sine_*ly,
                        request_.transit_grid.origin_y+sine_*lx+cosine_*ly,
                        request_.transit_grid.origin_yaw+k*2*pi/bins});
    }
    return points;
  }

  double query(double x, double y, double yaw) const {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(yaw)) return infinity();
    int i=0,j=0;
    if (!index(x,y,i,j)) return infinity();
    const auto& grid=request_.transit_grid;
    const double dx=x-grid.origin_x,dy=y-grid.origin_y;
    const double u=(cosine_*dx+sine_*dy)/cell-0.5;
    const double v=(-sine_*dx+cosine_*dy)/cell-0.5;
    double h=std::fmod((yaw-grid.origin_yaw)/(2*pi/bins),static_cast<double>(bins));
    if(h<0) h+=bins;
    const int i0=static_cast<int>(std::floor(u)),j0=static_cast<int>(std::floor(v)),k0=static_cast<int>(std::floor(h));
    const double wx=u-i0,wy=v-j0,wh=h-k0;
    double result=0.0;
    for(int oy=0;oy<=1;++oy) {
      const double yw=oy?wy:1.0-wy;
      if(yw==0) continue;
      const int jj=j0+oy;
      for(int ox=0;ox<=1;++ox) {
        const double weight=(ox?wx:1.0-wx)*yw;
        if(weight==0) continue;
        const int ii=i0+ox;
        if(ii<0 || ii>=width_ || jj<0 || jj>=height_) return nearest(x,y,yaw);
        for(int oh=0;oh<=1;++oh) {
          const double hw=oh?wh:1.0-wh;
          if(hw==0) continue;
          const double value=values_[node(ii,jj,(k0+oh)%bins)];
          if(!std::isfinite(value)) return nearest(x,y,yaw);
          result+=weight*hw*value;
        }
      }
    }
    return result;
  }

 private:
  static double infinity() { return std::numeric_limits<double>::infinity(); }
  static int even_round(double value) {
    // Python round(), including exact half-integer ties and negative values.
    const double lower=std::floor(value),fraction=value-lower;
    if(fraction<0.5) return static_cast<int>(lower);
    if(fraction>0.5) return static_cast<int>(lower+1);
    return static_cast<int>(std::fmod(lower,2.0)==0?lower:lower+1);
  }
  void check_deadline() const {
    if(Clock::now()>=deadline_) throw std::runtime_error("lane_route_deadline");
  }
  bool preferred(int i,int j,double heading) const {
    const auto& policy=request_.lane_policy;if(!policy.enabled) return true;
    const double lx=(i+0.5)*cell,ly=(j+0.5)*cell;
    const double x=request_.transit_grid.origin_x+cosine_*lx-sine_*ly;
    const double y=request_.transit_grid.origin_y+sine_*lx+cosine_*ly;
    if(x<policy.min_x-1e-9||x>policy.max_x+1e-9||y<policy.min_y-1e-9||y>policy.max_y+1e-9) return true;
    for(const auto& range:policy.junction_y_ranges) if(y>=range.first-1e-9&&y<=range.second+1e-9) return true;
    const double motion=std::sin(heading),center=.5*(policy.min_x+policy.max_x);
    if(std::abs(motion)<=1e-12) return false;
    return motion>0?x>=center-1e-9:x<=center+1e-9;
  }
  double motion_cost(int i,int j,int k,const Motion& motion) const {
    if(!request_.lane_policy.enabled) return motion.cost;
    const double heading=request_.transit_grid.origin_yaw+k*2*pi/bins;
    double nonpreferred=preferred(i,j,heading)?0.0:1.0;
    for(std::size_t sample=0;sample<motion.samples.size();++sample) {
      const auto& offset=motion.samples[sample];
      const double yaw=heading+motion.dk*2*pi/bins*(sample+1)/motion.samples.size();
      if(!preferred(i+offset.first,j+offset.second,yaw)) nonpreferred+=1.0;
    }
    return motion.cost*(1.0+nonpreferred/(motion.samples.size()+1));
  }
  std::size_t node(int i,int j,int k) const {
    return (static_cast<std::size_t>(j)*width_+i)*bins+k;
  }
  bool index(double x,double y,int& i,int& j) const {
    const auto& grid=request_.transit_grid;
    const double dx=x-grid.origin_x,dy=y-grid.origin_y;
    i=static_cast<int>(std::floor((cosine_*dx+sine_*dy)/cell));
    j=static_cast<int>(std::floor((-sine_*dx+cosine_*dy)/cell));
    return i>=0 && i<width_ && j>=0 && j<height_;
  }
  int heading(double yaw) const {
    const int k=even_round((yaw-request_.transit_grid.origin_yaw)/(2*pi/bins));
    return (k%bins+bins)%bins;
  }
  double nearest(double x,double y,double yaw) const {
    int i=0,j=0;
    if(!index(x,y,i,j)) return infinity();
    const int k=heading(yaw);
    const double value=values_[node(i,j,k)];
    if(std::isfinite(value)) return value;
    double best=infinity();
    for(int dj=-1;dj<=1;++dj) for(int di=-1;di<=1;++di) {
      const int ii=i+di,jj=j+dj;
      if(ii<0||ii>=width_||jj<0||jj>=height_) continue;
      for(int dk=-1;dk<=1;++dk) {
        const double candidate=values_[node(ii,jj,(k+dk+bins)%bins)];
        if(std::isfinite(candidate)) best=std::min(best,candidate+cell*(std::abs(di)+std::abs(dj)+std::abs(dk)));
      }
    }
    return best;
  }
  static void edt_line(const std::vector<double>& f,std::vector<double>& d) {
    const int n=static_cast<int>(f.size());
    std::vector<int> sites(static_cast<std::size_t>(n));
    std::vector<double> bounds(static_cast<std::size_t>(n)+1);
    int top=0;sites[0]=0;bounds[0]=-infinity();bounds[1]=infinity();
    for(int q=1;q<n;++q) {
      double intersection=0;
      for(;;) {
        const int p=sites[top];
        intersection=((f[q]+double(q)*q)-(f[p]+double(p)*p))/(2.0*(q-p));
        if(intersection>bounds[top]) break;
        --top;
      }
      ++top;sites[top]=q;bounds[top]=intersection;bounds[top+1]=infinity();
    }
    top=0;d.resize(static_cast<std::size_t>(n));
    for(int q=0;q<n;++q) {
      while(bounds[top+1]<q) ++top;
      const double difference=q-sites[top];d[q]=difference*difference+f[sites[top]];
    }
  }
  void build_free() {
    const auto& grid=request_.transit_grid;
    std::vector<unsigned char> occupied(static_cast<std::size_t>(width_)*height_,0);
    for(int y=0;y<grid.height;++y) {
      check_deadline();
      for(int x=0;x<grid.width;++x) {
        const int value=grid.cells[static_cast<std::size_t>(y)*grid.width+x];
        if(value>=0 && value<request_.limits.obstacle_threshold) continue;
        const int i=std::min(width_-1,static_cast<int>((x+0.5)*grid.resolution/cell));
        const int j=std::min(height_-1,static_cast<int>((y+0.5)*grid.resolution/cell));
        occupied[static_cast<std::size_t>(j)*width_+i]=1;
      }
    }
    const auto clearance=occupancy_clearance(width_,height_,cell,occupied,deadline_);
    const double inflation=0.5*std::max(request_.geometry.truck_width,request_.geometry.trailer_width)+0.5;
    free_.resize(occupied.size());
    for(int j=0;j<height_;++j) for(int i=0;i<width_;++i)
      free_[static_cast<std::size_t>(j)*width_+i]=
          clearance[static_cast<std::size_t>(j)*width_+i]>inflation;
  }
  void build_motions() {
    const auto& g=request_.geometry;
    const double truck_radius=std::max(1.3*g.trailer_wheelbase,g.truck_wheelbase/std::tan(request_.limits.steering));
    const double radius=std::sqrt(std::max(truck_radius*truck_radius+g.hitch_offset*g.hitch_offset-
                                          g.trailer_wheelbase*g.trailer_wheelbase,
                                          std::pow(0.25*g.trailer_wheelbase,2)));
    const double step=2*pi/bins;
    for(int k=0;k<bins;++k) {
      check_deadline();const double theta=k*step;
      Motion straight;
      straight.di=even_round(3*std::cos(theta));straight.dj=even_round(3*std::sin(theta));
      straight.cost=std::hypot(straight.di,straight.dj)*cell;
      const int count=std::max(2,2*std::max(std::abs(straight.di),std::abs(straight.dj)));
      for(int t=1;t<=count;++t)
        straight.samples.emplace_back(even_round(double(straight.di)*t/count),even_round(double(straight.dj)*t/count));
      motions_[k].push_back(straight);
      for(int sign:{1,-1}) {
        Motion turn;turn.dk=sign;
        const double curvature=sign/radius,arc=radius*step;
        turn.cost=arc*1.25;
        const int pieces=std::max(2,static_cast<int>(std::ceil(arc/(0.5*cell))));
        for(int t=1;t<=pieces;++t) {
          const double s=arc*t/pieces;
          const double sx=(std::sin(theta+s*curvature)-std::sin(theta))/curvature;
          const double sy=-(std::cos(theta+s*curvature)-std::cos(theta))/curvature;
          turn.samples.emplace_back(even_round(sx/cell),even_round(sy/cell));
        }
        turn.di=turn.samples.back().first;turn.dj=turn.samples.back().second;
        motions_[k].push_back(std::move(turn));
      }
    }
  }
  void add_source(int i,int j,int k,double cost) {
    if(i<0||i>=width_||j<0||j>=height_||!free_[static_cast<std::size_t>(j)*width_+i]) return;
    auto& value=values_[node(i,j,k)];value=std::min(value,std::max(cost,1e-9));
  }
  double setup_cost(const Approach& setup) const {
    return 3.0*request_.geometry.trailer_wheelbase*std::abs(wrap_to_pi(setup.state.psi1-setup.state.psi2));
  }
  void seed_setups() {
    for(const auto& setup:setups_) {
      check_deadline();if(!setup.lane_setup) continue;
      const auto axle=trailer_axle(setup.state,request_.geometry);
      int i=0,j=0;if(!index(axle.first,axle.second,i,j)) continue;
      if(!free_[static_cast<std::size_t>(j)*width_+i]) {
        std::tuple<int,int,int> best{1000,-1,-1};
        for(int dj=-3;dj<=3;++dj) for(int di=-3;di<=3;++di) {
          const int ii=i+di,jj=j+dj;
          if(ii>=0&&ii<width_&&jj>=0&&jj<height_&&free_[static_cast<std::size_t>(jj)*width_+ii])
            best=std::min(best,std::make_tuple(std::abs(di)+std::abs(dj),ii,jj));
        }
        if(std::get<1>(best)<0) continue;
        i=std::get<1>(best);j=std::get<2>(best);
      }
      add_source(i,j,heading(setup.state.psi2),setup_cost(setup));
    }
  }
  using Point=std::pair<double,double>;
  static std::vector<Point> clip(std::vector<Point> polygon,int i,int j) {
    for(const auto& plane:std::array<std::array<double,3>,4>{{
        {0,i*cell,1},{0,(i+1)*cell,-1},{1,j*cell,1},{1,(j+1)*cell,-1}}}) {
      if(polygon.empty()) break;
      const int axis=static_cast<int>(plane[0]);const double bound=plane[1],sign=plane[2];
      auto value=[&](const Point& p) { return axis?p.second:p.first; };
      std::vector<Point> next;Point previous=polygon.back();
      bool previous_inside=sign*(value(previous)-bound)>=0;
      for(const auto& current:polygon) {
        const bool inside=sign*(value(current)-bound)>=0;
        if(inside!=previous_inside) {
          const double f=(bound-value(previous))/(value(current)-value(previous));
          next.emplace_back(previous.first+f*(current.first-previous.first),
                            previous.second+f*(current.second-previous.second));
        }
        if(inside) next.push_back(current);
        previous=current;previous_inside=inside;
      }
      polygon=std::move(next);
    }
    return polygon;
  }
  bool contains(const State& state) const {
    return approaches_contain(state,request_.geometry,setups_,false);
  }
  void seed_windows() {
    std::vector<const Approach*> ordered;
    for(const auto& setup:setups_) if(setup.lane_setup) ordered.push_back(&setup);
    std::stable_sort(ordered.begin(),ordered.end(),[&](const Approach* a,const Approach* b) {
      return setup_cost(*a)<setup_cost(*b);
    });
    std::vector<unsigned char> accepted(values_.size(),0);
    const auto& grid=request_.transit_grid;const auto& g=request_.geometry;
    const double yaw_step=2*pi/bins;
    for(const Approach* setup:ordered) {
      check_deadline();const auto& anchor=approach_anchor(*setup);const auto axle=trailer_axle(anchor,g);
      const double yaw=anchor.psi2,c=std::cos(yaw),s=std::sin(yaw);
      std::vector<Point> box;
      const double low=-setup->backoff-setup->longitudinal_tolerance,high=setup->longitudinal_tolerance;
      const double lateral=setup->lateral_tolerance;
      for(const auto& corner:std::array<Point,4>{{{low,-lateral},{high,-lateral},{high,lateral},{low,lateral}}}) {
        const double dx=axle.first+corner.first*c-corner.second*s-grid.origin_x;
        const double dy=axle.second+corner.first*s+corner.second*c-grid.origin_y;
        box.emplace_back(cosine_*dx+sine_*dy,-sine_*dx+cosine_*dy);
      }
      std::vector<std::pair<int,double>> yaws;
      for(int k=0;k<bins;++k) {
        const double error=wrap_to_pi(grid.origin_yaw+k*yaw_step-yaw);
        if(std::abs(error)>setup->yaw_tolerance+0.5*yaw_step) continue;
        const double reserve=std::min(1e-8,setup->yaw_tolerance/2);
        const double representative=yaw+std::clamp(error,-setup->yaw_tolerance+reserve,setup->yaw_tolerance-reserve);
        if(heading(representative)==k) yaws.emplace_back(k,representative);
      }
      const double own=wrap_to_pi(setup->state.psi1-setup->state.psi2);
      const double gamma_reserve=std::min(1e-8,setup->max_articulation/2);
      const std::array<double,4> gammas{{0.0,own,-setup->max_articulation,setup->max_articulation}};
      double min_x=infinity(),min_y=infinity(),max_x=-infinity(),max_y=-infinity();
      for(const auto& p:box) { min_x=std::min(min_x,p.first);max_x=std::max(max_x,p.first);
                              min_y=std::min(min_y,p.second);max_y=std::max(max_y,p.second); }
      const int i0=std::max(0,static_cast<int>(std::floor(min_x/cell))),
                i1=std::min(width_-1,static_cast<int>(std::floor(max_x/cell))),
                j0=std::max(0,static_cast<int>(std::floor(min_y/cell))),
                j1=std::min(height_-1,static_cast<int>(std::floor(max_y/cell)));
      for(int j=j0;j<=j1;++j) for(int i=i0;i<=i1;++i) {
        check_deadline();if(!free_[static_cast<std::size_t>(j)*width_+i]) continue;
        const auto intersection=clip(box,i,j);if(intersection.empty()) continue;
        double lx=0,ly=0;for(const auto& p:intersection) { lx+=p.first;ly+=p.second; }
        lx/=intersection.size();ly/=intersection.size();
        const double x=grid.origin_x+cosine_*lx-sine_*ly,y=grid.origin_y+sine_*lx+cosine_*ly;
        int ii=0,jj=0;if(!index(x,y,ii,jj)||ii!=i||jj!=j) continue;
        for(const auto& candidate:yaws) {
          const auto key=node(i,j,candidate.first);if(accepted[key]) continue;
          for(double gamma:gammas) {
            check_deadline();gamma=std::clamp(gamma,-setup->max_articulation+gamma_reserve,
                                                   setup->max_articulation-gamma_reserve);
            const double psi2=candidate.second,psi1=psi2+gamma;
            const State state{x+g.trailer_wheelbase*std::cos(psi2)-g.hitch_offset*std::cos(psi1),
                              y+g.trailer_wheelbase*std::sin(psi2)-g.hitch_offset*std::sin(psi1),psi1,psi2};
            if(contains(state)&&state_valid(state,g,grid,request_.limits)) {
              accepted[key]=1;const double cost=setup_cost(*setup);
              window_sources_.emplace_back(key,cost);
              add_source(i,j,candidate.first,cost);break;
            }
          }
        }
      }
    }
  }
  void solve() {
    using Item=std::pair<double,std::size_t>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> open;
    for(std::size_t key=0;key<values_.size();++key)
      if(std::isfinite(values_[key])) open.emplace(values_[key],key);
    std::array<std::vector<std::pair<int,const Motion*>>,bins> incoming;
    for(int k=0;k<bins;++k) for(const auto& motion:motions_[k])
      incoming[(k+motion.dk+bins)%bins].emplace_back(k,&motion);
    std::size_t pops=0;
    while(!open.empty()) {
      if((pops++&255)==0) check_deadline();
      const auto item=open.top();open.pop();const double cost=item.first;const auto key=item.second;
      if(cost>values_[key]) continue;
      const int k=static_cast<int>(key%bins);const auto spatial=key/bins;
      const int i=static_cast<int>(spatial%width_),j=static_cast<int>(spatial/width_);
      for(const auto& arrival:incoming[k]) {
        const auto& motion=*arrival.second;const int predecessor_i=i-motion.di,predecessor_j=j-motion.dj;
        if(predecessor_i<0||predecessor_i>=width_||predecessor_j<0||predecessor_j>=height_||
           !free_[static_cast<std::size_t>(predecessor_j)*width_+predecessor_i]) continue;
        bool valid=true;
        for(const auto& sample:motion.samples) {
          const int ii=predecessor_i+sample.first,jj=predecessor_j+sample.second;
          if(ii<0||ii>=width_||jj<0||jj>=height_||!free_[static_cast<std::size_t>(jj)*width_+ii]) {
            valid=false;break;
          }
        }
        if(!valid) continue;
        const auto predecessor=node(predecessor_i,predecessor_j,arrival.first);
        const double next=cost+motion_cost(predecessor_i,predecessor_j,arrival.first,motion);
        if(next<values_[predecessor]) { values_[predecessor]=next;open.emplace(next,predecessor); }
      }
    }
    check_deadline();
  }

  const Request& request_;
  const std::vector<Approach>& setups_;
  Deadline deadline_;
  int width_{},height_{};
  double cosine_{},sine_{};
  std::vector<unsigned char> free_;
  std::array<std::vector<Motion>,bins> motions_;
  std::vector<double> values_;
  std::vector<std::pair<std::size_t,double>> window_sources_;
};
SearchResult search_lane_prepared(const Request&,const State&,double steering,int direction,
    double distance_since_switch,const std::vector<Approach>&,Deadline,const PointRouteField&);
} // namespace v5::detail
