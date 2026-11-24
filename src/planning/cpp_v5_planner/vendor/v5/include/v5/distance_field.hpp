#pragma once
#include "v5/planner.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace v5::detail {
inline void squared_edt_line(const std::vector<double>& input,std::vector<double>& output) {
  const int n=static_cast<int>(input.size());
  std::vector<int> sites(static_cast<std::size_t>(n));
  std::vector<double> bounds(static_cast<std::size_t>(n)+1);
  int top=0;sites[0]=0;
  bounds[0]=-std::numeric_limits<double>::infinity();bounds[1]=-bounds[0];
  for(int q=1;q<n;++q) {
    double intersection=0;
    for(;;) {
      const int p=sites[top];
      intersection=((input[q]+double(q)*q)-(input[p]+double(p)*p))/(2.0*(q-p));
      if(intersection>bounds[top]) break;
      --top;
    }
    ++top;sites[top]=q;bounds[top]=intersection;bounds[top+1]=std::numeric_limits<double>::infinity();
  }
  top=0;output.resize(static_cast<std::size_t>(n));
  for(int q=0;q<n;++q) {
    while(bounds[top+1]<q) ++top;
    const double difference=q-sites[top];output[q]=difference*difference+input[sites[top]];
  }
}

// Equivalent to scipy.ndimage.distance_transform_edt(np.pad(~occupied,1))[1:-1,1:-1].
// The occupied mask and returned table are request-local; no map answers are cached.
inline std::vector<double> occupancy_clearance(int width,int height,double resolution,
    const std::vector<unsigned char>& occupied,Deadline deadline=Deadline::max()) {
  if(width<=0||height<=0||occupied.size()!=static_cast<std::size_t>(width)*height)
    throw std::invalid_argument("invalid_distance_field_shape");
  const auto check=[&] {
    if(Clock::now()>=deadline) throw std::runtime_error("distance_field_deadline");
  };
  check();const int w=width+2,h=height+2;
  std::vector<double> table(static_cast<std::size_t>(w)*h,0.0),line,transformed;
  for(int j=1;j<h-1;++j) {
    check();
    for(int i=1;i<w-1;++i)
      table[static_cast<std::size_t>(j)*w+i]=occupied[static_cast<std::size_t>(j-1)*width+i-1]?0.0:1e15;
  }
  for(int j=0;j<h;++j) {
    check();line.assign(table.begin()+static_cast<std::ptrdiff_t>(j)*w,
                        table.begin()+static_cast<std::ptrdiff_t>(j+1)*w);
    squared_edt_line(line,transformed);
    std::copy(transformed.begin(),transformed.end(),table.begin()+static_cast<std::ptrdiff_t>(j)*w);
  }
  for(int i=0;i<w;++i) {
    check();line.resize(static_cast<std::size_t>(h));
    for(int j=0;j<h;++j) line[j]=table[static_cast<std::size_t>(j)*w+i];
    squared_edt_line(line,transformed);
    for(int j=0;j<h;++j) table[static_cast<std::size_t>(j)*w+i]=transformed[j];
  }
  std::vector<double> output(occupied.size());
  for(int j=0;j<height;++j) {
    check();
    for(int i=0;i<width;++i)
      output[static_cast<std::size_t>(j)*width+i]=std::sqrt(table[static_cast<std::size_t>(j+1)*w+i+1])*resolution;
  }
  return output;
}
}
