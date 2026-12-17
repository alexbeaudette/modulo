#include "cpp_v5_planner/adapter.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace cpp_v5_planner {
namespace {
struct Element {
  std::string name;
  std::map<std::string,std::string> attributes;
  std::vector<Element> children;
  std::string attr(const std::string& key, const std::string& fallback = "") const {
    const auto found=attributes.find(key);
    return found==attributes.end()?fallback:found->second;
  }
};
// Minimal strict XML reader for the OSM subset. It accepts ordinary XML quoting,
// declarations and comments, but never resolves external entities or a DTD.
class XmlReader {
public:
  explicit XmlReader(const std::string& text):text_(text) {}
  Element read() {
    if(text_.size()>=3 && static_cast<unsigned char>(text_[0])==0xef &&
        static_cast<unsigned char>(text_[1])==0xbb && static_cast<unsigned char>(text_[2])==0xbf) pos_=3;
    skip(); auto result=element(0); skip();
    if(pos_!=text_.size()) fail("trailing XML content");
    return result;
  }
private:
  const std::string& text_; std::size_t pos_{};
  [[noreturn]] void fail(const std::string& why) const {
    throw std::invalid_argument("invalid Lanelet2 XML: "+why+" at byte "+std::to_string(pos_));
  }
  bool starts(const std::string& value) const { return text_.compare(pos_,value.size(),value)==0; }
  void whitespace() {while(pos_<text_.size()&&std::isspace(static_cast<unsigned char>(text_[pos_])))++pos_;}
  void skip() {
    for(;;) {
      whitespace(); std::string end;
      if(starts("<!--"))end="-->"; else if(starts("<?"))end="?>"; else break;
      const auto finish=text_.find(end,pos_+2); if(finish==std::string::npos)fail("unterminated comment/declaration");
      pos_=finish+end.size();
    }
  }
  std::string name() {
    const auto begin=pos_;
    while(pos_<text_.size()) {
      const auto ch=static_cast<unsigned char>(text_[pos_]);
      if(!std::isalnum(ch)&&ch!='_'&&ch!=':'&&ch!='-'&&ch!='.')break;
      ++pos_;
    }
    if(begin==pos_)fail("expected name");
    return text_.substr(begin,pos_-begin);
  }
  std::string quoted() {
    if(pos_>=text_.size()||(text_[pos_]!='\''&&text_[pos_]!='"'))fail("expected quoted attribute");
    const char quote=text_[pos_++]; std::string result;
    while(pos_<text_.size()&&text_[pos_]!=quote) {
      const char ch=text_[pos_++];
      if(ch=='<')fail("unescaped attribute character");
      if(ch!='&') { result+=ch; continue; }
      const auto finish=text_.find(';',pos_); if(finish==std::string::npos)fail("unterminated entity");
      const auto entity=text_.substr(pos_,finish-pos_); pos_=finish+1;
      if(entity=="amp")result+='&';else if(entity=="lt")result+='<';else if(entity=="gt")result+='>';
      else if(entity=="quot")result+='"';else if(entity=="apos")result+='\'';
      else fail("unsupported entity");
    }
    if(pos_>=text_.size())fail("unterminated attribute");
    ++pos_; return result;
  }
  Element element(int depth) {
    if(depth>64)fail("excessive nesting");
    if(pos_>=text_.size()||text_[pos_++]!='<')fail("expected element");
    Element out; out.name=name();
    for(;;) {
      whitespace();
      if(starts("/>")) {pos_+=2;return out;}
      if(starts(">")) {++pos_;break;}
      const auto key=name();whitespace();
      if(pos_>=text_.size()||text_[pos_++]!='=')fail("expected attribute equals");
      whitespace(); const auto value=quoted();
      if(!out.attributes.emplace(key,value).second)fail("duplicate attribute");
    }
    for(;;) {
      skip();
      if(starts("</")) {
        pos_+=2;const auto close=name();whitespace();
        if(close!=out.name||pos_>=text_.size()||text_[pos_++]!='>')fail("mismatched close tag");
        return out;
      }
      if(pos_>=text_.size())fail("unterminated element");
      if(text_[pos_]=='<')out.children.push_back(element(depth+1));
      else { // OSM primitives contain no relevant text.
        const auto finish=text_.find('<',pos_);if(finish==std::string::npos)fail("unterminated element text");
        pos_=finish;
      }
    }
  }
};
std::string lower_trim(std::string value) {
  const auto first=value.find_first_not_of(" \t\r\n");
  if(first==std::string::npos)return "";
  value=value.substr(first,value.find_last_not_of(" \t\r\n")-first+1);
  for(char& ch:value)ch=static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return value;
}
double number(const std::string& value) {
  std::size_t consumed=0;double result;
  try {result=std::stod(value,&consumed);}catch(const std::exception&) {throw std::invalid_argument("invalid map number: "+value);}
  if(consumed!=value.size()||!std::isfinite(result))throw std::invalid_argument("invalid map number: "+value);
  return result;
}
std::map<std::string,std::string> tags(const Element& element) {
  std::map<std::string,std::string> result;
  for(const auto& child:element.children)if(child.name=="tag")result[child.attr("k")]=child.attr("v");
  return result;
}
std::string get(const std::map<std::string,std::string>& values,const std::string& name,const std::string& fallback="") {
  const auto found=values.find(name);return found==values.end()?fallback:found->second;
}
Polygon open_ring(Polygon points) {
  if(points.size()>1&&std::hypot(points.front().first-points.back().first,points.front().second-points.back().second)<1e-9)points.pop_back();
  return points;
}
double cross(const Point& o,const Point& a,const Point& b) {
  return (a.first-o.first)*(b.second-o.second)-(a.second-o.second)*(b.first-o.first);
}
Polygon convex_hull(Polygon points) {
  for(auto& p:points){p.first=std::nearbyint(p.first*1e9)/1e9;p.second=std::nearbyint(p.second*1e9)/1e9;}
  std::sort(points.begin(),points.end());points.erase(std::unique(points.begin(),points.end()),points.end());
  if(points.size()<3)throw std::invalid_argument("parking space polygon is degenerate");
  Polygon lower,upper;
  for(const auto& p:points){while(lower.size()>=2&&cross(lower[lower.size()-2],lower.back(),p)<=0)lower.pop_back();lower.push_back(p);}
  for(auto it=points.rbegin();it!=points.rend();++it){while(upper.size()>=2&&cross(upper[upper.size()-2],upper.back(),*it)<=0)upper.pop_back();upper.push_back(*it);}
  lower.pop_back();upper.pop_back();lower.insert(lower.end(),upper.begin(),upper.end());
  if(lower.size()<3)throw std::invalid_argument("parking space polygon is degenerate");
  return lower;
}
ParkingSpace parking_space(const std::string& id,const Polygon& points,const std::map<std::string,std::string>& values) {
  const bool closed=points.size()>3&&std::hypot(points.front().first-points.back().first,points.front().second-points.back().second)<1e-9;
  Polygon polygon;
  if(closed)polygon=open_ring(points);
  else {
    const auto width=get(values,"width");
    if(width.empty())throw std::invalid_argument("parking_space "+id+" is an open linestring without a width tag");
    const double half=.5*number(width);
    if(points.size()<2||half<=0)throw std::invalid_argument("parking space needs two points and positive width");
    Polygon left,right;
    for(std::size_t i=0;i<points.size();++i) {
      const auto& a=points[i?i-1:0];const auto& b=points[std::min(points.size()-1,i+1)];
      const auto& p=points[i];const double heading=std::atan2(b.second-a.second,b.first-a.first);
      const double nx=-std::sin(heading)*half,ny=std::cos(heading)*half;
      left.emplace_back(p.first+nx,p.second+ny);right.emplace_back(p.first-nx,p.second-ny);
    }
    polygon=right;polygon.insert(polygon.end(),left.rbegin(),left.rend());
  }
  const auto arrival=lower_trim(get(values,"arrival_direction"));
  if(!arrival.empty()&&arrival!="forward"&&arrival!="reverse")throw std::invalid_argument("parking_space "+id+": arrival_direction must be forward or reverse");
  const auto occupied=lower_trim(get(values,"occupied","no"));
  const auto entry=get(values,"entry_yaw_rad");
  const auto kind=lower_trim(get(values,"parking_type"));
  if(!entry.empty()&&(!arrival.empty()||kind=="parallel"))
    throw std::invalid_argument("parking_space "+id+": conflicting entry and arrival settings");
  return {id,convex_hull(polygon),occupied=="yes"||occupied=="true"||occupied=="1",
          kind,arrival=="forward"?1:arrival=="reverse"?-1:0,
          entry.empty()?std::nullopt:std::optional<double>{number(entry)}};
}
} // namespace

bool point_in_polygon(double x,double y,const Polygon& polygon) {
  bool inside=false;
  for(std::size_t i=0;i<polygon.size();++i) {
    const auto& a=polygon[i];const auto& b=polygon[(i+1)%polygon.size()];
    if(a.second==b.second)continue;
    const bool crosses=(a.second>y)!=(b.second>y);
    const double crossing=a.first+(y-a.second)*(b.first-a.first)/(b.second-a.second);
    if(crosses&&x<crossing)inside=!inside;
  }
  return inside;
}
YardMap load_lanelet2_map(const std::string& path) {
  std::ifstream stream(path,std::ios::binary);if(!stream)throw std::invalid_argument("lanelet2 map not found: "+path);
  std::ostringstream text;text<<stream.rdbuf();return parse_lanelet2_osm(text.str(),path);
}
YardMap parse_lanelet2_osm(const std::string& xml,const std::string& source) {
  const auto root=XmlReader(xml).read();if(root.name!="osm")throw std::invalid_argument("expected OSM root");
  std::map<std::string,Point> nodes;
  struct Way {Polygon points;std::map<std::string,std::string> values;};
  std::map<std::string,Way> ways;
  for(const auto& node:root.children)if(node.name=="node") {
    const auto values=tags(node);
    if(!values.count("local_x")||!values.count("local_y"))throw std::invalid_argument("lanelet2 node "+node.attr("id")+" has no local_x/local_y tags");
    nodes[node.attr("id")]={number(values.at("local_x")),number(values.at("local_y"))};
  }
  for(const auto& way:root.children)if(way.name=="way") {
    Way data;data.values=tags(way);
    for(const auto& nd:way.children)if(nd.name=="nd") {
      const auto found=nodes.find(nd.attr("ref"));if(found==nodes.end())throw std::invalid_argument("lanelet2 way references missing node "+nd.attr("ref"));
      data.points.push_back(found->second);
    }
    ways[way.attr("id")]=std::move(data);
  }
  YardMap result;result.source=source;
  for(const auto& relation:root.children)if(relation.name=="relation") {
    const auto values=tags(relation);
    if(get(values,"type")!="lanelet"||get(values,"subtype","road")=="crosswalk"||get(values,"subtype","road")=="walkway")continue;
    std::map<std::string,std::string> members;
    for(const auto& member:relation.children)if(member.name=="member"&&member.attr("type")=="way")members[member.attr("role")]=member.attr("ref");
    if(!members.count("left")||!members.count("right"))throw std::invalid_argument("lanelet lacks left or right bound");
    if(!ways.count(members["left"])||!ways.count(members["right"]))throw std::invalid_argument("lanelet references missing way");
    auto polygon=ways.at(members["left"]).points;const auto& right=ways.at(members["right"]).points;
    polygon.insert(polygon.end(),right.rbegin(),right.rend());result.drivable.push_back(open_ring(std::move(polygon)));
  }
  std::vector<std::string> ids;for(const auto& way:ways)ids.push_back(way.first);
  try {std::sort(ids.begin(),ids.end(),[](const auto& a,const auto& b){return std::stoll(a)<std::stoll(b);});}
  catch(const std::exception&){throw std::invalid_argument("OSM way id must be a signed integer");}
  for(const auto& id:ids) {
    const auto& way=ways.at(id);const auto kind=get(way.values,"type");
    if(kind=="parking_lot")result.drivable.push_back(open_ring(way.points));
    else if(kind=="obstacle")result.obstacles.push_back(open_ring(way.points));
    else if(kind=="parking_space")result.parking_spaces.push_back(parking_space(id,way.points,way.values));
  }
  for(const auto* polygons:{&result.drivable,&result.obstacles})for(const auto& polygon:*polygons)
    if(polygon.size()<3)throw std::invalid_argument("lanelet2 polygons need at least three distinct points");
  return result;
}
v5::Grid rasterize(const YardMap& map,double resolution,double padding,const std::vector<std::string>& occupied_space_ids) {
  if(!std::isfinite(resolution)||resolution<=0||!std::isfinite(padding)||padding<0)throw std::invalid_argument("grid resolution/padding invalid");
  double xmin=std::numeric_limits<double>::infinity(),ymin=xmin,xmax=-xmin,ymax=-xmin;
  auto bounds=[&](const Polygon& polygon){for(const auto& p:polygon){xmin=std::min(xmin,p.first);ymin=std::min(ymin,p.second);xmax=std::max(xmax,p.first);ymax=std::max(ymax,p.second);}};
  for(const auto& p:map.drivable)bounds(p);for(const auto& p:map.parking_spaces)bounds(p.polygon);
  if(!std::isfinite(xmin)||xmax<=xmin||ymax<=ymin)throw std::invalid_argument("lanelet2 map has no drivable area");
  // Keep the source operation order: algebraic reassociation can change a
  // ceil at an exact cell boundary for fractional map coordinates.
  const double origin_x=xmin-padding,origin_y=ymin-padding;
  const double w=std::ceil((xmax+padding-origin_x)/resolution);
  const double h=std::ceil((ymax+padding-origin_y)/resolution);
  if(w<1||h<1||w>100000||h>100000||w*h>100000000)throw std::invalid_argument("occupancy grid dimensions exceed safe allocation");
  v5::Grid grid;grid.width=static_cast<int>(w);grid.height=static_cast<int>(h);grid.resolution=resolution;
  grid.origin_x=origin_x;grid.origin_y=origin_y;
  const auto size=static_cast<std::size_t>(grid.width)*grid.height;
  std::vector<bool> free(size,false),blocked(size,false);
  std::set<std::string> occupied(occupied_space_ids.begin(),occupied_space_ids.end());
  auto unknown=occupied;
  for(const auto& space:map.parking_spaces)unknown.erase(space.id);
  if(!unknown.empty())throw std::invalid_argument("occupied parking space not in map: "+*unknown.begin());
  auto paint=[&](std::vector<bool>& mask,const Polygon& p) {
    if(p.size()<3)throw std::invalid_argument("degenerate occupancy polygon");
    double ax=p[0].first,bx=ax,ay=p[0].second,by=ay;
    for(const auto& q:p){if(!std::isfinite(q.first)||!std::isfinite(q.second))throw std::invalid_argument("nonfinite polygon");ax=std::min(ax,q.first);bx=std::max(bx,q.first);ay=std::min(ay,q.second);by=std::max(by,q.second);}
    const int c0=std::max(0,static_cast<int>(std::floor((ax-grid.origin_x)/resolution)));
    const int c1=std::min(grid.width-1,static_cast<int>(std::ceil((bx-grid.origin_x)/resolution)));
    const int r0=std::max(0,static_cast<int>(std::floor((ay-grid.origin_y)/resolution)));
    const int r1=std::min(grid.height-1,static_cast<int>(std::ceil((by-grid.origin_y)/resolution)));
    for(int row=r0;row<=r1;++row)for(int column=c0;column<=c1;++column)
      if(point_in_polygon(grid.origin_x+(column+.5)*resolution,grid.origin_y+(row+.5)*resolution,p))mask[static_cast<std::size_t>(row)*grid.width+column]=true;
  };
  for(const auto& p:map.drivable)paint(free,p);
  for(const auto& p:map.parking_spaces)paint((p.occupied||occupied.count(p.id))?blocked:free,p.polygon);
  for(const auto& p:map.obstacles)paint(blocked,p);
  grid.cells.resize(size);for(std::size_t i=0;i<size;++i)grid.cells[i]=free[i]&&!blocked[i]?0:100;
  grid.validate();return grid;
}
} // namespace cpp_v5_planner
