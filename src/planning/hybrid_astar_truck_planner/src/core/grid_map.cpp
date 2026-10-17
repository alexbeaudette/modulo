#include "hybrid_astar_truck_planner/grid_map.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace hybrid_astar_truck_planner
{

GridMap::GridMap(int width, int height, double resolution, double origin_x, double origin_y)
: width_(width), height_(height), resolution_(resolution), origin_x_(origin_x), origin_y_(origin_y),
  occ_(static_cast<size_t>(width) * height, 1)
{
}

void GridMap::fillPolygon(const Polygon & polygon, uint8_t value)
{
  const size_t n = polygon.size();
  if (n < 3) {return;}
  double ymin = polygon[0][1], ymax = polygon[0][1];
  for (const auto & p : polygon) {
    ymin = std::min(ymin, p[1]);
    ymax = std::max(ymax, p[1]);
  }
  const int j0 = std::max(0, static_cast<int>(std::ceil((ymin - origin_y_) / resolution_ - 0.5)));
  const int j1 =
    std::min(height_ - 1, static_cast<int>(std::floor((ymax - origin_y_) / resolution_ - 0.5)));
  std::vector<double> xs;
  for (int j = j0; j <= j1; ++j) {
    const double y = origin_y_ + (j + 0.5) * resolution_;
    xs.clear();
    for (size_t k = 0; k < n; ++k) {
      const Point2 & a = polygon[k];
      const Point2 & b = polygon[(k + 1) % n];
      if ((a[1] <= y && y < b[1]) || (b[1] <= y && y < a[1])) {
        xs.push_back(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
      }
    }
    std::sort(xs.begin(), xs.end());
    for (size_t k = 0; k + 1 < xs.size(); k += 2) {
      const int i0 = std::max(0, static_cast<int>(std::ceil((xs[k] - origin_x_) / resolution_ - 0.5)));
      const int i1 = std::min(
        width_ - 1, static_cast<int>(std::floor((xs[k + 1] - origin_x_) / resolution_ - 0.5)));
      for (int i = i0; i <= i1; ++i) {occ_[static_cast<size_t>(j) * width_ + i] = value;}
    }
  }
}

void GridMap::drawPolyline(const Polygon & line, uint8_t value)
{
  for (size_t k = 0; k + 1 < line.size(); ++k) {
    const double dx = line[k + 1][0] - line[k][0];
    const double dy = line[k + 1][1] - line[k][1];
    const int steps = std::max(1, static_cast<int>(std::ceil(std::hypot(dx, dy) / (0.25 * resolution_))));
    for (int t = 0; t <= steps; ++t) {
      const double x = line[k][0] + dx * t / steps;
      const double y = line[k][1] + dy * t / steps;
      const int i = static_cast<int>(std::floor((x - origin_x_) / resolution_));
      const int j = static_cast<int>(std::floor((y - origin_y_) / resolution_));
      if (i >= 0 && j >= 0 && i < width_ && j < height_) {
        occ_[static_cast<size_t>(j) * width_ + i] = value;
      }
    }
  }
}

namespace
{
// Felzenszwalb & Huttenlocher squared distance transform of a sampled function.
void edt1d(const double * f, int n, double * d, int * v, double * z)
{
  int k = 0;
  v[0] = 0;
  z[0] = -std::numeric_limits<double>::infinity();
  z[1] = std::numeric_limits<double>::infinity();
  for (int q = 1; q < n; ++q) {
    auto intersect = [&](int p) {
        return ((f[q] + static_cast<double>(q) * q) - (f[p] + static_cast<double>(p) * p)) /
               (2.0 * q - 2.0 * p);
      };
    double s = intersect(v[k]);
    while (s <= z[k]) {  // z[0] = -inf stops this at k = 0
      --k;
      s = intersect(v[k]);
    }
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = std::numeric_limits<double>::infinity();
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < q) {++k;}
    const double dq = q - v[k];
    d[q] = dq * dq + f[v[k]];
  }
}
}  // namespace

void GridMap::finalize()
{
  const int w = width_, h = height_;
  const double big = 1e12;
  std::vector<double> g(static_cast<size_t>(w) * h);
  const int n = std::max(w, h);
  std::vector<double> f(n), d(n), z(n + 1);
  std::vector<int> v(n);
  // Columns
  for (int i = 0; i < w; ++i) {
    for (int j = 0; j < h; ++j) {f[j] = occ_[static_cast<size_t>(j) * w + i] ? 0.0 : big;}
    edt1d(f.data(), h, d.data(), v.data(), z.data());
    for (int j = 0; j < h; ++j) {g[static_cast<size_t>(j) * w + i] = d[j];}
  }
  // Rows
  dist_.assign(static_cast<size_t>(w) * h, 0.0f);
  for (int j = 0; j < h; ++j) {
    for (int i = 0; i < w; ++i) {f[i] = g[static_cast<size_t>(j) * w + i];}
    edt1d(f.data(), w, d.data(), v.data(), z.data());
    for (int i = 0; i < w; ++i) {
      // Outside the map counts as occupied: the first outside cell centre is
      // min(i + 1, j + 1, w - i, h - j) cells away.
      const double edge = std::min(std::min(i + 1, j + 1), std::min(w - i, h - j));
      const double cells = std::min(std::sqrt(d[i]), edge);
      dist_[static_cast<size_t>(j) * w + i] = static_cast<float>(cells * resolution_);
    }
  }
  prefix_.assign(static_cast<size_t>(h) * (w + 1), 0);
  for (int j = 0; j < h; ++j) {
    int32_t * row = &prefix_[static_cast<size_t>(j) * (w + 1)];
    const uint8_t * occ = &occ_[static_cast<size_t>(j) * w];
    for (int i = 0; i < w; ++i) {row[i + 1] = row[i] + (occ[i] ? 1 : 0);}
  }
}

bool GridMap::rectOccupied(double cx, double cy, double c, double s, double hl, double hw) const
{
  const double ex = std::fabs(c) * hl + std::fabs(s) * hw;
  const double ey = std::fabs(s) * hl + std::fabs(c) * hw;
  if (cx - ex < origin_x_ || cy - ey < origin_y_ || cx + ex > origin_x_ + width_ * resolution_ ||
    cy + ey > origin_y_ + height_ * resolution_)
  {
    return true;
  }
  const double inv = 1.0 / resolution_;
  const int j0 = std::max(0, static_cast<int>(std::ceil((cy - ey - origin_y_) * inv - 0.5)));
  const int j1 = std::min(height_ - 1, static_cast<int>(std::floor((cy + ey - origin_y_) * inv - 0.5)));
  const bool use_c = std::fabs(c) > 1e-9;
  const bool use_s = std::fabs(s) > 1e-9;
  for (int j = j0; j <= j1; ++j) {
    const double dy = origin_y_ + (j + 0.5) * resolution_ - cy;
    double t0 = -1e18, t1 = 1e18;
    // Along the body axis: |t c + dy s| <= hl
    if (use_c) {
      double a = (-hl - dy * s) / c, b = (hl - dy * s) / c;
      if (a > b) {std::swap(a, b);}
      t0 = std::max(t0, a);
      t1 = std::min(t1, b);
    } else if (std::fabs(dy * s) > hl) {
      continue;
    }
    // Across the body: |-t s + dy c| <= hw
    if (use_s) {
      double a = (dy * c - hw) / s, b = (dy * c + hw) / s;
      if (a > b) {std::swap(a, b);}
      t0 = std::max(t0, a);
      t1 = std::min(t1, b);
    } else if (std::fabs(dy * c) > hw) {
      continue;
    }
    if (t0 > t1) {continue;}
    const int i0 = std::max(0, static_cast<int>(std::ceil((cx + t0 - origin_x_) * inv - 0.5)));
    const int i1 = std::min(width_ - 1, static_cast<int>(std::floor((cx + t1 - origin_x_) * inv - 0.5)));
    if (i0 > i1) {continue;}
    const int32_t * row = &prefix_[static_cast<size_t>(j) * (width_ + 1)];
    if (row[i1 + 1] - row[i0] > 0) {return true;}
  }
  return false;
}

bool pointInPolygon(double x, double y, const Polygon & polygon)
{
  bool inside = false;
  const size_t n = polygon.size();
  for (size_t i = 0, j = n - 1; i < n; j = i++) {
    const auto & a = polygon[i];
    const auto & b = polygon[j];
    if (((a[1] > y) != (b[1] > y)) && (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])) {
      inside = !inside;
    }
  }
  return inside;
}

// ---------------------------------------------------------------- lanelet2 OSM

namespace
{

struct XmlTag
{
  std::string name;
  std::vector<std::pair<std::string, std::string>> attrs;
  bool closing{false};
  bool self_closing{false};

  const std::string * attr(const char * key) const
  {
    for (const auto & kv : attrs) {
      if (kv.first == key) {return &kv.second;}
    }
    return nullptr;
  }
};

// Minimal XML tag scanner: enough for OSM (no CDATA, entities left as-is).
class XmlScanner
{
public:
  explicit XmlScanner(const std::string & text)
  : t_(text) {}

  bool next(XmlTag & tag)
  {
    while (true) {
      pos_ = t_.find('<', pos_);
      if (pos_ == std::string::npos) {return false;}
      if (t_.compare(pos_, 4, "<!--") == 0) {
        pos_ = t_.find("-->", pos_);
        if (pos_ == std::string::npos) {return false;}
        continue;
      }
      if (pos_ + 1 < t_.size() && (t_[pos_ + 1] == '?' || t_[pos_ + 1] == '!')) {
        pos_ = t_.find('>', pos_);
        if (pos_ == std::string::npos) {return false;}
        continue;
      }
      break;
    }
    size_t p = pos_ + 1;
    tag = XmlTag();
    if (p < t_.size() && t_[p] == '/') {
      tag.closing = true;
      ++p;
    }
    const size_t name_start = p;
    while (p < t_.size() && !std::isspace(static_cast<unsigned char>(t_[p])) && t_[p] != '>' &&
      t_[p] != '/')
    {
      ++p;
    }
    tag.name = t_.substr(name_start, p - name_start);
    while (p < t_.size()) {
      while (p < t_.size() && std::isspace(static_cast<unsigned char>(t_[p]))) {++p;}
      if (p >= t_.size()) {break;}
      if (t_[p] == '>') {
        ++p;
        break;
      }
      if (t_[p] == '/') {
        tag.self_closing = true;
        ++p;
        continue;
      }
      const size_t key_start = p;
      while (p < t_.size() && t_[p] != '=' && !std::isspace(static_cast<unsigned char>(t_[p])) &&
        t_[p] != '>')
      {
        ++p;
      }
      std::string key = t_.substr(key_start, p - key_start);
      while (p < t_.size() && (std::isspace(static_cast<unsigned char>(t_[p])) || t_[p] == '=')) {++p;}
      if (p < t_.size() && (t_[p] == '"' || t_[p] == '\'')) {
        const char q = t_[p++];
        const size_t val_start = p;
        while (p < t_.size() && t_[p] != q) {++p;}
        tag.attrs.emplace_back(std::move(key), t_.substr(val_start, p - val_start));
        ++p;
      }
    }
    pos_ = p;
    return true;
  }

private:
  const std::string & t_;
  size_t pos_{0};
};

struct OsmWay
{
  std::vector<long long> refs;
  std::map<std::string, std::string> tags;
};

struct OsmRelation
{
  std::vector<std::pair<std::string, long long>> way_members;  // role, ref
  std::map<std::string, std::string> tags;
};

Polygon convexHull(Polygon pts)
{
  std::sort(pts.begin(), pts.end());
  pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
  if (pts.size() < 3) {return pts;}
  auto cross = [](const Point2 & o, const Point2 & a, const Point2 & b) {
      return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    };
  Polygon hull(2 * pts.size());
  size_t k = 0;
  for (size_t i = 0; i < pts.size(); ++i) {
    while (k >= 2 && cross(hull[k - 2], hull[k - 1], pts[i]) <= 0) {--k;}
    hull[k++] = pts[i];
  }
  for (size_t i = pts.size() - 1, t = k + 1; i > 0; --i) {
    while (k >= t && cross(hull[k - 2], hull[k - 1], pts[i - 1]) <= 0) {--k;}
    hull[k++] = pts[i - 1];
  }
  hull.resize(k - 1);
  return hull;
}

bool isClosed(const std::vector<long long> & refs)
{
  return refs.size() >= 4 && refs.front() == refs.back();
}

}  // namespace

bool loadLanelet2Osm(
  const std::string & path, double resolution, double padding, MapData & out, std::string & error)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    error = "cannot open " + path;
    return false;
  }
  std::stringstream buffer;
  buffer << in.rdbuf();
  const std::string text = buffer.str();

  std::unordered_map<long long, Point2> nodes;
  std::unordered_map<long long, OsmWay> ways;
  std::vector<OsmRelation> relations;

  XmlScanner scanner(text);
  XmlTag tag;
  enum class Ctx { kNone, kNode, kWay, kRelation } ctx = Ctx::kNone;
  long long cur_id = 0;
  std::map<std::string, std::string> cur_tags;
  OsmWay cur_way;
  OsmRelation cur_rel;
  auto finish_node = [&]() {
      auto x = cur_tags.find("local_x");
      auto y = cur_tags.find("local_y");
      if (x != cur_tags.end() && y != cur_tags.end()) {
        nodes[cur_id] = {std::atof(x->second.c_str()), std::atof(y->second.c_str())};
      }
    };
  while (scanner.next(tag)) {
    if (tag.closing) {
      if (tag.name == "node" && ctx == Ctx::kNode) {
        finish_node();
      } else if (tag.name == "way" && ctx == Ctx::kWay) {
        cur_way.tags = cur_tags;
        ways[cur_id] = cur_way;
      } else if (tag.name == "relation" && ctx == Ctx::kRelation) {
        cur_rel.tags = cur_tags;
        relations.push_back(cur_rel);
      }
      if (tag.name == "node" || tag.name == "way" || tag.name == "relation") {ctx = Ctx::kNone;}
      continue;
    }
    if (tag.name == "node" || tag.name == "way" || tag.name == "relation") {
      const std::string * id = tag.attr("id");
      cur_id = id ? std::atoll(id->c_str()) : 0;
      cur_tags.clear();
      cur_way = OsmWay();
      cur_rel = OsmRelation();
      ctx = tag.name == "node" ? Ctx::kNode : (tag.name == "way" ? Ctx::kWay : Ctx::kRelation);
      if (tag.self_closing) {
        if (ctx == Ctx::kNode) {finish_node();}
        ctx = Ctx::kNone;
      }
    } else if (tag.name == "tag" && ctx != Ctx::kNone) {
      const std::string * k = tag.attr("k");
      const std::string * v = tag.attr("v");
      if (k && v) {cur_tags[*k] = *v;}
    } else if (tag.name == "nd" && ctx == Ctx::kWay) {
      const std::string * ref = tag.attr("ref");
      if (ref) {cur_way.refs.push_back(std::atoll(ref->c_str()));}
    } else if (tag.name == "member" && ctx == Ctx::kRelation) {
      const std::string * type = tag.attr("type");
      const std::string * ref = tag.attr("ref");
      const std::string * role = tag.attr("role");
      if (type && ref && *type == "way") {
        cur_rel.way_members.emplace_back(role ? *role : "", std::atoll(ref->c_str()));
      }
    }
  }
  if (nodes.empty()) {
    error = "no nodes with local_x/local_y tags in " + path;
    return false;
  }

  auto way_points = [&](const OsmWay & w, Polygon & pts) {
      pts.clear();
      for (long long r : w.refs) {
        auto it = nodes.find(r);
        if (it == nodes.end()) {return false;}
        pts.push_back(it->second);
      }
      return true;
    };
  auto tag_of = [](const std::map<std::string, std::string> & tags, const char * key) {
      auto it = tags.find(key);
      return it == tags.end() ? std::string() : it->second;
    };

  std::vector<Polygon> drivable, obstacles;
  std::vector<Polygon> obstacle_lines;
  std::vector<ParkingSpace> spaces;
  for (const auto & rel : relations) {
    if (tag_of(rel.tags, "type") != "lanelet") {continue;}
    const std::string sub = tag_of(rel.tags, "subtype");
    if (sub == "crosswalk" || sub == "walkway") {continue;}
    const OsmWay * left = nullptr;
    const OsmWay * right = nullptr;
    for (const auto & m : rel.way_members) {
      auto it = ways.find(m.second);
      if (it == ways.end()) {continue;}
      if (m.first == "left") {left = &it->second;}
      if (m.first == "right") {right = &it->second;}
    }
    Polygon l, r;
    if (!left || !right || !way_points(*left, l) || !way_points(*right, r)) {continue;}
    Polygon poly = l;
    poly.insert(poly.end(), r.rbegin(), r.rend());
    drivable.push_back(poly);
  }
  for (const auto & kv : ways) {
    const OsmWay & w = kv.second;
    const std::string type = tag_of(w.tags, "type");
    Polygon pts;
    if (!way_points(w, pts) || pts.size() < 2) {continue;}
    if (isClosed(w.refs)) {pts.pop_back();}
    if (type == "parking_lot" && pts.size() >= 3) {
      drivable.push_back(pts);
    } else if (type == "obstacle") {
      if (isClosed(w.refs) && pts.size() >= 3) {
        obstacles.push_back(pts);
      } else {
        obstacle_lines.push_back(pts);
      }
    } else if (type == "parking_space") {
      ParkingSpace sp;
      sp.id = std::to_string(kv.first);
      const std::string width = tag_of(w.tags, "width");
      if (!isClosed(w.refs) && !width.empty()) {
        const double hw = 0.5 * std::atof(width.c_str());
        Polygon offs;
        for (size_t k = 0; k + 1 < pts.size(); ++k) {
          const double dx = pts[k + 1][0] - pts[k][0];
          const double dy = pts[k + 1][1] - pts[k][1];
          const double len = std::hypot(dx, dy);
          if (len < 1e-9) {continue;}
          const double nx = -dy / len * hw, ny = dx / len * hw;
          for (const auto * p : {&pts[k], &pts[k + 1]}) {
            offs.push_back({(*p)[0] + nx, (*p)[1] + ny});
            offs.push_back({(*p)[0] - nx, (*p)[1] - ny});
          }
        }
        sp.polygon = convexHull(offs);
      } else {
        sp.polygon = convexHull(pts);
      }
      if (sp.polygon.size() < 3) {continue;}
      const std::string occ = tag_of(w.tags, "occupied");
      sp.occupied = occ == "yes" || occ == "true" || occ == "1";
      const std::string arr = tag_of(w.tags, "arrival_direction");
      sp.arrival_direction = arr == "forward" ? 1 : (arr == "reverse" ? -1 : 0);
      spaces.push_back(sp);
    }
  }
  if (drivable.empty() && spaces.empty()) {
    error = "no drivable area (lanelet, parking_lot or parking_space) in " + path;
    return false;
  }
  double xmin = 1e18, ymin = 1e18, xmax = -1e18, ymax = -1e18;
  auto grow = [&](const Polygon & poly) {
      for (const auto & p : poly) {
        xmin = std::min(xmin, p[0]);
        ymin = std::min(ymin, p[1]);
        xmax = std::max(xmax, p[0]);
        ymax = std::max(ymax, p[1]);
      }
    };
  for (const auto & p : drivable) {grow(p);}
  for (const auto & s : spaces) {grow(s.polygon);}
  xmin -= padding;
  ymin -= padding;
  xmax += padding;
  ymax += padding;
  const int w = static_cast<int>(std::ceil((xmax - xmin) / resolution));
  const int h = static_cast<int>(std::ceil((ymax - ymin) / resolution));
  out.grid = GridMap(w, h, resolution, xmin, ymin);
  for (const auto & p : drivable) {out.grid.fillPolygon(p, 0);}
  for (const auto & s : spaces) {out.grid.fillPolygon(s.polygon, s.occupied ? 1 : 0);}
  for (const auto & p : obstacles) {out.grid.fillPolygon(p, 1);}
  for (const auto & l : obstacle_lines) {out.grid.drawPolyline(l, 1);}
  out.grid.finalize();
  out.spaces = std::move(spaces);
  out.source = path;
  return true;
}

// ---------------------------------------------------------------- PGM + YAML

bool loadPgmYaml(const std::string & yaml_path, MapData & out, std::string & error)
{
  std::ifstream yin(yaml_path);
  if (!yin) {
    error = "cannot open " + yaml_path;
    return false;
  }
  std::string image, line;
  double res = 0.05, ox = 0.0, oy = 0.0, occ_th = 0.65, free_th = 0.196;
  bool negate = false;
  while (std::getline(yin, line)) {
    const auto hash = line.find('#');
    if (hash != std::string::npos) {line = line.substr(0, hash);}
    const auto colon = line.find(':');
    if (colon == std::string::npos) {continue;}
    auto trim = [](std::string s) {
        const auto a = s.find_first_not_of(" \t\"'");
        const auto b = s.find_last_not_of(" \t\"'\r");
        return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
      };
    const std::string key = trim(line.substr(0, colon));
    const std::string val = trim(line.substr(colon + 1));
    if (key == "image") {
      image = val;
    } else if (key == "resolution") {
      res = std::atof(val.c_str());
    } else if (key == "negate") {
      negate = std::atoi(val.c_str()) != 0;
    } else if (key == "occupied_thresh") {
      occ_th = std::atof(val.c_str());
    } else if (key == "free_thresh") {
      free_th = std::atof(val.c_str());
    } else if (key == "origin") {
      std::string v = val;
      std::replace(v.begin(), v.end(), '[', ' ');
      std::replace(v.begin(), v.end(), ']', ' ');
      std::replace(v.begin(), v.end(), ',', ' ');
      std::istringstream ss(v);
      ss >> ox >> oy;
    }
  }
  if (image.empty()) {
    error = "no image in " + yaml_path;
    return false;
  }
  if (image[0] != '/') {
    const auto slash = yaml_path.find_last_of('/');
    if (slash != std::string::npos) {image = yaml_path.substr(0, slash + 1) + image;}
  }
  std::ifstream in(image, std::ios::binary);
  if (!in) {
    error = "cannot open " + image;
    return false;
  }
  std::string magic;
  in >> magic;
  auto read_int = [&in]() {
      int v = 0;
      while (true) {
        in >> std::ws;
        if (in.peek() == '#') {
          std::string c;
          std::getline(in, c);
          continue;
        }
        in >> v;
        return v;
      }
    };
  const int w = read_int(), h = read_int(), maxval = read_int();
  if ((magic != "P5" && magic != "P2") || w <= 0 || h <= 0 || maxval <= 0 || maxval > 255) {
    error = "unsupported PGM (need 8-bit P5/P2): " + image;
    return false;
  }
  std::vector<uint8_t> pix(static_cast<size_t>(w) * h);
  if (magic == "P5") {
    in.get();
    in.read(reinterpret_cast<char *>(pix.data()), static_cast<std::streamsize>(pix.size()));
  } else {
    for (auto & p : pix) {p = static_cast<uint8_t>(read_int());}
  }
  out.grid = GridMap(w, h, res, ox, oy);
  auto & occ = out.grid.occupancy();
  for (int r = 0; r < h; ++r) {
    for (int c = 0; c < w; ++c) {
      double p = static_cast<double>(pix[static_cast<size_t>(r) * w + c]) / maxval;
      if (!negate) {p = 1.0 - p;}
      // Unknown (between the thresholds) is treated as occupied.
      occ[static_cast<size_t>(h - 1 - r) * w + c] = p < free_th ? 0 : 1;
      (void)occ_th;
    }
  }
  out.grid.finalize();
  out.spaces.clear();
  out.source = yaml_path;
  return true;
}

bool loadMapFile(const std::string & path, double resolution, MapData & out, std::string & error)
{
  auto ends_with = [&path](const std::string & ext) {
      return path.size() >= ext.size() && path.compare(path.size() - ext.size(), ext.size(), ext) == 0;
    };
  if (ends_with(".osm")) {return loadLanelet2Osm(path, resolution, 1.0, out, error);}
  if (ends_with(".yaml") || ends_with(".yml")) {return loadPgmYaml(path, out, error);}
  error = "unknown map format (expected .osm or .yaml): " + path;
  return false;
}

}  // namespace hybrid_astar_truck_planner
