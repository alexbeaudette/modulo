// Binary occupancy grid with an exact Euclidean distance field and per-row
// prefix sums, so an oriented-rectangle footprint is checked in O(rows). ROS-free.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace hybrid_astar_truck_planner
{

using Point2 = std::array<double, 2>;
using Polygon = std::vector<Point2>;

class GridMap
{
public:
  GridMap() = default;
  // All cells start occupied.
  GridMap(int width, int height, double resolution, double origin_x, double origin_y);

  int width() const {return width_;}
  int height() const {return height_;}
  double resolution() const {return resolution_;}
  double originX() const {return origin_x_;}
  double originY() const {return origin_y_;}
  bool empty() const {return width_ == 0 || height_ == 0;}

  std::vector<uint8_t> & occupancy() {return occ_;}
  const std::vector<uint8_t> & occupancy() const {return occ_;}

  // Sets every cell whose centre lies inside the polygon (even-odd rule).
  void fillPolygon(const Polygon & polygon, uint8_t value);
  // Marks every cell a polyline passes through.
  void drawPolyline(const Polygon & line, uint8_t value);

  // Builds the distance field and the row prefix sums. Call after editing cells.
  void finalize();

  bool cellOccupied(int i, int j) const
  {
    if (i < 0 || j < 0 || i >= width_ || j >= height_) {return true;}
    return occ_[static_cast<size_t>(j) * width_ + i] != 0;
  }
  // Distance from the centre of the cell holding (x, y) to the nearest occupied
  // cell centre (or the map edge) [m]. 0 outside the map.
  double clearance(double x, double y) const
  {
    const int i = static_cast<int>(std::floor((x - origin_x_) / resolution_));
    const int j = static_cast<int>(std::floor((y - origin_y_) / resolution_));
    if (i < 0 || j < 0 || i >= width_ || j >= height_) {return 0.0;}
    return dist_[static_cast<size_t>(j) * width_ + i];
  }
  // True if any occupied cell centre lies inside the rectangle centred at (cx, cy)
  // with heading (c, s) = (cos, sin), half length hl and half width hw, or if the
  // rectangle leaves the map.
  bool rectOccupied(double cx, double cy, double c, double s, double hl, double hw) const;

private:
  int width_{0};
  int height_{0};
  double resolution_{0.05};
  double origin_x_{0.0};
  double origin_y_{0.0};
  std::vector<uint8_t> occ_;
  std::vector<float> dist_;
  std::vector<int32_t> prefix_;  // height_ rows of (width_ + 1) running counts
};

struct ParkingSpace
{
  std::string id;
  Polygon polygon;           // convex
  bool occupied{false};
  int arrival_direction{0};  // +1 forward, -1 reverse, 0 not set
};

// A loaded map: drivable area free, everything else occupied. Empty parking
// spaces are free in `grid`; the planner decides per goal which ones it may use.
struct MapData
{
  GridMap grid;
  std::vector<ParkingSpace> spaces;
  std::string source;
};

bool pointInPolygon(double x, double y, const Polygon & polygon);

// Lanelet2 .osm (local_x/local_y node tags): lanelets, parking_lot and parking_space
// are drivable, `obstacle` ways and occupied bays are not.
bool loadLanelet2Osm(
  const std::string & path, double resolution, double padding, MapData & out, std::string & error);
// map_server style YAML + PGM.
bool loadPgmYaml(const std::string & yaml_path, MapData & out, std::string & error);
// Picks the loader from the extension (.osm or .yaml).
bool loadMapFile(
  const std::string & path, double resolution, MapData & out, std::string & error);

}  // namespace hybrid_astar_truck_planner
