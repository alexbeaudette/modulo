// ROS-free executable checks: packet health, conservative overlays and actual detour planning.
#include <cmath>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>

#include "truck_hybrid_astar/pedestrian_gate.hpp"
#include "truck_hybrid_astar/planner.hpp"

namespace tha = truck_hybrid_astar;

void check(bool value, const char * reason)
{
  if (!value) {throw std::runtime_error(reason);}
}

int main(int argc, char ** argv)
{
  tha::PedestrianGate gate;
  check(gate.holding(10.0), "missing source must hold");
  check(gate.ingest({1, 0, 0}, 10.0), "valid initial packet");
  check(!gate.holding(10.29), "fresh clear packet");
  check(gate.holding(10.31), "stale heartbeat must hold");
  check(gate.holding(9.0), "backwards clock must hold");
  check(!gate.ingest({1, 0, 1}, 11.0), "new replan generation requires hold");
  check(gate.holding(11.0), "malformed packet invalidates old permission");
  check(gate.ingest({1, 1, 1, 2, -1, 3, 1}, 11.0), "valid held replan");
  check(gate.generation() == 1 && gate.boxes().size() == 1, "retain generation and boxes");
  check(!gate.ingest({1, 0, 0}, 11.1), "generation rollback rejected");
  check(!gate.ingest({1, 1, 1, 3, 0, 2, 1}, 11.1), "inverted box rejected");
  check(!gate.ingest({1, 1, 1, 2, 0, std::numeric_limits<double>::quiet_NaN(), 1}, 11.1),
    "nonfinite box rejected");
  check(!gate.ingest({1, 1, 1.25}, 11.1), "fractional generation rejected");
  check(!gate.ingest({1, 1, 1, 0}, 11.1), "truncated box rejected");
  check(!gate.ingest({2, 1, 1}, 11.1), "unknown version rejected");
  check(gate.ingest({1, 0, 1}, 12.0), "same generation may clear after external assessment");

  tha::MapData small;
  small.grid = tha::GridMap(8, 8, 1.0, 0.0, 0.0);
  std::fill(small.grid.occupancy().begin(), small.grid.occupancy().end(), 0);
  small.grid.occupancy()[0] = 1;
  small.source = "static test map";
  small.spaces.push_back({"bay", {{5, 5}, {6, 5}, {6, 6}, {5, 6}}, true, -1});
  small.grid.finalize();
  auto overlay = tha::pedestrianOverlay(small, {{2.1, 2.1, 2.2, 2.2}, {4, 4, 4, 4}});
  check(overlay.grid.cellOccupied(2, 2), "thin obstacle must occupy intersected cell");
  check(overlay.grid.cellOccupied(3, 3) && overlay.grid.cellOccupied(4, 4),
    "boundary touching must be conservative on both sides");
  check(overlay.grid.cellOccupied(0, 0), "static obstacle must remain occupied");
  check(!small.grid.cellOccupied(2, 2), "source map must remain immutable");
  check(overlay.source == small.source && overlay.spaces.size() == 1 &&
    overlay.spaces[0].id == "bay" && overlay.spaces[0].occupied &&
    overlay.spaces[0].arrival_direction == -1, "parking metadata must survive overlay");
  auto cleared = tha::pedestrianOverlay(small, {});
  check(cleared.grid.occupancy() == small.grid.occupancy(), "overlay removal returns to static map");

  auto map = std::make_shared<tha::MapData>();
  map->grid = tha::GridMap(240, 240, 0.05, -4.0, -6.0);
  std::fill(map->grid.occupancy().begin(), map->grid.occupancy().end(), 0);
  map->grid.finalize();
  tha::VehicleParams vehicle;
  tha::PlannerParams params;
  params.time_budget = 3.0;
  tha::Planner planner(vehicle, params);
  planner.setMap(map);
  const tha::Pose2D start{0, 0, 0}, goal{4, 0, 0};
  auto straight = planner.plan(start, goal);
  check(straight.success, "nominal open-map mission should plan");
  auto live = std::make_shared<tha::MapData>(tha::pedestrianOverlay(*map, {{1.8, -0.4, 2.4, 0.4}}));
  planner.setMap(live);
  check(!planner.validate(straight.path, params.collision_margin).empty(),
    "original route must collide with live person");
  auto detour = planner.plan(start, goal);
  check(detour.success, "open-map live-obstacle detour should plan");
  check(planner.validate(detour.path, params.collision_margin).empty(),
    "detour must pass independent full-margin dense replay");
  check(std::hypot(detour.path.end().x - goal.x, detour.path.end().y - goal.y) < 0.05,
    "detour retains original rear-axle goal");
  check(map->grid.occupancy() != live->grid.occupancy(), "live layer must add occupied cells");
  std::cout << "pedestrian packet, overlay and full-margin detour checks passed\n";
  if (argc > 1 && std::string(argv[1]) == "--dump-reference") {
    // Feed the real native detour to the Python execution supervisor regression.
    std::cout << std::setprecision(17) << "reference=[";
    auto pose = detour.path.start;
    bool first = true;
    for (const auto & piece : detour.path.pieces) {
      const int count = std::max(1, static_cast<int>(std::ceil(std::abs(piece.length) / .025)));
      const int direction = piece.length >= 0 ? 1 : -1;
      for (int i = 0; i <= count; ++i) {
        const auto p = tha::advance(pose, piece.kappa, piece.length * i / count);
        if (!first) {std::cout << ',';}
        first = false;
        std::cout << '[' << p.x << ',' << p.y << ',' << p.yaw << ',' << direction << ']';
      }
      pose = tha::advance(pose, piece.kappa, piece.length);
    }
    std::cout << "]\n";
  }
}
