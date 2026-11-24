# Native search source snapshot

This directory is an independent source snapshot of the maintained native
planner in `src/cpp_hybrid_astar_v2/cpp_autoware_planner`. Building the standalone
package does not read or link that original directory.

Original source hashes are recorded in `provenance.json`. Files retain their
original notices, including Copyright 2026 Electrans, Copyright 2021 Tier IV,
Inc., and the Reeds–Shepp implementation's Copyright 2016 Guan-Horng Liu.
Apache 2.0 license terms are included in `LICENSE_Apache_20`. The full BSD
license for the Reeds–Shepp implementation remains at the top of
`include/autoware/freespace_planning_algorithms/reeds_shepp.hpp` and
`src/reeds_shepp.cpp`.

The standalone copy adapts the search to the shared V5 physical model:
exact truck arcs with implicit-midpoint articulation, the shared sampled
footprints, explicit approach/parking predicates, and forward circulation
steering cost. The original planner remains unchanged. The namespace and
small ROS-shaped compatibility records are implementation details; they do
not require ROS or Autoware at build time or runtime.

The standalone lane stage supplies its own port of V5's uniform 32-heading
point guide, checked clipped-window sources and periodic interpolation from
`src/point_route.hpp`; the older native 16-heading guide is unused there.
The C++ search receives those costs through explicit callbacks.

The surrounding standalone C++ modules implement regional coordination,
recovery and parallel escape/latch scheduling. This snapshot also exposes
distinct Reeds–Shepp candidates for the source's fitted-prefix seed protocol;
normal shortest-path behavior is kept separate and regression-checked.
The resulting planner remains unqualified for complete Python V5 behavioral
parity, including nonlinear optimizer convergence and controller execution.
