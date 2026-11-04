"""ROS-free direct-line planner with 8-connected A* and visibility shortcutting."""
from heapq import heappop, heappush
from math import hypot, isfinite


def plan(grid, start, goal, max_expansions=300000):
    if not all(isfinite(v) for point in (start, goal) for v in point[:2]):
        raise ValueError("Nonfinite start or goal")
    start, goal = tuple(start[:2]), tuple(goal[:2])
    if not grid.free(start):
        raise ValueError("Start lacks footprint clearance; check the initial pose and map alignment")
    if not grid.free(goal):
        raise ValueError("Goal lacks footprint clearance; choose a goal farther from walls and unknown space")
    if grid.line_free(start, goal):
        return [start, goal] if start != goal else [goal]
    first, last = grid.cell(start), grid.cell(goal)
    distance = lambda a, b: hypot(a[0] - b[0], a[1] - b[1])
    queue, costs, parent, closed = [(distance(first, last), 0., first)], {first: 0.}, {}, set()
    while queue:
        _, cost, cell = heappop(queue)
        if cell in closed:
            continue
        if cell == last:
            cells = [cell]
            while cells[-1] != first:
                cells.append(parent[cells[-1]])
            route = [start, *[grid.point(c) for c in reversed(cells)], goal]
            simplified = [start]
            index = 0
            while index < len(route) - 1:
                next_index = len(route) - 1
                while next_index > index + 1 and not grid.line_free(route[index], route[next_index]):
                    next_index -= 1
                if not grid.line_free(route[index], route[next_index]):
                    raise ValueError("No collision-free connection to grid path")
                simplified.append(route[next_index])
                index = next_index
            return simplified
        closed.add(cell)
        if len(closed) >= max_expansions:
            raise ValueError("A* search limit reached")
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            neighbor = cell[0] + dx, cell[1] + dy
            if (not grid.free_cell(neighbor) or (dx and dy and
                    (not grid.free_cell((cell[0] + dx, cell[1])) or not grid.free_cell((cell[0], cell[1] + dy))))):
                continue
            candidate = cost + hypot(dx, dy)
            if candidate < costs.get(neighbor, float("inf")):
                costs[neighbor], parent[neighbor] = candidate, cell
                heappush(queue, (candidate + distance(neighbor, last), candidate, neighbor))
    raise ValueError("No route with sufficient footprint clearance")


def round_corners(grid, route, corner_distance=.45, spacing=.05):
    """Quadratic corner blends, accepted only with full footprint clearance.

    Tight corners retain the collision-free polyline. The tracker can reduce
    lookahead and speed there rather than blindly cutting through an obstacle.
    """
    if not route or not all(map(isfinite, (corner_distance, spacing))) or corner_distance < 0 or spacing <= 0:
        raise ValueError("Invalid path smoothing distances")
    result = [tuple(route[0][:2])]
    for previous, corner, following in zip(route, route[1:], route[2:]):
        before = hypot(corner[0] - previous[0], corner[1] - previous[1])
        after = hypot(following[0] - corner[0], following[1] - corner[1])
        if min(before, after) < 1e-6:
            continue
        incoming = (corner[0] - previous[0]) / before, (corner[1] - previous[1]) / before
        outgoing = (following[0] - corner[0]) / after, (following[1] - corner[1]) / after
        cut = min(corner_distance, before * .3, after * .3)
        if cut < 1e-6:
            result.append(tuple(corner[:2]))
            continue
        blend = None
        for scale in (1., .5, .25, .125):
            entry = tuple(corner[i] - cut * scale * incoming[i] for i in (0, 1))
            exit = tuple(corner[i] + cut * scale * outgoing[i] for i in (0, 1))
            count = max(4, int(2 * cut * scale / min(spacing, grid.resolution / 3)) + 1)
            curve = [tuple((1 - t) ** 2 * entry[i] + 2 * t * (1 - t) * corner[i] + t ** 2 * exit[i]
                           for i in (0, 1)) for t in (k / count for k in range(count + 1))]
            if (grid.line_free(result[-1], entry) and
                    all(grid.line_free(a, b) for a, b in zip(curve, curve[1:]))):
                blend = curve
                break
        result.extend(blend if blend is not None else [tuple(corner[:2])])
    if len(route) > 1:
        result.append(tuple(route[-1][:2]))
    # Densify the straight legs too, so path headings and display footprints
    # describe the complete reference rather than just its sparse waypoints.
    dense = [result[0]]
    for a, b in zip(result, result[1:]):
        count = max(1, int(hypot(b[0] - a[0], b[1] - a[1]) / spacing) + 1)
        dense.extend((a[0] + (b[0] - a[0]) * k / count, a[1] + (b[1] - a[1]) * k / count)
                     for k in range(1, count + 1))
    return dense
