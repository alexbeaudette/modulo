"""Observed free floor, wall outlines and a V5 parking-lot map."""
from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import distance_transform_edt, label, binary_closing


@dataclass
class FloorMap:
    origin: np.ndarray
    resolution: float
    walls: np.ndarray
    occupied: np.ndarray
    observed: np.ndarray
    ground: float
    wall_band: tuple
    config: dict
    hit_votes: np.ndarray
    free_votes: np.ndarray

    def cell(self, xy):
        return np.floor((np.asarray(xy) - self.origin) / self.resolution).astype(int)

    def observe(self, sensor_xy, points):
        endpoints = points[(points[:, 2] >= self.wall_band[0]) & (points[:, 2] <= self.wall_band[1]), :2]
        if not len(endpoints):
            return
        # Vote once per scan, not once per point. This removes transient
        # people/objects when later scans repeatedly observe the same cell free.
        hit_cells = self.cell(endpoints)
        valid = ((hit_cells[:, 0] >= 0) & (hit_cells[:, 0] < self.occupied.shape[1])
                 & (hit_cells[:, 1] >= 0) & (hit_cells[:, 1] < self.occupied.shape[0]))
        hit_cells = hit_cells[valid]
        hits = np.zeros_like(self.occupied)
        hits[hit_cells[:, 1], hit_cells[:, 0]] = True
        observed = np.zeros_like(self.occupied)
        delta = endpoints - sensor_xy
        ranges = np.linalg.norm(delta, axis=1)
        bins = ((np.arctan2(delta[:, 1], delta[:, 0]) + np.pi) / (2 * np.pi)
                * self.config["ray_bins"]).astype(int) % self.config["ray_bins"]
        order = np.argsort(ranges)
        _, indices = np.unique(bins[order], return_index=True)
        for index in order[indices]:
            distance = min(ranges[index], self.config["max_observed_range_m"])
            if distance < self.resolution:
                continue
            endpoint = sensor_xy + delta[index] * distance / ranges[index]
            count = int(math.ceil(distance / (self.resolution / 2))) + 1
            cells = self.cell(sensor_xy + np.linspace(0, 1, count)[:, None] * (endpoint - sensor_xy))
            valid = ((cells[:, 0] >= 0) & (cells[:, 0] < self.occupied.shape[1])
                     & (cells[:, 1] >= 0) & (cells[:, 1] < self.occupied.shape[0]))
            cells = cells[valid]
            blocked = np.flatnonzero(hits[cells[:, 1], cells[:, 0]])
            if len(blocked):
                cells = cells[:blocked[0]]
            observed[cells[:, 1], cells[:, 0]] = True
        self.hit_votes += hits
        self.free_votes += observed & ~hits
        self.observed |= observed

    def region(self):
        minimum = self.config.get("min_wall_observations", 3)
        self.occupied = ((self.hit_votes >= minimum)
                         & (self.hit_votes > self.free_votes * self.config.get("hit_to_free_ratio", 0.5)))
        self.occupied |= binary_closing(self.occupied, structure=np.ones((3, 3)))
        clearance = distance_transform_edt(~self.occupied) * self.resolution
        free = self.observed & ~self.occupied & (clearance >= self.config["wall_clearance_m"])
        components, _ = label(free)
        seed = self.cell([0, 0])
        component = components[seed[1], seed[0]]
        if not component:
            raise ValueError(f"Map origin is not on observed free floor: occupied={self.occupied[seed[1], seed[0]]}, "
                             f"observed={self.observed[seed[1], seed[0]]}, clearance={clearance[seed[1], seed[0]]:.2f} m, "
                             f"floor={self.ground:.2f} m. Check ground band, mounting and self-filter.")
        return components == component

    def persistent_walls(self):
        cells = self.cell(self.walls[:, :2])
        return self.walls[self.occupied[cells[:, 1], cells[:, 0]]]


def make_floor_map(points, config):
    resolution = config["grid_resolution_m"]
    if resolution <= 0:
        raise ValueError("grid_resolution_m must be positive")
    ground = config.get("ground_z_m")
    if ground is None:
        # Dense floor returns usually form the dominant horizontal slab below
        # the rear-axle origin. Store the estimate so it can be checked/overridden.
        lower = points[(points[:, 2] > -1.5) & (points[:, 2] < 0.15), 2]
        if len(lower) < 100:
            raise ValueError("Cannot estimate floor height; set parking.ground_z_m")
        counts, edges = np.histogram(lower, bins=np.arange(-1.5, 0.151, 0.05))
        index = np.argmax(counts)
        ground = float((edges[index] + edges[index + 1]) / 2)
    band = (ground + config["wall_min_height_m"], ground + config["wall_max_height_m"])
    walls = points[(points[:, 2] >= band[0]) & (points[:, 2] <= band[1])]
    if len(walls) < 100:
        raise ValueError("Too few wall points in selected height band")
    origin = np.floor((np.minimum(walls[:, :2].min(0), [0, 0]) - 1) / resolution) * resolution
    maximum = np.maximum(walls[:, :2].max(0), [0, 0]) + 1
    width, height = np.ceil((maximum - origin) / resolution).astype(int)
    if width * height > 4_000_000:
        raise ValueError("Floor grid is too large; reduce max_range_m or increase grid_resolution_m")
    indexes = np.floor((walls[:, :2] - origin) / resolution).astype(int)
    counts = np.zeros((height, width), dtype=np.int32)
    np.add.at(counts, (indexes[:, 1], indexes[:, 0]), 1)
    occupied = counts >= config["min_wall_points_per_cell"]
    # Close wall pinholes, which only removes possible floor; it cannot mark
    # unobserved space as drivable. No closing/dilation of the observed mask.
    occupied |= binary_closing(occupied, structure=np.ones((3, 3)))
    return FloorMap(origin, resolution, walls, occupied, np.zeros_like(occupied), ground, band, config,
                    np.zeros_like(counts), np.zeros_like(counts))


def ring_area(ring):
    return 0.5 * float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1)
                              - ring[:, 1] * np.roll(ring[:, 0], -1)))


def export_parking_map(directory, floor, positions):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import yaml

    region = floor.region()
    floor.walls = floor.persistent_walls()
    height, width = region.shape
    xs = floor.origin[0] + (np.arange(width + 2) - 0.5) * floor.resolution
    ys = floor.origin[1] + (np.arange(height + 2) - 0.5) * floor.resolution
    fig, ax = plt.subplots()
    contours = ax.contour(xs, ys, np.pad(region.astype(float), 1), levels=[0.5])
    rings = [segment for segment in contours.allsegs[0] if len(segment) >= 4]
    plt.close(fig)
    if not rings:
        raise ValueError("No drivable boundary found")
    rings.sort(key=lambda ring: -abs(ring_area(ring)))
    outer, holes = rings[0], rings[1:]
    osm = ET.Element("osm", version="0.6", generator="agilex_fused_mapper")
    ET.SubElement(osm, "MetaInfo", format_version="1", map_version="1")
    identifier = 1
    for ring, kind in [(outer, "parking_lot")] + [(hole, "obstacle") for hole in holes]:
        if np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        references = []
        for x, y in ring:
            node = ET.SubElement(osm, "node", id=str(identifier), lat="0", lon="0")
            for key, value in (("local_x", x), ("local_y", y), ("ele", floor.ground)):
                ET.SubElement(node, "tag", k=key, v=f"{value:.4f}")
            references.append(str(identifier))
            identifier += 1
        way = ET.SubElement(osm, "way", id=str(identifier))
        identifier += 1
        for reference in references + references[:1]:
            ET.SubElement(way, "nd", ref=reference)
        ET.SubElement(way, "tag", k="type", v=kind)
        ET.SubElement(way, "tag", k="area", v="yes")
    ET.indent(osm)
    directory = Path(directory)
    ET.ElementTree(osm).write(directory / "lanelet2_map.osm", encoding="UTF-8", xml_declaration=True)
    (directory / "map_projector_info.yaml").write_text("projector_type: Local\n")

    pixels = np.full(region.shape, 205, dtype=np.uint8)
    pixels[region] = 254
    pixels[floor.occupied] = 0
    with (directory / "occupancy.pgm").open("wb") as stream:
        stream.write(f"P5\n{width} {height}\n255\n".encode())
        stream.write(pixels[::-1].tobytes())
    (directory / "occupancy.yaml").write_text(yaml.safe_dump(dict(image="occupancy.pgm", mode="trinary",
        resolution=floor.resolution, origin=[*map(float, floor.origin), 0.0], negate=0, occupied_thresh=0.65, free_thresh=0.196)))

    fig, ax = plt.subplots(figsize=(9, 10))
    walls = floor.walls[::max(1, len(floor.walls) // 60000)]
    ax.fill(outer[:, 0], outer[:, 1], facecolor="tab:green", alpha=0.25)
    ax.plot(outer[:, 0], outer[:, 1], color="tab:green", linewidth=1.2)
    for hole in holes:
        ax.fill(hole[:, 0], hole[:, 1], facecolor="white", edgecolor="tab:red", linewidth=0.5)
    ax.scatter(walls[:, 0], walls[:, 1], s=0.4, c="black", alpha=0.4)
    positions = np.asarray(positions)
    ax.plot(positions[:, 0], positions[:, 1], "--", color="tab:blue", linewidth=0.8)
    ax.plot(0, 0, "ro")
    minimum, maximum = outer.min(0) - 1.5, outer.max(0) + 1.5
    ax.set_xlim(minimum[0], maximum[0])
    ax.set_ylim(minimum[1], maximum[1])
    span = maximum - minimum
    length = max([candidate for candidate in (0.5, 1, 2, 5, 10) if candidate <= span[0] / 3], default=0.5)
    x, y = minimum + span * [0.06, 0.05]
    ax.plot([x, x + length], [y, y], "k-", linewidth=3)
    ax.text(x + length / 2, y + span[1] * 0.018, f"{length:g} m", ha="center", fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    handles = [Line2D([], [], color="black", marker=".", linestyle="", label="recorded walls / outline"),
               Patch(facecolor="tab:green", alpha=0.25, edgecolor="tab:green", label="candidate drivable space"),
               Line2D([], [], color="tab:blue", linestyle="--", label="fused recorded path"),
               Line2D([], [], color="red", marker="o", linestyle="", label="start (map origin)")]
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    ax.set(xlabel="x (m)", ylabel="y (m)", title=f"Recorded map: green floor ≥ {floor.config['wall_clearance_m']:g} m from walls")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(directory / "preview.png", dpi=160)
    fig.savefig(directory / "preview.svg")
    plt.close(fig)
    return dict(free_area_m2=float(region.sum() * floor.resolution ** 2), ground_z_m=floor.ground,
                wall_band_m=list(floor.wall_band), obstacle_regions=len(holes), drivable_source="observed rays, wall clearance, start-connected floor",
                unobserved_is_drivable=False, review_required=True)
