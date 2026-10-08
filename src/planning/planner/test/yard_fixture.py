"""Synthetic robot-scale lanelet2 yard used by the V5 adapter tests."""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree


def lab_yard_osm(*, bay_count: int = 9, bay_width: float = 1.1, bay_depth: float = 4.2,
                 aisle_width: float = 4.5, aisle_length: float = 30.0, first_bay_x: float = 10.0,
                 occupied=(), parallel_bay: bool = False,
                 parallel_bay_span: tuple[float, float] = (13.5, 19.0)) -> str:
    """A parking_lot aisle along +x with perpendicular bays on its north side.

    Bays are parking_space linestrings (centreline + width), ids 1001, 1002, ...
    With ``parallel_bay`` a single parallel bay (id 2001) is added on the south
    side, tagged ``parking_type=parallel``.
    """

    osm = ElementTree.Element("osm", version="0.6", generator="planner-test")
    next_node = [1]

    def node(x, y):
        identifier = str(next_node[0])
        next_node[0] += 1
        element = ElementTree.SubElement(osm, "node", id=identifier, lat="0", lon="0")
        for key, value in (("local_x", f"{x:.4f}"), ("local_y", f"{y:.4f}"), ("ele", "0.0")):
            ElementTree.SubElement(element, "tag", k=key, v=value)
        return identifier

    def way(identifier, refs, tags):
        element = ElementTree.SubElement(osm, "way", id=str(identifier))
        for ref in refs:
            ElementTree.SubElement(element, "nd", ref=ref)
        for key, value in tags.items():
            ElementTree.SubElement(element, "tag", k=key, v=str(value))

    south = -1.6 if parallel_bay else 0.0
    corners = [node(0.0, 0.0), node(aisle_length, 0.0), node(aisle_length, aisle_width), node(0.0, aisle_width)]
    way(500, corners + [corners[0]], {"type": "parking_lot", "area": "yes"})
    for index in range(bay_count):
        x = first_bay_x + (index + 0.5) * bay_width
        identifier = 1001 + index
        tags = {"type": "parking_space", "width": bay_width}
        if str(identifier) in {str(value) for value in occupied}:
            tags["occupied"] = "yes"
        way(identifier, [node(x, aisle_width), node(x, aisle_width + bay_depth)], tags)
    if parallel_bay:
        way(2001, [node(parallel_bay_span[0], south / 2.0), node(parallel_bay_span[1], south / 2.0)],
            {"type": "parking_space", "width": abs(south), "parking_type": "parallel"})
    return ElementTree.tostring(osm, encoding="unicode")
