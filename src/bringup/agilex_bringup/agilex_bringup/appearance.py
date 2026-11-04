"""Profile-owned visual assets and colours, independent of runtime adapters."""
import math
import xml.etree.ElementTree as ET


def default_appearance():
    return {"version": 1, "name": "Primitive geometry",
            "body": {"color": [.40, .69, .74, 1.]},
            "wheels": {"color": [.10, .18, .24, 1.]}}


def validate_appearance(value):
    if not isinstance(value, dict) or value.get("version") != 1:
        raise ValueError("Appearance must be a version-1 object")
    if not isinstance(value.get("name"), str) or not value["name"].strip():
        raise ValueError("Give the appearance a name")

    def vector(values, count, label, *, positive=False, color=False):
        if (not isinstance(values, list) or len(values) != count or
                any(type(v) not in (int, float) or not math.isfinite(v) or
                    (positive and v <= 0) or (color and not 0 <= v <= 1) for v in values)):
            raise ValueError(f"Invalid appearance {label}")

    def mesh(uri):
        if not isinstance(uri, str) or not uri.strip() or not uri.lower().endswith(".dae"):
            raise ValueError("Appearance meshes must reference COLLADA (.dae) files")

    for role in ("body", "wheels"):
        part = value.get(role, {})
        if not isinstance(part, dict):
            raise ValueError(f"Invalid {role} appearance")
        reference = part.get("reference_geometry", value.get("reference_geometry", {}))
        if not isinstance(reference, dict) or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                                                   for v in reference.values()):
            raise ValueError("Invalid appearance reference geometry")
        if "color" in part:
            vector(part["color"], 4, "color", color=True)
        for field in ("xyz", "rpy_deg", "scale"):
            if field in part:
                vector(part[field], 3, field, positive=field == "scale")
        if role == "body" and "mesh" in part:
            mesh(part["mesh"])
            axes = part.get("scale_with", ["length", "width", "height"])
            if (not isinstance(axes, list) or len(axes) != 3 or
                    any(axis not in ("length", "width", "height", "wheelbase", "wheel_radius", "wheel_width", "track_width")
                        or reference.get(axis, 0) <= 0 for axis in axes) or reference.get("wheel_radius", 0) <= 0):
                raise ValueError("Body mesh needs reference geometry for its three scale axes and wheel radius")
        if role == "wheels" and "meshes" in part:
            if not isinstance(part["meshes"], dict):
                raise ValueError("Wheel meshes must map axle/side names to COLLADA files")
            for name, uri in part["meshes"].items():
                if not isinstance(name, str) or not name:
                    raise ValueError("Invalid wheel mesh name")
                mesh(uri)
            if any(reference.get(key, 0) <= 0 for key in ("wheel_radius", "wheel_width")):
                raise ValueError("Wheel meshes need reference wheel radius and width")
    return value


def apply_appearance(robot, profile):
    """Replace visuals on the generated skeleton; keep its joints and sensors."""
    appearance = profile.get("appearance")
    if appearance is None:
        return
    validate_appearance(appearance)
    geometry = profile["geometry"]
    defaults = default_appearance()

    def visual(link, role):
        element = robot.find(f"link[@name='{link}']/visual")
        if element is None:
            return None
        material = element.find("material")
        material.find("color").set("rgba", " ".join(map(str, appearance.get(role, {}).get("color", defaults[role]["color"]))))
        return element

    def replace_mesh(element, uri, scale, xyz, rpy):
        shape = element.find("geometry")
        shape.clear()
        ET.SubElement(shape, "mesh", filename=uri, scale=" ".join(map(str, scale)))
        origin = element.find("origin")
        if origin is None:
            origin = ET.SubElement(element, "origin")
        origin.set("xyz", " ".join(map(str, xyz)))
        origin.set("rpy", " ".join(str(math.radians(v)) for v in rpy))

    body = appearance.get("body", {})
    element = visual("chassis", "body")
    if element is not None and body.get("mesh"):
        reference = body.get("reference_geometry", appearance.get("reference_geometry", {}))
        axes = body.get("scale_with", ["length", "width", "height"])
        ratios = [geometry[axis] / reference[axis] for axis in axes]
        scale = [a * b for a, b in zip(body.get("scale", [1., 1., 1.]), ratios)]
        # Mesh placement is calibrated relative to the axle midpoint. Keep the
        # generated chassis frame and express that placement as a visual origin.
        xyz = [a * b for a, b in zip(body.get("xyz", [0., 0., 0.]), ratios)]
        xyz[2] = geometry["wheel_radius"] + (body.get("xyz", [0., 0., 0.])[2] - reference["wheel_radius"]) * ratios[2]
        joint = next(j for j in robot.findall("joint") if j.find("child").get("link") == "chassis")
        offset = [float(v) for v in joint.find("origin").get("xyz").split()]
        replace_mesh(element, body["mesh"], scale, [a - b for a, b in zip(xyz, offset)], body.get("rpy_deg", [0., 0., 0.]))

    wheels = appearance.get("wheels", {})
    for link in robot.findall("link"):
        name = link.get("name")
        if not name.endswith("_wheel"):
            continue
        element = visual(name, "wheels")
        uri = wheels.get("meshes", {}).get(name.removesuffix("_wheel"))
        if element is not None and uri:
            reference = wheels.get("reference_geometry", appearance.get("reference_geometry", {}))
            radius = geometry["wheel_radius"] / reference["wheel_radius"]
            width = geometry["wheel_width"] / reference["wheel_width"]
            scale = [a * b for a, b in zip(wheels.get("scale", [1., 1., 1.]), (radius, radius, width))]
            xyz = [a * b for a, b in zip(wheels.get("xyz", [0., 0., 0.]), (radius, width, radius))]
            replace_mesh(element, uri, scale, xyz, wheels.get("rpy_deg", [90., 0., 0.]))
