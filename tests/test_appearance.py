"""Profile visual assets preserve mesh appearance without changing runtime selection."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/bringup/agilex_bringup"), str(ROOT / "src/gui/agilex_app")]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from agilex_bringup.appearance import validate_appearance
from agilex_bringup.vehicle_profiles import load_profile, new_profile, robot_description, save_profile
from agilex_bringup.vehicle_runtime import resolve_runtime
from agilex_app.model import VehicleModel, origin_matrix


def placed_visuals(urdf):
    root = ET.fromstring(urdf)
    transforms = {"base_link": np.eye(4)}
    while len(transforms) < len(root.findall("link")):
        for joint in root.findall("joint"):
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent in transforms and child not in transforms:
                transforms[child] = transforms[parent] @ origin_matrix(joint.find("origin"))
    return {name: ((transforms[name] @ points)[:3].T, color)
            for name, points, color in VehicleModel(urdf).visuals}


def test_hunter_visuals_match_original_meshes_and_keep_profile_hitch():
    import xacro
    profile = load_profile(ROOT / "config/vehicles/agilex_hunter_2.json")
    legacy = xacro.process_file(str(ROOT / "src/vehicle/agilex_description/urdf/agilex.urdf.xacro"),
                               mappings={"trailer": "false", "static": "true"}).toxml()
    current = robot_description(profile, static=True)
    expected, actual = placed_visuals(legacy), placed_visuals(current)
    for name in ("chassis", "front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel"):
        np.testing.assert_allclose(actual[name][0], expected[name][0], atol=1e-9)
        assert actual[name][1] == expected[name][1]
    assert profile["hitch"]["enabled"]
    assert "hitch_coupling" in actual
    assert all(joint.get("type") == "fixed" for joint in ET.fromstring(current).findall("joint"))
    renamed = deepcopy(profile)
    renamed["name"] = "A different robot"
    assert robot_description(renamed) == robot_description(profile)


@pytest.mark.parametrize("mutate", [
    lambda a: a["body"].update(color=[1., 0.]),
    lambda a: a["body"].update(color=[1., 0., float("nan"), 1.]),
    lambda a: a["body"].update(mesh="unsupported.png"),
    lambda a: a["body"].update(scale_with=["unknown", "width", "height"]),
    lambda a: a["reference_geometry"].update(wheel_radius=0.),
])
def test_invalid_appearance_is_rejected(mutate):
    appearance = json.loads((ROOT / "config/appearances/agilex_hunter_2.json").read_text())
    mutate(appearance)
    with pytest.raises(ValueError):
        validate_appearance(appearance)


def test_builder_preset_colours_and_geometry_roundtrip_without_runtime_changes(tmp_path, monkeypatch):
    from agilex_app.qt import QtWidgets
    from agilex_app.vehicle_builder import VehicleBuilder
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    folder = tmp_path / "config/appearances"
    folder.mkdir(parents=True)
    preset = folder / "saved_mesh.json"
    preset.write_text((ROOT / "config/appearances/agilex_hunter_2.json").read_text())
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    profile = new_profile()
    path = save_profile(profile)
    builder = VehicleBuilder(path)
    editor = builder.appearance_editor
    assert editor.preset.currentIndex() == 0
    original = resolve_runtime(builder.profile)
    editor.preset.setCurrentIndex(editor.preset.findData(str(preset)))
    assert builder.profile["appearance"]["body"]["mesh"].endswith("chassis.dae")
    assert not editor.preview.error
    editor.set_color("body", [.2, .3, .4, 1.])
    editor.set_color("wheels", [.1, .1, .1, 1.])
    assert resolve_runtime(builder.profile) == original
    assert builder._save()
    saved = load_profile(path)["appearance"]
    builder.close()
    reopened = VehicleBuilder(path)
    assert reopened.profile["appearance"] == saved
    assert reopened.appearance_editor.current["body"]["color"] == [.2, .3, .4, 1.]
    reopened.fields["geometry", "wheel_radius"].setValue(.2)
    assert reopened._save()
    assert load_profile(path)["appearance"]["wheels"]["meshes"] == saved["wheels"]["meshes"]
    reopened.close()


def test_imported_mesh_fits_profile_and_wheel_import_preserves_body_calibration(tmp_path, monkeypatch):
    import shutil
    from agilex_app.qt import QtWidgets
    from agilex_app.appearance_editor import AppearanceEditor
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    editor = AppearanceEditor()
    profile = new_profile()
    editor.set_value(None, profile)
    mesh = tmp_path / "custom body mesh.dae"
    shutil.copy(ROOT / "src/vehicle/agilex_description/meshes/hunter/chassis.dae", mesh)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *args: (str(mesh), ""))
    editor._choose_mesh("body")
    profile["appearance"] = deepcopy(editor.current)
    body, _ = placed_visuals(robot_description(profile))["chassis"]
    geometry = profile["geometry"]
    np.testing.assert_allclose(body.max(axis=0) - body.min(axis=0), [geometry["length"], geometry["width"], geometry["height"]])
    body_appearance = deepcopy(editor.current["body"])
    profile["geometry"]["wheel_radius"] = .22
    editor.update_profile(profile)
    mesh = ROOT / "src/vehicle/agilex_description/meshes/hunter/rear_left_wheel.dae"
    editor._choose_mesh("wheels")
    assert editor.current["body"] == body_appearance
    assert editor.current["wheels"]["reference_geometry"]["wheel_radius"] == .22
    profile["appearance"] = deepcopy(editor.current)
    placed = placed_visuals(robot_description(profile))
    wheel, _ = placed["rear_left_wheel"]
    np.testing.assert_allclose(wheel.max(axis=0) - wheel.min(axis=0), [.44, geometry["wheel_width"], .44], atol=1e-9)
