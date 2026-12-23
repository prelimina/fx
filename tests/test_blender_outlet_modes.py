"""Blender headless outlet-mode test (GPU-free: generate + engine validation).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_outlet_modes.py

An orifice mesh outlet must emit a Torricelli condition with its throat
area / discharge coefficient / line pressure, and a plane outlet must
emit finite-plane geometry (no mesh export for the plane). Outlets are
static: FLIP bakes outlet geometry at initialize.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-outlet-modes-")


def load_addon():
    spec = importlib.util.spec_from_file_location(
        "liquidizer_addon", os.path.join(ADDON_DIR, "__init__.py"),
        submodule_search_locations=[ADDON_DIR],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["liquidizer_addon"] = module
    spec.loader.exec_module(module)
    module.register()
    return module


def make_cube(name, location, size):
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def fresh_scene(resolution=32):
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    if not hasattr(bpy.types, "LIQUIDIZER_PT_simulation"):
        load_addon()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = resolution
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 5
    scene.render.fps = 24
    fluid = make_cube("water", (0.0, 0.0, 1.0), size=2.0)
    fluid.liquidizer.role = "FLUID"
    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True
    return scene


def main_orifice():
    scene = fresh_scene()
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.01))
    port = bpy.context.active_object
    port.name = "port"
    port.liquidizer.role = "OUTLET"
    port.liquidizer.outlet_mode = "orifice"
    port.liquidizer.orifice_area = 2e-4
    port.liquidizer.orifice_discharge_coefficient = 0.6
    port.liquidizer.orifice_line_pressure = -50.0

    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    setup = json.load(open(os.path.join(CACHE_DIR, "setup.json")))
    outlet = setup["scene"]["outlets"][0]
    assert outlet["name"] == "port"
    assert outlet["geometry"] == {"type": "mesh", "mesh": {"file": "meshes/port.obj"}}
    orifice = outlet["condition"]["orifice"]
    assert outlet["condition"]["type"] == "orifice" and orifice["law"] == "torricelli"
    assert orifice["flow"] == "outflow"
    assert abs(orifice["area"] - 2e-4) < 1e-9 and abs(orifice["discharge_coefficient"] - 0.6) < 1e-6
    assert orifice["line_pressure"] == {"type": "constant", "value": -50.0}
    assert outlet["particles"] == {"mode": "remove"}
    assert bpy.ops.liquidizer.validate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    print("OUTLET_MODES_ORIFICE_PASS")


def main_plane():
    scene = fresh_scene()
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 2.0))
    skimmer = bpy.context.active_object
    skimmer.name = "skimmer"
    skimmer.liquidizer.role = "OUTLET"
    skimmer.liquidizer.outlet_geometry = "PLANE"

    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    setup = json.load(open(os.path.join(CACHE_DIR, "setup.json")))
    entry = setup["scene"]["outlets"][0]
    assert entry["geometry"] == {
        "type": "plane", "center": [0.0, 2.0, -0.0], "normal": [0.0, 1.0, -0.0],
        "tangent": [1.0, -0.0, -0.0], "half_extents": [0.5, 0.5]}, entry
    assert entry["condition"] == {"type": "none"}
    assert entry["particles"] == {"mode": "remove"}
    assert "motion" not in entry  # FLIP bakes outlet geometry at initialize
    assert not os.path.exists(os.path.join(CACHE_DIR, "meshes", "skimmer.obj")), \
        "plane outlet must not export a mesh"
    assert bpy.ops.liquidizer.validate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    # Edit-mode offsets from the origin must be reflected in the center.
    for vertex in skimmer.data.vertices:
        vertex.co.x += 2
    skimmer.data.update()
    bpy.context.view_layer.update()
    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}
    setup = json.load(open(os.path.join(CACHE_DIR, "setup.json")))
    assert setup["scene"]["outlets"][0]["geometry"]["center"] == [2.0, 2.0, 0.0]

    # Rotated, non-uniformly scaled plane in a centimetre scene: local +Z
    # turned 90 deg about X is Blender -Y = solver +Z; local X stays X;
    # extents follow the object scale; lengths are converted to metres.
    import math
    for vertex in skimmer.data.vertices:
        vertex.co.x -= 2
    skimmer.data.update()
    skimmer.location = (1.0, 2.0, 3.0)
    skimmer.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    skimmer.scale = (3.0, 2.0, 1.0)
    scene.unit_settings.scale_length = 0.01
    bpy.context.view_layer.update()
    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    geometry = json.load(open(os.path.join(CACHE_DIR, "setup.json")))["scene"]["outlets"][0]["geometry"]
    for key, want in (("center", (0.01, 0.03, -0.02)), ("normal", (0.0, 0.0, 1.0)),
                      ("tangent", (1.0, 0.0, 0.0)), ("half_extents", (0.015, 0.01))):
        assert all(abs(g - w) < 1e-6 for g, w in zip(geometry[key], want)), (key, geometry[key], want)
    scene.unit_settings.scale_length = 1.0
    print("OUTLET_MODES_PLANE_PASS")


main_orifice()
main_plane()
