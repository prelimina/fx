"""Blender headless outlet test (GPU-free: generate + engine validation).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_outlet.py

A fluid cube in an inverted tank plus a flat outlet patch on the floor:
generation must emit a mesh disposal outlet (condition none, particles
remove) and the engine must accept the setup.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-phase7-")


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


def main():
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    load_addon()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 32
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 5

    fluid = make_cube("water", (0.0, 0.0, 1.0), size=2.0)
    fluid.liquidizer.role = "FLUID"
    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.01))
    drain = bpy.context.active_object
    drain.name = "drain"
    drain.liquidizer.role = "OUTLET"

    bpy.ops.mesh.primitive_plane_add(size=0.5, location=(1.0, 0.0, 0.01))
    feed = bpy.context.active_object
    feed.name = "feed"
    feed.liquidizer.role = "OUTLET"
    feed.liquidizer.outlet_mode = "prescribed_outflow"
    feed.liquidizer.volume_rate = 0.002

    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    setup = json.load(open(os.path.join(CACHE_DIR, "setup.json")))
    outlets = setup["scene"]["outlets"]
    assert outlets[0] == {
        "name": "drain",
        "geometry": {"type": "mesh", "mesh": {"file": "meshes/drain.obj"}},
        "condition": {"type": "none"},
        "particles": {"mode": "remove"},
    }, outlets
    assert outlets[1]["name"] == "feed"
    assert outlets[1]["geometry"] == {"type": "mesh", "mesh": {"file": "meshes/feed.obj"}}
    assert outlets[1]["condition"]["type"] == "prescribed_outflow"
    assert abs(outlets[1]["condition"]["volume_rate"]["value"] - 0.002) < 1e-9, outlets
    assert bpy.ops.liquidizer.validate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    print("PHASE7_PASS")


main()
