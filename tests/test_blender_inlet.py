"""Blender headless inlet bake test (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_inlet.py

A small fluid box at the bottom of a tank plus a mesh inlet above it
emitting downward: the bake must initialize with the inlet, and the
surface must grow between frame 1 and the last frame.
"""

import importlib.util
import json
import math
import os
import shutil
import tempfile
import sys

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-phase6-")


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
    scene.render.fps = 24

    fluid = make_cube("water", (0.0, 0.0, 0.5), size=1.0)  # spans z 0..1
    fluid.liquidizer.role = "FLUID"
    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True

    # Flat patch above the fluid, normal facing down (into the fluid).
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 1.6))
    inlet = bpy.context.active_object
    inlet.name = "nozzle"
    inlet.rotation_euler = (math.pi, 0.0, 0.0)
    inlet.liquidizer.role = "INLET"
    inlet.liquidizer.max_velocity = 0.5

    rc = bpy.ops.liquidizer.bake_cache()
    assert rc == {"FINISHED"}, f"bake failed: {scene.liquidizer.last_status}"
    print("PHASE6 baked:", scene.liquidizer.last_status)

    setup = json.load(open(os.path.join(CACHE_DIR, "setup.json")))
    assert setup["scene"]["inlets"] == [{
        "name": "nozzle",
        "max_velocity": {"type": "constant", "value": 0.5},
        "geometry": {"type": "mesh", "mesh": {"file": "meshes/nozzle.obj"}},
    }], setup["scene"]["inlets"]
    meta = json.load(open(os.path.join(CACHE_DIR, "cache", "meta.json")))
    first, last = meta["frames"][0]["vertex_count"], meta["frames"][-1]["vertex_count"]
    print(f"PHASE6 surface verts frame 1: {first}, last frame: {last}")
    assert last > first, "inlet did not grow the fluid surface"
    print("PHASE6_PASS")


def main_animated():
    """An animated inlet: plane descends 0.5 m (Blender Z) over 5 frames."""
    import shutil
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    if not hasattr(bpy.types, "LIQUIDIZER_PT_simulation"):
        load_addon()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 32
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 5
    scene.render.fps = 24
    fluid = make_cube("water", (0.0, 0.0, 0.5), size=1.0)
    fluid.liquidizer.role = "FLUID"
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 1.6))
    inlet = bpy.context.active_object
    inlet.name = "nozzle"
    inlet.rotation_euler = (math.pi, 0.0, 0.0)
    inlet.liquidizer.role = "INLET"
    inlet.liquidizer.max_velocity = 0.5
    inlet.keyframe_insert(data_path="location", frame=1)
    inlet.location = (0.0, 0.0, 1.1)
    inlet.keyframe_insert(data_path="location", frame=5)

    assert bpy.ops.liquidizer.validate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    setup = json.load(open(os.path.join(CACHE_DIR, "setup.json")))
    keys = setup["scene"]["inlets"][0]["motion"]["keyframes"]["translation"]["keys"]
    print("PHASE6 animated inlet keys:", keys)
    assert keys[0] == [0.0, 0.0, 0.0, 0.0]
    assert abs(keys[-1][0] - 4 / 24) < 1e-9
    assert keys[-1][1:] == [0.0, -0.5, -0.0], keys  # Blender -Z -> solver -Y
    print("PHASE6_ANIMATED_PASS")


def main_animated_direction():
    """A rotating inlet with an explicit direction: the solver stores the
    direction in the frame-1 reference frame and rotates it with the
    motion, so the addon must emit the frame-1 world-axis conversion."""
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    if not hasattr(bpy.types, "LIQUIDIZER_PT_simulation"):
        load_addon()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 32
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 3
    scene.render.fps = 24
    fluid = make_cube("water", (0.0, 0.0, 0.5), size=1.0)
    fluid.liquidizer.role = "FLUID"
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 1.6))
    inlet = bpy.context.active_object
    inlet.name = "nozzle"
    inlet.rotation_euler = (math.pi, 0.0, 0.0)
    inlet.liquidizer.role = "INLET"
    inlet.liquidizer.max_velocity = 0.5
    inlet.liquidizer.direction_z = -1.0  # Blender world axes at frame 1
    inlet.keyframe_insert(data_path="location", frame=1)
    inlet.location = (0.0, 0.0, 1.2)
    inlet.keyframe_insert(data_path="location", frame=3)

    assert bpy.ops.liquidizer.validate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    setup = json.load(open(os.path.join(CACHE_DIR, "setup.json")))
    geometry = setup["scene"]["inlets"][0]["geometry"]
    assert geometry["direction"] == [0.0, -1.0, -0.0], geometry
    assert "motion" in setup["scene"]["inlets"][0]
    print("PHASE6_DIRECTION_PASS")


main()
main_animated()
main_animated_direction()
