"""Blender headless animated-collider bake test (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_animated_collider.py

A paddle collider keyframed from Blender y=0 to y=1 over 3 frames must
bake with solver motion keyframes (Blender +Y -> solver -Z), and the
solver must initialize with that motion.
"""

import importlib.util
import json
import os
import shutil
import tempfile
import sys

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-phase4-")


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
    scene.frame_start, scene.frame_end = 1, 3
    scene.render.fps = 24

    fluid = make_cube("water", (0.0, 0.0, 1.0), size=2.0)
    fluid.liquidizer.role = "FLUID"

    paddle = make_cube("paddle", (0.0, 0.0, 1.0), size=1.0)
    paddle.liquidizer.role = "COLLIDER"
    paddle.location = (0.0, 0.0, 1.0)
    paddle.keyframe_insert(data_path="location", frame=1)
    paddle.location = (0.0, 1.0, 1.0)
    paddle.keyframe_insert(data_path="location", frame=3)

    rc = bpy.ops.liquidizer.bake_cache()
    assert rc == {"FINISHED"}, f"bake failed: {scene.liquidizer.last_status}"
    print("PHASE4 baked:", scene.liquidizer.last_status)

    setup = json.load(open(os.path.join(CACHE_DIR, "setup.json")))
    body = next(b for b in setup["scene"]["bodies"] if b["name"] == "paddle")
    motion = body["motion"]["keyframes"]
    print("PHASE4 motion:", json.dumps(motion))
    assert "rotation" not in motion, motion
    keys = motion["translation"]["keys"]
    assert keys[0] == [0.0, 0.0, 0.0, 0.0], keys
    assert abs(keys[-1][0] - 2 / 24) < 1e-9, keys
    # Blender +Y displacement of 1.0 -> solver -Z of 1.0.
    assert keys[-1][1:] == [0.0, 0.0, -1.0], keys
    meta = json.load(open(os.path.join(CACHE_DIR, "cache", "meta.json")))
    assert len(meta["frames"]) == 3
    print("PHASE4_PASS")


main()
