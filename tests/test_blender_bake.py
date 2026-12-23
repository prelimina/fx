"""Blender headless bake + playback test (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_bake.py

Bakes 3 frames of a fluid cube inside an inverted tank at resolution 32,
then checks meta/frame files and that playback rebuilds the LiquidizerCache
mesh in Blender axes (fluid spans Blender z 0..2).
"""

import importlib.util
import json
import os
import sys
import tempfile

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-phase3-")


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
    import shutil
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
    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True

    rc = bpy.ops.liquidizer.bake_cache()
    assert rc == {"FINISHED"}, f"bake failed: {scene.liquidizer.last_status}"
    print("PHASE3 baked:", scene.liquidizer.last_status)

    meta = json.load(open(os.path.join(CACHE_DIR, "cache", "meta.json")))
    assert meta["frame_start"] == 1 and meta["frame_end"] == 3
    assert len(meta["frames"]) == 3, meta
    for entry in meta["frames"]:
        path = os.path.join(CACHE_DIR, "cache", entry["file"])
        assert os.path.isfile(path), path
        assert entry["vertex_count"] > 0, entry
        assert entry["index_count"] % 3 == 0
    assert meta["frames"][0]["time"] == 0.0
    assert abs(meta["frames"][2]["time"] - 2 / 24) < 1e-6

    # Playback: frame 2 must rebuild LiquidizerCache with Blender-z extents 0..2.
    scene.frame_set(2)
    rc = bpy.ops.liquidizer.refresh_cache()
    assert rc == {"FINISHED"}, "refresh_cache failed"
    obj = scene.objects.get("LiquidizerCache")
    assert obj is not None, "LiquidizerCache object not created"
    zs = [v.co.z for v in obj.data.vertices]
    # Mesher reconstruction sits within ~one spacing (0.1406) of the 0..2 fluid.
    assert zs and max(zs) <= 2.15 and min(zs) >= -0.15, (min(zs), max(zs))
    print(f"PHASE3 playback verts={len(obj.data.vertices)} polys={len(obj.data.polygons)} z_range={min(zs)}..{max(zs)}")
    print("PHASE3_PASS")


main()
