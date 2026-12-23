"""Blender headless quick-setup bakes (GPU, Vulkan): Dam Break and Tank Fill.

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_quick_setup_bake.py

An open scene (water on a floor plate, no container) must drain off the
floor and out of the open domain faces.
Dam Break must initialize (its water column sits flush with the tank:
sub-cell gaps fail FLIP initialization) and collapse toward +x.
Tank Fill has no Fluid object: the tank starts empty and the downward
inflow fills it. Frame 1 must have no surface, later frames a growing
liquid body inside the tank, and the cache mesh gets the water material.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-tankfill-")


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


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def dam_break():
    clear_scene()
    scene = bpy.context.scene
    assert bpy.ops.liquidizer.quick_setup_dam_break() == {"FINISHED"}
    scene.liquidizer.resolution_cells = 32
    scene.liquidizer.cache_dir = os.path.join(CACHE_DIR, "dam_break")
    scene.frame_start, scene.frame_end = 1, 13
    scene.render.fps = 24
    rc = bpy.ops.liquidizer.bake_cache()
    assert rc == {"FINISHED"}, f"bake failed: {scene.liquidizer.last_status}"
    front = []
    for frame in (1, 13):
        scene.frame_set(frame)
        verts = scene.objects["LiquidizerCache"].data.vertices
        assert len(verts), f"frame {frame}: no surface"
        front.append(max(v.co.x for v in verts))
    print("DAMBREAK front x:", front)
    # The column spans x -2..-0.8; after 0.5 s its front has run downstream.
    assert front[0] < -0.6 and front[1] > front[0] + 0.3, front
    print("DAMBREAK_PASS")


def open_floor():
    """No container: water dropped on a floor plate runs off its edges and
    leaves through the open domain faces (no invisible walls, and the
    liquid is not simulated forever after it falls off)."""
    clear_scene()
    scene = bpy.context.scene
    menus = sys.modules["liquidizer_addon"].menus
    menus._make_box("floor", (-1.5, -1.5, -0.2), (1.5, 1.5, 0.0), "COLLIDER")
    menus._make_box("water", (-0.6, -0.6, 0.3), (0.6, 0.6, 1.5), "FLUID")
    scene.liquidizer.resolution_cells = 24
    scene.liquidizer.cache_dir = os.path.join(CACHE_DIR, "open_floor")
    scene.frame_start, scene.frame_end = 1, 7  # 0.25 s; the drain check runs 3 s below
    scene.render.fps = 24
    rc = bpy.ops.liquidizer.bake_cache()
    assert rc == {"FINISHED"}, f"bake failed: {scene.liquidizer.last_status}"
    cache_dir = os.path.join(scene.liquidizer.cache_dir, "cache")
    meta = json.load(open(os.path.join(cache_dir, "meta.json")))
    cache_io = sys.modules["liquidizer_addon"].cache_io

    # Free fall from rest: after 0.25 s (frame 7) the block's top (1.5 m)
    # is at 1.19 m. Liquid that starts against a domain face sticks to it,
    # leaving the top at >= 1.5 m; the cell margin prevents it.
    top = float(cache_io.read_frame(os.path.join(cache_dir, meta["frames"][6]["file"])).positions[:, 1].max())
    print(f"OPENFLOOR surface top at 0.25 s: {top:.3f} m")
    assert top < 1.4, f"liquid hangs from the domain top ({top:.3f} m)"
    # Liquid that runs off the floor leaves through the open faces: count
    # particles (surface-mesh volume is unreliable for thin falling sheets).
    bridge = sys.modules["liquidizer_addon"].bridge
    with bridge.Session(bridge.find_library(""), scene.liquidizer.setup_path) as session:
        session.initialize()
        n0 = len(session.particle_positions().positions)
        session.advance_to(3.0)
        n3 = len(session.particle_positions().positions)
    print(f"OPENFLOOR particles {n0} -> {n3} after 3 s")
    assert n0 > 0 and n3 < 0.3 * n0, "liquid did not leave the open scene"
    print("OPENFLOOR_PASS")


def tank_fill():
    clear_scene()
    scene = bpy.context.scene
    assert bpy.ops.liquidizer.quick_setup_tank_fill() == {"FINISHED"}
    scene.liquidizer.resolution_cells = 24
    scene.liquidizer.cache_dir = os.path.join(CACHE_DIR, "tank_fill")
    scene.frame_start, scene.frame_end = 1, 13
    scene.render.fps = 24

    rc = bpy.ops.liquidizer.bake_cache()
    assert rc == {"FINISHED"}, f"bake failed: {scene.liquidizer.last_status}"
    meta = json.load(open(os.path.join(scene.liquidizer.cache_dir, "cache", "meta.json")))
    counts = [f["vertex_count"] for f in meta["frames"]]
    print("TANKFILL vertex counts:", counts)
    assert len(counts) == 13, counts
    assert counts[0] == 0, "the tank must start empty"
    assert counts[-1] > 0, "the inflow must have emitted liquid by frame 13"

    scene.frame_set(13)
    obj = scene.objects.get("LiquidizerCache")
    assert obj is not None and len(obj.data.vertices) == counts[-1]
    xs = [v.co.x for v in obj.data.vertices]
    zs = [v.co.z for v in obj.data.vertices]
    # Liquid stays inside the 2 x 2 x 2 tank (z 0..2), below the inflow at 1.8.
    assert -1.15 <= min(xs) and max(xs) <= 1.15, (min(xs), max(xs))
    assert -0.15 <= min(zs) and max(zs) <= 1.95, (min(zs), max(zs))
    assert [m.name for m in obj.data.materials] == ["LiquidizerWater"], obj.data.materials[:]
    assert scene.render.use_lock_interface
    assert scene.objects["inflow"].hide_render
    print("TANKFILL_PASS")


def main():
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    load_addon()
    dam_break()
    open_floor()
    tank_fill()


main()
