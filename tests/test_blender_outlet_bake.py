"""Blender headless outlet bake test (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_outlet_bake.py

An orifice outlet inside a falling fluid cube and a static finite-plane
outlet must generate, validate and bake end-to-end through the engine,
and must actually remove liquid: the particle count at the last frame
has to drop clearly below that of the same scene without the outlet.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-outlet-bake-")
# Minimum extra liquid fraction an outlet must remove versus the same scene
# without it (particle counts from direct engine runs of the generated setup).
MIN_DRAIN_FRACTION = 0.01  # the control keeps every particle (ratio 1.000)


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


def fresh_scene(end_frame):
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    if not hasattr(bpy.types, "LIQUIDIZER_PT_simulation"):
        load_addon()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 32
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, end_frame
    scene.render.fps = 24
    return scene


def bake_and_check(scene, expect_frames):
    assert bpy.ops.liquidizer.bake_cache() == {"FINISHED"}, scene.liquidizer.last_status
    meta = json.load(open(os.path.join(CACHE_DIR, "cache", "meta.json")))
    assert [f["frame"] for f in meta["frames"]] == list(range(1, expect_frames + 1)), meta["frames"]
    return meta


def final_particle_ratio(scene, end_frame):
    """Particles left at the last frame over particles at the first, from a
    direct engine run of the generated setup (the cached surface meshes are
    clipped open at walls, so their enclosed volume is not a liquid measure)."""
    addon = sys.modules["liquidizer_addon"]
    bridge, mapping = addon.bridge, addon.mapping
    end = mapping.frame_time(end_frame, scene.frame_start, scene.render.fps, scene.render.fps_base)
    with bridge.Session(bridge.find_library(addon.properties.lib_path()),
                        scene.liquidizer.setup_path, backend=addon.properties.backend()) as session:
        session.initialize()
        start = len(session.particle_positions().positions)
        session.advance_to(end)
        return len(session.particle_positions().positions) / start


def assert_drains(name, scene, end_frame, outlet):
    """The outlet must remove liquid relative to the same scene without it."""
    drained = final_particle_ratio(scene, end_frame)
    outlet.liquidizer.role = "NONE"
    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    control = final_particle_ratio(scene, end_frame)
    outlet.liquidizer.role = "OUTLET"
    print(f"{name} particles left at frame {end_frame}: with outlet {drained:.3f}, without {control:.3f}")
    assert drained < control - MIN_DRAIN_FRACTION, (
        f"{name}: outlet removed too little liquid ({drained:.3f} vs {control:.3f} without it)")


def main_orifice():
    scene = fresh_scene(24)
    fluid = make_cube("water", (0.0, 0.0, 0.5), size=2.0)
    fluid.liquidizer.role = "FLUID"
    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True

    # Port just inside the fluid volume. (A port exactly on the fluid mesh
    # face, or a floor coincident with it, breaks interface seeding.)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.05))
    port = bpy.context.active_object
    port.name = "port"
    port.liquidizer.role = "OUTLET"
    port.liquidizer.outlet_mode = "orifice"
    port.liquidizer.orifice_area = 0.25
    port.liquidizer.orifice_discharge_coefficient = 0.9
    port.liquidizer.orifice_line_pressure = 0.0

    meta = bake_and_check(scene, 24)
    print(f"ORIFICE_BAKE verts frame 1: {meta['frames'][0]['vertex_count']}, "
          f"last frame: {meta['frames'][-1]['vertex_count']}")
    assert_drains("ORIFICE", scene, 24, port)
    print("ORIFICE_BAKE_PASS")


def main_plane():
    # A static finite-plane outlet inside the fluid (FLIP bakes outlet
    # geometry at initialize; animated outlets fail on advance_to).
    scene = fresh_scene(12)
    fluid = make_cube("water", (0.0, 0.0, 1.0), size=2.0)
    fluid.liquidizer.role = "FLUID"

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.5))
    skimmer = bpy.context.active_object
    skimmer.name = "skimmer"
    skimmer.liquidizer.role = "OUTLET"
    skimmer.liquidizer.outlet_geometry = "PLANE"

    meta = bake_and_check(scene, 12)
    print(f"PLANE_BAKE verts frame 1: {meta['frames'][0]['vertex_count']}, "
          f"last frame: {meta['frames'][-1]['vertex_count']}")
    assert_drains("PLANE", scene, 12, skimmer)
    print("PLANE_BAKE_PASS")


main_orifice()
main_plane()
