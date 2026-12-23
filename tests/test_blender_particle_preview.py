"""Blender headless particle-preview test (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_particle_preview.py

Starts a live preview, enables the particle overlay, and checks the
LiquidizerParticles point cloud appears with solver particles, moves
when the timeline advances, and disappears when the toggle (or the
preview) is turned off.
"""

import importlib.util
import os
import shutil
import sys
import tempfile

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-particles-")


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


def particle_positions(obj):
    return [(v.co.x, v.co.y, v.co.z) for v in obj.data.vertices[:16]]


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
    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True

    scene.frame_set(1)
    assert bpy.ops.liquidizer.start_preview() == {"FINISHED"}, scene.liquidizer.last_status
    assert scene.objects.get("LiquidizerParticles") is None, \
        "particles must stay hidden until enabled"

    scene.liquidizer.preview_particles = True
    obj = scene.objects.get("LiquidizerParticles")
    assert obj is not None and len(obj.data.vertices) > 0, "no particle cloud at frame 1"
    assert obj.modifiers.get("Particles") is not None, "missing point-cloud modifier"
    # Display radius follows the cell spacing (a quarter cell, in Blender units).
    import json
    spacing = json.load(open(scene.liquidizer.setup_path))["discretization"]["spacing"]
    modifier = obj.modifiers["Particles"]
    radius = sys.modules["liquidizer_addon"].playback.get_modifier_input(modifier, "Radius")
    want = 0.25 * spacing / scene.unit_settings.scale_length
    assert abs(radius - want) < 1e-6 * want, (radius, want)
    before = particle_positions(obj)
    print(f"PARTICLES frame 1: {len(obj.data.vertices)} particles")

    scene.frame_set(3)
    assert len(obj.data.vertices) > 0
    assert particle_positions(obj) != before, "particle cloud did not move"
    print(f"PARTICLES frame 3: {len(obj.data.vertices)} particles")

    scene.liquidizer.preview_particles = False
    assert scene.objects.get("LiquidizerParticles") is None, \
        "particle cloud must be removed when toggled off"

    scene.liquidizer.preview_particles = True
    assert scene.objects.get("LiquidizerParticles") is not None
    assert bpy.ops.liquidizer.stop_preview() == {"FINISHED"}
    assert scene.objects.get("LiquidizerParticles") is None, \
        "particle cloud must be removed when the preview stops"
    print("PARTICLES_PASS")


main()
