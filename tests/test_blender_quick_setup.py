"""Blender headless quick-setup test (GPU-free: generate + engine validation).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_quick_setup.py

Quick Setup: Dam Break must build tagged objects that generate a valid
setup; a manual fluid velocity must appear as an initial interface rule.
Tank Fill starts empty and fills from an inlet.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-phase8-")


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


def main():
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    load_addon()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    scene = bpy.context.scene
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 25

    assert bpy.ops.liquidizer.quick_setup_dam_break() == {"FINISHED"}
    roles = {o.name: o.liquidizer.role for o in scene.objects}
    assert roles == {"water": "FLUID", "tank": "COLLIDER"}, roles
    assert scene.objects["tank"].liquidizer.invert
    assert scene.liquidizer.resolution_cells == 64
    # Helper roles are wireframes kept out of renders; so is the preset's
    # tank (an opaque container would hide the liquid).
    water, tank = scene.objects["water"], scene.objects["tank"]
    assert (water.display_type, water.hide_render) == ("WIRE", True)
    assert (tank.display_type, tank.hide_render) == ("WIRE", True)
    tank.liquidizer.role = "NONE"  # colliders keep their display: role changes leave it
    assert (tank.display_type, tank.hide_render) == ("WIRE", True)
    tank.liquidizer.role = "COLLIDER"
    water.liquidizer.role = "NONE"  # restores the user's display settings
    assert (water.display_type, water.hide_render) == ("TEXTURED", False)
    water.liquidizer.role = "FLUID"

    water = scene.objects["water"]
    water.liquidizer.fluid_velocity_mode = "MANUAL"
    water.liquidizer.fluid_velocity = (0.0, 0.0, 1.0)  # Blender +Z -> solver +Y

    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    setup = json.load(open(os.path.join(CACHE_DIR, "setup.json")))
    assert setup["initial"]["interface_rules"] == [
        {"interface": "water", "state": {"velocity": [0.0, 1.0, -0.0]}}], setup.get("initial")
    assert bpy.ops.liquidizer.validate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    assert bpy.ops.liquidizer.quick_setup_tank_fill() == {"FINISHED"}
    roles = {o.name: o.liquidizer.role for o in scene.objects}
    assert roles == {"tank": "COLLIDER", "inflow": "INLET"}, roles
    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    setup = json.load(open(os.path.join(CACHE_DIR, "setup.json")))
    assert setup["scene"]["initial_interfaces"] == [], setup["scene"]["initial_interfaces"]
    assert [i["name"] for i in setup["scene"]["inlets"]] == ["inflow"]
    assert bpy.ops.liquidizer.validate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    # An unsaved file has no folder for "//": caches go to a temp folder,
    # not Blender's working directory.
    assert not bpy.data.filepath
    resolved = sys.modules["liquidizer_addon"].playback.resolve_cache_dir("//liquidizer_cache")
    assert resolved == os.path.join(tempfile.gettempdir(), "liquidizer", "liquidizer_cache"), resolved
    # 3D View sidebar panels are filtered by mode when bl_context is set:
    # bl_context = "object" once hid the role panel in every mode.
    panels = sys.modules["liquidizer_addon"].panels
    for cls in panels.CLASSES:
        assert getattr(cls, "bl_context", "") in ("", "objectmode"), (cls, cls.bl_context)
    print("PHASE8_PASS")


main()
