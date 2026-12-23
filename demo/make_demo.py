"""Generate the demo .blend: a Dam Break quick setup at resolution 48.

Run from the repo root:

  blender -b --factory-startup --python demo/make_demo.py

The result (demo/dambreak.blend) has the Liquidizer scene
settings stored; enable the addon and Generate / Bake from there.
"""

import importlib.util
import os
import sys

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
OUTPUT = os.path.join(os.path.dirname(__file__), "dambreak.blend")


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
    import bpy

    load_addon()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    assert bpy.ops.liquidizer.quick_setup_dam_break() == {"FINISHED"}
    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 48  # 64 OOMs on modest GPUs
    scene.frame_start, scene.frame_end = 1, 48
    scene.render.fps = 24
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(OUTPUT))
    print(f"DEMO written: {OUTPUT}")


main()
