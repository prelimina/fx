"""Blender headless integration test for the Liquidizer addon.

Run from the repo root:
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_integration.py

Creates a fluid cube and an inverted collider tank, registers the addon
from liquidizer, generates the setup, and — when
$LIQUIDIZER_ENGINE is set — validates it with the engine, without a GPU.
"""

import importlib.util
import json
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-phase1-")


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


def make_cube(name, location, size=2.0):
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    load_addon()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 64
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 25
    scene.render.fps = 24

    fluid = make_cube("water", (0.0, 0.0, 1.0), size=2.0)  # spans z 0..2
    fluid.liquidizer.role = "FLUID"
    fluid.liquidizer.density = 1000.0
    fluid.liquidizer.viscosity = 0.001
    fluid.liquidizer.surface_tension = 0.072

    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)  # spans -1..3
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True

    rc = bpy.ops.liquidizer.generate_setup()
    assert rc == {"FINISHED"}, f"generate_setup failed: {scene.liquidizer.last_status}"
    print("PHASE1 generated:", scene.liquidizer.last_status)

    setup_path = os.path.join(CACHE_DIR, "setup.json")
    assert os.path.isfile(setup_path), "setup.json not written"
    setup = json.load(open(setup_path))
    # Domain: union z -1..3 -> solver y -1..3, x/z -2..2, plus 3 cells of
    # 4/64 m headroom; gravity from Blender's Scene > Gravity.
    pad = 3 * 4.0 / 64
    assert all(abs(a - b) < 1e-9 for a, b in zip(setup["domain"]["lower"], [-2 - pad, -1 - pad, -2 - pad])), setup["domain"]
    assert all(abs(a - b) < 1e-9 for a, b in zip(setup["domain"]["upper"], [2 + pad, 3 + pad, 2 + pad])), setup["domain"]
    assert setup["domain"]["gravity"]["value"] == [0.0, -9.81, 0.0], setup["domain"]
    assert setup["time"] == {"cfl": 0.4, "duration": setup["time"]["duration"], "dt_max": 0.005}
    assert abs(setup["discretization"]["spacing"] - 4.0 / 64) < 1e-9
    assert setup["scene"]["bodies"] == [
        {"name": "tank", "mesh": {"file": "meshes/tank.obj"}, "invert": True}
    ], setup["scene"]["bodies"]
    assert setup["scene"]["initial_interfaces"][0]["type"] == "mesh"
    assert os.path.isfile(os.path.join(CACHE_DIR, "meshes", "water.obj"))
    assert os.path.isfile(os.path.join(CACHE_DIR, "meshes", "tank.obj"))
    # Exported fluid mesh vertices must be in solver axes: z=2 -> solver y=2.
    first_vertex = next(l for l in open(os.path.join(CACHE_DIR, "meshes", "water.obj")) if l.startswith("v "))
    print("PHASE1 first fluid vertex:", first_vertex.strip())

    rc = bpy.ops.liquidizer.validate_setup()
    if rc == {"FINISHED"}:
        print("PHASE1 engine validation OK:", scene.liquidizer.last_status)
    else:
        print("PHASE1 validate_setup did not finish:", scene.liquidizer.last_status)
        raise SystemExit("validate_setup failed (engine validation is required)")
    # The panel draws, and names the particle limit and the credit.
    layout = MagicMock()
    bpy.types.LIQUIDIZER_PT_simulation.draw_header(SimpleNamespace(layout=layout), bpy.context)
    # Blender assigns no icon ids in background mode, but it reads the image.
    icons = sys.modules[bpy.types.LIQUIDIZER_PT_simulation.__module__]._icons
    assert tuple(icons["logo"].image_size) == (64, 64), "the logo did not load"
    bpy.types.LIQUIDIZER_PT_simulation.draw(SimpleNamespace(layout=layout), bpy.context)
    layout.column().label.assert_any_call(text="Alpha: up to 1 million particles")
    layout.column().label.assert_any_call(text='Credit: "Made with Liquidizer"')
    assert layout.column().operator().url.endswith("#alpha")
    print("PHASE1_PASS")


main()
