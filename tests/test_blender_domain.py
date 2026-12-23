"""Blender headless Domain-object test (GPU, Vulkan for the short runs).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_domain.py

An optional Domain object sets the simulated region (instead of the tagged
objects' bounds + 3 cells) and which of its sides are walls; open sides
remove liquid that reaches them. Fluids must lie inside it; colliders may
extend past it.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-domain-")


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


def expect_error(op, text):
    """Background mode turns an operator's ERROR report into RuntimeError."""
    try:
        rc = op()
    except RuntimeError as exc:
        assert text in str(exc), exc
        return
    raise AssertionError(f"expected an error containing {text!r}, got {rc}")


def setup():
    return json.load(open(os.path.join(CACHE_DIR, "setup.json")))


def particles_after(addon, seconds):
    bridge = addon.bridge
    with bridge.Session(bridge.find_library(""), bpy.context.scene.liquidizer.setup_path) as session:
        session.initialize()
        n0 = len(session.particle_positions().positions)
        session.advance_to(seconds)
        return n0, len(session.particle_positions().positions)


def main():
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    addon = load_addon()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 24
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 25
    menus = addon.menus
    menus._make_box("floor", (-1.5, -1.5, -0.2), (1.5, 1.5, 0.0), "COLLIDER")
    menus._make_box("water", (-0.6, -0.6, 0.3), (0.6, 0.6, 1.5), "FLUID")

    # Add > Liquidizer > Domain fits a box 25% larger than the tagged objects.
    assert bpy.ops.liquidizer.add_domain() == {"FINISHED"}
    domain = scene.objects["Domain"]
    assert domain.liquidizer.role == "DOMAIN"
    assert (domain.display_type, domain.hide_render) == ("WIRE", True)
    expect_error(bpy.ops.liquidizer.add_domain, "already has a Domain")
    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    s = setup()
    # Blender x -2.25..2.25, y -2.25..2.25, z -0.625..1.925 -> solver (x, z, -y).
    # The open top moves out to a whole cell: 2.55 m / 0.1875 -> 14 cells, 2.0 m.
    lo, hi = s["domain"]["lower"], s["domain"]["upper"]
    want_lo, want_hi = (-2.25, -0.625, -2.25), (2.25, 2.0, 2.25)
    assert all(abs(a - b) < 1e-5 for a, b in zip(lo + hi, want_lo + want_hi)), (lo, hi)
    assert abs(s["discretization"]["spacing"] - 4.5 / 24) < 1e-6, s["discretization"]
    assert "boundaries" not in s
    assert len([o for o in s["scene"]["outlets"] if o["geometry"]["type"] == "domain_face"]) == 6
    assert not os.path.exists(os.path.join(CACHE_DIR, "meshes", "Domain.obj")), "Domain exported as a mesh"
    open_n0, open_n = particles_after(addon, 2.0)

    # Close every side: nothing leaves.
    for side in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"):
        setattr(domain.liquidizer, f"domain_closed_{side}", True)
    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    s = setup()
    assert sorted(b["face"] for b in s["boundaries"]) == sorted(addon.mapping.DOMAIN_FACES)
    assert not [o for o in s["scene"]["outlets"] if o["geometry"]["type"] == "domain_face"]
    closed_n0, closed_n = particles_after(addon, 2.0)
    print(f"DOMAIN open: {open_n0} -> {open_n}; closed: {closed_n0} -> {closed_n} particles after 2 s")
    assert closed_n == closed_n0, "liquid left a closed domain"
    assert open_n < 0.5 * open_n0, "liquid did not leave the open domain"

    # Only the floor closed (Blender Z- = solver y_min).
    for side in ("x_min", "x_max", "y_min", "y_max", "z_max"):
        setattr(domain.liquidizer, f"domain_closed_{side}", False)
    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    assert setup()["boundaries"] == [{"face": "y_min", "type": "wall"}], setup()["boundaries"]

    # Fluid must be inside; a collider may stick out (the floor did above).
    domain.scale.x = 0.2
    bpy.context.view_layer.update()
    expect_error(bpy.ops.liquidizer.generate_setup, "outside the Domain object: water")
    domain.scale.x = 1.0
    domain.liquidizer.role = "NONE"  # back to the automatic region
    assert (domain.display_type, domain.hide_render) == ("TEXTURED", False)
    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    assert setup()["domain"]["upper"][0] < 2.0, "the untagged Domain still sets the region"
    print("DOMAIN_PASS")


main()
