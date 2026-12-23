"""Blender headless Alembic export test (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_alembic.py

Bakes three frames, exports them as liquidizer.abc through Blender's
built-in Alembic exporter (playback feeds the frames), then re-imports
the file and requires the evaluated vertex count at every frame to
match the cache meta.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-alembic-")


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


def evaluated_vertex_count(obj, frame):
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    try:
        return len(mesh.vertices)
    finally:
        eval_obj.to_mesh_clear()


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

    assert bpy.ops.liquidizer.bake_cache() == {"FINISHED"}, scene.liquidizer.last_status
    abc = os.path.join(CACHE_DIR, "liquidizer.abc")
    assert bpy.ops.liquidizer.export_alembic() == {"FINISHED"}, scene.liquidizer.last_status
    assert os.path.isfile(abc) and os.path.getsize(abc) > 0, f"no Alembic at {abc}"
    meta = json.load(open(os.path.join(CACHE_DIR, "cache", "meta.json")))
    expected = {f["frame"]: f["vertex_count"] for f in meta["frames"]}

    # Exporting again while the archive is loaded must not rewrite it under
    # Blender's open reader (that crashed Blender on the next frame change).
    def alembic_object():
        return next((o for o in scene.objects if o.get("liquidizer_output") == "LiquidizerAlembic"), None)

    assert bpy.ops.liquidizer.render_from_alembic() == {"FINISHED"}, scene.liquidizer.last_status
    assert bpy.ops.liquidizer.export_alembic() == {"FINISHED"}, scene.liquidizer.last_status
    assert not scene.liquidizer.playback, "export left Render from Alembic"
    for frame, count in expected.items():
        assert evaluated_vertex_count(alembic_object(), frame) == count, frame
    # A new bake drops the loaded archive and returns to playback.
    assert bpy.ops.liquidizer.bake_cache() == {"FINISHED"}, scene.liquidizer.last_status
    assert alembic_object() is None and scene.liquidizer.playback
    assert not bpy.data.cache_files, "the archive is still open"
    assert bpy.ops.liquidizer.render_from_alembic() == {"FINISHED"}, scene.liquidizer.last_status
    # A copy the user made keeps the archive open: refuse instead.
    scene.collection.objects.link(alembic_object().copy())
    scene.objects[-1]["liquidizer_output"] = ""
    try:
        bpy.ops.liquidizer.export_alembic()
    except RuntimeError as exc:
        assert "Another object uses" in str(exc), exc
    else:
        raise AssertionError("exported over an archive that is in use")

    # Exercise the archive itself, with no addon playback handlers.
    __import__("liquidizer_addon").unregister()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    assert bpy.ops.wm.alembic_import(filepath=abc) == {"FINISHED"}, "import failed"
    imported = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert len(imported) == 1, f"expected one imported mesh, got {[o.name for o in imported]}"
    obj = imported[0]
    for frame, count in expected.items():
        got = evaluated_vertex_count(obj, frame)
        print(f"ALEMBIC frame {frame}: imported {got} verts, cached {count}")
        assert got == count, f"frame {frame}: imported {got} != cached {count}"
    # Positions, not just counts: an axis or unit mistake must fail.
    import numpy as np
    addon = sys.modules["liquidizer_addon"]
    cache_dir = os.path.join(CACHE_DIR, "cache")
    unit_scale = bpy.context.scene.unit_settings.scale_length
    for entry in meta["frames"]:
        cached = addon.cache_io.read_frame(os.path.join(cache_dir, entry["file"]))
        want = addon.playback.solver_to_blender_array(cached.positions, unit_scale)
        bpy.context.scene.frame_set(entry["frame"])
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            got = np.array([tuple(evaluated.matrix_world @ v.co) for v in mesh.vertices], np.float32)
        finally:
            evaluated.to_mesh_clear()
        order_got = np.lexsort(got.T[::-1])
        order_want = np.lexsort(want.T[::-1])
        err = float(np.abs(got[order_got] - want[order_want]).max()) if len(want) else 0.0
        print(f"ALEMBIC frame {entry['frame']}: max position error {err:.2e}")
        assert err < 1e-4, f"frame {entry['frame']}: imported positions off by {err}"
    print("ALEMBIC_PASS")


main()
