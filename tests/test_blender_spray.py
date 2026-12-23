"""Spray: bake, playback, resume and Alembic (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_spray.py
"""

import importlib.util
import json
import os
import sys
import tempfile

import bpy
import numpy as np

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
ROOT = tempfile.mkdtemp(prefix="liquidizer-spray-")


def load_addon():
    spec = importlib.util.spec_from_file_location(
        "liquidizer_addon", os.path.join(ADDON_DIR, "__init__.py"),
        submodule_search_locations=[ADDON_DIR])
    module = importlib.util.module_from_spec(spec)
    sys.modules["liquidizer_addon"] = module
    spec.loader.exec_module(module)
    module.register()
    return module


def cloud(obj):
    """(positions, radii, velocities) of the spheres that render, by radius."""
    geometry = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
    attributes = geometry.pointcloud.attributes
    n = len(geometry.pointcloud.points)
    out = []
    for name, field, width in (("position", "vector", 3), ("radius", "value", 1), ("velocity", "vector", 3)):
        values = np.empty(n * width, np.float32)
        attributes[name].data.foreach_get(field, values)
        out.append(values.reshape(n, width))
    order = np.lexsort(out[0].T)
    return [values[order] for values in out]


addon = load_addon()
cache_io, spray, playback = addon.cache_io, addon.spray, addon.playback
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
scene = bpy.context.scene
props = scene.liquidizer
assert bpy.ops.liquidizer.quick_setup_dam_break() == {"FINISHED"}
addon.menus._make_box("step", (0.4, -0.4, 0.0), (0.7, 0.4, 0.3), "COLLIDER")
props.resolution_cells = 48
props.spray = True
scene.frame_start, scene.frame_end = 1, 24


def bake_dir(name):
    props.cache_dir = os.path.join(ROOT, name)
    return os.path.join(ROOT, name, "cache")


def records(folder, frame):
    r = cache_io.read_spray(os.path.join(folder, cache_io.spray_filename(frame)))
    return r[np.argsort(r["id"])]


whole = bake_dir("whole")
assert bpy.ops.liquidizer.bake_cache() == {"FINISHED"}, props.last_status
counts = [len(records(whole, f)) for f in range(1, 25)]
print("SPRAY particles per frame:", counts)
assert counts[0] == 0, "spray in still water"
assert max(counts) > 20, "no spray in a splash"

# Playback: the spheres are the cached particles' droplets.
frame = 1 + int(np.argmax(counts))
scene.frame_set(frame)
obj = playback.output_object(scene, playback.SPRAY_OBJECT_NAME)
spacing = json.load(open(os.path.join(whole, "meta.json")))["spacing"]
centres, radii, _velocities = spray.droplets(
    cache_io.read_spray(os.path.join(whole, cache_io.spray_filename(frame))), spacing)
shown = cloud(obj)
want = playback.solver_to_blender_array(centres, 1.0)
order = np.lexsort(want.T)
np.testing.assert_allclose(np.sort(shown[1][:, 0]), np.sort(radii), atol=1e-6)
np.testing.assert_allclose(shown[0].mean(0), want.mean(0), atol=1e-5)
assert np.linalg.norm(shown[2], axis=1).max() > 0.5, "spray has no velocity for motion blur"
scene.frame_set(1)
assert len(obj.data.vertices) == 0, "spray left over from another frame"

# Stopped and resumed: the same spray, also in the first frame after the stop,
# and with some of it bumped and held as spray at that moment.
held = [int((records(whole, f)["unfallen"] > 0).sum()) for f in range(1, 24)]
print("SPRAY held per frame:", held)
assert max(held) > 0, "no held spray to resume"
stop = 1 + int(np.argmax(held))
resumed = bake_dir("resumed")
job = addon.operators._start_bake_job(bpy.context)
for _ in range(stop):
    assert job.step_once()
job.finish(cancelled=True)
assert bpy.ops.liquidizer.bake_cache(resume=True) == {"FINISHED"}, props.last_status
for f in (stop + 1, min(24, stop + 4)):
    np.testing.assert_array_equal(records(resumed, f), records(whole, f))

# Alembic: the spheres survive without the add-on's playback.
scene.frame_set(frame)
before = cloud(playback.output_object(scene, playback.SPRAY_OBJECT_NAME))
assert bpy.ops.liquidizer.render_from_alembic() == {"FINISHED"}, props.last_status
scene.frame_set(frame)
alembic = playback.output_object(scene, playback.SPRAY_ALEMBIC_OBJECT_NAME)
after = cloud(alembic)
assert len(after[1]) == len(before[1])
np.testing.assert_allclose(np.sort(after[1][:, 0]), np.sort(before[1][:, 0]), atol=1e-6)
np.testing.assert_allclose(after[0].mean(0), before[0].mean(0), atol=1e-5)
np.testing.assert_allclose(after[2].mean(0), before[2].mean(0), atol=1e-4)
assert obj.hide_render and not alembic.hide_render
assert [m.type for m in obj.modifiers] == ["NODES"] and obj.modifiers[0].show_render

# Without spray the next bake has none, and the old droplets go.
props.spray = False
scene.frame_end = 3
plain = bake_dir("plain")
assert bpy.ops.liquidizer.bake_cache() == {"FINISHED"}, props.last_status
assert not [name for name in os.listdir(plain) if "spray" in name]
assert playback.output_object(scene, playback.SPRAY_ALEMBIC_OBJECT_NAME) is None
scene.frame_set(2)
assert len(obj.data.vertices) == 0
print("SPRAY_PASS")
