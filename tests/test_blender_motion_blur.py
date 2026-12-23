"""Blender headless motion-blur / render-path test (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_motion_blur.py

The bake stores the grid velocity at every surface vertex; playback puts
it on LiquidizerCache as the `velocity` attribute (Blender units per
second), which Cycles uses for motion blur. Render from Alembic plays the
same frames, velocities included, through Blender's own Mesh Sequence
Cache, so a render needs neither the add-on nor its handler.
"""

import importlib.util
import os
import shutil
import sys
import tempfile

import bpy
import numpy as np

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-mblur-")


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


def attr_vectors(mesh, name="velocity"):
    attr = mesh.attributes.get(name)
    if attr is None:
        return None
    out = np.empty(3 * len(mesh.vertices), np.float32)
    attr.data.foreach_get("vector", out)
    return out.reshape(-1, 3)


def coords(mesh):
    out = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def render_alpha(scene, blur):
    scene.render.use_motion_blur = blur
    scene.render.filepath = os.path.join(CACHE_DIR, f"render_{int(blur)}.png")
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(scene.render.filepath, check_existing=False)
    return np.array(img.pixels[:]).reshape(scene.render.resolution_y, scene.render.resolution_x, 4)[..., 3]


def main():
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    addon = load_addon()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene = bpy.context.scene
    assert bpy.ops.liquidizer.quick_setup_dam_break() == {"FINISHED"}
    scene.liquidizer.resolution_cells = 32
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 12
    scene.render.fps = 24
    assert bpy.ops.liquidizer.bake_cache() == {"FINISHED"}, scene.liquidizer.last_status

    # Every cached frame carries one velocity per vertex.
    cache_io = addon.cache_io
    cache_dir = os.path.join(CACHE_DIR, "cache")
    frames = {f: cache_io.read_frame(os.path.join(cache_dir, cache_io.frame_filename(f))) for f in (7, 8, 9)}
    for f, m in frames.items():
        assert m.velocities.shape == m.positions.shape, (f, m.velocities.shape, m.positions.shape)
    # The surface is closed (faces against the tank kept): every edge is
    # shared by two triangles, as refracting water needs.
    tris = frames[8].indices.reshape(-1, 3)
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, uses = np.unique(edges, axis=0, return_counts=True)
    assert int((uses == 1).sum()) == 0, f"{int((uses == 1).sum())} open edges in the surface"

    # Playback: the attribute is in Blender axes and units per second, and
    # it agrees with the surface's actual motion: the collapsing column's
    # front (solver +x) advances at roughly the speed its vertices report.
    scene.frame_set(8)
    cache = scene.objects["LiquidizerCache"]
    vel = attr_vectors(cache.data)
    assert vel is not None and len(vel) == len(cache.data.vertices), "no velocity attribute"
    co = coords(cache.data)
    speed = np.linalg.norm(vel, axis=1)
    assert 0.3 < speed.max() < 15.0, speed.max()
    front = lambda m: float(np.percentile(m.positions[:, 0], 99.5))
    front_speed = (front(frames[9]) - front(frames[7])) / (2 / 24)
    near_front = co[:, 0] > np.percentile(co[:, 0], 98)
    reported = float(np.median(vel[near_front, 0]))
    print(f"MBLUR front moves {front_speed:.2f} m/s; front vertices report vx {reported:.2f} m/s")
    assert front_speed > 0.5 and 0.5 * front_speed < reported < 2.0 * front_speed, (front_speed, reported)
    # Blender Z is up: the falling column's top moves down.
    top = co[:, 2] > np.percentile(co[:, 2], 95)
    assert float(np.median(vel[top, 2])) < 0.0, np.median(vel[top, 2])

    # Render from Alembic: same frames and velocities through Blender's own
    # cache modifier; the handler-driven object is hidden and playback off.
    assert bpy.ops.liquidizer.render_from_alembic() == {"FINISHED"}, scene.liquidizer.last_status
    alembic = scene.objects.get("LiquidizerAlembic")
    assert alembic is not None
    assert [m.type for m in alembic.modifiers] == ["MESH_SEQUENCE_CACHE"], alembic.modifiers[:]
    assert not scene.liquidizer.playback
    assert cache.hide_render and not alembic.hide_render
    assert [m.name for m in alembic.data.materials] == ["LiquidizerWater"]
    scene.frame_set(8)
    evaluated = alembic.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert len(evaluated.vertices) == len(frames[8].positions), (len(evaluated.vertices), len(frames[8].positions))
    # The Alembic frame is the cached frame, vertex for vertex (the export's
    # "animated" marker modifier must not change the geometry).
    abc_co = coords(evaluated)
    cache_co = addon.playback.solver_to_blender_array(frames[8].positions, scene.unit_settings.scale_length)
    sort = lambda p: p[np.lexsort(p.T[::-1])]
    assert np.allclose(sort(abc_co), sort(cache_co), atol=1e-6), "Alembic geometry differs from the cache"
    abc_vel = attr_vectors(evaluated)
    assert abc_vel is not None, "Alembic lost the velocities"
    assert abs(float(np.linalg.norm(abc_vel, axis=1).max()) - float(speed.max())) < 0.05 * speed.max()

    # A Cycles render of the Alembic object with motion blur differs from
    # one without it (blur needs the velocities: topology changes per frame).
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 5.0
    # Oblique view from above: the cache is the free surface only (faces on
    # the tank walls are cut), which a front view sees edge-on.
    cam.location = (0.0, -7.0, 8.0)
    cam.rotation_euler = (0.785398, 0.0, 0.0)
    scene.camera = cam
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.render.resolution_x, scene.render.resolution_y = 96, 48
    scene.render.film_transparent = True
    scene.render.motion_blur_shutter = 1.0
    # Opaque stand-in material: the clear water is nearly invisible in alpha.
    opaque = bpy.data.materials.new("opaque")
    alembic.data.materials[0] = opaque
    sharp, blurred = render_alpha(scene, False), render_alpha(scene, True)
    # Blur smears the moving edges: many more partially covered pixels.
    soft = lambda a: int(((a > 0.1) & (a < 0.9)).sum())
    print(f"MBLUR soft-edge pixels: sharp {soft(sharp)}, motion blur {soft(blurred)}")
    assert soft(blurred) > 1.3 * soft(sharp) + 10, (soft(sharp), soft(blurred))

    # Back to handler playback: the Alembic object hides again.
    scene.liquidizer.playback = True
    assert alembic.hide_render and not cache.hide_render
    print("MBLUR_PASS")


main()
