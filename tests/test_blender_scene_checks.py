"""Headless Blender checks of scene collection (no GPU).

Run from the repo root:
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_scene_checks.py

- concave n-gons are triangulated inside the polygon (a fan is not);
- a fluid's "Axis" initial velocity follows the object's rotation and
  ignores its scale;
- rotating fluids and scaling colliders are rejected, not silently ignored;
- cache playback rebuilds the mesh with the right vertices and triangles.
"""

import importlib.util
import math
import os
import sys
import tempfile

import bpy
from mathutils import Matrix

ADDON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "liquidizer")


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


def expect_mapping_error(fn, needle):
    from liquidizer_addon.mapping import MappingError
    try:
        fn()
    except MappingError as exc:
        assert needle in str(exc), exc
        return
    raise AssertionError(f"expected MappingError containing {needle!r}")


def check_concave_ngon():
    from liquidizer_addon import scene_io
    # L-shaped hexagon (area 3) starting at a vertex whose fan leaves the polygon.
    xy = [(2, 1), (1, 1), (1, 2), (0, 2), (0, 0), (2, 0)]
    mesh = bpy.data.meshes.new("L")
    mesh.from_pydata([(x, y, 0.0) for x, y in xy], [], [list(range(6))])
    mesh.update()
    positions, indices = scene_io._mesh_arrays(mesh, Matrix.Identity(4), 1.0)
    # Solver axes: Blender (x, y, 0) -> (x, 0, -y); project back to (x, y).
    pts = [(p[0], -p[2]) for p in positions]
    areas = []
    for t in range(0, len(indices), 3):
        (ax, ay), (bx, by), (cx, cy) = (pts[i] for i in indices[t:t + 3])
        areas.append(0.5 * ((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)))
    assert len(areas) == 4, areas
    assert all(a > 0 for a in areas), f"triangle outside the polygon: {areas}"
    assert abs(sum(areas) - 3.0) < 1e-9, areas
    reflected, mirrored_indices = scene_io._mesh_arrays(
        mesh, Matrix.Diagonal((-1, 1, 1, 1)), 1.0)
    pts = [(p[0], -p[2]) for p in reflected]
    for t in range(0, len(mirrored_indices), 3):
        (ax, ay), (bx, by), (cx, cy) = (pts[i] for i in mirrored_indices[t:t + 3])
        assert (bx - ax) * (cy - ay) - (cx - ax) * (by - ay) > 0
    bpy.data.meshes.remove(mesh)


def check_undo_sync_and_timer_cleanup(scene):
    """After an undo the cache fields follow meta.json on disk; add-on
    unregister removes a modal bake's timer (Blender does not call cancel)."""
    import json
    addon = sys.modules["liquidizer_addon"]
    operators = addon.operators
    cache_root = tempfile.mkdtemp(prefix="liquidizer-undo-")
    scene.liquidizer.cache_dir = cache_root
    os.makedirs(os.path.join(cache_root, "cache"))
    meta_path = os.path.join(cache_root, "cache", "meta.json")
    with open(meta_path, "w") as fh:
        json.dump({"version": 1, "frames": [{"frame": 1}, {"frame": 2}]}, fh)
    scene.liquidizer.cache_path, scene.liquidizer.cache_frames = "", 7  # stale undo values
    operators._sync_cache_props(scene)
    assert (scene.liquidizer.cache_path, scene.liquidizer.cache_frames) == (meta_path, 2)
    os.remove(meta_path)
    operators._sync_cache_props(scene)
    assert (scene.liquidizer.cache_path, scene.liquidizer.cache_frames) == ("", 0)

    wm = bpy.context.window_manager
    operators._modal_ui = (wm, wm.event_timer_add(60.0))
    addon.unregister()
    assert operators._modal_ui is None, "unregister left the bake timer behind"
    operators._end_modal_ui()  # idempotent
    addon.register()


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    load_addon()
    from liquidizer_addon import playback, scene_io

    check_concave_ngon()

    scene = bpy.context.scene
    scene.frame_start, scene.frame_end, scene.render.fps = 1, 3, 24
    cache_dir = tempfile.mkdtemp(prefix="liquidizer-checks-")

    # Axis velocity: local +X of a fluid turned 90 deg about Z and scaled 3x
    # is world +Y, i.e. solver -Z, at exactly the set speed.
    fluid = make_cube("water", (0.0, 0.0, 1.0), size=1.0)
    fluid.rotation_euler = (0.0, 0.0, math.radians(90.0))
    fluid.scale = (3.0, 3.0, 3.0)
    fluid.liquidizer.role = "FLUID"
    fluid.liquidizer.fluid_velocity_mode = "AXIS"
    fluid.liquidizer.fluid_axis = "X"
    fluid.liquidizer.fluid_speed = 2.0
    bpy.context.view_layer.update()
    vel = scene_io.fluid_velocity(fluid, fluid.liquidizer)
    assert all(abs(a - b) < 1e-6 for a, b in zip(vel, (0.0, 0.0, -2.0))), vel

    fluids, *_ = scene_io.collect_specs(cache_dir)
    assert fluids[0].velocity is not None

    # A fluid that only rotates is animated and must be rejected.
    fluid.keyframe_insert(data_path="rotation_euler", frame=1)
    fluid.rotation_euler = (0.0, 0.0, math.radians(100.0))
    fluid.keyframe_insert(data_path="rotation_euler", frame=3)
    expect_mapping_error(lambda: scene_io.collect_specs(cache_dir), "rotates")
    fluid.animation_data_clear()
    fluid.rotation_euler = (0.0, 0.0, math.radians(90.0))

    # Animated scale is not rigid motion: the collider is sent as vertices.
    box = make_cube("box", (2.0, 0.0, 1.0), size=0.5)
    box.liquidizer.role = "COLLIDER"
    box.keyframe_insert(data_path="scale", frame=1)
    box.scale = (2.0, 2.0, 2.0)
    box.keyframe_insert(data_path="scale", frame=3)
    _, colliders, *_ = scene_io.collect_specs(cache_dir)
    assert not colliders[0].mesh_path and len(colliders[0].deform_keys) >= 2
    spans = [max(p[0] for p in shape) - min(p[0] for p in shape) for _t, shape in colliders[0].deform_keys]
    assert abs(spans[0] - 0.5) < 1e-5 and abs(spans[-1] - 1.0) < 1e-5, spans
    box.liquidizer.role = "INLET"  # everything but colliders stays rigid
    expect_mapping_error(lambda: scene_io.collect_specs(cache_dir), "animated scale")
    box.liquidizer.role = "COLLIDER"
    box.animation_data_clear()
    box.scale = (1.0, 1.0, 1.0)
    scene_io.collect_specs(cache_dir)  # static again: accepted

    # Shape keys can deform an object whose rigid pose is unchanged.
    box.shape_key_add(name="Basis")
    shape = box.shape_key_add(name="Deform")
    shape.data[0].co.x += 0.25
    shape.value = 0.0
    shape.keyframe_insert(data_path="value", frame=1)
    shape.value = 1.0
    shape.keyframe_insert(data_path="value", frame=3)
    _, colliders, *_ = scene_io.collect_specs(cache_dir)
    first, last = colliders[0].deform_keys[0][1], colliders[0].deform_keys[-1][1]
    moved = [max(abs(a - b) for a, b in zip(p, q)) for p, q in zip(first, last)]
    assert sorted(round(m, 4) for m in moved) == [0.0] * 7 + [0.25], moved
    box.liquidizer.role = "INLET"
    expect_mapping_error(lambda: scene_io.collect_specs(cache_dir), "only colliders can change shape")
    box.liquidizer.role = "COLLIDER"
    box.shape_key_clear()

    # A modifier that changes the topology over time has no fixed vertices.
    array = box.modifiers.new("Array", "ARRAY")
    array.count = 1
    array.keyframe_insert(data_path="count", frame=1)
    array.count = 3
    array.keyframe_insert(data_path="count", frame=3)
    expect_mapping_error(lambda: scene_io.collect_specs(cache_dir), "changes its topology")
    box.modifiers.remove(array)
    box.animation_data_clear()

    # Keys that linear interpolation reproduces are dropped.
    import numpy as np
    ramp = [np.full((2, 3), v) for v in (0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0)]
    assert scene_io.reduce_keys(ramp, 1e-6) == [0, 2, 5, 6], scene_io.reduce_keys(ramp, 1e-6)

    # Object names can contain directory separators; exported paths stay local.
    box.name = "../wall/mesh"
    _, colliders, *_ = scene_io.collect_specs(cache_dir)
    assert os.path.dirname(colliders[0].mesh_path) == "meshes"
    assert os.path.isfile(os.path.join(cache_dir, colliders[0].mesh_path))

    # Playback: two triangles in solver metres -> Blender units.
    scene.unit_settings.scale_length = 0.5
    # User geometry with the conventional output name must be preserved.
    user_obj = make_cube(playback.CACHE_OBJECT_NAME, (0, 0, 0), 1.0)
    playback.update_cache_object(
        scene, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, -1.0)],
        [0, 1, 2, 0, 2, 3])
    mesh = playback.output_object(scene, playback.CACHE_OBJECT_NAME).data
    assert len(user_obj.data.vertices) == 8
    assert (len(mesh.vertices), len(mesh.polygons), len(mesh.loops)) == (4, 2, 6)
    assert [list(p.vertices) for p in mesh.polygons] == [[0, 1, 2], [0, 2, 3]]
    co = tuple(mesh.vertices[3].co)
    assert all(abs(a - b) < 1e-6 for a, b in zip(co, (0.0, 2.0, 2.0))), co  # (x, -z, y) / 0.5
    assert mesh.validate() is False, "mesh needed repairs"
    playback.update_cache_object(scene, [], [])
    assert len(mesh.vertices) == 0 and len(mesh.polygons) == 0
    playback.update_cache_object(scene, [(0, 0, 0)] * 3, [0, 1, 2])
    scene.liquidizer.cache_dir = cache_dir
    assert not playback.load_frame(scene, 42)
    assert not len(mesh.vertices)
    assert len(user_obj.data.vertices) == 8
    check_undo_sync_and_timer_cleanup(scene)
    print("SCENE_CHECKS_PASS")


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(1)
