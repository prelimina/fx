"""Colliders that change shape: shape keys and armatures (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_deforming_collider.py

A submerged sphere inflated by a shape key must lift the water in a closed
tank by its added volume over the tank's area. A paddle bent by a bone must
bake, resume after a stop, and preview backwards from snapshots.
"""

import importlib.util
import json
import math
import os
import sys
import tempfile
from unittest.mock import patch

import bpy
import numpy as np

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
ROOT = tempfile.mkdtemp(prefix="liquidizer-deform-")


def load_addon():
    spec = importlib.util.spec_from_file_location(
        "liquidizer_addon", os.path.join(ADDON_DIR, "__init__.py"),
        submodule_search_locations=[ADDON_DIR])
    module = importlib.util.module_from_spec(spec)
    sys.modules["liquidizer_addon"] = module
    spec.loader.exec_module(module)
    module.register()
    return module


def tank(addon, size, height, depth, name):
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene = bpy.context.scene
    scene.liquidizer.cache_dir = os.path.join(ROOT, name)
    scene.render.fps = 24
    h = size / 2
    domain = addon.menus._make_box("tank", (-h, -h, 0), (h, h, height), "DOMAIN")
    for side in ("x_min", "x_max", "y_min", "y_max", "z_min"):
        setattr(domain.liquidizer, f"domain_closed_{side}", True)
    addon.menus._make_box("water", (-h, -h, 0), (h, h, depth), "FLUID")
    return scene


def level(positions, size, columns=12):
    """Median over columns of the highest particle (solver y is up)."""
    ij = np.clip(((positions[:, [0, 2]] / size + 0.5) * columns).astype(int), 0, columns - 1)
    top = np.zeros(columns * columns)
    np.maximum.at(top, ij[:, 0] * columns + ij[:, 1], positions[:, 1])
    return float(np.median(top))


def inside(obj, positions, margin):
    """Particles deeper than ``margin`` inside the evaluated closed mesh."""
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    inv = ev.matrix_world.inverted()
    from mathutils import Vector
    lo = np.min([ev.matrix_world @ Vector(c) for c in ev.bound_box], axis=0)
    hi = np.max([ev.matrix_world @ Vector(c) for c in ev.bound_box], axis=0)
    world = np.stack([positions[:, 0], -positions[:, 2], positions[:, 1]], axis=1)
    count = 0
    for p in world[np.all((world > lo) & (world < hi), axis=1)]:
        ok, near, normal, _face = ev.closest_point_on_mesh(inv @ Vector(p))
        offset = inv @ Vector(p) - near
        count += ok and offset.dot(normal) < 0 and offset.length > margin
    return count


def inflating_sphere(addon):
    size, depth, r0, r1 = 1.2, 0.9, 0.2, 0.4
    scene = tank(addon, size, 1.6, depth, "sphere")
    scene.liquidizer.resolution_cells = 48
    scene.frame_start, scene.frame_end = 1, 49
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=r0, location=(0, 0, 0.45))
    ball = bpy.context.object
    ball.liquidizer.role = "COLLIDER"
    ball.shape_key_add(name="Basis")
    big = ball.shape_key_add(name="Big")
    for point in big.data:
        point.co *= r1 / r0
    big.value = 0.0
    big.keyframe_insert("value", frame=1)
    big.value = 1.0
    big.keyframe_insert("value", frame=25)

    assert bpy.ops.liquidizer.generate_setup() == {"FINISHED"}, scene.liquidizer.last_status
    setup = json.load(open(scene.liquidizer.setup_path))
    body = next(b for b in setup["scene"]["bodies"] if b["name"] == ball.name)
    keys = 1 + len(body["motion"]["deformation"]["morph_targets"])
    assert keys <= 26, f"{keys} keys: the hold after frame 25 was not dropped"

    bridge = addon.bridge
    with bridge.Session(bridge.find_library(""), scene.liquidizer.setup_path) as session:
        session.initialize()
        before = session.particle_positions().positions
        session.advance_to(48 / 24)
        after = session.particle_positions().positions
    scene.frame_set(49)
    rise = level(after, size) - level(before, size)
    expected = 4 / 3 * math.pi * (r1 ** 3 - r0 ** 3) / size ** 2
    leaked = inside(ball, after, 0.025)
    print(f"DEFORM sphere: {keys} keys, level rose {rise:.3f} m (expected {expected:.3f}), "
          f"particles {len(before)} -> {len(after)}, inside {leaked}")
    assert len(after) == len(before)
    assert abs(rise - expected) < 0.2 * expected, (rise, expected)
    assert leaked <= len(after) * 1e-4, leaked


def bent_paddle(addon):
    scene = tank(addon, 1.6, 1.2, 0.6, "paddle")
    scene.liquidizer.resolution_cells = 40
    scene.frame_start, scene.frame_end = 1, 12
    # A 0.16 x 0.7 x 0.9 m slab standing in the water, cut into slices.
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.5))
    paddle = bpy.context.object
    paddle.name = "paddle"
    paddle.scale = (0.16, 0.7, 0.9)
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=7)
    bpy.ops.object.mode_set(mode="OBJECT")
    paddle.liquidizer.role = "COLLIDER"
    rig = bpy.data.objects.new("rig", bpy.data.armatures.new("rig"))
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, z0, z1 in (("low", 0.0, 0.5), ("high", 0.5, 1.0)):
        bone = rig.data.edit_bones.new(name)
        bone.head, bone.tail = (0, 0, z0), (0, 0, z1)
    bpy.ops.object.mode_set(mode="OBJECT")
    for name in ("low", "high"):
        group = paddle.vertex_groups.new(name=name)
        for v in paddle.data.vertices:
            w = min(1.0, max(0.0, (v.co.z - 0.3) / 0.4))
            group.add([v.index], w if name == "high" else 1 - w, "REPLACE")
    paddle.modifiers.new("Armature", "ARMATURE").object = rig
    pose = rig.pose.bones["high"]
    pose.rotation_mode = "XYZ"
    for frame, angle in ((1, 0), (12, 45)):
        pose.rotation_euler = (math.radians(angle), 0, 0)
        pose.keyframe_insert("rotation_euler", frame=frame)

    # Stop, then resume from the checkpoint in a new session.
    job = addon.operators._start_bake_job(bpy.context)
    for _ in range(5):
        assert job.step_once()
    job.finish(cancelled=True)
    assert addon.operators.resumable_frame(scene) == 5, scene.liquidizer.last_status
    assert bpy.ops.liquidizer.bake_cache(resume=True) == {"FINISHED"}, scene.liquidizer.last_status
    assert scene.liquidizer.cache_frames == 12

    # A setup the solver cannot checkpoint still bakes when one is due; it
    # just cannot resume.
    def refuse(_session, _path):
        raise addon.bridge.BridgeError(4, "unsupported", "no checkpoints here")
    with patch.object(addon.operators, "CHECKPOINT_INTERVAL_S", 0.0), \
            patch.object(addon.bridge.Session, "write_checkpoint", refuse):
        job = addon.operators._start_bake_job(bpy.context)
        for _ in range(3):
            assert job.step_once()
        job.finish(cancelled=True)
    assert scene.liquidizer.cache_frames == 3
    assert addon.operators.resumable_frame(scene) is None

    # Live preview, scrubbing back to a snapshot.
    scene.frame_set(1)
    assert bpy.ops.liquidizer.start_preview() == {"FINISHED"}, scene.liquidizer.last_status
    for frame in (8, 3):
        scene.frame_set(frame)
        assert scene.liquidizer.preview_active, scene.liquidizer.last_status
        positions = addon.live._session_call(lambda s: s.particle_positions().positions)
        leaked = inside(paddle, positions, 0.02)
        print(f"DEFORM paddle frame {frame}: {len(positions)} particles, inside {leaked}")
        assert leaked <= len(positions) * 1e-3, leaked
    assert addon.live._snapshots, "no preview snapshots beside a deforming collider"
    assert bpy.ops.liquidizer.stop_preview() == {"FINISHED"}


addon = load_addon()
inflating_sphere(addon)
bent_paddle(addon)
print("DEFORM_PASS")
