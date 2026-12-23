"""Headless Blender check of collider motion and unit-scale mapping (no GPU).

Run from the repo root:
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_motion_mapping.py

An off-origin paddle starts rotated, holds still, then turns and moves.
The scene uses 1 Blender unit = 1 cm. The test applies the generated
setup's keys the way the solver's motion program does:

    x(t) = rotation_center + p(t) + R(q(t)) (x0 - rotation_center)

to the exported OBJ and compares every frame against Blender's own
world-space vertices. If an engine is found, it also validates the
setup (parse only, no GPU).
"""

import importlib.util
import json
import math
import os
import sys
import tempfile

import bpy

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


def quat_rotate(q, v):
    x, y, z, w = q
    # v' = v + 2w (u x v) + 2 u x (u x v), u = (x, y, z)
    cx, cy, cz = y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]
    ccx, ccy, ccz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return (v[0] + 2 * (w * cx + ccx), v[1] + 2 * (w * cy + ccy), v[2] + 2 * (w * cz + ccz))


def read_obj_vertices(path):
    with open(path, encoding="utf-8") as fh:
        return [tuple(float(c) for c in line.split()[1:4]) for line in fh if line.startswith("v ")]


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    load_addon()
    from liquidizer_addon import bridge
    from liquidizer_addon.mapping import blender_to_solver

    scene = bpy.context.scene
    scene.frame_start, scene.frame_end, scene.render.fps = 1, 8, 24
    scale = 0.01  # 1 Blender unit = 1 cm
    scene.unit_settings.scale_length = scale

    fluid = make_cube("water", (0.0, 0.0, 30.0), size=40.0)
    fluid.liquidizer.role = "FLUID"

    # Off the world origin, starts rotated 30 deg about Z, holds for frames
    # 1-3, turns to 40 deg and slides +X by 15 by frame 6, then holds.
    paddle = make_cube("paddle", (200.0, 0.0, 50.0), size=20.0)
    paddle.liquidizer.role = "COLLIDER"
    paddle.rotation_euler = (0.0, 0.0, math.radians(30.0))
    for frame in (1, 3):
        paddle.keyframe_insert(data_path="location", frame=frame)
        paddle.keyframe_insert(data_path="rotation_euler", frame=frame)
    paddle.location = (215.0, 0.0, 50.0)
    paddle.rotation_euler = (0.0, 0.0, math.radians(40.0))
    for frame in (6, 8):
        paddle.keyframe_insert(data_path="location", frame=frame)
        paddle.keyframe_insert(data_path="rotation_euler", frame=frame)

    cache_dir = tempfile.mkdtemp(prefix="liquidizer-motion-")
    scene.liquidizer.cache_dir = cache_dir
    rc = bpy.ops.liquidizer.generate_setup()
    assert rc == {"FINISHED"}, scene.liquidizer.last_status
    setup = json.load(open(os.path.join(cache_dir, "setup.json")))
    body = next(b for b in setup["scene"]["bodies"] if b["name"] == "paddle")
    motion = body["motion"]
    t_keys = motion["keyframes"]["translation"]["keys"]
    r_keys = motion["keyframes"]["rotation"]["keys"]
    n_frames = scene.frame_end - scene.frame_start + 1

    # One key per frame (holds survive), starting at the exported pose.
    assert len(t_keys) == n_frames and len(r_keys) == n_frames, (len(t_keys), len(r_keys))
    assert t_keys[0][1:] == [0.0, 0.0, 0.0], t_keys[0]
    assert r_keys[0][1:] == [0.0, 0.0, 0.0, 1.0], r_keys[0]
    assert max(abs(v) for v in r_keys[2][1:4]) < 1e-9, "frame 3 is still held"
    last_angle = math.degrees(2 * math.atan2(r_keys[-1][2], r_keys[-1][4]))
    assert abs(last_angle - 10.0) < 1e-4, f"relative turn should be 10 deg, got {last_angle}"

    # Pivot = paddle origin at frame 1, solver axes, metres.
    center = motion["reference"]["rotation_center"]
    want_center = [v * scale for v in blender_to_solver((200.0, 0.0, 50.0))]
    assert all(abs(a - b) < 1e-6 for a, b in zip(center, want_center)), (center, want_center)

    # Meshes are in metres, inside the (metre) domain.
    lo, hi = setup["domain"]["lower"], setup["domain"]["upper"]
    for name in ("water", "paddle"):
        for v in read_obj_vertices(os.path.join(cache_dir, "meshes", f"{name}.obj")):
            assert all(lo[i] - 1e-6 <= v[i] <= hi[i] + 1e-6 for i in range(3)), (name, v, lo, hi)

    # Replay the keys on the exported paddle and compare with Blender.
    x0 = read_obj_vertices(os.path.join(cache_dir, "meshes", "paddle.obj"))
    mesh = paddle.data
    worst = 0.0
    for idx, frame in enumerate(range(scene.frame_start, scene.frame_end + 1)):
        scene.frame_set(frame)
        expected = [tuple(c * scale for c in blender_to_solver(tuple(paddle.matrix_world @ v.co)))
                    for v in mesh.vertices]
        p, q = t_keys[idx][1:], r_keys[idx][1:]
        for a, e in zip(x0, expected):
            r = quat_rotate(q, tuple(a[i] - center[i] for i in range(3)))
            got = tuple(center[i] + p[i] + r[i] for i in range(3))
            worst = max(worst, max(abs(got[i] - e[i]) for i in range(3)))
    assert worst < 1e-5, f"replayed paddle off by {worst} m"
    print(f"MOTION replay max error {worst:.2e} m over {n_frames} frames")

    # Playback converts solver metres back to Blender units.
    from liquidizer_addon import playback
    playback.update_cache_object(scene, [(0.5, 0.25, -1.0)], [])
    got = tuple(scene.objects[playback.CACHE_OBJECT_NAME].data.vertices[0].co)
    want = (50.0, 100.0, 25.0)  # solver (x, y, z) m -> Blender (x, -z, y) cm
    assert all(abs(a - b) < 1e-3 for a, b in zip(got, want)), (got, want)

    try:
        lib = bridge.find_library("")
    except FileNotFoundError:
        print("engine not found: skipping validate_setup")
    else:
        result = bridge.Bridge(lib).validate_setup(json.dumps(setup), cache_dir)
        assert result.ok, f"{result.error_code}: {result.error_message}"
        print("validate_setup: OK")
    print("MOTION_MAPPING_PASS")


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(1)
