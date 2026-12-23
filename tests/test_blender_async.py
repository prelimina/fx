"""Blender headless test of the worker-thread paths (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_async.py

The GUI bakes and previews on a worker thread so Blender stays responsive.
Headless Blender runs no modal operators, so this drives the same code
directly: an async bake must return at once, write frames while the main
thread is free, cancel cleanly mid-run, and report a failed async
initialize without dropping the previous cache. Live-preview requests
must return at once and coalesce to the newest frame.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-async-")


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


def wait_for(predicate, timeout=300.0):  # a new engine first compiles its shaders
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def main():
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    addon = load_addon()
    ops, live = addon.operators, addon.live
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 32
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 40
    scene.render.fps = 24
    make_cube("water", (0.0, 0.0, 1.0), size=2.0).liquidizer.role = "FLUID"
    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True

    # Async bake: init and frames run on the worker; the main thread is free.
    job = ops._start_bake_job(bpy.context, init_async=True)
    t0 = time.perf_counter()
    job.start_async()
    assert time.perf_counter() - t0 < 0.1, "start_async blocked"
    assert job.worker.on_worker_thread() is False
    wait_for(lambda: job.index >= 3 or job.done)
    assert job.error() is None, job.error()
    job.cancel_requested = True
    wait_for(lambda: job.done)
    baked = job.index
    assert 3 <= baked < len(job.frames), baked
    job.finish(cancelled=True)
    meta = json.load(open(os.path.join(CACHE_DIR, "cache", "meta.json")))
    assert [f["frame"] for f in meta["frames"]] == list(range(1, baked + 1)), meta["frames"]
    assert scene.liquidizer.cache_frames == baked and not scene.liquidizer.baking
    print(f"ASYNC bake cancelled after {baked} frames")

    # A failed async initialize is reported and keeps the previous cache.
    with patch.object(addon.bridge.Session, "initialize", side_effect=RuntimeError("injected init failure")):
        job = ops._start_bake_job(bpy.context, init_async=True)
        job.start_async()
        wait_for(lambda: job.done)
    assert "injected init failure" in str(job.error()), job.error()
    job.finish(cancelled=True)
    assert scene.liquidizer.cache_frames == baked, scene.liquidizer.cache_frames
    assert os.path.isfile(os.path.join(CACHE_DIR, "cache", "meta.json"))
    print("ASYNC failed init kept the previous cache")

    # Live preview: requests return at once and coalesce to the newest.
    scene.frame_set(1)
    assert bpy.ops.liquidizer.start_preview() == {"FINISHED"}, scene.liquidizer.last_status
    live.suspend()  # drive requests directly, not through frame_set
    advanced = []
    session = live._worker.session
    real_advance = session.advance_to
    session.advance_to = lambda t: (advanced.append(t), real_advance(t))[1]
    slowest = 0.0
    for frame in (8, 16, 24, 32, 40):
        scene.frame_current = frame
        t0 = time.perf_counter()
        live.request(scene, wait=False)
        slowest = max(slowest, time.perf_counter() - t0)
    assert slowest < 0.05, f"request blocked {slowest:.3f}s"
    live.wait_idle(scene)
    assert live._applied_id == live._next_id, (live._applied_id, live._next_id)
    t40 = addon.mapping.frame_time(40, 1, 24)
    assert abs(live._worker.call(lambda s: s.get_time()[0]) - t40) < 1e-9
    print(f"ASYNC preview: slowest request {slowest * 1000:.1f} ms, advanced to {len(advanced)} times")
    live.resume()
    assert bpy.ops.liquidizer.stop_preview() == {"FINISHED"}
    print("ASYNC_PASS")


main()
