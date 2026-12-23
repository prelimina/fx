"""Blender headless crash-safe / resumable bake test (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_resume.py

meta.json is rewritten after every baked frame (incomplete until the bake
ends), so a crash keeps every finished frame playable. A stopped bake
leaves a restart checkpoint; Resume Bake continues from it, and the result
equals an uninterrupted bake bit for bit. A changed scene refuses to
resume.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile

import bpy
import numpy as np

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
ROOT = tempfile.mkdtemp(prefix="liquidizer-resume-")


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


def meta(cache):
    return json.load(open(os.path.join(cache, "cache", "meta.json")))


def frame_rows(addon, cache, frame):
    m = addon.cache_io.read_frame(os.path.join(cache, "cache", addon.cache_io.frame_filename(frame)))
    p = m.positions
    return p[np.lexsort(p.T[::-1])]


def expect_error(fn, text):
    try:
        fn()
    except RuntimeError as exc:
        assert text in str(exc), exc
        return
    raise AssertionError(f"expected an error containing {text!r}")


def main():
    shutil.rmtree(ROOT, ignore_errors=True)
    addon = load_addon()
    ops = addon.operators
    ops.CHECKPOINT_INTERVAL_S = 0.0  # checkpoint after every frame here
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene = bpy.context.scene
    assert bpy.ops.liquidizer.quick_setup_dam_break() == {"FINISHED"}
    scene.liquidizer.resolution_cells = 32
    scene.frame_start, scene.frame_end = 1, 12
    scene.render.fps = 24

    # Reference: one uninterrupted bake.
    reference = os.path.join(ROOT, "reference")
    scene.liquidizer.cache_dir = reference
    assert bpy.ops.liquidizer.bake_cache() == {"FINISHED"}, scene.liquidizer.last_status
    assert meta(reference)["complete"] and "checkpoint" not in meta(reference)
    assert not os.path.exists(os.path.join(reference, "cache", "checkpoint.bin"))

    # Crash safety: mid-bake the index on disk already lists every finished
    # frame, marked incomplete.
    resumed = os.path.join(ROOT, "resumed")
    scene.liquidizer.cache_dir = resumed
    job = ops._start_bake_job(bpy.context)
    for _ in range(5):
        assert job.step_once()
    on_disk = meta(resumed)
    assert not on_disk["complete"] and [f["frame"] for f in on_disk["frames"]] == [1, 2, 3, 4, 5], on_disk
    assert on_disk["checkpoint"]["frame"] == 5, on_disk["checkpoint"]  # after frame 5, before its index
    job.finish(cancelled=True)  # Stop Bake
    stopped = meta(resumed)
    assert stopped["checkpoint"]["frame"] == 5 and not stopped["complete"], stopped
    assert ops.resumable_frame(scene) == 5
    assert scene.liquidizer.cache_frames == 5
    scene.frame_set(3)
    assert len(scene.objects["LiquidizerCache"].data.vertices) > 0, "stopped bake does not play back"
    print("RESUME stopped after 5 frames with a checkpoint")

    # Resume finishes the bake; the result equals the uninterrupted one.
    assert bpy.ops.liquidizer.bake_cache(resume=True) == {"FINISHED"}, scene.liquidizer.last_status
    done = meta(resumed)
    assert done["complete"] and "checkpoint" not in done
    assert [f["frame"] for f in done["frames"]] == list(range(1, 13))
    assert not os.path.exists(os.path.join(resumed, "cache", "checkpoint.bin"))
    assert ops.resumable_frame(scene) is None
    for frame in (5, 6, 12):
        assert np.array_equal(frame_rows(addon, reference, frame), frame_rows(addon, resumed, frame)), \
            f"resumed frame {frame} differs from the uninterrupted bake"
    print("RESUME frames 6..12 after resuming equal the uninterrupted bake bitwise")

    # Nothing to resume on a complete cache; a changed scene refuses.
    expect_error(lambda: bpy.ops.liquidizer.bake_cache(resume=True), "Nothing to resume")
    job = ops._start_bake_job(bpy.context)
    for _ in range(3):
        job.step_once()
    job.finish(cancelled=True)
    assert ops.resumable_frame(scene) == 3
    scene.objects["water"].location.x += 0.05
    bpy.context.view_layer.update()
    expect_error(lambda: bpy.ops.liquidizer.bake_cache(resume=True), "scene changed")
    assert ops.resumable_frame(scene) == 3, "a refused resume must keep the interrupted bake"
    print("RESUME_PASS")


main()
