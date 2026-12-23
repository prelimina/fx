"""Headless bake-cancellation test (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_bake_cancel.py

Drives the modal operator's job directly (background mode has no modal
loop): two frames, then cancel, and checks meta.json lists exactly
those two frames and that both files exist.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-cancel-")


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


def main():
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    addon = load_addon()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 32
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 5
    scene.render.fps = 24

    fluid = make_cube("water", (0.0, 0.0, 1.0), size=2.0)
    fluid.liquidizer.role = "FLUID"
    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True

    job = addon.operators._start_bake_job(bpy.context)
    assert job.step_once() and job.step_once()
    assert job.index == 2
    try:
        addon.operators._start_bake_job(bpy.context)
    except RuntimeError as exc:
        assert "already running" in str(exc)
    else:
        raise AssertionError("Concurrent bake accepted")
    # Exercise registration, Escape and timer-driven termination of the
    # GUI modal operator using the actual job and a headless WM stand-in.
    operator_type = addon.operators.LIQUIDIZER_OT_bake_cache
    wm = Mock()
    context = SimpleNamespace(scene=scene, window_manager=wm, window=None)
    operator = SimpleNamespace(report=Mock(), resume=False)
    operator._end_modal = lambda ctx: operator_type._end_modal(operator, ctx)
    with patch.object(addon.operators, "_start_bake_job", return_value=job):
        assert operator_type.invoke(operator, context, None) == {"RUNNING_MODAL"}
    wm.modal_handler_add.assert_called_once_with(operator)
    assert operator_type.modal(operator, context, SimpleNamespace(type="ESC", value="PRESS")) == {"RUNNING_MODAL"}
    assert operator_type.modal(operator, context, SimpleNamespace(type="TIMER")) == {"CANCELLED"}
    wm.event_timer_remove.assert_called_once()
    wm.progress_end.assert_called_once()

    meta = json.load(open(os.path.join(CACHE_DIR, "cache", "meta.json")))
    assert [f["frame"] for f in meta["frames"]] == [1, 2], meta["frames"]
    for entry in meta["frames"]:
        assert os.path.isfile(os.path.join(CACHE_DIR, "cache", entry["file"])), entry
    assert scene.liquidizer.cache_frames == 2
    assert not scene.liquidizer.baking
    # A failed initialize must end the engine host and
    # preserve the old completed-frame index.
    with patch.object(addon.bridge, "Session") as session_type:
        session_type.return_value.initialize.side_effect = RuntimeError("injected initialize failure")
        try:
            addon.operators._start_bake_job(bpy.context)
        except RuntimeError as exc:
            assert "injected initialize failure" in str(exc)
        else:
            raise AssertionError("Expected failed initialization")
        session_type.return_value.close.assert_called_once()
    assert os.path.exists(os.path.join(CACHE_DIR, "cache", "meta.json"))

    # Cancelling before the first frame must invalidate the previous index.
    job = addon.operators._start_bake_job(bpy.context)
    job.finish(cancelled=True)
    assert scene.liquidizer.cache_frames == 0
    assert not os.path.exists(os.path.join(CACHE_DIR, "cache", "meta.json"))
    assert not scene.liquidizer.baking
    print("BAKE_CANCEL_PASS")


main()
