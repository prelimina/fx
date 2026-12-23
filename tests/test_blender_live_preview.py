"""Blender headless live-preview test (GPU, Vulkan).

Run from the repo root:
  LIQUIDIZER_ENGINE=/path/to/libliquidizer_engine.so \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_live_preview.py

Starts a preview, scrubs forward (advance_to) past a snapshot frame,
then backwards and requires the rewound mesh to match the forward-pass
vertex count exactly (restore + advance, not reset + replay).
"""

import importlib.util
import os
import shutil
import sys
import tempfile

import bpy

ADDON_DIR = os.path.join(os.path.dirname(__file__), "..", "liquidizer")
CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-phase5-")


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
    load_addon()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 32
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 12
    scene.render.fps = 24

    fluid = make_cube("water", (0.0, 0.0, 1.0), size=2.0)
    fluid.liquidizer.role = "FLUID"
    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True

    scene.frame_set(1)
    rc = bpy.ops.liquidizer.start_preview()
    assert rc == {"FINISHED"}, f"start_preview failed: {scene.liquidizer.last_status}"
    assert scene.liquidizer.preview_active
    obj = scene.objects.get("LiquidizerCache")
    assert obj is not None and len(obj.data.vertices) > 0, "no mesh at frame 1"
    print(f"PHASE5 frame 1 verts={len(obj.data.vertices)}")

    addon = __import__("liquidizer_addon")
    live = addon.live
    import numpy as np

    def coords():
        """Vertex positions sorted by (x, y, z): the surface mesher emits
        vertices in a run-dependent order (GPU atomic append), so the same
        state can produce a permuted vertex list. The sorted set is bitwise
        reproducible."""
        co = np.empty(3 * len(obj.data.vertices), np.float32)
        obj.data.vertices.foreach_get("co", co)
        rows = co.reshape(-1, 3)
        return rows[np.lexsort(rows.T[::-1])]

    def goto(frame):
        scene.frame_set(frame)
        # _on_frame_change stops the preview on any error and keeps the old
        # mesh, so a dead preview would otherwise still "have vertices".
        assert scene.liquidizer.preview_active, f"preview died at frame {frame}: {scene.liquidizer.last_status}"
        assert len(obj.data.vertices) > 0, f"no mesh at frame {frame}"
        return coords()

    calls = {"reset": 0, "restore": 0}
    session = live._worker.session  # lives on the preview worker thread
    real_reset, real_restore = session.reset, session.restore_state
    session.reset = lambda: (calls.__setitem__("reset", calls["reset"] + 1), real_reset())[1]
    session.restore_state = lambda st: (calls.__setitem__("restore", calls["restore"] + 1), real_restore(st))[1]

    def t(frame):
        return addon.mapping.frame_time(frame, scene.frame_start, scene.render.fps, scene.render.fps_base)

    # Forward 1 -> 3 -> 12: the jump to 12 passes frame 10 and must snapshot it.
    forward = {3: goto(3), 12: goto(12)}
    assert live._snapshots_supported, "snapshots unsupported for this setup"
    assert sorted(live._snapshots) == [t(1), t(10)], sorted(live._snapshots)
    assert calls == {"reset": 0, "restore": 0}, calls
    print(f"PHASE5 forward 1->3->12 snapshots at {sorted(live._snapshots)}")

    # Backwards to 3: restore snapshot 1 (not reset), bit-identical mesh.
    rewound3 = goto(3)
    assert calls == {"reset": 0, "restore": 1}, calls
    assert np.array_equal(rewound3, forward[3]), "rewound frame 3 differs from the forward pass"

    # Forward jump 3 -> 12 restores snapshot 10 instead of advancing from 3.
    again12 = goto(12)
    assert calls == {"reset": 0, "restore": 2}, calls
    assert np.array_equal(again12, forward[12]), "frame 12 via snapshot 10 differs"
    print("PHASE5 rewind and forward-jump restores match the forward pass bitwise")

    # Memory cap: with room for ~1.5 snapshots the earliest is kept and the
    # newest additions are thinned.
    one = max(live._snapshot_bytes.values())
    assert one > 0, live._snapshot_bytes
    live.SNAPSHOT_BUDGET_BYTES = int(1.5 * one)
    states = list(live._snapshots.values())
    live._session_call(live._evict_snapshots)  # snapshots belong to the worker
    assert sorted(live._snapshots) == [t(1)], sorted(live._snapshots)

    def alive(state):
        try:
            return live._session_call(lambda _session: state.info()) is not None
        except live.bridge.BridgeError:
            return False

    assert [alive(s) for s in states].count(True) == 1, "evicted snapshots were not freed"
    print(f"PHASE5 snapshot cap kept {sorted(live._snapshots)} ({one} bytes each)")

    rc = bpy.ops.liquidizer.stop_preview()
    assert rc == {"FINISHED"} and not scene.liquidizer.preview_active
    print("PHASE5_PASS")


main()
