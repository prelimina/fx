# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Live viewport preview: a persistent FLIP session stepped on frame
changes, updating the LiquidizerCache mesh object without baking.

The session lives on a ``SessionWorker`` thread, so stepping never blocks
Blender's UI. A frame change only records the newest target (rapid
scrubbing coalesces to the last frame asked for) and wakes the worker; a
main-thread timer applies each finished frame to the scene. In background
mode and while rendering, a frame change waits for its frame instead, so
scripts and renders always see the geometry of the frame they asked for.

Each request restores the newest in-memory snapshot at or before the
target time when that is closer than the current state (scrubbing
backwards, or jumping forward past a snapshot), then advances. Advancing
stops at every snapshot frame on the way, so a big jump still leaves
rewind points behind, and checks for a newer target between those
chunks. Snapshots are keyed by solver time (so fps or frame-range edits
cannot misplace them) and capped in total size; the densest are thinned
first. If the solver cannot checkpoint, a backward scrub resets and
replays. While a preview is active, bake/generate suspend the
frame-change stepping (they sample frames themselves). Requires ``bpy``.
"""

from __future__ import annotations

import atexit
import json
import threading
from dataclasses import dataclass

import bpy

from . import bridge, playback, properties, worker
from .mapping import frame_time

# Snapshot every Nth timeline frame so a backward scrub replays at most
# N-1 frames instead of the whole range. Snapshot at frame_start too.
SNAPSHOT_INTERVAL_FRAMES = 10
# Total host memory for snapshots. A ~1M-particle state is tens to hundreds
# of MB, so an uncapped long preview could hold many GB.
SNAPSHOT_BUDGET_BYTES = 2 << 30
_TIME_EPS = 1e-9
_POLL_S = 0.05

# Main thread.
_worker: worker.SessionWorker | None = None
_scene: bpy.types.Scene | None = None
_suspended = False
_rendering = False
_spacing_m = 0.0  # cell spacing of the preview setup, for the particle radius
_applied_id = 0
_init_future = None  # GUI start: initialize() running on the worker

# Shared between the main thread and the worker, under _lock.
_lock = threading.Lock()
_pending: "_Request | None" = None  # newest unprocessed request
_draining = False  # a drain task is queued or running on the worker
_result: "_Result | None" = None  # newest finished frame, not yet applied
_next_id = 0

# Worker thread only (tests may read them once the worker is idle).
_snapshots: dict[float, bridge.State] = {}  # solver time [s] -> snapshot
_snapshot_bytes: dict[float, int] = {}
_snapshots_supported = True


@dataclass(frozen=True)
class _Request:
    id: int
    target: float  # solver time [s]
    stops: tuple[float, ...]  # snapshot times on the way, ascending
    particles: bool


@dataclass(frozen=True)
class _Result:
    id: int
    mesh: bridge.SurfaceMesh | None = None
    particles: object = None  # (n, 3) positions or None
    error: BaseException | None = None


def is_active() -> bool:
    return _worker is not None


def suspend() -> None:
    global _suspended
    _suspended = True


def resume() -> None:
    global _suspended
    _suspended = False


def _session_call(fn):
    """Run ``fn(session)`` on the preview worker and wait (tests, toggles)."""
    if _worker is None:
        raise RuntimeError("No live preview session")
    return _worker.call(fn)


def stop(scene: bpy.types.Scene | None = None) -> None:
    global _worker, _scene, _snapshots_supported, _pending, _result, _draining, _init_future, _applied_id
    preview_worker, _worker = _worker, None
    _init_future, _applied_id = None, 0
    with _lock:
        _pending, _result = None, None
    if preview_worker is not None:
        # Waits for the chunk in progress; Session.close() then destroys
        # the snapshot State handles on the worker.
        preview_worker.close()
    _snapshots.clear()
    _snapshot_bytes.clear()
    _snapshots_supported = True
    with _lock:
        # After close: a drain finishing during shutdown may have published.
        _pending, _result, _draining = None, None, False
    preview_scene, _scene = _scene, None
    for target in (preview_scene, scene):
        if target is None:
            continue
        try:
            target.liquidizer.preview_active = False
            if target is preview_scene:
                playback.remove_particles_object(target)
        except ReferenceError:
            pass  # the scene was deleted while previewing
    playback.invalidate()


def refresh_particles(scene: bpy.types.Scene) -> None:
    """Sync the particle point cloud with the preview (used by the
    preview_particles toggle): request the current frame again, now with
    or without particles."""
    if _worker is None or scene != _scene:
        return
    if scene.liquidizer.preview_particles:
        request(scene)
    else:
        playback.remove_particles_object(scene)


def start(scene: bpy.types.Scene, setup_path: str, backend: str) -> None:
    """Start a preview session from a generated setup and sync it to the
    scene's current frame. In the UI this returns at once (initialize and
    the first frame run on the worker; errors land in the status line); in
    background mode it waits, and errors raise."""
    global _worker, _scene, _spacing_m, _init_future
    stop(scene)
    with open(setup_path, encoding="utf-8") as fh:
        _spacing_m = float(json.load(fh)["discretization"]["spacing"])
    lib = bridge.find_library(properties.lib_path())
    _worker = worker.SessionWorker(lambda: bridge.Session(lib, setup_path, backend=backend),
                                   name="liquidizer-preview")
    _scene = scene
    try:
        _init_future = _worker.submit(lambda session: session.initialize())
        if bpy.app.background:
            _init_future.result()
        scene.liquidizer.preview_active = True
        request(scene)
    except Exception:
        stop(scene)
        raise
    if not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=_POLL_S)


def _is_snapshot_frame(scene: bpy.types.Scene, frame: int) -> bool:
    return frame == scene.frame_start or frame % SNAPSHOT_INTERVAL_FRAMES == 0


def request(scene: bpy.types.Scene, wait: bool | None = None) -> None:
    """Ask the worker for the scene's current frame. Returns at once in
    the UI (the timer applies the frame); with ``wait`` (default: in
    background mode or while rendering) blocks and applies it now."""
    global _pending, _draining, _next_id
    if _worker is None:
        return
    fps, fps_base = scene.render.fps, scene.render.fps_base
    target_frame = max(scene.frame_start, min(scene.frame_end, scene.frame_current))
    stops = tuple(frame_time(f, scene.frame_start, fps, fps_base)
                  for f in range(scene.frame_start, target_frame + 1)
                  if _is_snapshot_frame(scene, f))
    with _lock:
        _next_id += 1
        _pending = _Request(_next_id, frame_time(target_frame, scene.frame_start, fps, fps_base),
                            stops, bool(scene.liquidizer.preview_particles))
        start_drain = not _draining
        _draining = True
    future = _worker.submit(_drain) if start_drain else None
    if wait is None:
        wait = bpy.app.background or _rendering
    if wait:
        _wait_idle(future)
        _apply(scene)


def _wait_idle(future=None) -> None:
    """Block until the worker has no pending request (main thread)."""
    if future is not None:
        future.result()
    # A drain that was already running picks the request up; a marker task
    # queued behind it returns once that drain has finished.
    if _worker is not None:
        _worker.call(lambda _session: None)


def wait_idle(scene: bpy.types.Scene | None = None) -> None:
    """Block until the preview caught up and apply its frame (tests)."""
    _wait_idle()
    _apply(scene or _scene)


# --- worker thread -----------------------------------------------------------

def _newer_request() -> bool:
    with _lock:
        return _pending is not None


def _drain(session: bridge.Session) -> None:
    """Worker: process requests until none is pending; publish the last."""
    global _pending, _draining, _result
    while True:
        with _lock:
            req, _pending = _pending, None
            if req is None:
                _draining = False
                return
        try:
            if not _sync(session, req):
                continue  # superseded mid-way; the newer request is pending
            mesh = session.surface_mesh(velocities=True, normals=False)
            particles = session.particle_positions().positions if req.particles else None
            out = _Result(req.id, mesh=mesh, particles=particles)
        except BaseException as exc:  # noqa: BLE001 - reported on the main thread
            out = _Result(req.id, error=exc)
        with _lock:
            _result = out


def _evict_snapshots(session: bridge.Session) -> None:
    """Thin snapshots until they fit the budget: drop the one closest to its
    predecessor (densest region), never the earliest."""
    while sum(_snapshot_bytes.values()) > SNAPSHOT_BUDGET_BYTES and len(_snapshots) > 1:
        times = sorted(_snapshots)
        victim = min(times[1:], key=lambda t: t - times[times.index(t) - 1])
        session.discard_state(_snapshots.pop(victim))
        _snapshot_bytes.pop(victim, None)


def _maybe_snapshot(session: bridge.Session, time_s: float) -> None:
    """Snapshot the current state (at ``time_s``), best-effort."""
    global _snapshots_supported
    if not _snapshots_supported:
        return
    if any(abs(t - time_s) <= _TIME_EPS for t in _snapshots):
        return
    try:
        state = session.save_state()
        session.close_state_window()
    except bridge.BridgeError as exc:
        if exc.code == "state_unsupported":
            _snapshots_supported = False  # this solver/setup cannot checkpoint
            return
        raise
    _snapshots[time_s] = state
    try:
        _snapshot_bytes[time_s] = state.info()[2]
    except bridge.BridgeError:
        _snapshot_bytes[time_s] = 0
    _evict_snapshots(session)


def _sync(session: bridge.Session, req: _Request) -> bool:
    """Worker: bring the session to ``req.target``. Restores the best
    snapshot if it is closer than the current state, then advances through
    the snapshot stops. False if a newer request arrived on the way."""
    target = req.target
    current = session.get_time()[0]
    best = max((t for t in _snapshots if t <= target + _TIME_EPS), default=None)
    if target < current - _TIME_EPS or (best is not None and best > current + _TIME_EPS):
        restored = False
        if best is not None:
            try:
                session.restore_state(_snapshots[best])
                restored = True
            except bridge.BridgeError:
                pass  # fall back to reset + replay
        if not restored:
            session.reset()
        current = session.get_time()[0]
    for t in req.stops:
        if t < current - _TIME_EPS:
            continue
        if t > current + _TIME_EPS:
            if _newer_request():
                return False
            session.advance_to(t)
            current = t
        _maybe_snapshot(session, current)
    if target > current + _TIME_EPS:
        if _newer_request():
            return False
        session.advance_to(target)
    return True


# --- main thread -------------------------------------------------------------

def _apply(scene: bpy.types.Scene | None) -> None:
    """Put the newest finished frame into the scene (main thread)."""
    global _result, _applied_id
    if _worker is None or scene is None:
        return
    if _init_future is not None and _init_future.done() and _init_future.exception() is not None:
        scene.liquidizer.last_status = f"Preview error: {_init_future.exception()}"
        stop(scene)
        return
    with _lock:
        out, _result = _result, None
    if out is None:
        return
    if out.error is not None and _init_future is not None and _init_future.exception() is not None:
        out = _Result(out.id, error=_init_future.exception())  # report the cause
    if out.error is not None:
        scene.liquidizer.last_status = f"Preview error: {out.error}"
        stop(scene)
        if bpy.app.background:
            raise out.error
        return
    if _applied_id == 0:
        scene.liquidizer.last_status = "Live preview running"
    _applied_id = out.id
    playback.update_cache_object(scene, out.mesh.positions, out.mesh.indices, out.mesh.velocities)
    playback.clear_spray(scene)  # a bake's; the preview has none
    if out.particles is not None and scene.liquidizer.preview_particles:
        playback.update_particles_object(scene, out.particles, _spacing_m)
    elif not scene.liquidizer.preview_particles:
        playback.remove_particles_object(scene)


def _poll():
    """Timer: apply finished frames while a preview runs."""
    if _worker is None:
        return None
    if _rendering:
        return _POLL_S  # the render applies its frames itself (request(wait=True))
    try:
        scene = _scene
        if scene is not None:
            _apply(scene)
    except ReferenceError:
        stop()
        return None
    except Exception as exc:  # never break the UI on a preview error
        if _scene is not None:
            _scene.liquidizer.last_status = f"Preview error: {exc}"
        stop(_scene)
        return None
    return _POLL_S


@bpy.app.handlers.persistent
def _on_frame_change(scene: bpy.types.Scene, _depsgraph) -> None:
    if _worker is None or _suspended or scene != _scene:
        return
    try:
        request(scene)
    except Exception as exc:  # never break the viewport on a preview error
        scene.liquidizer.last_status = f"Preview error: {exc}"
        stop(scene)


@bpy.app.handlers.persistent
def _on_render_start(_scene, _depsgraph=None) -> None:
    global _rendering
    _rendering = True


@bpy.app.handlers.persistent
def _on_render_end(_scene, _depsgraph=None) -> None:
    global _rendering
    _rendering = False


def _at_exit() -> None:
    # Blender may quit without unregistering add-ons: release the GPU
    # session on its own thread before the interpreter goes away.
    if _worker is not None:
        _worker.close()


atexit.register(_at_exit)

_RENDER_HANDLERS = (
    ("render_init", _on_render_start),
    ("render_complete", _on_render_end),
    ("render_cancel", _on_render_end),
)


def register():
    bpy.app.handlers.frame_change_post.append(_on_frame_change)
    for name, fn in _RENDER_HANDLERS:
        getattr(bpy.app.handlers, name).append(fn)


def unregister():
    stop()
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
    if _on_frame_change in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_on_frame_change)
    for name, fn in _RENDER_HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if fn in handlers:
            handlers.remove(fn)
