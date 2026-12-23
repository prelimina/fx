# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Setup generation and validation, baking, and Alembic export."""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import Future

import bpy

from . import bridge, cache_io, live, playback, properties, scene_io, spray, worker
from . import mapping
from .mapping import Settings, build_setup


_resolve_cache_dir = playback.resolve_cache_dir


def generate_setup(context: bpy.types.Context) -> dict:
    """Shared by the generate and validate operators. Returns the setup dict
    and writes ``setup.json`` + exported meshes; raises MappingError/OSError."""
    if _bake_job is not None and not _bake_job.finished:
        raise RuntimeError("Stop the active bake first")
    live.stop()  # Generated geometry may change the setup used by reset.
    live.suspend()
    playback.suspend()  # ... or reload cache frames while sampling
    try:
        return _generate_setup_inner(context)
    finally:
        playback.resume()
        live.resume()


def _generate_setup_inner(context: bpy.types.Context) -> dict:
    scene = context.scene
    props = scene.liquidizer
    cache_dir = _resolve_cache_dir(props.cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    fluids, colliders, fluid_mesh_paths, inlets, outlets, domain = scene_io.collect_specs(cache_dir)
    settings = Settings(
        resolution_cells=props.resolution_cells,
        # Blender's own Scene > Gravity (stored in Blender units/s^2).
        gravity=tuple(g * scene.unit_settings.scale_length for g in scene.gravity)
        if scene.use_gravity else (0.0, 0.0, 0.0),
        domain=domain[0] if domain else None,
        closed_faces=domain[1] if domain else frozenset(),
        duration_s=mapping.frame_time(scene.frame_end + 1, scene.frame_start,
                                      scene.render.fps, scene.render.fps_base),
        unit_scale=scene.unit_settings.scale_length,
        spray=props.spray,
    )
    generated = build_setup(fluids, colliders, settings, fluid_mesh_paths=fluid_mesh_paths,
                            inlets=inlets, outlets=outlets)
    setup_path = os.path.join(cache_dir, "setup.json")
    with open(setup_path, "w", encoding="utf-8") as fh:
        # Deforming colliders carry every vertex of every key: keep those
        # compact (json.dumps without indent is also the fast C encoder).
        deforms = any(c.deform_keys for c in colliders)
        fh.write(json.dumps(generated.setup, indent=None if deforms else 2))
        fh.write("\n")
    props.setup_path = setup_path
    props.last_status = (
        f"Generated {setup_path}: domain {generated.domain_lower}..{generated.domain_upper}, "
        f"spacing {generated.spacing:.6g} m"
    )
    return generated.setup


class LIQUIDIZER_OT_generate_setup(bpy.types.Operator):
    bl_idname = "liquidizer.generate_setup"
    bl_label = "Generate Setup JSON"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            generate_setup(context)
        except Exception as exc:  # surface mapping / IO errors in the UI
            context.scene.liquidizer.last_status = f"Error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, context.scene.liquidizer.last_status)
        return {"FINISHED"}


class LIQUIDIZER_OT_validate_setup(bpy.types.Operator):
    bl_idname = "liquidizer.validate_setup"
    bl_label = "Validate Setup (no GPU)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            setup = generate_setup(context)
            lib = bridge.find_library(properties.lib_path())
            result = bridge.Bridge(lib).validate_setup(
                json.dumps(setup), _resolve_cache_dir(context.scene.liquidizer.cache_dir),
                backend=properties.backend(),
            )
        except Exception as exc:
            context.scene.liquidizer.last_status = f"Error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if result.ok:
            context.scene.liquidizer.last_status = (
                f"Valid: {context.scene.liquidizer.setup_path} (engine {result.engine_version})"
            )
            self.report({"INFO"}, "Setup validates")
            return {"FINISHED"}
        context.scene.liquidizer.last_status = f"Invalid [{result.error_code}]: {result.error_message}"
        self.report({"ERROR"}, f"{result.error_code}: {result.error_message}")
        return {"CANCELLED"}


# Write a restart checkpoint at least this often while baking (and always
# when a bake is stopped), so a crash or a stop can resume. One checkpoint
# of a ~370k-particle dam break is ~23 MB and takes ~0.2 s to write.
CHECKPOINT_INTERVAL_S = 30.0
CHECKPOINT_NAME = "checkpoint.bin"
META_VERSION = 2


def setup_hash(setup_path: str) -> str:
    """Hash of the setup JSON and every file it references (exported
    meshes): a resumed bake must continue the very same simulation."""
    digest = hashlib.sha256()
    with open(setup_path, "rb") as fh:
        raw = fh.read()
    digest.update(raw)
    files = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "file" and isinstance(value, str):
                    files.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads(raw))
    base = os.path.dirname(setup_path)
    for rel in sorted(set(files)):
        digest.update(rel.encode())
        with open(os.path.join(base, rel), "rb") as fh:
            digest.update(fh.read())
    return digest.hexdigest()


def resumable_frame(scene: bpy.types.Scene) -> int | None:
    """Timeline frame an interrupted bake can resume after, or None. Cheap
    (reads meta.json); the setup itself is checked when resuming."""
    try:
        meta = cache_io.read_meta(playback.meta_path_for(scene))
    except (OSError, ValueError):
        return None
    ckpt = meta.get("checkpoint")
    if meta.get("complete", True) or not ckpt:
        return None
    cache_dir = os.path.dirname(playback.meta_path_for(scene))
    if not os.path.isfile(os.path.join(cache_dir, ckpt.get("file", ""))):
        return None
    frame = ckpt.get("frame")
    return frame if isinstance(frame, int) and frame < meta.get("frame_end", frame) else None


class _BakeJob:
    """One bake. The session lives on a ``SessionWorker`` thread. ``step_once`` bakes one
    frame and waits (headless ``bake_cache``); ``start_async`` bakes the
    remaining frames on the worker while Blender's UI keeps running, and
    the modal operator polls ``index`` / ``done``. Bookkeeping that touches
    Blender data (``finish``) always runs on the main thread.

    Crash safety: meta.json is rewritten (atomically) after every frame and
    marked incomplete until the bake finishes, so finished frames always
    play back; a restart checkpoint is written every CHECKPOINT_INTERVAL_S
    and when a bake stops early. ``resume`` continues an incomplete bake
    from its checkpoint (bit-identical to an uninterrupted bake) when the
    setup (JSON and meshes) is unchanged."""

    def __init__(self, context: bpy.types.Context, init_async: bool = False, resume: bool = False):
        self.scene = context.scene
        self.props = self.scene.liquidizer
        live.stop(self.scene)  # a bake needs the process's one live session
        self.generated = generate_setup(context)
        self.cache_dir = os.path.join(_resolve_cache_dir(self.props.cache_dir), "cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.frame_start = self.scene.frame_start
        self.frame_end = self.scene.frame_end
        self.fps = self.scene.render.fps
        self.fps_base = self.scene.render.fps_base
        self.setup_path = self.props.setup_path
        self.setup_hash = setup_hash(self.setup_path)
        self.frames = range(self.frame_start, self.frame_end + 1)
        self.index = 0  # frames written; advanced by whichever thread bakes
        self.entries: list[dict] = []
        self.cancel_requested = False
        self.finished = False
        self._async: Future | None = None
        self._checkpoint_frame: int | None = None
        self._checkpoints_supported = True
        self.spray = self.props.spray
        self._last_checkpoint = time.monotonic()
        self.resume_from: int | None = self._resume_point() if resume else None
        lib, setup_path, backend = (bridge.find_library(properties.lib_path()),
                                    self.props.setup_path, properties.backend())
        self.worker = worker.SessionWorker(
            lambda: bridge.Session(lib, setup_path, backend=backend), name="liquidizer-bake")
        # GUI bakes initialize (device, shaders: ~2 s) on the worker as part
        # of start_async; headless bakes wait here so errors raise directly.
        self._initialized = False
        if not init_async:
            try:
                self.worker.call(self._initialize)
            except Exception:
                self.worker.close()
                raise
        self.props.cache_path = ""
        self.props.cache_frames = 0
        # A Render-from-Alembic object would show the previous bake: drop
        # it and go back to handler playback (re-run it after this bake).
        if playback.output_object(self.scene, playback.ALEMBIC_OBJECT_NAME) is not None:
            playback.remove_alembic_object(self.scene)
            self.props.playback = True
        playback.invalidate()

    def _resume_point(self) -> int:
        """Main thread: validate the interrupted bake; return its checkpoint
        frame and load its finished entries up to there."""
        meta_path = os.path.join(self.cache_dir, cache_io.META_NAME)
        try:
            meta = cache_io.read_meta(meta_path)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Nothing to resume: {exc}") from exc
        ckpt = meta.get("checkpoint") or {}
        if meta.get("complete", True) or not ckpt:
            raise RuntimeError("Nothing to resume: the cache is complete or has no checkpoint")
        if meta.get("setup_hash") != self.setup_hash:
            raise RuntimeError("Cannot resume: the scene changed since that bake (setup or meshes "
                               "differ); bake again from the start")
        for key, now in (("frame_start", self.frame_start), ("fps", self.fps), ("fps_base", self.fps_base)):
            if meta.get(key) != now:
                raise RuntimeError(f"Cannot resume: {key} changed since that bake")
        frame = ckpt.get("frame")
        if not isinstance(frame, int) or not self.frame_start <= frame < self.frame_end:
            raise RuntimeError("Cannot resume: the checkpoint is outside the frame range")
        if not os.path.isfile(os.path.join(self.cache_dir, ckpt.get("file", ""))):
            raise RuntimeError("Cannot resume: the checkpoint file is missing")
        self.entries = [e for e in meta.get("frames", []) if e.get("frame", frame + 1) <= frame]
        if [e["frame"] for e in self.entries] != list(range(self.frame_start, frame + 1)):
            raise RuntimeError("Cannot resume: frames before the checkpoint are missing")
        self.index = len(self.entries)
        self._checkpoint_frame = frame
        return frame

    def _initialize(self, session: bridge.Session) -> None:
        """Worker thread: initialize (and restore the checkpoint when
        resuming), then drop files the bake will rewrite (only once the
        bake can run, so a failed start keeps them)."""
        session.initialize()
        if self.resume_from is not None:
            session.load_checkpoint(os.path.join(self.cache_dir, CHECKPOINT_NAME))
            for frame in range(self.resume_from + 1, self.frame_end + 1):
                stale = os.path.join(self.cache_dir, cache_io.frame_filename(frame))
                if os.path.exists(stale):
                    cache_io.remove_file(stale)
        else:
            for stale in os.listdir(self.cache_dir):
                if ((stale.startswith("frame_") and stale.endswith(".bin"))
                        or stale in (cache_io.META_NAME, CHECKPOINT_NAME)):
                    cache_io.remove_file(os.path.join(self.cache_dir, stale))
        if self.spray:
            # Spray is told from thin films by the velocity a frame earlier,
            # and stays spray until it lands.
            self._spray_selector = spray.Selector(
                self.generated["discretization"]["spacing"],
                self.generated["domain"]["gravity"]["value"])
            _positions, velocities, ids = session.particle_motion()
            before = (cache_io.read_spray(os.path.join(self.cache_dir, cache_io.spray_filename(self.resume_from)))
                      if self.resume_from is not None else ())
            self._spray_selector.remember(velocities, ids, before)
        self._last_checkpoint = time.monotonic()
        self._initialized = True

    def _meta(self, complete: bool) -> dict:
        return {
            "version": META_VERSION,
            "complete": complete,
            "setup_path": self.setup_path,
            "setup_hash": self.setup_hash,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "fps": self.fps,
            "fps_base": self.fps_base,
            "domain_lower": list(self.generated["domain"]["lower"]),
            "domain_upper": list(self.generated["domain"]["upper"]),
            "spacing": self.generated["discretization"]["spacing"],
            **({"checkpoint": {"frame": self._checkpoint_frame, "file": CHECKPOINT_NAME}}
               if self._checkpoint_frame is not None and not complete else {}),
            "frames": list(self.entries),
        }

    def _write_checkpoint(self, session: bridge.Session) -> None:
        """Worker thread: checkpoint the state after the last written frame
        (written beside, then renamed over, the previous one)."""
        if (not self._checkpoints_supported or not self.entries
                or self._checkpoint_frame == self.entries[-1]["frame"]):
            return
        path = os.path.join(self.cache_dir, CHECKPOINT_NAME)
        try:
            session.write_checkpoint(path + ".tmp")
        except bridge.BridgeError as exc:
            if exc.code != "unsupported":
                raise
            # A setup outside the solver's checkpoints: bake on, without resume.
            self._checkpoints_supported = False
            return
        cache_io.replace_file(path + ".tmp", path)
        self._checkpoint_frame = self.entries[-1]["frame"]
        self._last_checkpoint = time.monotonic()

    def _bake_frame(self, session: bridge.Session) -> None:
        """Worker thread: advance to and write the next frame (numpy and
        file I/O only, no Blender data), then the index (and, now and then,
        a checkpoint) so a crash loses at most the frame in progress."""
        frame = self.frames[self.index]
        target = mapping.frame_time(frame, self.frame_start, self.fps, self.fps_base)
        if target > 0.0:
            session.advance_to(target)
        # No normals: nothing reads them (Blender computes its own, also
        # for the Alembic export); they were 24% of a 1M-particle frame.
        mesh = session.surface_mesh(velocities=True, normals=False)
        positions, indices, velocities = mesh.positions, mesh.indices, mesh.velocities
        entry = {"frame": frame, "file": cache_io.frame_filename(frame), "time": mesh.time}
        if self.spray:
            spacing = self.generated["discretization"]["spacing"]
            particles, speeds, ids = session.particle_motion()
            records = self._spray_selector.select(
                particles, speeds, ids, 0.0 if frame == self.frame_start else self.fps_base / self.fps)
            positions, indices, velocities, records = spray.replace_blobs(
                positions, indices, velocities, records, particles, ids, spacing)
            entry["spray"] = cache_io.spray_filename(frame)
            cache_io.write_spray(os.path.join(self.cache_dir, entry["spray"]), records)
        cache_io.write_frame(os.path.join(self.cache_dir, entry["file"]), frame,
                             positions, mesh.normals, indices, velocities)
        entry.update(vertex_count=len(positions), index_count=len(indices))
        self.entries.append(entry)
        self.index += 1
        if (self.index < len(self.frames)
                and time.monotonic() - self._last_checkpoint >= CHECKPOINT_INTERVAL_S):
            self._write_checkpoint(session)
        cache_io.write_meta(self.cache_dir, self._meta(complete=self.index == len(self.frames)))

    def _bake_remaining(self, session: bridge.Session) -> None:
        """Worker thread: bake until done or cancelled (checked per frame)."""
        if not self._initialized and not self.cancel_requested:
            self._initialize(session)
        while self.index < len(self.frames) and not self.cancel_requested:
            self._bake_frame(session)

    def step_once(self) -> bool:
        """Bake the next frame, waiting for it. False when no frames remain."""
        if self.finished or self.index >= len(self.frames):
            return False
        self.worker.call(self._bake_frame)
        self.props.last_status = f"Baking frame {self.frames[self.index - 1]} ({self.index}/{len(self.frames)})"
        return self.index < len(self.frames)

    def start_async(self) -> None:
        if self._async is None and not self.finished:
            self._async = self.worker.submit(self._bake_remaining)

    @property
    def done(self) -> bool:
        """The async bake has stopped (finished, cancelled or failed)."""
        return self._async is not None and self._async.done()

    def error(self) -> BaseException | None:
        return self._async.exception() if self.done else None

    def finish(self, cancelled: bool = False) -> None:
        """Stop the worker (waiting for the frame in progress), checkpoint an
        unfinished bake so it can resume, close the session, and index the
        frames written so far (a cancelled bake still plays back from its
        finished frames)."""
        if self.finished:
            return
        self.finished = True
        self.cancel_requested = self.cancel_requested or cancelled
        complete = self.index == len(self.frames)
        if self._initialized and self.entries and not complete:
            try:
                self.worker.call(self._write_checkpoint)
            except Exception:  # noqa: BLE001 - a failed solver may not checkpoint
                pass
        self.worker.close()
        self.props.baking = False
        if self.entries:
            self.props.cache_path = cache_io.write_meta(self.cache_dir, self._meta(complete=complete))
            if complete:
                checkpoint = os.path.join(self.cache_dir, CHECKPOINT_NAME)
                if os.path.exists(checkpoint):
                    cache_io.remove_file(checkpoint)
        elif not self._initialized:
            # Cancelled while initializing: the previous bake's files were
            # never removed, so keep pointing at them.
            _sync_cache_props(self.scene)
            self.props.last_status = "Bake cancelled before it started; previous cache kept"
            playback.invalidate()
            if self.props.playback:
                playback.load_frame(self.scene, self.scene.frame_current)
            return
        else:
            self.props.cache_path = ""
        self.props.cache_frames = len(self.entries)
        resumable = "" if complete or self._checkpoint_frame is None else \
            f"; Resume Bake continues after frame {self._checkpoint_frame}"
        self.props.last_status = (
            f"Bake stopped after {len(self.entries)} frames{resumable}"
            if not complete else f"Baked {len(self.entries)} frames -> {self.props.cache_path}")
        playback.invalidate()
        if self.props.playback:
            playback.load_frame(self.scene, self.scene.frame_current)


_bake_job: _BakeJob | None = None
# (window_manager, timer) of the running modal bake. Module-level so that
# unregister() can remove them: Blender frees a modal handler on add-on
# unregister without calling the operator's cancel().
_modal_ui: tuple | None = None


def _end_modal_ui() -> None:
    """Remove the bake timer and progress bar; safe to call repeatedly."""
    global _modal_ui
    if _modal_ui is None:
        return
    wm, timer = _modal_ui
    _modal_ui = None
    try:
        wm.event_timer_remove(timer)
    except (ReferenceError, ValueError):
        pass
    try:
        wm.progress_end()
    except ReferenceError:
        pass


def _start_bake_job(context: bpy.types.Context, init_async: bool = False,
                    resume: bool = False) -> _BakeJob:
    global _bake_job
    if _bake_job is not None and not _bake_job.finished:
        raise RuntimeError("A bake is already running")
    _bake_job = _BakeJob(context, init_async=init_async, resume=resume)
    _bake_job.props.baking = True
    return _bake_job


def bake_cache(context: bpy.types.Context, resume: bool = False) -> dict:
    """Blocking bake for headless tests: generate, run every frame, write
    the cache. The GUI operator drives the same job from a timer."""
    job = _start_bake_job(context, resume=resume)
    try:
        while job.step_once():
            pass
    except Exception:
        job.finish(cancelled=True)
        raise
    job.finish()
    return job.generated


class LIQUIDIZER_OT_bake_cache(bpy.types.Operator):
    bl_idname = "liquidizer.bake_cache"
    bl_label = "Bake Cache"
    bl_options = {"REGISTER"}

    resume: bpy.props.BoolProperty(
        name="Resume", description="Continue an interrupted bake from its checkpoint",
        default=False, options={"SKIP_SAVE"})

    def execute(self, context):
        # Background mode calls execute() directly (invoke is GUI-only).
        try:
            bake_cache(context, resume=self.resume)
        except Exception as exc:
            context.scene.liquidizer.last_status = f"Bake error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, context.scene.liquidizer.last_status)
        return {"FINISHED"}

    def invoke(self, context, event):
        global _modal_ui
        try:
            job = _start_bake_job(context, init_async=True, resume=self.resume)
        except Exception as exc:
            context.scene.liquidizer.last_status = f"Bake error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self._job = job
        self._shown = 0
        job.props.last_status = "Bake starting (initializing the solver)"
        wm = context.window_manager
        wm.progress_begin(0.0, 1.0)
        _end_modal_ui()  # a stale timer from an interrupted bake, if any
        # The frames bake on the worker thread; the timer only polls.
        _modal_ui = (wm, wm.event_timer_add(0.1, window=context.window))
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _end_modal(self, context):
        _end_modal_ui()

    def cancel(self, context):
        try:
            self._job.finish(cancelled=True)
        finally:
            self._end_modal(context)

    def _show_progress(self, context, job) -> None:
        """Status, progress bar and the newest baked frame in the viewport."""
        index = job.index
        if index == self._shown:
            return
        self._shown = index
        frame = job.frames[index - 1]
        job.props.last_status = f"Baking frame {frame} ({index}/{len(job.frames)})"
        context.window_manager.progress_update(index / len(job.frames))
        try:
            mesh = cache_io.read_frame(os.path.join(job.cache_dir, cache_io.frame_filename(frame)))
            playback.update_cache_object(job.scene, mesh.positions, mesh.indices, mesh.velocities)
            if job.spray:
                playback.update_spray_object(
                    job.scene, cache_io.read_spray(os.path.join(job.cache_dir, cache_io.spray_filename(frame))),
                    job.generated["discretization"]["spacing"])
        except (OSError, ValueError):
            pass  # display only
        for area in getattr(context.screen, "areas", ()):
            if area.type == "VIEW_3D":
                area.tag_redraw()

    def modal(self, context, event):
        job = self._job
        if event.type == "ESC" and event.value == "PRESS":
            job.cancel_requested = True
            return {"RUNNING_MODAL"}
        if event.type == "Z" and event.value == "PRESS" and (event.ctrl or event.oskey):
            # Undo replaces the scene data the bake writes to, so it would
            # cancel the bake (see _before_file_change); swallow the shortcut.
            self.report({"WARNING"}, "Undo is disabled while baking (Esc cancels the bake)")
            return {"RUNNING_MODAL"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            if not (job.finished or job.cancel_requested):
                job.start_async()  # first tick; no-op afterwards
                self._show_progress(context, job)
                if not job.done:
                    return {"RUNNING_MODAL"}
                if job.error() is not None:
                    raise job.error()
            if job.finished or job.cancel_requested:
                job.finish(cancelled=True)
            else:
                job.finish()
        except Exception as exc:
            try:
                job.finish(cancelled=True)
            finally:
                self._end_modal(context)
            job.props.last_status = f"Bake error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self._end_modal(context)
        if job.cancel_requested:
            return {"CANCELLED"}
        self.report({"INFO"}, job.props.last_status)
        return {"FINISHED"}


class LIQUIDIZER_OT_stop_bake(bpy.types.Operator):
    bl_idname = "liquidizer.stop_bake"
    bl_label = "Stop Bake"
    bl_options = {"REGISTER"}

    def execute(self, context):
        if _bake_job is not None and not _bake_job.finished:
            _bake_job.cancel_requested = True
            self.report({"INFO"}, "Bake stopping after the current frame")
            return {"FINISHED"}
        self.report({"WARNING"}, "No bake is running")
        return {"CANCELLED"}


class LIQUIDIZER_OT_export_alembic(bpy.types.Operator):
    bl_idname = "liquidizer.export_alembic"
    bl_label = "Export Alembic"
    bl_options = {"REGISTER"}

    def execute(self, context):
        scene = context.scene
        props = scene.liquidizer
        if _bake_job is not None and not _bake_job.finished:
            self.report({"ERROR"}, "Stop the bake before exporting")
            return {"CANCELLED"}
        if live.is_active():
            self.report({"ERROR"}, "Stop the live preview before exporting")
            return {"CANCELLED"}
        try:
            meta = cache_io.read_meta(playback.meta_path_for(scene))
        except (OSError, ValueError, KeyError):
            self.report({"ERROR"}, "No baked cache to export; bake first")
            return {"CANCELLED"}
        frames = sorted(f["frame"] for f in meta.get("frames", []))
        if not frames:
            self.report({"ERROR"}, "Baked cache has no frames")
            return {"CANCELLED"}
        path = alembic_path(scene)
        # Blender keeps a loaded archive open and crashes when it reads one
        # that was rewritten underneath: unload ours, reload it at the end.
        reload_alembic = playback.output_object(scene, playback.ALEMBIC_OBJECT_NAME) is not None
        playback.remove_alembic_object(scene)
        if any(_same_file(bpy.path.abspath(cache.filepath), path) for cache in bpy.data.cache_files):
            self.report({"ERROR"}, f"Another object uses {path}; remove it before exporting")
            return {"CANCELLED"}
        # With playback off the user may be looking at other geometry in
        # LiquidizerCache; keep it to put back after the export.
        shown = None
        if not props.playback:
            existing = playback.output_object(scene, playback.CACHE_OBJECT_NAME)
            shown = playback.mesh_snapshot(existing) if existing is not None else None
        if not playback.load_frame(scene, frames[0]):
            self.report({"ERROR"}, f"No baked frame for frame {frames[0]}")
            return {"CANCELLED"}
        obj = playback.output_object(scene, playback.CACHE_OBJECT_NAME)
        if obj is None:
            self.report({"ERROR"}, "No LiquidizerCache object to export")
            return {"CANCELLED"}
        # Spray may only appear later in the shot: load a frame that has some,
        # so that its object exists and is exported.
        for entry in meta["frames"]:
            spray_path = os.path.join(os.path.dirname(playback.meta_path_for(scene)), entry.get("spray") or "")
            if entry.get("spray") and len(cache_io.read_spray(spray_path)):
                playback.load_frame(scene, entry["frame"])
                break
        spray_obj = (playback.output_object(scene, playback.SPRAY_OBJECT_NAME)
                     if any(entry.get("spray") for entry in meta["frames"]) else None)
        # The exporter steps frames itself; playback's frame_change_pre
        # handler loads each cached frame into LiquidizerCache. Force
        # playback on for the export, restoring the user's setting after.
        was_playback = props.playback
        original_frame, original_subframe = scene.frame_current, scene.frame_subframe
        selected = list(context.selected_objects)
        active = context.view_layer.objects.active
        props.playback = True
        bpy.ops.object.select_all(action="DESELECT")
        context.view_layer.objects.active = obj
        obj.select_set(True)
        if spray_obj is not None:
            # Export the droplet triangles, not the spheres made from them.
            spray_obj.select_set(True)
            shown_modifiers = [(m, m.show_viewport, m.show_render) for m in spray_obj.modifiers]
            for modifier, _viewport, _render in shown_modifiers:
                modifier.show_viewport = modifier.show_render = False
        # ponytail: Blender classifies handler-driven meshes as static (it
        # would write the first frame only). A temporary no-op modifier marks
        # the mesh as animated: Smooth with 0 iterations. A Triangulate marker
        # plus the exporter's own triangulation cost 930 ms/frame on a 196k-
        # vertex surface (1M-particle dam break); this costs 52 ms/frame for
        # the same file (the surface is already triangles). Remove when the
        # exporter exposes an explicit animated-mesh option.
        exported = [o for o in (obj, spray_obj) if o is not None]
        for target in exported:
            target.modifiers.new("Liquidizer animated cache", "SMOOTH").iterations = 0
        try:
            rc = bpy.ops.wm.alembic_export(
                filepath=path, start=frames[0], end=frames[-1], selected=True,
                normals=True, triangulate=False, uvs=False, orcos=False,
                export_custom_properties=False,
                init_scene_frame_range=False, as_background_job=False,
            )
        finally:
            for target in exported:
                target.modifiers.remove(target.modifiers["Liquidizer animated cache"])
            if spray_obj is not None:
                for modifier, viewport, render in shown_modifiers:
                    modifier.show_viewport, modifier.show_render = viewport, render
            props.playback = was_playback
            scene.frame_set(original_frame, subframe=original_subframe)
            if was_playback:
                playback.load_frame(scene, original_frame)
            elif shown is not None:
                playback.restore_mesh_snapshot(obj, shown)
            else:
                playback.clear_surface(scene)
            bpy.ops.object.select_all(action="DESELECT")
            for selected_obj in selected:
                selected_obj.select_set(True)
            context.view_layer.objects.active = active
        if rc != {"FINISHED"}:
            self.report({"ERROR"}, f"Alembic export failed for {path}")
            return {"CANCELLED"}
        if reload_alembic:
            bpy.ops.liquidizer.render_from_alembic()
            props.playback = was_playback
        props.last_status = (
            f"Exported Alembic frames {frames[0]}..{frames[-1]} -> {path}")
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


def _same_file(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def alembic_path(scene: bpy.types.Scene) -> str:
    return os.path.join(os.path.dirname(os.path.dirname(playback.meta_path_for(scene))), "liquidizer.abc")


class LIQUIDIZER_OT_render_from_alembic(bpy.types.Operator):
    """Play the bake back through Blender's own Alembic cache (exported
    first if missing or older than the bake), so renders and render farms
    need neither this add-on nor its frame-change handler; the per-vertex
    velocities give Cycles motion blur. Tick Play back cache to switch back"""
    bl_idname = "liquidizer.render_from_alembic"
    bl_label = "Render from Alembic"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        props = scene.liquidizer
        if (_bake_job is not None and not _bake_job.finished) or live.is_active():
            self.report({"ERROR"}, "Stop the bake or live preview first")
            return {"CANCELLED"}
        path = alembic_path(scene)
        meta = playback.meta_path_for(scene)
        if not os.path.isfile(meta):
            self.report({"ERROR"}, "No baked cache; bake first")
            return {"CANCELLED"}
        playback.remove_alembic_object(scene)
        if not os.path.isfile(path) or os.path.getmtime(path) < os.path.getmtime(meta):
            if bpy.ops.liquidizer.export_alembic() != {"FINISHED"}:
                self.report({"ERROR"}, f"Alembic export failed: {props.last_status}")
                return {"CANCELLED"}
        source = playback.output_object(scene, playback.CACHE_OBJECT_NAME)
        materials = list(source.data.materials) if source is not None else [playback.water_material()]
        before = set(bpy.data.objects)
        selected = list(context.selected_objects)
        active = context.view_layer.objects.active
        rc = bpy.ops.wm.alembic_import(filepath=path, set_frame_range=False)
        imported = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
        for obj in [o for o in bpy.data.objects if o not in before and o.type != "MESH"]:
            bpy.data.objects.remove(obj, do_unlink=True)
        # Imported objects are named after the exported ones, plus ".001".
        sprays = [o for o in imported if o.name.startswith(playback.SPRAY_OBJECT_NAME)]
        surfaces = [o for o in imported if o not in sprays]
        if rc != {"FINISHED"} or len(surfaces) != 1 or len(sprays) > 1:
            self.report({"ERROR"}, f"Could not load {path}")
            return {"CANCELLED"}
        for obj in sprays:
            obj.name = playback.SPRAY_ALEMBIC_OBJECT_NAME
            obj["liquidizer_output"] = playback.SPRAY_ALEMBIC_OBJECT_NAME
            playback.add_spray_modifier(obj)
        obj = surfaces[0]
        obj.name = playback.ALEMBIC_OBJECT_NAME
        obj["liquidizer_output"] = playback.ALEMBIC_OBJECT_NAME
        obj.data.materials.clear()
        for mat in materials:
            obj.data.materials.append(mat)
        bpy.ops.object.select_all(action="DESELECT")
        for sel in selected:
            if sel.name in bpy.data.objects:
                sel.select_set(True)
        context.view_layer.objects.active = active
        props.playback = False  # update callback hides LiquidizerCache, shows this
        props.last_status = f"Rendering from Alembic: {path}"
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class LIQUIDIZER_OT_refresh_cache(bpy.types.Operator):
    bl_idname = "liquidizer.refresh_cache"
    bl_label = "Refresh Cache Frame"
    bl_options = {"REGISTER"}

    def execute(self, context):
        if context.scene.liquidizer.baking or context.scene.liquidizer.preview_active:
            self.report({"ERROR"}, "Stop the bake or live preview before refreshing")
            return {"CANCELLED"}
        if playback.load_frame(context.scene, context.scene.frame_current):
            self.report({"INFO"}, f"Loaded frame {context.scene.frame_current}")
            return {"FINISHED"}
        self.report({"WARNING"}, "No baked frame for the current timeline frame")
        return {"CANCELLED"}


class LIQUIDIZER_OT_clear_cache(bpy.types.Operator):
    bl_idname = "liquidizer.clear_cache"
    bl_label = "Clear Cache"
    bl_options = {"REGISTER"}

    def execute(self, context):
        props = context.scene.liquidizer
        if _bake_job is not None and not _bake_job.finished:
            self.report({"ERROR"}, "Stop the bake before clearing the cache")
            return {"CANCELLED"}
        live.stop(context.scene)
        cache_dir = os.path.dirname(playback.meta_path_for(context.scene))
        removed = 0
        if os.path.isdir(cache_dir):
            for stale in os.listdir(cache_dir):
                if ((stale.startswith("frame_") and stale.endswith(".bin"))
                        or stale in (cache_io.META_NAME, CHECKPOINT_NAME)):
                    cache_io.remove_file(os.path.join(cache_dir, stale))
                    removed += 1
        props.cache_path = ""
        props.cache_frames = 0
        playback.clear_surface(context.scene)
        props.last_status = f"Cache cleared ({removed} files)"
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class LIQUIDIZER_OT_start_preview(bpy.types.Operator):
    bl_idname = "liquidizer.start_preview"
    bl_label = "Start Live Preview"
    bl_options = {"REGISTER"}

    def execute(self, context):
        try:
            generate_setup(context)
            live.start(context.scene, context.scene.liquidizer.setup_path,
                       properties.backend())
        except Exception as exc:
            context.scene.liquidizer.last_status = f"Preview error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if context.scene.liquidizer.preview_active and not bpy.app.background:
            context.scene.liquidizer.last_status = "Live preview starting (initializing the solver)"
        else:
            context.scene.liquidizer.last_status = "Live preview running"
        self.report({"INFO"}, "Live preview started")
        return {"FINISHED"}


class LIQUIDIZER_OT_stop_preview(bpy.types.Operator):
    bl_idname = "liquidizer.stop_preview"
    bl_label = "Stop Live Preview"
    bl_options = {"REGISTER"}

    def execute(self, context):
        live.stop(context.scene)
        context.scene.liquidizer.last_status = "Live preview stopped"
        return {"FINISHED"}


CLASSES = (LIQUIDIZER_OT_generate_setup, LIQUIDIZER_OT_validate_setup,
           LIQUIDIZER_OT_bake_cache, LIQUIDIZER_OT_stop_bake,
           LIQUIDIZER_OT_export_alembic, LIQUIDIZER_OT_render_from_alembic,
           LIQUIDIZER_OT_refresh_cache,
           LIQUIDIZER_OT_clear_cache,
           LIQUIDIZER_OT_start_preview, LIQUIDIZER_OT_stop_preview)


@bpy.app.handlers.persistent
def _before_file_change(_dummy):
    if _bake_job is not None and not _bake_job.finished:
        _bake_job.cancel_requested = True
        _bake_job.finish(cancelled=True)
    live.stop()


@bpy.app.handlers.persistent
def _after_file_change(_dummy):
    for scene in bpy.data.scenes:
        scene.liquidizer.preview_active = False
        scene.liquidizer.baking = False
    playback.invalidate()


def _sync_cache_props(scene: bpy.types.Scene) -> None:
    """Point cache_path/cache_frames at what is on disk. Undo restores the
    values of an older step, which may not match the cache files any more
    (e.g. a bake that was running when the user undid something)."""
    props = scene.liquidizer
    meta_path = os.path.join(_resolve_cache_dir(props.cache_dir), "cache", cache_io.META_NAME)
    try:
        frames = cache_io.read_meta(meta_path).get("frames", [])
    except (OSError, ValueError):
        props.cache_path, props.cache_frames = "", 0
        return
    props.cache_path, props.cache_frames = meta_path, len(frames)


@bpy.app.handlers.persistent
def _after_undo(_dummy):
    _after_file_change(None)
    for scene in bpy.data.scenes:
        _sync_cache_props(scene)


def register():
    bpy.app.handlers.load_post.append(_after_file_change)
    bpy.app.handlers.load_pre.append(_before_file_change)
    bpy.app.handlers.undo_pre.append(_before_file_change)
    bpy.app.handlers.undo_post.append(_after_undo)
    bpy.app.handlers.redo_post.append(_after_undo)
    bpy.app.handlers.redo_pre.append(_before_file_change)
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    _before_file_change(None)
    _end_modal_ui()
    bpy.app.handlers.load_post.remove(_after_file_change)
    bpy.app.handlers.load_pre.remove(_before_file_change)
    bpy.app.handlers.undo_pre.remove(_before_file_change)
    bpy.app.handlers.undo_post.remove(_after_undo)
    bpy.app.handlers.redo_post.remove(_after_undo)
    bpy.app.handlers.redo_pre.remove(_before_file_change)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
