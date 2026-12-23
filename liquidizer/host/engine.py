# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: MIT
"""ctypes binding of the engine's C API: only what the add-on uses.

One ``Engine`` holds at most one simulation session. The C API confines a
session to the thread that created it; the host has a single thread.
"""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np

_OK = 0
_BUFFER_TOO_SMALL = 7

_c_float_p = ctypes.POINTER(ctypes.c_float)
_c_uint32_p = ctypes.POINTER(ctypes.c_uint32)
_c_uint64_p = ctypes.POINTER(ctypes.c_uint64)
_c_void_pp = ctypes.POINTER(ctypes.c_void_p)


class EngineError(RuntimeError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class _SurfaceMesh(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("frame", ctypes.c_uint32),
        ("time", ctypes.c_double),
        ("vertex_count", ctypes.c_uint32),
        ("index_count", ctypes.c_uint32),
        ("positions", _c_float_p),
        ("positions_capacity", ctypes.c_size_t),
        ("normals", _c_float_p),
        ("normals_capacity", ctypes.c_size_t),
        ("indices", _c_uint32_p),
        ("indices_capacity", ctypes.c_size_t),
        # v2; an older library echoes the smaller struct_size and leaves
        # these alone.
        ("velocities", _c_float_p),
        ("velocities_capacity", ctypes.c_size_t),
    ]


class _ParticlePositions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("frame", ctypes.c_uint32),
        ("time", ctypes.c_double),
        ("count", ctypes.c_uint32),
        ("positions", _c_float_p),
        ("positions_capacity", ctypes.c_size_t),
        # v2
        ("velocities", _c_float_p),
        ("velocities_capacity", ctypes.c_size_t),
        ("ids", _c_uint64_p),
        ("ids_capacity", ctypes.c_size_t),
    ]


_SIGNATURES = {
    "prelimina_api_version": (ctypes.c_uint32, []),
    "prelimina_version": (ctypes.c_char_p, []),
    "prelimina_max_particles": (ctypes.c_uint32, []),
    "prelimina_first_start": (ctypes.c_int, []),
    "prelimina_compile_progress": (None, [_c_uint64_p, _c_uint64_p]),
    "prelimina_last_error_code": (ctypes.c_char_p, []),
    "prelimina_last_error_message": (ctypes.c_char_p, []),
    "prelimina_session_create_from_file": (
        ctypes.c_int, [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, _c_void_pp]),
    "prelimina_session_create_from_json": (
        ctypes.c_int, [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, _c_void_pp]),
    "prelimina_session_initialize": (ctypes.c_int, [ctypes.c_void_p]),
    "prelimina_session_reset": (ctypes.c_int, [ctypes.c_void_p]),
    "prelimina_session_advance_to": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_double, _c_uint32_p]),
    "prelimina_session_get_time": (
        ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
                       ctypes.POINTER(ctypes.c_double), _c_uint32_p]),
    "prelimina_session_get_surface_mesh": (ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(_SurfaceMesh)]),
    "prelimina_session_get_particle_positions": (
        ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(_ParticlePositions)]),
    "prelimina_session_save_state": (ctypes.c_int, [ctypes.c_void_p, _c_void_pp]),
    "prelimina_session_restore_state": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]),
    "prelimina_session_close_state_window": (ctypes.c_int, [ctypes.c_void_p]),
    "prelimina_state_info": (
        ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), _c_uint32_p,
                       ctypes.POINTER(ctypes.c_size_t)]),
    "prelimina_state_destroy": (None, [ctypes.c_void_p]),
    "prelimina_session_write_checkpoint": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]),
    "prelimina_session_load_checkpoint": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]),
    "prelimina_session_destroy": (None, [ctypes.c_void_p]),
}
# Not in the first libraries.
_OPTIONAL = {"prelimina_max_particles", "prelimina_first_start", "prelimina_compile_progress"}


def _load(lib_path: str) -> ctypes.CDLL:
    if sys.platform.startswith("linux"):
        # A library straight from its build tree can carry RUNPATHs that no
        # longer exist. Loading its siblings by path first (slang before sgl)
        # makes the loader reuse them by SONAME instead of searching.
        directory = os.path.dirname(os.path.abspath(lib_path))
        siblings = [n for n in os.listdir(directory)
                    if (n == "libsgl.so" or n.startswith("libslang-compiler.so."))
                    and not n.endswith(".dwarf")]
        for name in sorted(siblings, key=lambda n: (not n.startswith("libslang"), n)):
            ctypes.CDLL(os.path.join(directory, name), mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(lib_path)
    for name, (restype, argtypes) in _SIGNATURES.items():
        if name in _OPTIONAL and not hasattr(lib, name):
            continue
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes
    return lib


def _pointer(array: np.ndarray, pointer_type):
    return array.ctypes.data_as(pointer_type)


class Engine:
    """The methods the add-on may call (see ``METHODS``). Each returns a JSON
    value, or a pair of one and a dict of arrays. The arrays are views of
    buffers reused by the next readback."""

    METHODS = frozenset({
        "info", "validate", "create", "initialize", "reset", "advance_to", "get_time",
        "surface_mesh", "particles", "save_state", "state_info", "destroy_state",
        "restore_state", "close_state_window", "write_checkpoint", "load_checkpoint", "close"})

    def __init__(self, lib_path: str):
        self._lib = _load(lib_path)
        self._session = ctypes.c_void_p()
        self._states: dict[int, ctypes.c_void_p] = {}
        self._next_state = 0
        self._buffers: dict[str, np.ndarray] = {}

    def _check(self, status: int) -> None:
        if status != _OK:
            raise EngineError(status, self._lib.prelimina_last_error_code().decode("utf-8", "replace"),
                              self._lib.prelimina_last_error_message().decode("utf-8", "replace"))

    def info(self) -> dict:
        limited = hasattr(self._lib, "prelimina_max_particles")
        return {"api_version": self._lib.prelimina_api_version(),
                "version": self._lib.prelimina_version().decode("utf-8", "replace"),
                "max_particles": self._lib.prelimina_max_particles() if limited else 0,
                "first_start": self.first_start()}

    def first_start(self) -> bool:
        """Whether this engine has yet to run a step on this computer, and so
        still has its GPU programs to compile."""
        return hasattr(self._lib, "prelimina_first_start") and bool(self._lib.prelimina_first_start())

    def compiled_programs(self) -> int:
        """The one method that another thread may use during a call."""
        finished = ctypes.c_uint64()
        self._lib.prelimina_compile_progress(ctypes.byref(finished), None)
        return finished.value

    def validate(self, setup_json: str, base_path: str, backend: str) -> None:
        """Parse and check a setup without creating a GPU device."""
        session = ctypes.c_void_p()
        self._check(self._lib.prelimina_session_create_from_json(
            setup_json.encode("utf-8"), base_path.encode("utf-8"), b"flip",
            backend.encode("utf-8"), ctypes.byref(session)))
        self._lib.prelimina_session_destroy(session)

    def create(self, setup_path: str, backend: str) -> None:
        self._check(self._lib.prelimina_session_create_from_file(
            setup_path.encode("utf-8"), b"flip", backend.encode("utf-8"), ctypes.byref(self._session)))

    def initialize(self) -> None:
        self._check(self._lib.prelimina_session_initialize(self._session))

    def reset(self) -> None:
        self._check(self._lib.prelimina_session_reset(self._session))

    def advance_to(self, end_time: float) -> int:
        steps = ctypes.c_uint32()
        self._check(self._lib.prelimina_session_advance_to(self._session, end_time, ctypes.byref(steps)))
        return steps.value

    def get_time(self) -> list:
        t, dt, frame = ctypes.c_double(), ctypes.c_double(), ctypes.c_uint32()
        self._check(self._lib.prelimina_session_get_time(
            self._session, ctypes.byref(t), ctypes.byref(dt), ctypes.byref(frame)))
        return [t.value, dt.value, frame.value]

    def _read(self, function, struct_type, wanted: dict):
        """Fill one of the readback structs. ``wanted`` maps each requested
        array to (numpy dtype, pointer type, values per element, name of its
        element count). Every call extracts from the GPU, so the buffers are
        sized from the last frame and only outgrowing them (+25% headroom)
        costs a second call."""
        for attempt in range(2):
            query = struct_type()
            query.struct_size = ctypes.sizeof(query)
            for name, (dtype, pointer_type, _width, _count) in wanted.items():
                buffer = self._buffers.setdefault(name, np.empty(0, dtype))
                setattr(query, name, _pointer(buffer, pointer_type))
                setattr(query, f"{name}_capacity", buffer.size)
            status = function(self._session, ctypes.byref(query))
            sizes = {name: width * getattr(query, count)
                     for name, (_dtype, _pointer_type, width, count) in wanted.items()}
            if status == _BUFFER_TOO_SMALL and attempt == 0:
                for name, size in sizes.items():
                    if self._buffers[name].size < size:
                        self._buffers[name] = np.empty(size + size // 4, wanted[name][0])
                continue
            self._check(status)
            arrays = {name: self._buffers[name][:size] for name, size in sizes.items()}
            for name, (_dtype, _pointer_type, width, _count) in wanted.items():
                if width > 1:
                    arrays[name] = arrays[name].reshape(-1, width)
            return query, arrays
        raise AssertionError("unreachable")

    def surface_mesh(self, velocities: bool, normals: bool):
        """The free surface now. ``velocities`` also samples the grid velocity
        at every vertex (one more GPU pass)."""
        wanted = {"positions": (np.float32, _c_float_p, 3, "vertex_count"),
                  "indices": (np.uint32, _c_uint32_p, 1, "index_count")}
        if normals:
            wanted["normals"] = (np.float32, _c_float_p, 3, "vertex_count")
        if velocities:
            wanted["velocities"] = (np.float32, _c_float_p, 3, "vertex_count")
        mesh, arrays = self._read(self._lib.prelimina_session_get_surface_mesh, _SurfaceMesh, wanted)
        if mesh.struct_size < ctypes.sizeof(mesh):
            arrays.pop("velocities", None)
        return {"frame": mesh.frame, "time": mesh.time}, arrays

    def particles(self, motion: bool):
        """The live particles now: positions and, with ``motion``, velocities
        and ids (which need flip.diagnostics.particle_identity)."""
        wanted = {"positions": (np.float32, _c_float_p, 3, "count")}
        if motion:
            wanted["velocities"] = (np.float32, _c_float_p, 3, "count")
            wanted["ids"] = (np.uint64, _c_uint64_p, 1, "count")
        query, arrays = self._read(
            self._lib.prelimina_session_get_particle_positions, _ParticlePositions, wanted)
        if motion and query.struct_size < ctypes.sizeof(query):
            raise EngineError(-1, "library_too_old",
                              "this engine cannot read back particle velocities; spray needs a newer one")
        return {"frame": query.frame, "time": query.time}, arrays

    def save_state(self) -> int:
        handle = ctypes.c_void_p()
        self._check(self._lib.prelimina_session_save_state(self._session, ctypes.byref(handle)))
        self._next_state += 1
        self._states[self._next_state] = handle
        return self._next_state

    def state_info(self, state: int) -> list:
        t, frame, size = ctypes.c_double(), ctypes.c_uint32(), ctypes.c_size_t()
        self._check(self._lib.prelimina_state_info(
            self._states[state], ctypes.byref(t), ctypes.byref(frame), ctypes.byref(size)))
        return [t.value, frame.value, size.value]

    def destroy_state(self, state: int) -> None:
        handle = self._states.pop(state, None)
        if handle is not None:
            self._lib.prelimina_state_destroy(handle)

    def restore_state(self, state: int) -> None:
        self._check(self._lib.prelimina_session_restore_state(self._session, self._states[state]))

    def close_state_window(self) -> None:
        self._check(self._lib.prelimina_session_close_state_window(self._session))

    def write_checkpoint(self, path: str) -> None:
        self._check(self._lib.prelimina_session_write_checkpoint(self._session, path.encode("utf-8")))

    def load_checkpoint(self, path: str) -> None:
        self._check(self._lib.prelimina_session_load_checkpoint(self._session, path.encode("utf-8")))

    def close(self) -> None:
        for state in list(self._states):
            self.destroy_state(state)
        if self._session:
            self._lib.prelimina_session_destroy(self._session)
            self._session = ctypes.c_void_p()
