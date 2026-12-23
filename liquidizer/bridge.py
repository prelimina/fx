# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The add-on's side of the engine.

The engine is a program of its own (``host/main.py``, which loads the engine
library) that this module starts and talks to over pipes. It never runs inside
Blender: if it or the GPU driver crashes, Blender reports an error and goes on.

No ``bpy`` here.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from .host import wire

LIBRARY_NAME = {"win32": "liquidizer_engine.dll", "darwin": "libliquidizer_engine.dylib"}.get(
    sys.platform, "libliquidizer_engine.so")
# The GPU backend the add-on is tested with on each platform.
DEFAULT_BACKEND = "metal" if sys.platform == "darwin" else "vulkan"
HOST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "host", "main.py")
LIMIT_URL = "https://github.com/prelimina/fx#alpha"
# Most particles the engine runs, 0 for no limit; None until it first starts.
particle_limit: int | None = None
# While an engine works on its first start on this computer; else None. Read by the
# user interface.
first_start: "FirstStart | None" = None
# Closing the GPU device takes well under a second; a hung driver never ends.
_EXIT_TIMEOUT_S = 20.0


class BridgeError(RuntimeError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"[{code}] {message} (status {status})")
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class BridgeResult:
    ok: bool
    status: int
    error_code: str = ""
    error_message: str = ""
    engine_version: str = ""


def _empty_vec3() -> np.ndarray:
    return np.empty((0, 3), np.float32)


def _empty_indices() -> np.ndarray:
    return np.empty(0, np.uint32)


@dataclass(frozen=True)
class SurfaceMesh:
    """Solver coordinates (metres): positions/normals are (n, 3) float32,
    indices a flat uint32 triangle list; velocities (n, 3) m/s when
    requested and supported by the engine, else (0, 3)."""
    frame: int
    time: float
    positions: np.ndarray = field(default_factory=_empty_vec3)
    normals: np.ndarray = field(default_factory=_empty_vec3)
    indices: np.ndarray = field(default_factory=_empty_indices)
    velocities: np.ndarray = field(default_factory=_empty_vec3)


@dataclass(frozen=True)
class ParticlePositions:
    """Solver coordinates (metres): (n, 3) float32 positions."""
    frame: int
    time: float
    positions: np.ndarray = field(default_factory=_empty_vec3)


class FirstStart:
    """How far the engine's first start on a computer is: it compiles its GPU
    programs until the first step is done."""

    # (programs compiled, share of the time) of a small dam break: 45 s on a
    # desktop. The first two stages load the solver's modules and compile
    # nothing for 10 s and more.
    STAGES = ((0, 0.0), (10, 0.3), (30, 0.65), (120, 0.78), (200, 0.85), (270, 0.9), (330, 0.95), (400, 0.99))

    def __init__(self):
        self._stage = 0
        self._since = time.monotonic()

    def compiled(self, programs: int) -> None:
        stage = sum(programs >= count for count, _share in self.STAGES) - 1
        if stage > self._stage:
            self._stage, self._since = stage, time.monotonic()

    @property
    def share(self) -> float:
        """0 to 1, never falling. Within a stage it moves with the time, ever
        slower towards the next."""
        stage, since = self._stage, self._since
        low, high = self.STAGES[stage][1], self.STAGES[min(stage + 1, len(self.STAGES) - 1)][1]
        return low + (high - low) * (1.0 - math.exp((since - time.monotonic()) / 6.0))


def _creation_flags() -> int:
    """Windows: share Blender's console if it has one (the engine logs there),
    and never open a new one."""
    if sys.platform != "win32":
        return 0
    import ctypes
    return 0 if ctypes.windll.kernel32.GetConsoleWindow() else subprocess.CREATE_NO_WINDOW


class _Host:
    """A running engine host. Not thread-safe: one owner at a time."""

    def __init__(self, lib_path: str, simulates: bool = False):
        self._first_start: FirstStart | None = None
        global particle_limit
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"Liquidizer engine not found: {lib_path}")
        # Inside Blender sys.executable is the bundled Python, not Blender.
        self.process = subprocess.Popen(
            [sys.executable, "-I", HOST, os.path.abspath(lib_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=_creation_flags())
        try:
            self.info = self.call("info")
            particle_limit = self.info["max_particles"]
            if self.info["first_start"] and simulates:
                self._first_start = FirstStart()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> "_Host":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def exchange(self, method: str, **arguments) -> tuple[object, dict]:
        """(result, arrays) of one engine call."""
        global first_start
        if self._first_start is None:
            return self._exchange(method, arguments)
        first_start = self._first_start
        try:
            result = self._exchange(method, arguments)
        finally:
            first_start = None
        if method == "advance_to":
            self._first_start = None
        return result

    def _exchange(self, method: str, arguments: dict) -> tuple[object, dict]:
        try:
            wire.write(self.process.stdin, {"method": method, "arguments": arguments})
            while "progress" in (message := wire.read(self.process.stdout))[0]:
                if self._first_start is not None:
                    self._first_start.compiled(message[0]["progress"])
            reply, arrays = message
        except (OSError, EOFError, ValueError) as exc:
            try:
                code = self.process.wait(_EXIT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                self.process.kill()
                code = self.process.wait()
            raise BridgeError(-1, "engine_stopped", f"the engine stopped unexpectedly during {method} "
                              f"(exit code {code}); see the system console for its log") from exc
        if "error" in reply:
            raise self._error(method, **reply["error"])
        return reply["result"], arrays

    def call(self, method: str, **arguments):
        return self.exchange(method, **arguments)[0]

    def _error(self, method: str, status: int, code: str, message: str) -> BridgeError:
        # The setups we write allow a completely full domain, so the only
        # particle ceiling a scene can hit is the engine's own.
        limit = getattr(self, "info", {}).get("max_particles", 0)
        if limit and "max_particles" in message:
            return BridgeError(status, "particle_limit", f"this scene needs more than {limit:,} particles, "
                               "the most Liquidizer runs for now; lower the resolution or use less liquid")
        return BridgeError(status, code, f"{method}: {message}")

    def close(self) -> None:
        """End the host, waiting for it to release the GPU."""
        for pipe in (self.process.stdin, self.process.stdout):
            try:
                pipe.close()
            except OSError:
                pass  # it is gone already
        try:
            self.process.wait(_EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class Bridge:
    """Validation only: parses a setup without a GPU device."""

    def __init__(self, lib_path: str):
        self.lib_path = lib_path

    def validate_setup(self, setup_json: str, base_path: str | None,
                       backend: str = DEFAULT_BACKEND) -> BridgeResult:
        with _Host(self.lib_path) as host:
            version = host.info["version"]
            try:
                host.call("validate", setup_json=setup_json, base_path=base_path or "", backend=backend)
            except BridgeError as exc:
                return BridgeResult(False, exc.status, exc.code, exc.message, version)
            return BridgeResult(True, 0, engine_version=version)


class State:
    """An in-memory snapshot from ``Session.save_state``. Destroyed by
    ``Session.close``; do not use after the owning session closes."""

    def __init__(self, host: _Host, key: int):
        self._host = host
        self._key = key

    def info(self) -> tuple[float, int, int]:
        """(time [s], solver frame, size [bytes])."""
        return tuple(self._host.call("state_info", state=self._key))

    def destroy(self) -> None:
        self._host.call("destroy_state", state=self._key)


class Session:
    """A live simulation of a setup file, in an engine host of its own; use as
    a context manager so the GPU is always released."""

    def __init__(self, lib_path: str, setup_path: str, backend: str = DEFAULT_BACKEND):
        self.setup_path = setup_path
        self.backend = backend
        self.host: _Host | None = _Host(lib_path, simulates=True)
        try:
            self.host.call("create", setup_path=setup_path, backend=backend)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        host, self.host = self.host, None
        if host is not None:
            host.close()

    def save_state(self) -> State:
        """Snapshot the complete state in memory (checkpoint + held
        inputs). Raises BridgeError with code ``state_unsupported`` when
        the solver/setup has no restart checkpoints."""
        return State(self.host, self.host.call("save_state"))

    def discard_state(self, state: State) -> None:
        """Free one snapshot now instead of at ``close``."""
        state.destroy()

    def restore_state(self, state: State) -> None:
        self.host.call("restore_state", state=state._key)

    def close_state_window(self) -> None:
        self.host.call("close_state_window")

    def write_checkpoint(self, path: str) -> None:
        """Restart checkpoint of the complete state, on disk."""
        self.host.call("write_checkpoint", path=path)

    def load_checkpoint(self, path: str) -> None:
        """Restore a checkpoint written by ``write_checkpoint`` (after
        ``initialize``)."""
        self.host.call("load_checkpoint", path=path)

    def initialize(self) -> None:
        self.host.call("initialize")

    def reset(self) -> None:
        self.host.call("reset")

    def advance_to(self, end_time: float) -> int:
        return self.host.call("advance_to", end_time=float(end_time))

    def get_time(self) -> tuple[float, float, int]:
        return tuple(self.host.call("get_time"))

    def surface_mesh(self, velocities: bool = False, normals: bool = True) -> SurfaceMesh:
        """Current free-surface mesh. Call once per output frame, never per
        substep: each call extracts it on the GPU. ``velocities`` also samples
        the grid velocity at each vertex (one extra GPU pass), for motion
        blur; ``normals=False`` skips the normals (Blender computes its own)."""
        mesh, arrays = self.host.exchange("surface_mesh", velocities=velocities, normals=normals)
        return SurfaceMesh(frame=mesh["frame"], time=mesh["time"], **arrays)

    def particle_positions(self) -> ParticlePositions:
        """Current particle positions. Call once per output frame, after
        advancing, never per substep."""
        query, arrays = self.host.exchange("particles", motion=False)
        return ParticlePositions(frame=query["frame"], time=query["time"], **arrays)

    def particle_motion(self):
        """(positions, velocities, ids) of the live particles: (n, 3) float32
        metres and m/s, and uint64 ids that follow a particle through
        reordering. The setup needs ``flip.diagnostics.particle_identity``."""
        _query, arrays = self.host.exchange("particles", motion=True)
        return arrays["positions"], arrays["velocities"], arrays["ids"]


def find_library(explicit: str = "") -> str:
    """Resolve the engine library: explicit path, $LIQUIDIZER_ENGINE, then the
    ``lib/`` folder that comes with the packaged add-on."""
    bundled = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib", LIBRARY_NAME)
    for path in (explicit, os.environ.get("LIQUIDIZER_ENGINE", ""), bundled):
        if path:
            path = os.path.abspath(os.path.expanduser(path))
            if os.path.isfile(path):
                return path
    raise FileNotFoundError(
        "The Liquidizer engine is missing. Install a packaged release of the add-on, which "
        "includes it, or set the path of " + LIBRARY_NAME + " in the add-on preferences.")
