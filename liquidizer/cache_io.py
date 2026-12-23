# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-frame surface-mesh cache: binary frame files plus a JSON index.

numpy + ``json``, no ``bpy``. Frame files hold one extracted mesh in
solver coordinates; the meta file records which frames exist and the setup
they were baked from. Playback converts to Blender coordinates on load
(see ``playback``).

Layout (little endian): header, positions (3 float32 per vertex), normals
(same, only with FLAG_HAS_NORMALS), indices (uint32 flat triangle list),
velocities (3 float32 per vertex, m/s, only with FLAG_HAS_VELOCITIES; files
written before velocities existed simply lack the flag).
Arrays are read and written whole, never per vertex.
"""

from __future__ import annotations

import json
import os
import struct
import threading
import time
from dataclasses import dataclass, field

import numpy as np

try:
    from . import spray
except ImportError:  # imported as a plain module by the unit tests
    import spray

MAGIC = b"PREL1\x00\x00\x00"
_HEADER = struct.Struct("<8siIII")  # magic, frame, vertex_count, index_count, flags
FLAG_HAS_NORMALS = 1
FLAG_HAS_VELOCITIES = 2
_KNOWN_FLAGS = FLAG_HAS_NORMALS | FLAG_HAS_VELOCITIES
SPRAY_MAGIC = b"PRELSPR2"
_SPRAY_MAGIC_1 = b"PRELSPR1"  # still read: without RECORD's fall and unfallen
META_NAME = "meta.json"


def _empty_vec3() -> np.ndarray:
    return np.empty((0, 3), np.float32)


def _empty_indices() -> np.ndarray:
    return np.empty(0, np.uint32)


@dataclass(frozen=True)
class FrameMesh:
    """positions/normals/velocities: (n, 3) float32 (normals and velocities
    may be (0, 3)); indices: flat uint32 triangle list."""
    frame: int
    positions: np.ndarray = field(default_factory=_empty_vec3)
    normals: np.ndarray = field(default_factory=_empty_vec3)
    indices: np.ndarray = field(default_factory=_empty_indices)
    velocities: np.ndarray = field(default_factory=_empty_vec3)


def frame_filename(frame: int) -> str:
    return f"frame_{frame:06d}.bin"


def _vec3(values) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(values, "<f4").reshape(-1, 3))


def write_frame(path: str, frame: int, positions, normals, indices, velocities=()) -> None:
    """Write one frame. Positions/normals/velocities are (n, 3) arrays or
    sequences of 3-tuples in solver coordinates (normals and velocities may
    be empty); indices is a flat triangle list."""
    positions = _vec3(positions)
    normals = _vec3(normals)
    velocities = _vec3(velocities)
    if len(velocities) not in (0, len(positions)):
        raise ValueError("velocities must be empty or match positions")
    indices = np.ascontiguousarray(np.asarray(indices, "<u4").ravel())
    if len(normals) not in (0, len(positions)):
        raise ValueError("normals must be empty or match positions")
    if len(indices) % 3 != 0:
        raise ValueError("indices must be a multiple of 3")
    if len(indices) and int(indices.max()) >= len(positions):
        raise ValueError("index out of range for positions")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        flags = ((FLAG_HAS_NORMALS if len(normals) else 0)
                 | (FLAG_HAS_VELOCITIES if len(velocities) else 0))
        fh.write(_HEADER.pack(MAGIC, frame, len(positions), len(indices), flags))
        fh.write(positions.tobytes())
        if len(normals):
            fh.write(normals.tobytes())
        fh.write(indices.tobytes())
        if len(velocities):
            fh.write(velocities.tobytes())


def _read_array(fh, count: int, dtype: str, path: str) -> np.ndarray:
    nbytes = count * np.dtype(dtype).itemsize
    data = fh.read(nbytes)
    if len(data) != nbytes:
        raise ValueError(f"{path}: truncated frame data")
    return np.frombuffer(data, dtype=dtype)


def read_frame(path: str) -> FrameMesh:
    with open(path, "rb") as fh:
        header = fh.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError(f"{path}: truncated header")
        magic, frame, vertex_count, index_count, flags = _HEADER.unpack(header)
        if magic != MAGIC:
            raise ValueError(f"{path}: not a Liquidizer cache frame (bad magic)")
        if flags & ~_KNOWN_FLAGS or index_count % 3:
            raise ValueError(f"{path}: invalid frame flags or triangle count")
        vec3_blocks = 1 + bool(flags & FLAG_HAS_NORMALS) + bool(flags & FLAG_HAS_VELOCITIES)
        expected_size = _HEADER.size + 12 * vertex_count * vec3_blocks + 4 * index_count
        if os.fstat(fh.fileno()).st_size != expected_size:
            raise ValueError(f"{path}: invalid frame size")
        positions = _read_array(fh, 3 * vertex_count, "<f4", path).reshape(-1, 3)
        normals = (_read_array(fh, 3 * vertex_count, "<f4", path).reshape(-1, 3)
                   if flags & FLAG_HAS_NORMALS else _empty_vec3())
        indices = _read_array(fh, index_count, "<u4", path)
        velocities = (_read_array(fh, 3 * vertex_count, "<f4", path).reshape(-1, 3)
                      if flags & FLAG_HAS_VELOCITIES else _empty_vec3())
        if len(indices) and int(indices.max()) >= vertex_count:
            raise ValueError(f"{path}: index out of range for positions")
    # Native dtype, writable copies (frombuffer views are read-only).
    return FrameMesh(frame=frame, positions=positions.astype(np.float32),
                     normals=normals.astype(np.float32), indices=indices.astype(np.uint32),
                     velocities=velocities.astype(np.float32))


# The UI reads the index on every panel redraw while the bake thread
# rewrites it. Windows denies both sides when they overlap, so they take turns.
_meta_lock = threading.Lock()
_LOCKED_FILE_TIMEOUT_S = 2.0


def _retry_while_locked(operation) -> None:
    """Windows refuses to rename over or delete a file that anything has
    open (a playback read, a virus scanner, a sync client); wait it out."""
    deadline = time.monotonic() + _LOCKED_FILE_TIMEOUT_S
    while True:
        try:
            operation()
            return
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
        time.sleep(0.01)


def replace_file(source: str, target: str) -> None:
    """``os.replace`` that waits for a briefly open ``target``."""
    _retry_while_locked(lambda: os.replace(source, target))


def remove_file(path: str) -> None:
    """``os.remove`` that waits for a briefly open ``path``."""
    _retry_while_locked(lambda: os.remove(path))


def spray_filename(frame: int) -> str:
    return f"frame_{frame:06d}.spray.bin"


def write_spray(path: str, records: np.ndarray) -> None:
    """Write one frame's ``spray.RECORD`` array."""
    with open(path, "wb") as fh:
        fh.write(SPRAY_MAGIC + struct.pack("<I", len(records)))
        fh.write(records.astype(spray.RECORD).tobytes())


def read_spray(path: str) -> np.ndarray:
    with open(path, "rb") as fh:
        data = fh.read()
    head = len(SPRAY_MAGIC) + 4
    dtype = {SPRAY_MAGIC: spray.RECORD, _SPRAY_MAGIC_1: spray.RECORD_1}.get(data[:len(SPRAY_MAGIC)])
    if dtype is None or len(data) < head:
        raise ValueError(f"{path}: not a Liquidizer spray frame")
    count = struct.unpack_from("<I", data, len(SPRAY_MAGIC))[0]
    if len(data) != head + count * dtype.itemsize:
        raise ValueError(f"{path}: invalid spray frame size")
    records = np.frombuffer(data, dtype, offset=head)
    if dtype is spray.RECORD:
        return records
    out = np.zeros(count, spray.RECORD)
    for name in dtype.names:
        out[name] = records[name]
    return out


def write_meta(cache_dir: str, meta: dict) -> str:
    """Write the index atomically (temp file + rename): it is rewritten
    after every baked frame, and a crash must never leave it half written."""
    path = os.path.join(cache_dir, META_NAME)
    os.makedirs(cache_dir, exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")

    def publish() -> None:
        with _meta_lock:
            os.replace(path + ".tmp", path)

    _retry_while_locked(publish)
    return path


def read_meta(path: str) -> dict:
    with _meta_lock, open(path, encoding="utf-8") as fh:
        meta = json.load(fh)
    if not isinstance(meta, dict) or not isinstance(meta.get("frames", []), list):
        raise ValueError(f"{path}: invalid cache index")
    return meta
