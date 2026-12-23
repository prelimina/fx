# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: MIT
"""Messages between the add-on and the engine host, over a pair of pipes.

One message: a little-endian uint32 with the length of a JSON object, that
object, and then the raw bytes of the arrays its ``arrays`` member lists as
``[name, dtype, shape]``, in that order.

A request has ``method`` and ``arguments``; its reply has ``result``, or
``error`` with ``status``, ``code`` and ``message``. Before the reply can come
messages with only ``progress``: how many GPU programs the engine has compiled
since the host started.
"""

from __future__ import annotations

import json
import struct

import numpy as np

_LENGTH = struct.Struct("<I")


def write(stream, message: dict, arrays: dict | None = None) -> None:
    arrays = {name: np.ascontiguousarray(a) for name, a in (arrays or {}).items()}
    header = json.dumps({**message, "arrays": [[name, a.dtype.str, a.shape]
                                               for name, a in arrays.items()]}).encode("utf-8")
    stream.write(_LENGTH.pack(len(header)))
    stream.write(header)
    for a in arrays.values():
        if a.size:
            stream.write(a.data)
    stream.flush()


def _fill(stream, buffer) -> None:
    view = memoryview(buffer)
    while len(view):
        n = stream.readinto(view)
        if not n:
            raise EOFError("the other side closed the pipe")
        view = view[n:]


def read(stream) -> tuple[dict, dict]:
    """(message, arrays); raises EOFError when the other side is gone."""
    length = bytearray(_LENGTH.size)
    _fill(stream, length)
    header = bytearray(_LENGTH.unpack(length)[0])
    _fill(stream, header)
    message = json.loads(header)
    arrays = {}
    for name, dtype, shape in message.pop("arrays"):
        a = np.empty(shape, dtype)
        if a.size:
            _fill(stream, a.data.cast("B"))
        arrays[name] = a
    return message, arrays
