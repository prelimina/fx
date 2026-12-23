# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: MIT
"""The engine host: a program of its own that runs the simulation engine.

    python main.py ENGINE_LIBRARY

Started by the add-on (``liquidizer/bridge.py``) with Blender's bundled
Python. It answers requests from its standard input on its standard output
(see ``wire.py``), one at a time, and ends when the input closes, so it never
outlives Blender. Nothing here uses Blender.
"""

import os
import sys
import threading

REPORT_S = 0.2


def report(engine, send, done: threading.Event) -> None:
    """Thread, during a call: send the number of compiled GPU programs whenever
    it moved, until ``done``. The reply is only written after this has ended."""
    last = 0
    while not done.wait(REPORT_S):
        now = engine.compiled_programs()
        if now != last:
            last = now
            try:
                send({"progress": now})
            except OSError:
                return  # Blender is gone; the main thread finds out


def main() -> None:
    # Keep the reply pipe to ourselves: the engine and its GPU driver may print,
    # and what they print belongs with the log on standard error.
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    requests = sys.stdin.buffer
    # Python runs isolated (-I), which leaves this folder off the path. Last,
    # so that nothing here can hide a standard module.
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    import engine
    import wire

    loaded = None
    while True:
        try:
            request, _arrays = wire.read(requests)
        except EOFError:
            break
        arrays = None
        try:
            if loaded is None:
                loaded = engine.Engine(sys.argv[1])
            if request["method"] not in engine.Engine.METHODS:
                raise ValueError(f"unknown method {request['method']!r}")
            method = getattr(loaded, request["method"])
            if loaded.first_start():
                done = threading.Event()
                reporter = threading.Thread(target=report, args=(loaded, lambda m: wire.write(replies, m), done))
                reporter.start()
                try:
                    result = method(**request["arguments"])
                finally:
                    done.set()
                    reporter.join()
            else:
                result = method(**request["arguments"])
            if isinstance(result, tuple):
                result, arrays = result
            reply = {"result": result}
        except engine.EngineError as exc:
            reply = {"error": {"status": exc.status, "code": exc.code, "message": str(exc)}}
        except Exception as exc:  # noqa: BLE001 - reported to the add-on
            reply = {"error": {"status": -1, "code": "host_error", "message": f"{type(exc).__name__}: {exc}"}}
        wire.write(replies, reply, arrays)
    if loaded is not None:
        loaded.close()
    sys.stderr.flush()
    # Skip the interpreter's and the libraries' teardown: the session and its
    # GPU device are already closed, and some drivers hang when unloaded.
    os._exit(0)


if __name__ == "__main__":
    main()
