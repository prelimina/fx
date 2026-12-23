# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A dedicated thread that owns one ``bridge.Session``.

The engine answers one call at a time, so every call on a session (create,
initialize, advance, readback, snapshots, close) runs on this worker.
Blender's main thread submits work and picks up results; it never touches the
session, so the UI keeps running while the solver advances.

No ``bpy`` here: the worker must never touch Blender data.
"""

from __future__ import annotations

import queue
import threading
from concurrent.futures import Future
from typing import Callable

from . import bridge

_STOP = object()


class SessionWorker:
    """Owns a session created by ``factory()`` on its own thread.

    ``submit(fn)`` runs ``fn(session)`` on the worker, in submission
    order, and returns a ``Future``. ``close()`` destroys the session on
    the worker and joins the thread. If the factory raises, the first
    ``submit``'s future and ``ready`` carry the error.
    """

    def __init__(self, factory: Callable[[], bridge.Session], name: str = "liquidizer-session"):
        self.session: bridge.Session | None = None
        self.ready: Future = Future()
        self._queue: queue.Queue = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(target=self._run, args=(factory,), name=name, daemon=True)
        self._thread.start()

    def _run(self, factory) -> None:
        try:
            self.session = factory()
        except BaseException as exc:  # noqa: BLE001 - reported to the caller
            self.ready.set_exception(exc)
        else:
            self.ready.set_result(self.session)
        while True:
            item = self._queue.get()
            if item is _STOP:
                break
            fn, future = item
            if not future.set_running_or_notify_cancel():
                continue
            if self.session is None:
                future.set_exception(RuntimeError("Liquidizer session was not created"))
                continue
            try:
                future.set_result(fn(self.session))
            except BaseException as exc:  # noqa: BLE001 - reported to the caller
                future.set_exception(exc)
        if self.session is not None:
            self.session.close()
            self.session = None

    def submit(self, fn: Callable[[bridge.Session], object]) -> Future:
        if self._closed:
            raise RuntimeError("Liquidizer session worker is closed")
        future: Future = Future()
        self._queue.put((fn, future))
        return future

    def call(self, fn: Callable[[bridge.Session], object], timeout: float | None = None):
        """Run ``fn(session)`` on the worker and wait for its result."""
        return self.submit(fn).result(timeout)

    def on_worker_thread(self) -> bool:
        return threading.current_thread() is self._thread

    def close(self) -> None:
        """Finish queued work, destroy the session on the worker, join.
        Blocks until the call in progress (at most one solver chunk) ends."""
        if self._closed:
            return
        self._closed = True
        self._queue.put(_STOP)
        if not self.on_worker_thread():
            self._thread.join()
