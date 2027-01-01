"""``watched``, which wakes a run once a flag it can only read is set.

A run that waits sleeps until it has news. Most news comes by itself: a call that is over puts what it gave on the run's
queue, and a timer says when it is due. But nothing tells a run that its host has set a ``threading.Event``, or that
an event loop has closed. Each of those is a flag that can only be read, again and again.

So one thread reads them, for every run that is streamed or awaited, and wakes the run whose flag is set. A run that
waits costs that thread a read of its flags, and doesn't wake. The thread is there only while a run has flags to read.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import time
from collections.abc import Callable, Iterator, Sequence
from threading import Lock, Thread

#: How long the thread sleeps between two reads of the flags, in seconds. A flag is seen about this soon.
SECONDS_BETWEEN_READS = 0.05


class _Watch:
    """The flags of one run, and how to wake it. They are read with the context variables of the thread that makes this."""

    def __init__(self, flags: Sequence[Callable[[], bool]], wake: Callable[[], None]) -> None:
        self._flags, self._wake = flags, wake
        self._variables = contextvars.copy_context()

    def read(self) -> None:
        """Wakes the run if one of its flags is set.

        A host's own subclass of an event may raise as it is read, a ``CancelledError`` too. The run is woken then. It
        reads the flag itself and raises what that raises, so the fault stays with the run whose flag it is.
        """
        try:
            is_set = any(self._variables.run(flag) for flag in self._flags)
        except BaseException:  # noqa: BLE001  the run that is woken raises it
            is_set = True
        if is_set:
            self._wake()


class _FlagReader:
    """Reads the flags of every run that is going, on one thread.

    The thread starts with the first watch, and ends at the first read that finds none left. So runs made one after
    the other share it.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._watches: set[_Watch] = set()
        self._thread: Thread | None = None

    def add(self, watch: _Watch) -> None:
        """Reads the flags of ``watch`` from now on."""
        with self._lock:
            self._watches.add(watch)
            if self._thread is None:
                thread = Thread(target=self._read_flags, name="conductor-flags", daemon=True)
                thread.start()
                self._thread = thread

    def remove(self, watch: _Watch) -> None:
        """Reads the flags of ``watch`` no more."""
        with self._lock:
            self._watches.discard(watch)

    def _read_flags(self) -> None:
        """Runs on the thread."""
        while True:
            time.sleep(SECONDS_BETWEEN_READS)
            # in a function of its own, so nothing of a run is kept while this sleeps
            if not self._read_once():
                return

    def _read_once(self) -> bool:
        """Reads every flag once. Returns whether there was any to read, and if not, the thread ends."""
        with self._lock:
            watches = list(self._watches)
            if not watches:
                self._thread = None
                return False
        for watch in watches:
            watch.read()
        return True


#: The reader of each process, by its id. A process made by a fork has its parent's reader, without the thread and
#: perhaps with the lock held. So it makes one of its own.
_READERS: dict[int, _FlagReader] = {}


@contextlib.contextmanager
def watched(flags: Sequence[Callable[[], bool]], wake: Callable[[], None]) -> Iterator[None]:
    """Calls ``wake`` while one of ``flags`` is set, for as long as the ``with`` block runs.

    It is called again at each read that finds one set, so what comes up after the first is seen too.

    Args:
        flags: Each returns whether it is set, such as ``loop.is_closed``.
        wake: Wakes the run. It is called on another thread, and must be quick.
    """
    reader, watch = _READERS.setdefault(os.getpid(), _FlagReader()), _Watch(flags, wake)
    try:
        reader.add(watch)
        yield
    finally:
        reader.remove(watch)
