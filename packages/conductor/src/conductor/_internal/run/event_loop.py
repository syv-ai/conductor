"""``LoopCalls``, which makes the calls of ``async def`` nodes on an event loop.

The scheduler (``scheduler.py``) works on a thread, and a call of an ``async def`` node is a task on an event loop.
The scheduler starts such a call with ``LoopCalls.start`` and goes on. It hears back once the task is over, so it never
waits for one task alone.

Which loop it is depends on how the run was started. ``run.stream()`` and ``run.resume()`` use the loop of the code
that iterates or awaits them, so a node may use a client that was made there. ``run.resume_sync()`` is called from plain
code, so ``own_loop`` runs a loop for it on a thread of its own. On a thread, since the calling thread may be running a
loop already, as in a notebook.
"""

from __future__ import annotations

import asyncio
import contextlib
from asyncio import AbstractEventLoop, Task, TimerHandle
from asyncio import Event as AsyncioEvent
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import Future
from contextvars import Context
from threading import Thread
from typing import Any

#: How long a cancelled call may take to clean up, in seconds. After that the run goes on without it.
SECONDS_TO_CLEAN_UP = 5.0


class LoopCall:
    """One call that runs as a task on the loop. ``LoopCalls.start`` makes it, and any thread may ``cancel`` it."""

    def __init__(
        self,
        calls: LoopCalls,
        make: Callable[[], Coroutine[Any, Any, Any]],
        over: Callable[[Task[Any] | None], None],
    ) -> None:
        self._calls, self._make, self._over = calls, make, over
        self._task: Task[Any] | None = None
        #: When to stop waiting for a cancelled task to clean up. ``None`` until it is cancelled.
        self._too_long: TimerHandle | None = None

    def cancel(self) -> None:
        """Cancels the task, from any thread."""
        self._calls.on_loop(self.cancel_task)

    def start_task(self) -> None:
        """Starts the task. It runs on the loop."""
        self._task = asyncio.create_task(self._make())
        self._calls.going[self] = self._task
        self._task.add_done_callback(self._task_done)
        if self._calls.closed:
            self.cancel_task()

    def cancel_task(self) -> None:
        """Cancels the task if it is still going. It runs on the loop.

        A task is cancelled once. A second cancel, also after one of the loop's own as it shuts down, would cut short
        what the node does to clean up.
        """
        if (task := self._calls.going.get(self)) is None or self._too_long is not None:
            return
        if not task.cancelling():
            task.cancel()
        self._too_long = self._calls.loop.call_later(SECONDS_TO_CLEAN_UP, self._give_up)

    def _give_up(self) -> None:
        """The task was cancelled, and still runs after ``SECONDS_TO_CLEAN_UP``."""
        del self._calls.going[self]
        self._over(None)

    def _task_done(self, task: Task[Any]) -> None:
        if self._too_long is not None:
            self._too_long.cancel()
        self._calls.going.pop(self, None)
        self._over(task)


class LoopCalls:
    """Starts calls on one event loop, and cancels what is left of them when the run is over.

    Attributes:
        loop: The loop.
        going: The calls that are still going, each with its task. Only code on the loop touches it.
        closed: Whether ``close`` was called. A call that starts after that is cancelled before it begins.
    """

    def __init__(self, loop: AbstractEventLoop) -> None:
        self.loop = loop
        self.going: dict[LoopCall, Task[Any]] = {}
        self.closed = False

    def start(
        self,
        make: Callable[[], Coroutine[Any, Any, Any]],
        over: Callable[[Task[Any] | None], None],
        variables: Context,
    ) -> LoopCall:
        """Starts a call as a task on the loop, from any thread.

        Args:
            make: Makes the coroutine to run.
            over: Called on the loop once the task is done, with the task. It is called with ``None`` first for a task
                that was cancelled and hasn't cleaned up within ``SECONDS_TO_CLEAN_UP``. It is never called if the
                loop closes first, so whoever waits for it looks at ``loop.is_closed()`` too.
            variables: The context variables the task sees. It gets a copy.
        """
        call = LoopCall(self, make, over)
        self.on_loop(call.start_task, variables)
        return call

    def on_loop(self, action: Callable[[], None], variables: Context | None = None) -> None:
        """Runs ``action`` on the loop soon, from any thread. It does nothing once the loop has closed."""
        with contextlib.suppress(RuntimeError):
            self.loop.call_soon_threadsafe(action, context=variables)

    async def close(self) -> None:
        """Cancels every call still going, and waits until they have cleaned up, for ``SECONDS_TO_CLEAN_UP`` at most."""
        self.closed = True
        for call in list(self.going):
            call.cancel_task()
        if self.going:
            await asyncio.wait(self.going.values(), timeout=SECONDS_TO_CLEAN_UP)


@contextlib.contextmanager
def own_loop() -> Iterator[LoopCalls]:
    """Runs an event loop on a thread of its own while the ``with`` block goes on.

    It is a daemon thread, so a task that never ends doesn't keep the process from exiting.
    """
    started: Future[tuple[LoopCalls, AsyncioEvent]] = Future()

    async def until_the_block_ends() -> None:
        calls, block_ended = LoopCalls(asyncio.get_running_loop()), AsyncioEvent()
        started.set_result((calls, block_ended))
        await block_ended.wait()
        await calls.close()

    thread = Thread(
        target=lambda: asyncio.run(until_the_block_ends()), name="conductor-loop", daemon=True
    )
    thread.start()
    calls, block_ended = started.result()
    try:
        yield calls
    finally:
        calls.on_loop(block_ended.set)
        # asyncio.run ends what the nodes left behind on the loop, such as a task nobody awaited
        thread.join(SECONDS_TO_CLEAN_UP)
