"""``LoopCalls``, which makes the calls of ``async def`` nodes on an event loop.

The scheduler (``scheduler.py``) works on a thread, and a call of an ``async def`` node is a task on an event loop.
The scheduler starts such a call with ``LoopCalls.start`` and goes on. It hears back once the task is over, so it never
waits for one task alone.

Which loop it is depends on how the run was started. ``run.stream()`` and ``run.resume()`` use the loop of the code
that iterates or awaits them, so a node may use a client that was made there. ``run.resume_sync()`` is called from plain
code, so ``run_on_own_loop`` awaits the run there on a loop of its own. That loop is on another thread, since the calling
thread may be running one already, as in a notebook.
"""

from __future__ import annotations

import asyncio
import contextlib
from asyncio import AbstractEventLoop, Runner, Task, TimerHandle
from asyncio import Event as AsyncioEvent
from collections.abc import Callable, Coroutine
from concurrent.futures import Future, wait
from contextvars import Context, copy_context
from queue import Empty, Queue
from threading import Thread
from typing import Any, cast

#: How long a cancelled call may take to clean up, in seconds. After that the run goes on without it.
SECONDS_TO_CLEAN_UP = 5.0


class LoopCall:
    """One call that runs as a task on the loop. ``LoopCalls.start`` makes it, and any thread may ``cancel`` it.

    Whoever starts a call keeps this, and ``make`` and ``over`` keep whoever starts it. So each is let go once it was
    called, and nothing is kept until the garbage collector runs.
    """

    def __init__(
        self,
        calls: LoopCalls,
        make: Callable[[], Coroutine[Any, Any, Any]],
        over: Callable[[Task[Any] | None], None],
    ) -> None:
        self._calls, self._make, self._over = calls, make, over
        #: When to stop waiting for a cancelled task to clean up. ``None`` until it is cancelled.
        self._too_long: TimerHandle | None = None

    def cancel(self) -> None:
        """Cancels the task, from any thread."""
        self._calls.on_loop(self.cancel_task)

    def start_task(self) -> None:
        """Starts the task. It runs on the loop."""
        task = asyncio.create_task(self._make())
        del self._make
        self._calls.going[self] = task
        task.add_done_callback(self._task_done)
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
        self._calls.leave(self)
        self._over(None)

    def _task_done(self, task: Task[Any]) -> None:
        if self._too_long is not None:
            self._too_long.cancel()
        self._calls.leave(self)
        over = self._over
        del self._over
        over(task)


class LoopCalls:
    """Starts calls on one event loop, and cancels what is left of them when the run is over.

    Attributes:
        loop: The loop.
        going: The calls that are still waited for, each with its task. Only code on the loop touches it.
        closed: Whether ``close`` was called. A call that starts after that is cancelled before it begins.
    """

    def __init__(self, loop: AbstractEventLoop) -> None:
        self.loop = loop
        self.going: dict[LoopCall, Task[Any]] = {}
        self.closed = False
        #: Set once ``close`` was called and no call is waited for any more.
        self._over = AsyncioEvent()

    def leave(self, call: LoopCall) -> None:
        """``call`` is over, or was given up on, so it isn't waited for any more. It runs on the loop."""
        self.going.pop(call, None)
        if self.closed and not self.going:
            self._over.set()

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
        """Cancels every call still going, and waits until they have cleaned up.

        Each has ``SECONDS_TO_CLEAN_UP`` from when it was cancelled, which may have been before this.
        """
        self.closed = True
        for call in list(self.going):
            call.cancel_task()
        if self.going:
            await self._over.wait()


def run_on_own_loop[T](main: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Runs a coroutine on an event loop made for it, on a thread of its own, and returns or raises what it does.

    It returns as soon as the coroutine is over, and waits for nothing the nodes left behind on the loop, such as a task
    nobody awaited or work in the loop's thread pool. The loop's thread then cancels such a task, lets it clean up and
    closes the loop, for as long as the process goes on. It is a daemon thread, so a process that ends meanwhile, as a script
    whose last line is ``run_sync``, cuts the task off in the middle of its clean-up, or before it.

    When this thread is interrupted, on a Ctrl-C, the coroutine is cancelled first, and has ``SECONDS_TO_CLEAN_UP``.

    Args:
        main: Makes the coroutine. It is called on the loop, and sees a copy of this thread's context variables.
    """
    started: Future[Task[None]] = Future()
    # What the coroutine returned or raised. An exception keeps every frame it went through, and those frames keep this
    # queue. Taken out of it, the exception isn't kept by itself.
    over: Queue[tuple[T | None, BaseException | None]] = Queue()

    async def run_main() -> None:
        task = asyncio.current_task()
        assert task is not None
        started.set_result(task)
        try:
            over.put((await main(), None))
        except BaseException as error:  # noqa: BLE001  raised on the thread that called
            over.put((None, error))

    def run_loop() -> None:
        try:
            with Runner() as runner:
                runner.run(run_main())
        except BaseException as error:  # noqa: BLE001  such as a loop that can't be made
            over.put((None, error))

    thread = Thread(target=copy_context().run, args=(run_loop,), name="conductor-loop", daemon=True)
    ended = None
    try:
        thread.start()  # the loop may be running before this returns, so an interrupt in it cancels too
        # a thread that waits without an end can't always be interrupted: on Windows, or when another gets the signal
        while ended is None:
            with contextlib.suppress(Empty):
                ended = over.get(timeout=1.0)
    except BaseException:
        # a thread that couldn't be started has no identifier, and never makes the task
        if thread.ident is not None and wait([started], SECONDS_TO_CLEAN_UP).done:
            task = started.result()
            with contextlib.suppress(RuntimeError, Empty):  # the loop has closed, or takes too long
                task.get_loop().call_soon_threadsafe(task.cancel)
                over.get(timeout=SECONDS_TO_CLEAN_UP)
        raise
    result, error = ended
    if error is not None:
        try:
            raise error
        finally:
            del ended, error  # kept by the exception, as a local of this frame
    return cast("T", result)
