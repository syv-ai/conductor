"""``run.stream()``, which runs a graph and gives the host each event as it happens.

A host iterates the stream with ``async for``, on an asyncio event loop. A plain ``def`` node may be slow and would
block that loop. So the scheduler runs on a thread of its own, and hands the calls of nodes to other threads
(``scheduler.py``). Each event it makes is
handed to an asyncio queue, and the stream gives them out from that queue. That way a slow node never blocks the
host's event loop. An ``async def`` node is called on the host's loop itself (``event_loop.py``). The thread gets a copy of the context variables of the code that iterates the stream, as
``asyncio.to_thread`` passes them on, so a node reads them as the host set them.
"""

from __future__ import annotations

import asyncio
import contextvars
import time
from asyncio import AbstractEventLoop, Queue
from asyncio import Event as AsyncioEvent
from collections.abc import AsyncGenerator, Callable
from queue import SimpleQueue
from threading import Event as ThreadEvent
from threading import Thread
from typing import Any

from .event_loop import LoopCalls
from .events import Event, EventBase, RunCheckpoint
from .flags import watched
from .state import StopCheck


async def stream(
    run_scheduler: Callable[
        [
            Callable[[EventBase], None],
            StopCheck,
            LoopCalls,
            SimpleQueue[Any],
            Callable[[], float | None],
        ],
        object,
    ],
    timeout: float | None,
    cancel: AsyncioEvent | ThreadEvent | None,
    hand_back: AsyncioEvent | ThreadEvent | None,
) -> AsyncGenerator[Event]:
    """Runs ``run_scheduler`` on a thread of its own, and gives out its events as they come.

    This is what ``run.stream()`` returns. For the README graph, the events are ``RunStart``, then ``NodeStart`` and
    ``NodeComplete`` for ``lines``, ``shout`` and ``join``, then ``RunEnd``.

    ``run_scheduler`` is the streamed run's ``Run._run_scheduler``, with the run's context and settings already
    given. It is called with five things: the function to hand each event to, the check to make before each
    call, what makes the calls on the loop, the queue the scheduler waits on, and when the host took the last
    checkpoint. The check is a ``StopCheck``, from ``cancel``, ``hand_back`` and ``timeout``. ``Run.stream`` says what
    each argument does.

    Each checkpoint is a copy of the whole run, so while the run goes on, the scheduler makes no copy while the last
    waits to be taken. A checkpoint is taken once the host asks for the event after it, so a host that saves it in
    its loop holds the next copy back until the save is done. The seconds to the next copy count from then too, so
    the run goes on for that long between two saves, however long a save takes. A host that falls behind gets the
    newest run in its next checkpoint, and fewer copies are made.

    If the host stops iterating, no new call starts. The calls on the loop are cancelled, and closing the stream waits
    until they have cleaned up. If the scheduler itself raises, the stream raises the same
    exception once the events before it are given out.
    """
    loop, events = asyncio.get_running_loop(), Queue["Event | None"]()
    stop = StopCheck(timeout, cancel, hand_back)

    loop_calls = LoopCalls(loop)
    # what the scheduler waits on. A ``None`` wakes it, to look at what changed here.
    news: SimpleQueue[Any] = SimpleQueue()
    failed: list[BaseException] = []
    # when the host took the last checkpoint, or the stream started. The scheduler's thread sets it to None as it hands
    # one over, before the host can see it, and this one sets the time as the host takes it.
    checkpoint_taken_at: float | None = time.monotonic()

    def emit(event: EventBase) -> None:
        nonlocal checkpoint_taken_at
        if isinstance(event, RunCheckpoint):
            checkpoint_taken_at = None
        _hand_over(loop, events, event)

    def wake() -> None:
        if news.empty():  # it is called again and again while a flag is set
            news.put(None)

    def call_scheduler() -> None:
        try:
            with watched([*stop.flags, loop.is_closed], wake):
                run_scheduler(emit, stop, loop_calls, news, lambda: checkpoint_taken_at)
        except BaseException as error:  # an engine bug: the host gets it after the events
            failed.append(error)
        finally:
            _hand_over(loop, events, None)

    # the scheduler sees the context variables of the code that iterates the stream, as asyncio.to_thread passes them on
    thread = Thread(
        target=contextvars.copy_context().run,
        args=(call_scheduler,),
        name="conductor-scheduler",
        daemon=True,
    )
    thread.start()
    try:
        while (event := await events.get()) is not None:
            yield event
            # taken once the host asks for the next event, so no copy is made while it is still saving this one
            if isinstance(event, RunCheckpoint):
                checkpoint_taken_at = time.monotonic()
                news.put(None)  # the next copy may be due from now on
        if failed:
            raise failed.pop()  # it keeps this frame, so the list must not keep it
    finally:
        stop.closed = True
        news.put(None)
        await loop_calls.close()


def _hand_over(loop: AbstractEventLoop, events: Queue[Any], event: Any) -> None:
    """Puts an event on the listener's queue, from the scheduler's thread.

    If the listener's event loop has closed, the listener is gone, and the event is dropped.
    """
    try:
        loop.call_soon_threadsafe(events.put_nowait, event)
    except RuntimeError:
        pass
