"""``run.stream()``, which runs a graph and gives the host each event as it happens.

A host iterates the stream with ``async for``, on an asyncio event loop. The nodes themselves are plain functions,
and some are slow. So the scheduler runs on a thread of its own, and hands the calls of nodes to other threads
(``scheduler.py``). Each event it makes is
handed to an asyncio queue, and the stream gives them out from that queue. That way a slow node never blocks the
host's event loop. The thread gets a copy of the context variables of the code that iterates the stream, as
``asyncio.to_thread`` passes them on, so a node reads them as the host set them.
"""

from __future__ import annotations

import asyncio
import contextvars
from asyncio import AbstractEventLoop, Queue
from asyncio import Event as AsyncioEvent
from collections.abc import AsyncGenerator, Callable
from threading import Event as ThreadEvent
from threading import Thread
from typing import Any

from .events import Event, EventBase, RunCheckpoint
from .state import LastResume, stop_check


async def stream(
    run_scheduler: Callable[
        [Callable[[EventBase], None], Callable[[], LastResume] | None, Callable[[], bool]], object
    ],
    timeout: float | None,
    cancel: AsyncioEvent | ThreadEvent | None,
    hand_back: AsyncioEvent | ThreadEvent | None,
) -> AsyncGenerator[Event]:
    """Runs ``run_scheduler`` on a thread of its own, and gives out its events as they come.

    This is what ``run.stream()`` returns. For the README graph, the events are ``RunStart``, then ``NodeStart`` and
    ``NodeComplete`` for ``lines``, ``shout`` and ``join``, then ``RunEnd``.

    ``run_scheduler`` is the streamed run's ``Run._run_scheduler``, with the run's context and settings already
    given. It is called with three things: the function to hand each event to, the check to make before each
    call, and whether a checkpoint still waits for the host to take it. The check is ``stop_check``'s, from
    ``cancel``, ``hand_back`` and ``timeout``. ``Run.stream`` says what each argument does.

    Each checkpoint is a copy of the whole run, so while the run goes on, the scheduler makes no copy while the last
    waits to be taken. A checkpoint is taken once the host asks for the event after it, so a host that saves it in
    its loop holds the next copy back until the save is done. A host that falls behind gets the newest run in its
    next checkpoint, and fewer copies are made.

    If the host stops iterating, no new call starts. If the scheduler itself raises, the stream raises the same
    exception once the events before it are given out.
    """
    loop, events = asyncio.get_running_loop(), Queue["Event | None"]()
    cancelled = ThreadEvent()  # set once the host stops iterating
    stop = stop_check(timeout, cancelled, cancel, hand_back=hand_back)

    failed: list[BaseException] = []
    # set while a checkpoint is on the queue, from the scheduler's thread, and cleared as the host takes it
    checkpoint_waits = ThreadEvent()

    def emit(event: EventBase) -> None:
        if isinstance(event, RunCheckpoint):
            checkpoint_waits.set()
        _hand_over(loop, events, event)

    def call_scheduler() -> None:
        try:
            run_scheduler(emit, stop, checkpoint_waits.is_set)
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
                checkpoint_waits.clear()
        if failed:
            raise failed[0]
    finally:
        cancelled.set()


def _hand_over(loop: AbstractEventLoop, events: Queue[Any], event: Any) -> None:
    """Puts an event on the listener's queue, from the scheduler's thread.

    If the listener's event loop has closed, the listener is gone, and the event is dropped.
    """
    try:
        loop.call_soon_threadsafe(events.put_nowait, event)
    except RuntimeError:
        pass
