"""``emit``, which a node calls to hand the host a value of its own while one of its calls runs.

A node that reads a long document can say how far it has got::

    @reading.node("read", title="Read", description="Reads a document.")
    def read(document: Document) -> str:
        for number, page in enumerate(document.pages, 1):
            emit(PageRead(page=number, of=len(document.pages)))
            ...

The stream gives each value as a ``NodeEmitted``, in the same order as every other event. ``emit`` finds where
to send it through a context variable. ``call`` (``call.py``) sets it to a ``CallScope`` for each call it makes
in a run whose registry names an ``event_type``, and to the run's ``DroppedEvents`` where the registry names
none. So a graph that a node runs
inside its own call sets its own scope, and the outer stream never gets the inner run's values.

A value is checked wherever a run makes the call, so a node that emits a wrong one fails however the run was started. It
is handed on only where a stream listens. The scope opens when the scheduler starts
the call. It closes when the function returns or raises, or when the scheduler gives up on the call because its
``attempt_timeout`` ran out. A value emitted in a direct call of the node, after its call is over, or with a registry
that names no ``event_type`` is dropped, and not checked. The last may be meant,
as by a host that uses a package's nodes and doesn't want their events, or forgotten, so ``DroppedEvents`` logs it at
``INFO``.

A context variable is seen only by the call's own thread or task, by the tasks it starts, and by a thread that runs in a copy of its context:
``contextvars.copy_context().run`` or ``asyncio.to_thread``. A plain ``threading.Thread`` or a
``ThreadPoolExecutor`` starts in an empty context on Python 3.12, so a value emitted there is dropped too.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, ClassVar

from conductor._internal.node import EventValidator
from conductor._internal.problem import LOGGER, InvalidCallError, Problem


@dataclass(slots=True, eq=False)
class CallScope:
    """Where the values one call emits go, and whether they still count.

    The scheduler makes one for each call it starts in a run whose registry names an ``event_type``, and
    ``conductor.testing.emitted`` makes one for a test.

    Attributes:
        validator: Checks each value against the registry's ``event_type``.
        hand_over: Called with each value the validator gave back, from whatever thread the function emits on. In a
            stream it puts a ``NodeEmitted`` for the call on the stream (``NodeEvents.call_emitted``). In a run nobody
            listens to it does nothing.
        open: Whether the call is still going. Once it is false, a value emitted is dropped.
        refused: The ``invalid_event`` problem of the first value the validator refused, or ``None``. The call
            fails with it, even if the node catches the error ``emit`` raised.
        lock: Held while a value is handed over, and while the scope closes. So no value is handed over after the
            scheduler has closed the scope and gone on to the call's next event.
    """

    validator: EventValidator
    hand_over: Callable[[Any], None]
    open: bool = True
    refused: Problem | None = None
    lock: Lock = field(default_factory=Lock)

    def take(self, event: object) -> None:
        """Checks a value the call emitted and hands it over, or drops it if the call is over.

        Raises:
            InvalidCallError: ``invalid_event`` if the registry's ``event_type`` refuses the value.
        """
        # read again under the lock below; this first look only saves checking a value that would be dropped
        if not self.open:
            return
        try:
            checked = self.validator(event)
        except InvalidCallError as refused:
            if self.refused is None:
                (self.refused,) = refused.problems
            raise
        with self.lock:
            if self.open:
                self.hand_over(checked)

    def close(self) -> None:
        """Closes the scope, so every value emitted from now on is dropped."""
        with self.lock:
            self.open = False


@dataclass(slots=True, eq=False)
class DroppedEvents:
    """Where the values go in a run whose registry names no ``event_type``: nowhere, and the log says so once.

    Every call of the run shares one, where a call of any other run has a ``CallScope`` of its own.

    Attributes:
        logged: Held from the first value on, so only that one is logged, whatever threads emit.
        refused: ``None``, since no value is checked.
    """

    logged: Lock = field(default_factory=Lock)
    refused: ClassVar[None] = None

    def take(self, event: object) -> None:
        """Drops a value a call emitted, and logs a line for the first."""
        if self.logged.acquire(blocking=False):
            LOGGER.info(
                "a node emitted a %s, and everything this run's nodes emit is dropped, since the registry names "
                "no event_type. To get the events, name one: NodeRegistry(event_type=...)",
                type(event).__name__,
            )

    def close(self) -> None:
        """Does nothing: the run's other calls go on."""


#: The scope of the call running in this context, or ``None`` outside such a call.
CALL_SCOPE: ContextVar[CallScope | DroppedEvents | None] = ContextVar(
    "conductor_call_scope", default=None
)


def emit(event: object) -> None:
    """Hands the host a value while a node's call runs, such as how far the node has got.

    The value goes on the stream as a ``NodeEmitted``, between its node's ``NodeStart`` and that call's outcome. It
    must be of the registry's ``event_type``: ``NodeRegistry(event_type=PageRead)``. That is checked in every run, and a
    run that nobody streams then drops the value. Emit for milestones, such as a
    page read, not for each token: every value is one event in the stream, and in a served run one stored row.

    Call it from the call's own thread or task, from a task it starts, or from a thread that runs in a copy of the call's context, as
    ``contextvars.copy_context().run`` and ``asyncio.to_thread`` do. A plain ``threading.Thread`` or a
    ``ThreadPoolExecutor`` doesn't copy it, so ``emit`` there finds no call.

    Outside a run's call, ``emit`` drops the value and does nothing else. That is the case in a direct call of the node,
    after the call is over, and on a thread that doesn't copy the call's context. It drops the value unchecked too when
    the registry names no ``event_type``. A run logs that, once each time it goes on, on the ``conductor`` logger. A test collects what a node emits with
    ``conductor.testing.emitted``.

    Args:
        event: The value to hand over, of the registry's ``event_type``.

    Raises:
        InvalidCallError: ``invalid_event`` if the registry's ``event_type`` refuses the value. The call fails with
            it, whether or not the node catches it.
    """
    if (scope := CALL_SCOPE.get()) is not None:
        scope.take(event)
