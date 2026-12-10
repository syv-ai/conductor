"""``emit``, which a node calls to hand the host a value of its own while one of its calls runs.

A node that reads a long document can say how far it has got::

    @reading.node("read", title="Read", description="Reads a document.")
    def read(document: Document) -> str:
        for number, page in enumerate(document.pages, 1):
            emit(PageRead(page=number, of=len(document.pages)))
            ...

The stream gives each value as a ``NodeEmitted``, in the same order as every other event. ``emit`` finds where
to send it through a context variable. ``call`` (``call.py``) sets it to a ``CallScope`` for each call it makes
in a stream whose registry names an ``event_type``, and to ``None`` for any other call. So a graph that a node runs
inside its own call sets its own scope, and the outer stream never gets the inner run's values.

One rule decides whether a value counts: its call is open, in a stream. The scope opens when the scheduler starts
the call. It closes when the function returns or raises, or when the scheduler gives up on the call because its
``attempt_timeout`` ran out. A value emitted anywhere else is dropped: in ``run.resume()``, in a direct call of
the node, after its call is over, or with a registry that names no ``event_type``.

A context variable is seen only by the call's own thread, and by a thread that runs in a copy of its context:
``contextvars.copy_context().run`` or ``asyncio.to_thread``. A plain ``threading.Thread`` or a
``ThreadPoolExecutor`` starts in an empty context on Python 3.12, so a value emitted there is dropped too.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from conductor._internal.node import EventValidator
from conductor._internal.problem import InvalidCallError, Problem


@dataclass(slots=True, eq=False)
class CallScope:
    """Where the values one call emits go, and whether they still count.

    The scheduler makes one for each call it starts in a stream whose registry names an ``event_type``, and
    ``conductor.testing.emitted`` makes one for a test.

    Attributes:
        validator: Checks each value against the registry's ``event_type``.
        hand_over: Called with each value the validator gave back, from whatever thread the function emits on. In a
            stream it puts a ``NodeEmitted`` for the call on the stream (``NodeEvents.call_emitted``).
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

    def close(self) -> None:
        """Closes the scope, so every value emitted from now on is dropped."""
        with self.lock:
            self.open = False


#: The scope of the call running in this context, or ``None`` outside such a call.
CALL_SCOPE: ContextVar[CallScope | None] = ContextVar("conductor_call_scope", default=None)


def emit(event: object) -> None:
    """Hands the host a value while a node's call runs, such as how far the node has got.

    The value goes on the stream as a ``NodeEmitted``, between its node's ``NodeStart`` and that call's outcome. It
    must be of the registry's ``event_type``: ``NodeRegistry(event_type=PageRead)``. Emit for milestones, such as a
    page read, not for each token: every value is one event in the stream, and in a served run one stored row.

    Call it from the call's own thread, or from a thread that runs in a copy of the call's context, as
    ``contextvars.copy_context().run`` and ``asyncio.to_thread`` do. A plain ``threading.Thread`` or a
    ``ThreadPoolExecutor`` doesn't copy it, so ``emit`` there finds no call.

    Outside a call in a stream, ``emit`` drops the value and does nothing else. That is the case in
    ``run.resume()``, in a direct call of the node, after the call is over, on a thread that doesn't copy the call's
    context, and when the registry names no ``event_type``. A test collects what a node emits with
    ``conductor.testing.emitted``.

    Args:
        event: The value to hand over, of the registry's ``event_type``.

    Raises:
        InvalidCallError: ``invalid_event`` if the registry's ``event_type`` refuses the value. The call fails with
            it, whether or not the node catches it.
    """
    scope = CALL_SCOPE.get()
    # read again under the lock below; this first look only saves checking a value that would be dropped
    if scope is None or not scope.open:
        return
    try:
        checked = scope.validator(event)
    except InvalidCallError as refused:
        if scope.refused is None:
            (scope.refused,) = refused.problems
        raise
    with scope.lock:
        if scope.open:
            scope.hand_over(checked)
