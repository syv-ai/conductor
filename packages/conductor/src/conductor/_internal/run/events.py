"""The events a host gets while ``run.stream()`` runs a graph.

A host that shows a run as it goes, on a web page say, listens to these events. There is one class per event, and
``Event`` is the union of them all. ``EventOf[E]`` is the same union, with what a node emits read as an ``E``.

Take the first graph in conductor's README. It has three nodes::

    lines(text: str) -> Series[str]          # called once; returns ["a", "b"]
    shout(line: str, mark: str = "!") -> str # wired to lines.result: called once per line
    join(texts: Series[str]) -> str          # wired to shout.result: called once, with ["A!", "B!"]

``async for event in graph.stream({"text": "a\\nb"})`` gets these events, in this order::

    RunStart(waiting=())
    NodeStart(loc=("lines",))
    NodeStart(loc=("shout",))
    NodeProgress(loc=("shout",), count=CallCount(finished=1, known=2, total=2, ...))
    NodeStart(loc=("join",))
    NodeComplete(loc=("lines",), count=CallCount(finished=1, known=1, total=1, ...))
    NodeProgress(loc=("shout",), count=CallCount(finished=2, known=2, total=2, ...))
    NodeComplete(loc=("shout",), count=CallCount(finished=2, known=2, total=2, ...))
    NodeComplete(loc=("join",), count=CallCount(finished=1, known=1, total=1, ...))
    RunEnd(status="complete")

The ``...`` stands for the count's ``waiting``, ``skipped`` and ``none_input``, all 0 here. Left out as well are
``at``, when the event happened, which every event has, and the ``seconds`` a node's calls took.

``RunStart`` always comes first and ``RunEnd`` last. The one exception is a stream stopped with ``hand_back``,
which ends with ``RunCheckpoint`` instead. A node's ``NodeStart``, if it has one, comes before every other event
about that node, and its ``NodeComplete`` comes after all of them. Events about different nodes are mixed together.

Two rules explain the order above:

- ``NodeProgress`` comes at most four times a second for each node. ``shout``'s second call was made before
  ``NodeStart(join)``, but ``finished=2`` only shows up in the last count, just before ``NodeComplete(shout)``.
- The engine looks for complete nodes only when no call is ready to be made. Here that first happens after
  ``join`` is called, so even ``lines`` only completes after ``NodeStart(join)``.

Every event is a frozen pydantic model with a ``type``, such as ``"node_complete"``. ``event.model_dump(mode="json")``
turns it into JSON, to send to a web page for example. ``TypeAdapter(Event).validate_json(text)`` turns that JSON
back into an equal event. ``RunEnd`` and ``RunCheckpoint`` also hand the host the run itself, as ``event.run``, but
the run isn't in the JSON. The rules are in the reference: ``python -m conductor.about events``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Generic, Literal

from pydantic import AwareDatetime, ConfigDict, Field, PrivateAttr, SerializeAsAny
from typing_extensions import TypeVar

from conductor._internal.base import ConductorModel, Loc
from conductor._internal.problem import Problem

from .progress import CallCount
from .state import RunStatus
from .waiting import Waiting

if TYPE_CHECKING:
    from . import Run

#: The type of what a node emits: whatever it is, for a ``NodeEmitted`` that names none.
E = TypeVar("E", default=object)


class EventBase(ConductorModel):
    """The base class of every event.

    The JSON schema of an event marks every field as required, even ``type`` and the fields that have a default.
    That's true to what it writes, since ``model_dump`` always writes every field. So a client generated from the
    schema can count on each field being there.

    Attributes:
        at: When the event was made, in UTC, by the computer's clock. A host that reads its events late, or stores
            them first, still gets the time it happened. That clock can be set back, so two times never say which
            event came first: the order of the stream does. It is ``None`` only for an event that conductor 3.0
            wrote, or one made by hand without it.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    at: AwareDatetime | None = None


class _NodeEvent(EventBase):
    """The base class of every event about one node, such as ``NodeStart(loc=("shout",))``.

    It is never made itself, only its subclasses are.

    Attributes:
        loc: Which node the event is about, by its id: ``("shout",)``. For a node inside a subgraph, the subgraph
            node's id comes first, so ``shout`` inside the subgraph node ``loud`` is ``("loud", "shout")``. The loc
            names the node, not one of its calls. A node inside a loop gets one ``NodeStart``, one ``NodeComplete``
            and one ``NodeFailed`` for all its calls together. When an event is about one call, the model it
            carries says which call: the ``loc`` of its ``Problem`` or of its ``Waiting``.
    """

    loc: Loc


class RunStart(EventBase):
    """The first event of every stream, such as ``RunStart(waiting=())``.

    Attributes:
        waiting: The calls that were waiting for a person's answer when the stream started, in the same order as
            ``run.waiting``. Say a run stopped to wait for an answer, and is streamed again before anyone answers.
            Its stream starts with those calls here, and then ends right away with ``RunEnd(status="waiting")``.
    """

    type: Literal["run_start"] = "run_start"
    waiting: tuple[Waiting, ...] = ()


class NodeStart(_NodeEvent):
    """A node has started: its first call is about to be made, or it got its first outcome without a call.

    A node can get an outcome without being called in two ways. The outcome may be reused from the previous run,
    the one ``run.with_inputs(...)`` or ``run.again(...)`` was called on. Or the function isn't called because an
    argument is ``None``. Either way the node has started.

    A node that is skipped on every call, because it sits on a skipped branch, gets no ``NodeStart``.
    It only gets ``NodeComplete``, with ``NodeProgress`` before it if it is inside a loop. A node whose function
    returned ``SKIPPED`` was still called, so it does get its ``NodeStart``.

    A node inside a subgraph starts right after the subgraph node does: ``NodeStart(loc=("loud",))``, then
    ``NodeStart(loc=("loud", "shout"))``.

    A node gets at most one ``NodeStart`` in a stream. A node that already had an outcome when a stream started gets
    none in that stream. For example, after a person answers, the next stream has ``NodeComplete`` for the node that
    asked, with no ``NodeStart`` before it. A node with no outcome yet, such as one whose only call failed, starts
    again in the next stream.
    """

    type: Literal["node_start"] = "node_start"


class NodeEmitted(_NodeEvent, Generic[E]):
    """A value a node handed to ``emit`` while one of its calls ran, such as a page it has read.

    The host chooses what a node emits, and declares its type once: ``NodeRegistry(event_type=PageRead)``. A node
    then calls ``emit(PageRead(page=2, of=10))`` as it works, and the stream gives
    ``NodeEmitted(loc=("read",), call=("read", 0), event=PageRead(page=2, of=10))``.

    An emitted value counts only while its call is open, in a stream. So a call's events come after its node's
    ``NodeStart``, and before that call's ``NodeRetry``, ``NodeFailed``, ``NodeWaiting`` or ``NodeComplete``. Outside
    a stream, as in ``run.resume_sync()`` or a test that calls the node itself, ``emit`` drops the value. The rules are
    in the reference: ``python -m conductor.about events``.

    In a stream, ``event`` is the value the node emitted. It is written as the registry's ``event_type`` says, with
    that type's own serializer, so a subclass's extra fields aren't written. Read back from JSON with ``TypeAdapter(Event)``, it is
    plain JSON. ``TypeAdapter(EventOf[PageRead])`` reads it back as a ``PageRead``.

    Attributes:
        call: Which call emitted it, written as a ``Problem``'s ``loc``: the node's id, then its item indexes.
            Inside a subgraph, the subgraph node's id and item indexes come first: ``("loud", 1, "shout")``.
        event: The value the node emitted, of the registry's ``event_type``.
    """

    type: Literal["node_emitted"] = "node_emitted"
    call: Loc
    event: E


class NodeProgress(_NodeEvent):
    """Sent while a node inside a loop runs, to say how far it has got.

    Its ``count`` says how many of the node's calls have an outcome, and how many calls there will be. It is the
    same ``CallCount`` that ``run.progress`` shows. The event is sent at most four times a second.

    It comes after a call's outcome is written. One more comes with the final count, before the node's
    ``NodeComplete`` or at the end of the stream, unless the count hasn't changed. A node that isn't inside a loop
    has only one call, so it gets no ``NodeProgress``.

    In the README example, ``shout`` first has
    ``count=CallCount(finished=1, waiting=0, skipped=0, none_input=0, known=2, total=2)``, and then the same with
    ``finished=2``.

    Attributes:
        count: The node's ``CallCount``, the same as ``run.progress.nodes["shout"]`` at that moment.
    """

    type: Literal["node_progress"] = "node_progress"
    count: CallCount


class NodeComplete(_NodeEvent):
    """Sent when a node is finished: every call of it has an outcome.

    None of those outcomes is waiting for a person, and no call of the node, or of a node upstream of it, is still
    running. Each outcome may be done, answered, a ``None`` input or skipped. A node gets at most one ``NodeComplete`` in
    a run.

    The event doesn't carry the node's values. They are in the run, in ``run.results`` and ``run.none_input_calls``, so
    the event stays small however large the values are.

    Its ``count`` is the node's ``CallCount``, the same as ``run.progress`` has for the node. Some examples. Run the
    README graph with ``text="a\\n \\nb"``, and put a node ``strip`` before ``shout`` that returns ``None`` for
    the line ``" "``. Then ``shout``'s count has ``finished=3, none_input=1``. A node was skipped when every one of
    its calls was: ``finished > 0`` and ``skipped == finished``. A node inside a loop over an empty list has
    ``finished=0, skipped=0``, and wasn't skipped. A subgraph node completes once every node inside it has, and its
    count is the sum of theirs.

    Attributes:
        count: The node's ``CallCount``, the same as ``run.progress.nodes["shout"]`` at that moment. Every call is
            finished, so ``finished``, ``known`` and ``total`` are equal, and ``waiting`` is 0.
        reused: How many of the finished calls this stream reused from the previous run instead of making the
            call. For a subgraph node, it's the sum of the nodes inside it.
        seconds: How long the calls this stream made took, added up. Every attempt at a call counts, and a wait
            doesn't: neither the delay before a retry nor the wait for a place among the node's running calls. Calls
            that run at once each count in full, so the sum can be more than the time that passed. An attempt given
            up at its ``attempt_timeout`` counts until then, and until its function returned if what it returned was
            used. A reused outcome counts 0, and so does a call an earlier stream made. For a subgraph node, it's
            the sum of the nodes inside it. It is ``None`` only for an event that conductor 3.0 wrote, or one made by
            hand without it.
    """

    type: Literal["node_complete"] = "node_complete"
    count: CallCount
    reused: int = 0
    seconds: float | None = None


class NodeFailed(_NodeEvent):
    """A call of the node failed and won't be retried. The run ends, unless the node's ``Policy`` skips failed calls.

    The function raised an exception that the node's ``Policy`` doesn't retry, or it ran out of retries. After this
    event, the stream still sends ``NodeComplete`` for the nodes that are complete. A node that isn't complete gets
    no more events. The stream ends with ``RunEnd(status="failed")``, with this event's ``cause``.

    With ``Policy(on_failure="skip")``, the event comes once for each call that failed, and the run goes on without
    that call. The node's ``NodeProgress`` and ``NodeComplete`` follow as they do for any node, with the call among the
    ``skipped`` ones of their ``count``. ``run.failed_calls`` lists the same problems.

    If the stream's ``cancel`` was set by then, the stream ends with ``RunEnd(status="cancelled")`` instead, whatever
    the call failed with. A stream whose ``hand_back`` was set by then hands the run back, and the call is made again
    when the run goes on. One failure is an exception, and the event can't tell: a call past its ``attempt_timeout``
    that still returns before the stream is over keeps its outcome, and isn't made again.

    For example, take a node ``broken`` after ``lines`` that raises on the first line. It gets
    ``NodeFailed(loc=("broken",), cause=Problem(type="execution_failed", loc=("broken", 0), ...))``.

    Attributes:
        cause: Why the call failed. Its ``loc`` says which call it was: the node's id, then the call's item
            indexes, one index for each loop the node is inside. Inside a subgraph, the subgraph node's id and item
            indexes come first: ``("loud", 0, "shout")``.
    """

    type: Literal["node_failed"] = "node_failed"
    cause: Problem


class NodeRetry(_NodeEvent):
    """A call failed, and will be tried again, since the node's ``Policy`` retries that error.

    Say a node ``fetch`` has ``Policy(retries=1)``, and its first call raises ``ExternalError``. It gets
    ``NodeRetry(loc=("fetch",), attempt=1, retries=1, delay=1.0, cause=Problem(type="external_failed", loc=("fetch", 0), ...))``.
    If the retry works, the node goes on to ``NodeProgress`` and ``NodeComplete`` like any other node.

    Attributes:
        attempt: Which retry comes next: 1 for the first.
        retries: How many retries the node's ``Policy`` allows.
        delay: How many seconds from now the retry is made.
        cause: Why the call failed. Its ``loc`` says which call it was, as in ``NodeFailed``.
    """

    type: Literal["node_retry"] = "node_retry"
    attempt: int
    retries: int
    delay: float
    cause: Problem


class NodeWaiting(_NodeEvent):
    """A call asked a person a question, by raising ``Ask``, and is waiting for the answer.

    It comes as soon as the call's outcome is written. The calls downstream of the waiting call wait for the answer
    too. Every other call is still made. The node that asked gets no ``NodeComplete`` in this stream, and the stream
    ends with ``RunEnd(status="waiting")``. Once someone answers with ``run.with_answers(...)``, the next stream has the
    node's ``NodeComplete``.

    Say a node ``approve`` asks about each line. The call for the second line gets
    ``NodeWaiting(loc=("approve",), waiting=Waiting(loc=("approve", 1), ...))``. The event's ``loc`` names the
    node, and ``waiting.loc`` says which call it is.

    Attributes:
        waiting: The question, and which call asked it. Its ``id`` is what ``run.with_answers`` takes.
    """

    type: Literal["node_waiting"] = "node_waiting"
    waiting: Waiting


class _EventWithRun(EventBase):
    """The base class of the two events that also hand the host the run: ``RunEnd`` and ``RunCheckpoint``.

    The run rides along with the event but isn't part of it. It isn't in the event's JSON, and two events are
    compared without it. Only an event that a stream gives has a run. So an event read back from JSON equals the one
    the stream gave, but has no ``run``.
    """

    _run: Run | None = PrivateAttr(default=None)

    @property
    def run(self) -> Run:
        """The run, for the host to keep, or to save with ``run.to_json()``.

        The host is the program that uses conductor.

        Raises:
            AttributeError: The event was read back from JSON or made by hand, so it has no run.
        """
        if self._run is None:
            raise AttributeError(
                f"this {type(self).__name__} carries no run: it was read back from JSON or made by hand, "
                "and only an event a stream yields has the run"
            )
        return self._run

    def __eq__(self, other: object) -> bool:
        """Whether ``other`` is the same kind of event with the same fields. The run is left out.

        For any other kind of object, Python asks that object instead, as pydantic does. That's what makes
        ``event == unittest.mock.ANY`` true.
        """
        if type(other) is not type(self):
            return NotImplemented
        return self.__dict__ == other.__dict__


def with_run[E: _EventWithRun](event: E, run: Run) -> E:
    """Returns ``event`` with ``run`` attached, the way ``run.stream()`` gives its ``RunEnd`` or ``RunCheckpoint``."""
    event._run = run
    return event


class RunEnd(_EventWithRun):
    """The last event of a stream: the run is complete, is waiting for a person, or ended before it was complete.

    It comes after every other event, whatever the status. Its status is never ``running``. A stream stopped with
    ``stream(hand_back=)`` leaves the run going, so it gets no ``RunEnd``. It ends with ``RunCheckpoint`` instead.

    Attributes:
        status: ``complete``, ``waiting`` (for a person's answer), or how the run ended before it was complete. It
            ends early as ``failed`` when a call failed, as ``stopped`` when a series had more items than the run's
            item limit, set with ``run.with_max_items(...)``, and as ``timed_out`` when the stream's ``timeout``
            passed. It ends for good as ``cancelled`` when the stream's ``cancel`` was set. A stream of a run already
            ``cancelled`` or ``declined`` calls no node.
        cause: The problem that ended the run, or ``None`` when the status is ``complete`` or ``waiting``.
        run: The run as the stream left it, with all its values. It isn't in the event's JSON.
    """

    type: Literal["run_end"] = "run_end"
    status: RunStatus
    cause: Problem | None = None


class RunCheckpoint(_EventWithRun):
    """A copy of the run, handed over while calls are still being made, so the host can save it.

    A host that saves each copy loses little if its process dies. ``Run.from_json`` loads the copy back, and
    ``run.resume()`` makes only the calls that have no outcome in it.

    It comes in two cases. The first is ``stream(checkpoint_every=seconds)``. Then a copy comes once a call's outcome
    was written since the last copy, and at least that many seconds have passed since the host took that copy or
    since the stream started. So an outcome written sooner is in the copy that comes when the seconds have passed, also
    while a long call runs. With ``checkpoint_every=0``, a copy comes after every outcome recorded.

    Say a node ``slow`` takes 20 milliseconds per line, and ``checkpoint_every=0.01``. Then ``text="a\\nb"`` gives
    ``NodeStart(slow)``, ``RunCheckpoint``, ``NodeProgress(slow)``, ``RunCheckpoint``, and so on.

    A copy costs the whole run, so while the run goes on, none is made while the last one waits to be taken. A copy
    is taken once the host asks for the event after it, so a host that saves it in its loop holds the next one back
    until the save is done. The seconds count from then, so a slow save gives fewer copies.

    With ``checkpoint_every``, one more copy comes when the run stops while calls are still running.
    Those are the calls of a node whose ``Policy`` sets a ``concurrency`` above 1 or an ``attempt_timeout``. The run
    may stop because a call failed, or because of ``cancel``, ``hand_back`` or ``timeout``. That copy comes before
    those calls are back. If the process dies while it waits for them, the host has everything but them. During a call
    of any other node, the run stops for ``cancel``, ``hand_back`` or ``timeout`` only once the call is back.
    Once the run has stopped, every copy is made, whether or not the last one was taken.

    The second case is ``stream(hand_back=event)``, once ``event`` is set. The stream makes no more calls, waits
    for the calls going on, and ends with a ``RunCheckpoint`` instead of ``RunEnd``, unless every call is done by then.
    The run hasn't ended. Its copy has the outcomes of those calls, and another process can go on with it.

    Its JSON is just ``{"type": "run_checkpoint"}``. The copy is for the host, not for a web page.

    Attributes:
        run: The copy of the run. Its status is ``running`` while the run goes on, and after ``hand_back``, and
            ``complete`` once every call is done. A copy made as the run stops early has the status it stops with: ``failed``, ``stopped``, ``cancelled`` or
            ``timed_out``. ``running`` is never saved, though. A copy loaded back from ``to_json()`` has the status
            its outcomes say.
    """

    type: Literal["run_checkpoint"] = "run_checkpoint"


# The events that are the same whatever a node emits.
_EventOfAnyGraph = (
    RunStart
    | NodeStart
    | NodeProgress
    | NodeComplete
    | NodeFailed
    | NodeRetry
    | NodeWaiting
    | RunCheckpoint
    | RunEnd
)

# Any event ``run.stream()`` gives, with ``T`` the type of what a node emits (``NodeEmitted``). The events are told
# apart by their ``type`` field, so ``TypeAdapter(EventOf[PageRead])`` can load any of them back from JSON, with each
# emitted value as a ``PageRead``. A ``NodeEmitted`` a stream gives holds the node's value as it is, whatever ``T`` a
# reader names, so it is written as its own class says (``SerializeAsAny``), with no warning from pydantic.
type EventOf[T] = Annotated[
    _EventOfAnyGraph | SerializeAsAny[NodeEmitted[T]], Field(discriminator="type")
]

# Any event, with what a node emits as whatever it is: the host's own value in a stream, plain JSON when read back
# with ``TypeAdapter(Event)``, which knows no host's types. It is ``object``, not ``Any``, so a type checker makes a
# host narrow it, with ``isinstance(event.event, PageRead)``. It is a ``type`` statement so that a JSON schema that
# uses it gives it a name: a model with a field ``event: Event`` gets ``{"$ref": "#/$defs/Event"}``, and FastAPI
# lists it as the component ``Event``. Pydantic names a generic model's schema by its class and its type, so this
# has the bare ``NodeEmitted``, where ``EventOf[object]`` would be listed with a ``NodeEmitted_object_``.
type Event = Annotated[_EventOfAnyGraph | SerializeAsAny[NodeEmitted], Field(discriminator="type")]
