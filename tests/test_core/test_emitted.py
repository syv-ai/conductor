"""What a node hands to ``emit``: where it goes, when it counts, and how it is checked.

A value is checked wherever a run makes the call, and handed on only where a stream listens, in a registry that names an
``event_type``. Each test streams a small graph, or calls a node outside a stream, and checks what came of the
values its nodes emitted.
"""

import asyncio
import contextlib
import contextvars
import logging
import warnings
from asyncio import Event as AsyncioEvent
from concurrent.futures import ThreadPoolExecutor
from threading import Event as ThreadEvent
from threading import RLock, Thread
from typing import Annotated, Any, Literal

import polars as pl
import pytest
from conductor import (
    Graph,
    InvalidCallError,
    NodeDeclarationError,
    NodeRegistry,
    Policy,
    Run,
    Series,
    emit,
    make_graph,
    subgraph,
)
from conductor.events import Event, EventOf, NodeEmitted
from conductor.testing import emitted
from pydantic import BaseModel, Field, PlainSerializer, TypeAdapter
from pydantic_core import core_schema
from pytest import LogCaptureFixture


class PageRead(BaseModel):
    type: Literal["page_read"] = "page_read"
    page: int


class Note(BaseModel):
    type: Literal["note"] = "note"
    text: str


type ReadEvent = Annotated[PageRead | Note, Field(discriminator="type")]


def _lines(registry: NodeRegistry[Any]) -> Any:
    @registry.node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return text.split()

    return lines


def _streamed(run: Run[Any], on: Any = lambda event, cancel: None) -> tuple[list[Any], Run[Any]]:
    """Streams ``run``, and returns every event but ``run_start`` and ``run_end``, with the run it ends with.

    ``on`` is called with each event and the stream's ``cancel``, and may wait on a thread before the next.
    """

    async def collect() -> tuple[list[Any], Run[Any]]:
        cancel, events = AsyncioEvent(), list[Any]()
        async for event in run.stream(cancel=cancel):
            if event.type == "run_end":
                return events, event.run
            if event.type != "run_start":
                events.append(event)
                await asyncio.to_thread(on, event, cancel)
        raise AssertionError("the stream ended with no run_end")

    return asyncio.run(collect())


def _line(event: Any) -> str:
    """Writes an event as a short line: its type, its loc, and the call and event of a ``NodeEmitted``."""
    line = f"{event.type} {'/'.join(map(str, event.loc))}"
    if isinstance(event, NodeEmitted):
        line += f" {'/'.join(map(str, event.call))} {event.event!r}"
    return line


def _reading(policy: Policy = Policy(), **registry: Any) -> tuple[NodeRegistry[Any], Any, Any]:
    """Returns a registry with ``lines`` and ``read``, which emits a ``PageRead`` per letter of its line."""
    nodes = NodeRegistry(**{"event_type": ReadEvent, **registry})
    lines = _lines(nodes)

    @nodes.node("read", title="Read", description="For a test.", policy=policy)
    def read(line: str) -> str:
        for page in range(1, len(line) + 1):
            emit(PageRead(page=page))
        return line

    return nodes, lines, read


# -- the order ----------------------------------------------------------------------------------------


def test_a_calls_values_come_in_order_after_its_nodes_start_and_before_its_node_completes():
    registry, lines, read = _reading()
    run = Graph.compile(make_graph(lines, read), registry).with_inputs({"text": "ab c"})

    events, ended = _streamed(run)

    assert ended.status == "complete"
    lines_of_read = [_line(event) for event in events if event.loc == ("read",)]
    assert lines_of_read[0] == "node_start read"
    assert [line for line in lines_of_read if line.startswith("node_emitted")] == [
        "node_emitted read read/0 PageRead(type='page_read', page=1)",
        "node_emitted read read/0 PageRead(type='page_read', page=2)",
        "node_emitted read read/1 PageRead(type='page_read', page=1)",
    ]
    assert lines_of_read[-1] == "node_complete read"


def test_a_retried_call_sends_each_attempts_values_on_its_side_of_the_retry():
    registry, attempts = NodeRegistry(event_type=Note), []

    @registry.node(
        "flaky",
        title="Flaky",
        description="For a test.",
        policy=Policy(retries=1, retry_delay=0.01, retry_on=(TimeoutError,)),
    )
    def flaky(text: str) -> str:
        attempts.append(text)
        emit(Note(text=f"attempt {len(attempts)}"))
        if len(attempts) == 1:
            raise TimeoutError
        return text

    events, ended = _streamed(Graph.compile(make_graph(flaky), registry).with_inputs({"text": "a"}))

    assert ended.status == "complete"
    assert [_line(event) for event in events] == [
        "node_start flaky",
        "node_emitted flaky flaky Note(type='note', text='attempt 1')",
        "node_retry flaky",
        "node_emitted flaky flaky Note(type='note', text='attempt 2')",
        "node_complete flaky",
    ]


def test_calls_on_pool_threads_send_their_values_each_named_by_its_call():
    registry, lines, read = _reading(Policy(concurrency=4))
    run = Graph.compile(make_graph(lines, read), registry).with_inputs({"text": "a bb ccc dddd"})

    events, ended = _streamed(run)

    assert ended.status == "complete"
    by_call: dict[tuple[Any, ...], list[int]] = {}
    for event in events:
        if isinstance(event, NodeEmitted):
            by_call.setdefault(event.call, []).append(event.event.page)
    assert by_call == {("read", n): list(range(1, n + 2)) for n in range(4)}
    complete = next(n for n, event in enumerate(events) if _line(event) == "node_complete read")
    assert all(not isinstance(event, NodeEmitted) for event in events[complete:])


def test_a_node_inside_a_subgraph_is_named_through_its_subgraph_node():
    registry, lines, read = _reading()
    inner = subgraph("loud", make_graph(read), title="Loud", description="For a test.")
    registry.add(inner)
    run = Graph.compile(make_graph(lines, inner), registry).with_inputs({"text": "a b"})

    events, _ = _streamed(run)

    assert [(event.loc, event.call) for event in events if isinstance(event, NodeEmitted)] == [
        (("loud", "read"), ("loud", 0, "read")),
        (("loud", "read"), ("loud", 1, "read")),
    ]


# -- when a value is dropped --------------------------------------------------------------------------


def test_a_value_emitted_after_its_call_timed_out_is_dropped_and_nothing_follows_the_failure():
    registry, late, emitted_late = NodeRegistry(event_type=Note), ThreadEvent(), ThreadEvent()

    @registry.node(
        "stuck", title="Stuck", description="For a test.", policy=Policy(attempt_timeout=0.05)
    )
    def stuck(text: str) -> str:
        emit(Note(text="before"))
        assert late.wait(5), "the test never let the call go on"
        emit(Note(text="after"))
        emitted_late.set()
        return text

    def on(event: Any, cancel: AsyncioEvent) -> None:
        if event.type == "node_failed":
            late.set()
            assert emitted_late.wait(5), "the call never emitted its late value"

    events, ended = _streamed(
        Graph.compile(make_graph(stuck), registry).with_inputs({"text": "a"}), on
    )

    assert ended.status == "failed" and ended.cause is not None and ended.cause.type == "timeout"
    assert [_line(event) for event in events] == [
        "node_start stuck",
        "node_emitted stuck stuck Note(type='note', text='before')",
        "node_failed stuck",
    ]


def test_a_value_a_thread_the_node_started_emits_after_the_call_returned_is_dropped():
    registry, later, emitted_later = NodeRegistry(event_type=Note), ThreadEvent(), ThreadEvent()

    def emit_later() -> None:
        assert later.wait(5), "the test never let the thread go on"
        emit(Note(text="later"))
        emitted_later.set()

    @registry.node("starter", title="Starter", description="For a test.")
    def starter(text: str) -> str:
        context = contextvars.copy_context()
        Thread(target=context.run, args=(emit_later,), daemon=True).start()
        emit(Note(text="now"))
        return text

    def on(event: Any, cancel: AsyncioEvent) -> None:
        if event.type == "node_complete":
            later.set()
            assert emitted_later.wait(5), "the thread never emitted"

    events, _ = _streamed(
        Graph.compile(make_graph(starter), registry).with_inputs({"text": "a"}), on
    )

    assert [event.event.text for event in events if isinstance(event, NodeEmitted)] == ["now"]


def test_a_thread_that_copies_the_calls_context_emits_and_a_plain_one_is_dropped():
    registry = NodeRegistry(event_type=Note)

    @registry.node("fans_out", title="Fans out", description="For a test.")
    def fans_out(text: str) -> str:
        with ThreadPoolExecutor(2) as pool:
            pool.submit(contextvars.copy_context().run, emit, Note(text="copied")).result()
            pool.submit(emit, Note(text="plain")).result()
        asyncio.run(asyncio.to_thread(emit, Note(text="to_thread")))
        return text

    events, _ = _streamed(Graph.compile(make_graph(fans_out), registry).with_inputs({"text": "a"}))

    assert [event.event.text for event in events if isinstance(event, NodeEmitted)] == [
        "copied",
        "to_thread",
    ]


def test_a_value_is_written_by_the_event_types_own_serializer():
    registry = NodeRegistry(
        event_type=Annotated[int, PlainSerializer(lambda cents: f"{cents / 100:.2f} kr")]
    )

    @registry.node("pays", title="Pays", description="For a test.")
    def pays(text: str) -> str:
        emit(1250)
        return text

    events, _ = _streamed(Graph.compile(make_graph(pays), registry).with_inputs({"text": "a"}))
    (sent,) = [event for event in events if isinstance(event, NodeEmitted)]

    assert sent.event == 1250
    assert sent.model_dump(mode="json")["event"] == "12.50 kr"
    assert TypeAdapter(Event).dump_python(sent, mode="json")["event"] == "12.50 kr"


class Money:
    """An amount with a schema of its own, which pydantic can check but can't write a JSON schema for."""

    def __init__(self, cents: int) -> None:
        self.cents = cents

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> core_schema.CoreSchema:
        return core_schema.no_info_plain_validator_function(
            lambda value: value if isinstance(value, Money) else Money(value),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda money: money.cents
            ),
        )


@pytest.mark.parametrize(
    "event_type",
    [RLock, Money, pl.DataFrame, "Undefined"],
    ids=["lock", "no_json_form", "frame", "forward_ref"],
)
def test_an_event_type_conductor_cant_write_in_an_event_is_refused_where_the_registry_is_declared(
    event_type: Any,
):
    with pytest.raises(NodeDeclarationError) as refused:
        NodeRegistry(event_type=event_type)

    assert refused.value.problems[0].type == "type_not_supported"


@pytest.mark.parametrize("beside", ["def nodes alone", "an async node"])
@pytest.mark.parametrize("how", ["stream", "awaited", "plainly"])
def test_a_value_the_type_refuses_fails_the_call_however_the_run_is_started(how: str, beside: str):
    registry = NodeRegistry(event_type=ReadEvent)

    @registry.node("wrong")
    def wrong(text: str) -> str:
        with contextlib.suppress(InvalidCallError):
            emit("a text")
        return text

    @registry.node("later")
    def later(text: str) -> str:
        return text

    @registry.node("later-async")
    async def later_async(text: str) -> str:
        return text

    last = later if beside == "def nodes alone" else later_async
    ready = Graph.compile(make_graph(wrong, last), registry).with_inputs({"text": "a"})
    if how == "stream":
        ended = _streamed(ready)[1]
    else:
        ended = asyncio.run(ready.resume()) if how == "awaited" else ready.resume_sync()
    assert ended.cause is not None
    assert (ended.status, ended.cause.type) == ("failed", "invalid_event")


def test_run_resume_and_a_direct_call_drop_what_a_node_emits():
    registry, lines, read = _reading()

    resumed = Graph.compile(make_graph(lines, read), registry).run_sync({"text": "ab"})

    assert resumed.status == "complete"
    assert read("abc") == "abc"


@pytest.mark.parametrize("policy", [Policy(), Policy(concurrency=4)])
def test_a_registry_with_no_event_type_drops_what_a_node_emits_and_a_run_logs_it_once(
    policy: Policy, caplog: LogCaptureFixture
):
    """Each time a run goes on it logs one line, however many calls emit, and whether or not a stream listens."""
    caplog.set_level(logging.INFO, "conductor")
    registry, lines, read = _reading(policy, event_type=None)
    run = Graph.compile(make_graph(lines, read), registry).with_inputs({"text": "ab cd ef"})
    assert run.resume_sync().status == "complete"

    for before in (1, 2):
        events, ended = _streamed(run)

        assert ended.status == "complete"
        assert [event for event in events if isinstance(event, NodeEmitted)] == []
        assert [(r.name, r.levelname) for r in caplog.records] == [("conductor", "INFO")] * (
            before + 1
        )
    assert "PageRead" in caplog.text and "event_type" in caplog.text


def test_a_graph_a_node_runs_inside_its_call_keeps_its_nodes_values_out_of_the_outer_stream():
    registry, lines, read = _reading()
    inner = Graph.compile(make_graph(lines, read), registry)

    @registry.node("outer", title="Outer", description="For a test.")
    def outer(text: str) -> str:
        emit(Note(text="outer"))
        done = inner.run_sync({"text": text})
        emit(Note(text="outer again"))
        return str(done.outputs["result"])

    events, ended = _streamed(
        Graph.compile(make_graph(outer), registry).with_inputs({"text": "ab"})
    )

    assert ended.status == "complete"
    assert [event.event for event in events if isinstance(event, NodeEmitted)] == [
        Note(text="outer"),
        Note(text="outer again"),
    ]


# -- checking a value ---------------------------------------------------------------------------------


def test_a_value_the_event_type_refuses_fails_the_call_with_invalid_event_and_is_not_retried():
    registry, calls = NodeRegistry(event_type=ReadEvent), []

    @registry.node(
        "wrong",
        title="Wrong",
        description="For a test.",
        policy=Policy(retries=2, retry_delay=0.01, retry_on=(Exception,)),
    )
    def wrong(text: str) -> str:
        calls.append(text)
        emit({"type": "page_read", "page": "1"})
        return text

    events, ended = _streamed(Graph.compile(make_graph(wrong), registry).with_inputs({"text": "a"}))

    assert calls == ["a"]
    assert ended.status == "failed" and ended.cause is not None
    assert (ended.cause.type, ended.cause.loc) == ("invalid_event", ("wrong",))
    assert [_line(event) for event in events] == ["node_start wrong", "node_failed wrong"]


def test_a_node_that_catches_the_refusal_still_fails_with_invalid_event():
    registry = NodeRegistry(event_type=Note)

    @registry.node("hides", title="Hides", description="For a test.")
    def hides(text: str) -> str:
        try:
            emit("not a note")
        except InvalidCallError:
            pass
        return text

    _, ended = _streamed(Graph.compile(make_graph(hides), registry).with_inputs({"text": "a"}))

    assert ended.cause is not None and ended.cause.type == "invalid_event"


# -- a registry's event_type ----------------------------------------------------------------------------


def test_a_subregistry_names_the_same_event_type_or_none():
    page_read = NodeRegistry(event_type=PageRead)
    page_read.add_subregistry(NodeRegistry())
    page_read.add_subregistry(NodeRegistry(event_type=PageRead))

    with pytest.raises(NodeDeclarationError) as other:
        page_read.add_subregistry(NodeRegistry(event_type=Note))
    with pytest.raises(NodeDeclarationError) as on_it_only:
        NodeRegistry().add_subregistry(NodeRegistry(event_type=Note))

    assert [error.problems[0].type for error in (other.value, on_it_only.value)] == [
        "event_type_differs",
        "event_type_differs",
    ]
    assert page_read.event_type is PageRead
    assert page_read.filter(lambda definition: True).event_type is PageRead


# -- reading a value back -----------------------------------------------------------------------------


def test_an_emitted_value_reads_back_as_json_through_event_and_typed_through_event_of():
    registry, lines, read = _reading()
    events, _ = _streamed(
        Graph.compile(make_graph(lines, read), registry).with_inputs({"text": "a"})
    )
    (sent,) = [event for event in events if isinstance(event, NodeEmitted)]
    body = sent.model_dump_json()

    as_json = TypeAdapter(Event).validate_json(body)
    typed = TypeAdapter(EventOf[ReadEvent]).validate_json(body)

    assert as_json == NodeEmitted(
        at=sent.at, loc=("read",), call=("read", 0), event={"type": "page_read", "page": 1}
    )
    assert typed == sent and isinstance(typed, NodeEmitted) and typed.event == PageRead(page=1)


def test_a_streamed_value_writes_through_event_and_event_of_as_it_writes_itself_with_no_warning():
    registry, lines, read = _reading()
    events, _ = _streamed(
        Graph.compile(make_graph(lines, read), registry).with_inputs({"text": "a"})
    )
    (sent,) = [event for event in events if isinstance(event, NodeEmitted)]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        written = {
            TypeAdapter(Event).dump_json(sent),
            TypeAdapter(EventOf[ReadEvent]).dump_json(sent),
            sent.model_dump_json().encode(),
        }

    assert len(written) == 1


def test_every_event_reads_back_through_event_of_a_host_type_as_through_event():
    registry, lines, read = _reading()
    events, _ = _streamed(
        Graph.compile(make_graph(lines, read), registry).with_inputs({"text": "a"})
    )

    for event in events:
        body = event.model_dump_json()
        assert TypeAdapter(EventOf[ReadEvent]).validate_json(body) == event
        assert TypeAdapter(Event).validate_json(body).model_dump_json() == body


# -- the collector for a test ---------------------------------------------------------------------------


def test_emitted_collects_what_a_node_called_directly_emits_checked_against_the_registry():
    registry, _, read = _reading()

    with emitted(registry) as events:
        read("ab")

    assert events == [PageRead(page=1), PageRead(page=2)]
    with pytest.raises(InvalidCallError) as refused, emitted(registry):
        emit("a page")
    assert refused.value.problems[0].type == "invalid_event"


def test_emitted_raises_a_refusal_the_node_caught_as_its_block_ends():
    registry = NodeRegistry(event_type=Note)

    @registry.node("hides", title="Hides", description="For a test.")
    def hides(text: str) -> str:
        try:
            emit("not a note")
        except InvalidCallError:
            pass
        emit(Note(text="after"))
        return text

    with pytest.raises(InvalidCallError) as refused, emitted(registry) as events:
        hides("a")

    assert refused.value.problems[0].type == "invalid_event"
    assert events == [Note(text="after")]


def test_emitted_collects_nothing_for_a_registry_with_no_event_type_nor_after_its_block():
    registry, _, read = _reading()
    no_event_type, _, read_too = _reading(event_type=None)

    with emitted(no_event_type) as dropped:
        read_too("ab")
    with emitted(registry) as kept:
        read("a")
    read("ab")

    assert dropped == [] and kept == [PageRead(page=1)]
