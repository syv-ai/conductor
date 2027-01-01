"""Nodes that are an ``async def``: which event loop their calls run on, how many go at once, and how they are stopped.

One rule decides the loop. Awaited or iterated (``run``, ``resume``, ``stream``), they run on the caller's loop. Called
plainly (``run_sync``, ``resume_sync``), they run on one conductor makes.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import gc
import logging
import os
import signal
import threading
import time
import weakref
from asyncio import (
    AbstractEventLoop,
    CancelledError,
    IncompleteReadError,
    StreamReader,
    StreamWriter,
    Task,
)
from asyncio import Event as AsyncioEvent
from collections.abc import AsyncIterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Barrier, Thread
from threading import Event as ThreadEvent
from typing import Any

import pytest
from conductor import (
    SKIPPED,
    Ask,
    Context,
    ExternalError,
    Graph,
    InvalidCallError,
    NodeDeclarationError,
    NodeRegistry,
    Policy,
    Run,
    Series,
    emit,
    make_graph,
    node,
)
from conductor.events import NodeComplete, NodeEmitted, NodeFailed, NodeStart, RunCheckpoint, RunEnd
from conductor.testing import check_registry, emitted
from httpx import AsyncClient
from pytest import LogCaptureFixture, MonkeyPatch

#: Long enough that a test which waits it out has failed.
_FOR_EVER = 60.0


@dataclass
class Seen:
    """What the nodes of one test saw, and the events by which it steers them."""

    loops: list[AbstractEventLoop] = field(default_factory=list)
    threads: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    started: ThreadEvent = field(default_factory=ThreadEvent)
    over: ThreadEvent = field(default_factory=ThreadEvent)


def _graph(*nodes: Any, context_type: Any = Seen, **options: Any) -> Graph[Any]:
    """A graph of ``nodes`` in a line, each wired to the one before."""
    registry: NodeRegistry[Any] = NodeRegistry(context_type=context_type)
    registry.add(*nodes)
    return Graph.compile(make_graph(*nodes, **options), registry)


@node("pages", title="Pages", description="For a test.")
def pages(ctx: Context[Seen], count: int) -> Series[str]:
    ctx.threads.append(threading.current_thread().name)
    return [f"p{number}" for number in range(count)]


@node("translate", title="Translate", description="For a test.")
async def translate(ctx: Context[Seen], page: str) -> str:
    ctx.loops.append(asyncio.get_running_loop())
    await asyncio.sleep(0)
    return page.upper()


@node("join", title="Join", description="For a test.")
def join(texts: Series[str]) -> str:
    return "+".join(texts)


@node("wait", title="Wait", description="For a test.")
async def wait(ctx: Context[Seen], text: str) -> str:
    """Goes on until it is cancelled, and takes a few turns of the loop to clean up."""
    ctx.steps.append("started")
    ctx.started.set()
    try:
        await asyncio.sleep(_FOR_EVER)
    finally:
        for _ in range(3):
            await asyncio.sleep(0)
        ctx.steps.append("cleaned up")
    return text


async def _started(seen: Seen) -> None:
    """Waits until a node has set ``seen.started``, without blocking the loop the node runs on."""
    await asyncio.to_thread(seen.started.wait)


# -- which loop ---------------------------------------------------------------------------------------------------


async def test_awaited_an_async_node_runs_on_the_callers_loop():
    seen = Seen()
    run = await _graph(pages, translate, join).run({"count": 3}, context=seen)
    assert run.outputs == {"result": "P0+P1+P2"}
    assert set(seen.loops) == {asyncio.get_running_loop()}
    assert threading.current_thread().name not in seen.threads, "a def node never blocks the loop"


async def test_resume_goes_on_with_a_run_and_leaves_the_old_one():
    seen = Seen()
    run = _graph(translate).with_inputs({"page": "a"})
    assert (await run.resume(context=seen)).outputs == {"result": "A"}
    assert run.status == "ready", "the run it was called on is left as it was"
    assert seen.loops == [asyncio.get_running_loop()]


async def test_iterated_an_async_node_runs_on_the_loop_that_iterates():
    seen = Seen()
    events = [
        event
        async for event in _graph(pages, translate, join)
        .with_inputs({"count": 2})
        .stream(context=seen)
    ]
    assert isinstance(events[-1], RunEnd)
    assert events[-1].run.outputs == {"result": "P0+P1"}
    assert set(seen.loops) == {asyncio.get_running_loop()}


def test_called_plainly_an_async_node_runs_on_a_loop_conductor_makes():
    seen = Seen()
    run = _graph(pages, translate, join).run_sync({"count": 3}, context=seen)
    assert run.outputs == {"result": "P0+P1+P2"}
    assert len(set(seen.loops)) == 1
    for thread in threading.enumerate():
        if thread.name == "conductor-loop":
            thread.join(_FOR_EVER)
    assert seen.loops[0].is_closed(), "the loop closes once the call is over"
    assert threading.current_thread().name not in seen.threads, (
        "a def node never holds back a cancel"
    )


async def test_called_plainly_where_a_loop_runs_it_works_too():
    """As in a cell of a notebook."""
    seen = Seen()
    assert _graph(translate).run_sync({"page": "a"}, context=seen).outputs == {"result": "A"}
    assert seen.loops != [asyncio.get_running_loop()]


async def test_a_client_made_on_the_apps_loop_works_in_every_call():
    """An ``httpx.AsyncClient`` keeps its connections open between calls, each tied to the loop it was made on."""

    async def answer(reader: StreamReader, writer: StreamWriter) -> None:
        with contextlib.suppress(IncompleteReadError):
            while request := await reader.readuntil(b"\r\n\r\n"):
                path = request.split()[1]
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: %d\r\n\r\n%b" % (len(path), path))
        writer.close()

    @node("fetch", title="Fetch", description="For a test.", policy=Policy(concurrency=4))
    async def fetch(ctx: Context[AsyncClient], line: str) -> str:
        return (await ctx.get(f"/{line}")).text

    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return text.split()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    graph = _graph(lines, fetch, join, context_type=AsyncClient)
    async with server, AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
        assert (await client.get("/before")).text == "/before"
        first = await graph.run({"text": "a b c d e f"}, context=client)
        assert first.outputs == {"result": "/a+/b+/c+/d+/e+/f"}
        assert (await first.with_inputs({"text": "g a"}).resume(context=client)).outputs == {
            "result": "/g+/a"
        }
        assert (await client.get("/after")).text == "/after"


# -- the same as a def ----------------------------------------------------------------------------------------------


async def test_a_call_of_the_node_itself_is_awaited():
    assert await translate(Seen(), "a") == "A"


async def _both_ways(graph: Graph[Any], inputs: dict[str, object], context: Any = None) -> Run[Any]:
    """Runs the graph awaited and plainly, checks that the two runs say the same, and returns one."""
    awaited = await graph.run(inputs, context=context)
    called = await asyncio.to_thread(graph.run_sync, inputs, context=context)
    assert awaited.to_json() == called.to_json()
    return awaited


async def test_it_may_skip():
    @node("odd", title="Odd", description="For a test.")
    async def odd(number: int) -> int:
        return number if number % 2 else SKIPPED

    @node("numbers", title="Numbers", description="For a test.")
    def numbers(count: int) -> Series[int]:
        return list(range(count))

    @node("total", title="Total", description="For a test.")
    async def total(numbers: Series[int]) -> int:
        return sum(numbers)

    run = await _both_ways(_graph(numbers, odd, total), {"count": 6})
    assert run.outputs == {"result": 9}


async def test_it_may_ask_a_person():
    @node("approve", title="Approve", description="For a test.", asks=True)
    async def approve(line: str) -> bool:
        raise Ask(f"Approve {line}?")

    @node("write", title="Write", description="For a test.")
    async def write(approved: bool) -> str:
        return f"approved: {approved}"

    run = await _both_ways(_graph(approve, write), {"line": "a"})
    (waiting,) = run.waiting
    assert (run.status, waiting.prompt) == ("waiting", "Approve a?")
    answered = await run.with_answers(waiting, True).resume()
    assert answered.outputs == {"result": "approved: True"}


def test_an_ask_the_node_did_not_declare_is_refused_where_it_is_declared():
    async def approve(line: str) -> bool:
        raise Ask("Approve?")

    with pytest.raises(NodeDeclarationError) as refused:
        node("approve", title="Approve", description="For a test.")(approve)
    assert refused.value.problems[0].type == "ask_not_declared"


async def test_its_failures_are_retried_and_reported_like_any_nodes():
    tries: list[str] = []

    @node(
        "fetch",
        title="Fetch",
        description="For a test.",
        policy=Policy(retries=2, retry_delay=0, on_failure="skip"),
    )
    async def fetch(line: str) -> str:
        tries.append(line)
        await asyncio.sleep(0)
        if line == "b" or tries.count(line) < 2:
            raise ExternalError("busy")
        return line

    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return text.split()

    run = await _graph(lines, fetch, join).run({"text": "a b c"})
    assert (run.status, run.outputs) == ("complete", {"result": "a+c"})
    assert [(p.type, p.loc) for p in run.failed_calls] == [("external_failed", ("fetch", 1))]
    assert tries == ["a", "a", "b", "b", "b", "c", "c"]


async def test_what_it_raises_ends_the_run_failed():
    @node("divide", title="Divide", description="For a test.")
    async def divide(number: int) -> int:
        return number // 0

    run = await _both_ways(_graph(divide), {"number": 1})
    assert run.cause is not None
    assert (run.status, run.cause.type, run.cause.ctx["error"]) == (
        "failed",
        "execution_failed",
        "ZeroDivisionError",
    )


async def test_it_runs_inside_subgraphs_and_their_loops():
    from conductor import subgraph

    registry: NodeRegistry[Seen] = NodeRegistry(context_type=Seen)
    registry.add(pages, translate, join)
    booklet = subgraph("booklet", make_graph(pages, translate, join))

    @registry.node("counts", title="Counts", description="For a test.")
    async def counts(most: int) -> Series[int]:
        return list(range(1, most + 1))

    @registry.node("shelve", title="Shelve", description="For a test.")
    def shelve(booklets: Series[str]) -> str:
        return " ".join(booklets)

    registry.add(booklet)
    graph = Graph.compile(
        make_graph(
            counts,
            booklet,
            shelve,
            edges=[("counts.result", "booklet.count"), ("booklet.result", "shelve.booklets")],
        ),
        registry,
    )
    run = await _both_ways(graph, {"most": 3}, Seen())
    assert run.outputs == {"result": "P0 P0+P1 P0+P1+P2"}


async def test_it_may_run_a_graph_of_its_own():
    inner = _graph(translate)

    @node("outer", title="Outer", description="For a test.")
    async def outer(ctx: Context[Seen], page: str) -> str:
        return str((await inner.run({"page": page}, context=ctx)).outputs["result"])

    seen = Seen()
    assert (await _graph(outer).run({"page": "a"}, context=seen)).outputs == {"result": "A"}
    assert seen.loops == [asyncio.get_running_loop()]


async def test_what_it_emits_comes_between_its_start_and_its_outcome():
    registry = NodeRegistry(event_type=int)

    @registry.node("count", title="Count", description="For a test.")
    async def count(to: int) -> int:
        for number in range(to):
            emit(number)
            await asyncio.sleep(0)
        # a task the node starts sees the call too
        await asyncio.create_task(_emit_later(to))
        return to

    async def _emit_later(number: int) -> None:
        emit(number)

    graph = Graph.compile(make_graph(count), registry)
    told = [
        event.event if isinstance(event, NodeEmitted) else type(event)
        async for event in graph.with_inputs({"to": 2}).stream()
        if isinstance(event, NodeStart | NodeEmitted | NodeComplete)
    ]
    assert told == [NodeStart, 0, 1, 2, NodeComplete]
    with emitted(registry) as events:
        await count(1)
    assert events == [0, 1]


async def test_an_emitted_value_its_type_refuses_fails_the_call():
    registry = NodeRegistry(event_type=int)

    @registry.node("count", title="Count", description="For a test.")
    async def count(to: int) -> int:
        with contextlib.suppress(InvalidCallError):
            emit("one")
        return to

    run = await Graph.compile(make_graph(count), registry).run({"to": 2})
    assert run.cause is not None
    assert run.cause.type == "invalid_event"


async def test_what_it_returns_is_checked():
    @node("count", title="Count", description="For a test.")
    async def count(text: str) -> int:
        return text  # type: ignore[return-value]

    run = await _both_ways(_graph(count), {"text": "a"})
    assert run.cause is not None
    assert run.cause.type == "invalid_output"


async def test_the_context_variables_are_a_copy_as_on_a_pool_thread():
    who = ContextVar("who", default="nobody")

    @node("one", title="One", description="For a test.")
    async def one(text: str) -> str:
        saw = who.get()
        who.set("one")
        return f"{text}{saw}"

    @node("two", title="Two", description="For a test.")
    def two(text: str) -> str:
        saw = who.get()
        who.set("two")
        return f"{text}, {saw}"

    @node("three", title="Three", description="For a test.")
    async def three(text: str) -> str:
        return f"{text}, {who.get()}"

    who.set("the host")
    graph = _graph(one, two, three)
    # what the async node set, nobody sees; what the def node set, the calls after it do
    assert (await graph.run({"text": ""})).outputs == {"result": "the host, the host, two"}
    assert who.get() == "the host"


# -- how many at once -----------------------------------------------------------------------------------------------


@dataclass
class Gate:
    """Counts the calls inside it, and lets them go once ``size`` are."""

    size: int
    inside: int = 0
    most: int = 0
    opened: AsyncioEvent = field(default_factory=AsyncioEvent)

    async def pass_through(self) -> None:
        self.inside += 1
        self.most = max(self.most, self.inside)
        if self.inside == self.size:
            self.opened.set()
        await self.opened.wait()
        self.inside -= 1


async def test_concurrency_lets_that_many_go_at_once():
    @node("numbers", title="Numbers", description="For a test.")
    def numbers(count: int) -> Series[int]:
        return list(range(count))

    @node("pass", title="Pass", description="For a test.", policy=Policy(concurrency=3))
    async def through(ctx: Context[Gate], number: int) -> int:
        await ctx.pass_through()
        return number

    gate = Gate(3)
    run = await _graph(numbers, through, context_type=Gate).run({"count": 9}, context=gate)
    assert (run.status, gate.most) == ("complete", 3)


async def test_by_default_a_run_makes_one_call_at_a_time_of_any_node():
    """As for ``def`` nodes: two branches that set no ``concurrency`` take turns."""
    gate = Gate(1)

    def passes(id: str) -> Any:
        async def through(ctx: Context[Gate], number: int) -> int:
            await ctx.pass_through()
            await asyncio.sleep(0)
            return number

        return node(id, title=id, description="For a test.")(through)

    @node("numbers", title="Numbers", description="For a test.")
    def numbers(count: int) -> Series[int]:
        return list(range(count))

    left, right = passes("left"), passes("right")
    graph = _graph(
        numbers,
        left,
        right,
        context_type=Gate,
        edges=[("numbers.result", "left.number"), ("numbers.result", "right.number")],
        outputs={"left": "left.result", "right": "right.result"},
    )
    run = await graph.run({"count": 3}, context=gate)
    assert (run.status, gate.most) == ("complete", 1)


async def test_a_nodes_concurrency_counts_every_run_in_the_process():
    @node("pass", title="Pass", description="For a test.", policy=Policy(concurrency=1))
    async def through(ctx: Context[Gate], number: int) -> int:
        await ctx.pass_through()
        await asyncio.sleep(0)
        return number

    gate, graph = Gate(1), _graph(through, context_type=Gate)
    runs = await asyncio.gather(
        *(graph.run({"number": number}, context=gate) for number in range(5))
    )
    assert [run.outputs["result"] for run in runs] == [0, 1, 2, 3, 4]
    assert gate.most == 1


async def test_a_slow_def_node_and_a_slow_async_node_run_side_by_side():
    met = Barrier(2)

    @node("thread", title="Thread", description="For a test.", policy=Policy(concurrency=2))
    def on_a_thread(text: str) -> str:
        met.wait(_FOR_EVER)
        return text

    @node("loop", title="Loop", description="For a test.", policy=Policy(concurrency=2))
    async def on_the_loop(text: str) -> str:
        await asyncio.to_thread(met.wait, _FOR_EVER)
        return text

    graph = _graph(
        on_a_thread,
        on_the_loop,
        edges=[],
        inputs={"text": ["thread.text", "loop.text"]},
        outputs={"a": "thread.result", "b": "loop.result"},
    )
    run = await graph.run({"text": "x"})
    assert run.outputs == {"a": "x", "b": "x"}


# -- stopping -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("make_event", [ThreadEvent, AsyncioEvent])
async def test_a_cancel_ends_the_call_for_real_and_waits_for_its_clean_up(
    make_event: Any, caplog: LogCaptureFixture
):
    seen, cancel = Seen(), make_event()
    running = asyncio.create_task(
        _graph(wait).run({"text": "a"}, context=seen, cancel=cancel),
    )
    await _started(seen)
    cancel.set()
    run = await running
    assert seen.steps == ["started", "cleaned up"]
    assert run.cause is not None
    assert (run.status, run.cause.type, run.failed_calls) == ("cancelled", "run_cancelled", [])
    assert not caplog.records, "a call that was stopped is no failure"


def test_a_cancel_from_another_thread_ends_a_plain_run():
    seen, cancel = Seen(), ThreadEvent()
    Thread(target=lambda: (seen.started.wait(), cancel.set())).start()
    run = _graph(wait).run_sync({"text": "a"}, context=seen, cancel=cancel)
    assert (run.status, seen.steps) == ("cancelled", ["started", "cleaned up"])


@pytest.mark.parametrize("how", ["cancel", "attempt_timeout"])
async def test_a_call_is_cancelled_while_a_def_node_is_called_beside_it(how: str):
    """The two doors do the same: the ``def`` call goes on until the async one has cleaned up."""
    policy = Policy(concurrency=2, attempt_timeout=0.05 if how == "attempt_timeout" else None)

    @node("first", policy=policy)
    async def first(ctx: Context[Seen], text: str) -> str:
        ctx.started.set()
        try:
            await asyncio.sleep(_FOR_EVER)
        finally:
            ctx.over.set()
        return text

    @node("second")
    def second(ctx: Context[Seen], text: str) -> bool:
        ctx.started.wait(_FOR_EVER)
        if how == "cancel":
            cancel.set()
        return ctx.over.wait(10)

    graph = _graph(
        first,
        second,
        edges=[],
        inputs={"text": "first.text", "other": "second.text"},
        outputs={"first": "first.result", "second": "second.result"},
    )
    for run in (graph.run, functools.partial(asyncio.to_thread, graph.run_sync)):
        seen, cancel = Seen(), ThreadEvent()
        ended = await run({"text": "a", "other": "b"}, context=seen, cancel=cancel)
        assert ended.status == ("cancelled" if how == "cancel" else "failed")
        assert ended.results["second"] == {"result": True}


def test_a_keyboard_interrupt_in_a_plain_run_cancels_its_calls():
    # a shell that starts the tests in the background has them ignore the signal
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    seen = Seen()
    Thread(target=lambda: (seen.started.wait(), os.kill(os.getpid(), signal.SIGINT))).start()
    try:
        with pytest.raises(KeyboardInterrupt):
            _graph(wait).run_sync({"text": "a"}, context=seen)
    finally:
        signal.signal(signal.SIGINT, before)
    assert seen.steps == ["started", "cleaned up"]


def test_an_interrupt_just_as_the_loop_starts_cancels_its_calls(monkeypatch: MonkeyPatch):
    seen, start = Seen(), Thread.start

    def interrupted(thread: Thread) -> None:
        start(thread)
        if thread.name == "conductor-loop":
            seen.started.wait()
            raise KeyboardInterrupt

    monkeypatch.setattr(Thread, "start", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _graph(wait).run_sync({"text": "a"}, context=seen)
    assert seen.steps == ["started", "cleaned up"]


def test_an_interrupt_before_the_loop_starts_keeps_the_nodes_from_starting(
    monkeypatch: MonkeyPatch,
):
    seen, start = Seen(), Thread.start
    loops: list[Thread] = []

    def interrupted(thread: Thread) -> None:
        if thread.name != "conductor-loop":
            return start(thread)
        loops.append(thread)
        raise KeyboardInterrupt

    monkeypatch.setattr(Thread, "start", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _graph(wait).run_sync({"text": "a"}, context=seen)
    start(loops[0])  # the system starts it all the same, once the interrupt has been raised
    loops[0].join(timeout=10)
    assert not loops[0].is_alive()
    assert seen.steps == []


def test_a_plain_run_whose_loop_cant_be_made_raises_why(monkeypatch: MonkeyPatch):
    def no_files_left() -> AbstractEventLoop:
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(asyncio.events, "new_event_loop", no_files_left)
    with pytest.raises(OSError, match="Too many open files"):
        _graph(translate).run_sync({"page": "a"}, context=Seen())


async def test_a_cancelled_run_keeps_what_the_other_calls_gave():
    @node("quick", title="Quick", description="For a test.")
    async def quick(text: str) -> str:
        return text.upper()

    seen, cancel = Seen(), ThreadEvent()
    running = asyncio.create_task(
        _graph(quick, wait).run({"text": "a"}, context=seen, cancel=cancel)
    )
    await _started(seen)
    cancel.set()
    assert (await running).results == {"quick": {"result": "A"}, "wait": {"result": None}}


async def test_a_cancelled_call_is_not_told_as_a_failure():
    seen, cancel = Seen(), AsyncioEvent()
    told = []
    async for event in _graph(wait).with_inputs({"text": "a"}).stream(context=seen, cancel=cancel):
        told.append(type(event).__name__)
        if isinstance(event, NodeStart):
            await _started(seen)
            cancel.set()
    assert told == ["RunStart", "NodeStart", "RunEnd"]


async def test_a_node_that_skips_its_failures_is_not_skipped_for_a_cancel():
    @node("wait", title="Wait", description="For a test.", policy=Policy(on_failure="skip"))
    async def skips(ctx: Context[Seen], text: str) -> str:
        return await wait(ctx, text)

    seen, cancel = Seen(), ThreadEvent()
    running = asyncio.create_task(_graph(skips).run({"text": "a"}, context=seen, cancel=cancel))
    await _started(seen)
    cancel.set()
    run = await running
    assert (run.status, run.failed_calls) == ("cancelled", [])


async def test_a_cancel_also_ends_the_calls_a_failed_run_waits_for():
    @node("fail", title="Fail", description="For a test.", policy=Policy(concurrency=2))
    async def fail(ctx: Context[Seen], text: str) -> str:
        await _started(ctx)
        raise ValueError(text)

    @node("wait", title="Wait", description="For a test.", policy=Policy(concurrency=2))
    async def waits(ctx: Context[Seen], text: str) -> str:
        return await wait(ctx, text)

    seen, cancel = Seen(), AsyncioEvent()
    graph = _graph(
        waits,
        fail,
        edges=[],
        inputs={"text": ["wait.text", "fail.text"]},
        outputs={"a": "wait.result", "b": "fail.result"},
    )
    async for event in graph.with_inputs({"text": "a"}).stream(context=seen, cancel=cancel):
        if isinstance(event, NodeFailed):
            cancel.set()
        if isinstance(event, RunEnd):
            assert event.run.status == "failed", "how the run ended stands"
    assert seen.steps == ["started", "cleaned up"]


async def test_a_hand_back_waits_for_the_call_and_keeps_its_outcome():
    hand_back, may_return = ThreadEvent(), AsyncioEvent()

    @node("slow", title="Slow", description="For a test.")
    async def slow(ctx: Context[Seen], text: str) -> str:
        ctx.started.set()
        await may_return.wait()
        return text.upper()

    seen, last = Seen(), None
    stream = (
        _graph(slow, translate)
        .with_inputs({"text": "a"})
        .stream(context=seen, hand_back=hand_back, checkpoint_every=_FOR_EVER)
    )
    async for event in stream:
        if isinstance(event, NodeStart):
            await _started(seen)
            hand_back.set()
        if isinstance(
            event, RunCheckpoint
        ):  # the one made as the stream stops, with the call going on
            may_return.set()
            last = event.run
    assert last is not None
    assert (last.status, last.results["slow"]) == ("running", {"result": "A"})
    assert seen.loops == [], "no new call starts"


async def test_a_cancel_after_a_hand_back_ends_the_call_and_the_run_still_goes_on_later():
    seen, hand_back, cancel, last = Seen(), ThreadEvent(), ThreadEvent(), None
    stream = (
        _graph(wait)
        .with_inputs({"text": "a"})
        .stream(context=seen, hand_back=hand_back, cancel=cancel, checkpoint_every=_FOR_EVER)
    )
    async for event in stream:
        if isinstance(event, NodeStart):
            await _started(seen)
            hand_back.set()
        assert not isinstance(event, NodeFailed)
        if isinstance(event, RunCheckpoint):
            cancel.set()
            last = event.run
    assert last is not None
    assert (last.status, seen.steps) == ("running", ["started", "cleaned up"])


async def test_an_attempt_past_its_timeout_is_cancelled_and_made_again():
    @node(
        "slow",
        title="Slow",
        description="For a test.",
        policy=Policy(attempt_timeout=0.05, retries=1, retry_delay=0),
    )
    async def slow(ctx: Context[Seen], text: str) -> str:
        if ctx.steps:
            return text.upper()
        return await wait(ctx, text)

    seen = Seen()
    run = await _graph(slow).run({"text": "a"}, context=seen)
    assert (run.outputs, seen.steps) == ({"result": "A"}, ["started", "cleaned up"])


async def test_a_call_past_its_last_timeout_has_cleaned_up_when_the_run_is_over():
    @node("slow", title="Slow", description="For a test.", policy=Policy(attempt_timeout=0.05))
    async def slow(ctx: Context[Seen], text: str) -> str:
        return await wait(ctx, text)

    seen = Seen()
    run = await _graph(slow).run({"text": "a"}, context=seen)
    assert run.cause is not None
    assert (run.status, run.cause.type) == ("failed", "timeout")
    assert seen.steps == ["started", "cleaned up"]


async def test_cancelling_the_task_that_awaits_a_run_cancels_its_calls():
    seen = Seen()
    running = asyncio.create_task(_graph(wait).run({"text": "a"}, context=seen))
    await _started(seen)
    running.cancel()
    with pytest.raises(CancelledError):
        await running
    assert seen.steps == ["started", "cleaned up"], "it waited for the clean-up"


async def test_a_break_out_of_a_stream_cancels_an_async_call_at_once():
    """Nothing else holds the stream, so Python closes it as the loop is left."""
    seen, before = Seen(), _scheduler_threads()
    async for event in _graph(wait).with_inputs({"text": "a"}).stream(context=seen):
        if isinstance(event, NodeStart):
            await _started(seen)
            break
    await _until_scheduled_calls_end(before)
    assert seen.steps == ["started", "cleaned up"]


async def test_a_break_out_of_a_stream_lets_a_def_call_end_and_starts_no_other():
    calls, may_return, before = [], ThreadEvent(), _scheduler_threads()

    @node("slow", title="Slow", description="For a test.")
    def slow(page: str) -> str:
        calls.append(page)
        may_return.wait(_FOR_EVER)
        return page

    run = _graph(pages, slow).with_inputs({"count": 5})
    async for event in run.stream(context=Seen()):
        if isinstance(event, NodeStart) and event.loc == ("slow",):
            break
    # the stream is closed on the next turns of the loop, before the call returns
    for _ in range(5):
        await asyncio.sleep(0)
    may_return.set()
    await _until_scheduled_calls_end(before)
    assert calls == ["p0"]


async def test_a_stream_kept_in_a_variable_runs_on_after_a_break_until_it_is_closed():
    seen = Seen()
    events = _graph(wait).with_inputs({"text": "a"}).stream(context=seen)
    async for event in events:
        if isinstance(event, NodeStart):
            await _started(seen)
            break
    for _ in range(5):
        await asyncio.sleep(0)
    assert seen.steps == ["started"]
    await events.aclose()
    assert seen.steps == ["started", "cleaned up"], "it waited for the clean-up"


async def _until_scheduled_calls_end(before: list[Thread]) -> None:
    """Waits until the threads of the streams started since ``before`` have ended, without blocking the loop."""
    for thread in set(_scheduler_threads()) - set(before):
        await asyncio.to_thread(thread.join, _FOR_EVER)
        assert not thread.is_alive()


def _scheduler_threads() -> list[Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "conductor-scheduler"]


def test_a_loop_that_shuts_down_lets_the_node_clean_up_and_leaves_no_thread():
    seen, before = Seen(), _scheduler_threads()

    async def app() -> None:
        nobody_awaits = asyncio.create_task(_graph(wait).run({"text": "a"}, context=seen))
        await _started(seen)
        assert not nobody_awaits.done()

    asyncio.run(app())
    assert seen.steps == ["started", "cleaned up"]
    for thread in set(_scheduler_threads()) - set(before):
        thread.join(_FOR_EVER)
        assert not thread.is_alive()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_a_loop_that_closes_under_a_call_leaves_no_thread():
    """A loop stopped and closed by hand cancels nothing, so the call never comes back."""
    seen, before = Seen(), _scheduler_threads()
    loop = asyncio.new_event_loop()

    async def app() -> None:
        running = asyncio.ensure_future(_graph(wait).run({"text": "a"}, context=seen))
        await _started(seen)
        assert not running.done()
        loop.stop()

    loop.create_task(app())
    loop.run_forever()
    (thread,) = set(_scheduler_threads()) - set(before)
    loop.set_exception_handler(lambda loop, details: None)
    loop.close()
    thread.join(_FOR_EVER)
    assert not thread.is_alive()
    gc.collect()  # Python warns about the tasks the loop left here, not in a later test


async def test_a_stream_closed_before_a_retry_is_due_leaves_no_thread():
    """The run waits for nothing but the time of its retry, which is far off."""

    @node("busy", policy=Policy(retries=1, retry_delay=3600.0))
    async def busy(text: str) -> str:
        raise ExternalError("busy")

    before = _scheduler_threads()
    events = _graph(busy).stream({"text": "a"})
    async for event in events:
        if event.type == "node_retry":
            break
    await events.aclose()
    for thread in set(_scheduler_threads()) - set(before):
        await asyncio.to_thread(thread.join, _FOR_EVER)
        assert not thread.is_alive()


class _ReadEvent(ThreadEvent):
    """An event that keeps which threads read it, and raises ``fault`` once it has one."""

    def __init__(self) -> None:
        super().__init__()
        self.read_by: list[int] = []
        self.fault: BaseException | None = None

    def is_set(self) -> bool:
        self.read_by.append(threading.get_ident())
        if self.fault is not None:
            raise self.fault
        return super().is_set()


async def _idle_runs(cancels: list[_ReadEvent]) -> list[Task[Run[Any]]]:
    """A run for each of ``cancels``, all on this loop, each in a call that waits until it is cancelled."""
    graph, seen = _graph(wait), [Seen() for _ in cancels]
    runs = [
        asyncio.create_task(graph.run({"text": "a"}, context=each, cancel=cancel))
        for each, cancel in zip(seen, cancels, strict=True)
    ]
    for each in seen:
        await _started(each)
    return runs


async def test_runs_that_only_wait_sleep_while_one_thread_reads_the_cancel_of_each():
    cancels = [_ReadEvent() for _ in range(20)]
    runs = await _idle_runs(cancels)
    for cancel in cancels:
        cancel.read_by.clear()
    async with asyncio.timeout(_FOR_EVER):
        while any(len(cancel.read_by) < 3 for cancel in cancels):
            await asyncio.sleep(0.01)
    assert len({thread for cancel in cancels for thread in cancel.read_by}) == 1

    for cancel in cancels:
        cancel.set()
    assert {run.status for run in await asyncio.gather(*runs)} == {"cancelled"}


async def test_a_cancel_is_read_with_the_context_variables_of_its_own_run():
    """A host's own ``is_set`` may look up which run or request it is for."""
    request: ContextVar[str] = ContextVar("request")

    class AsksForItsRequest(_ReadEvent):
        def is_set(self) -> bool:
            requests.append(request.get("none"))
            return super().is_set()

    requests: list[str] = []
    runs = []
    cancels = {"first": AsksForItsRequest(), "second": AsksForItsRequest()}
    for name, cancel in cancels.items():
        request.set(name)
        runs += await _idle_runs([cancel])
    requests.clear()
    async with asyncio.timeout(_FOR_EVER):
        while len(requests) < 6:
            await asyncio.sleep(0.01)
    assert set(requests) == {"first", "second"}
    for cancel in cancels.values():
        cancel.set()
    await asyncio.gather(*runs)


@pytest.mark.parametrize("fault", [ConnectionError("the flag is out of reach"), CancelledError()])
async def test_a_cancel_that_raises_as_it_is_read_ends_its_own_run_alone(fault: BaseException):
    """A host may read its flag from elsewhere, in an ``is_set`` of its own, and that can fail."""
    faulty, other = _ReadEvent(), _ReadEvent()
    runs = await _idle_runs([faulty, other])
    faulty.fault = fault
    with pytest.raises(type(fault)):
        await asyncio.wait_for(runs[0], _FOR_EVER)
    other.set()
    assert (await asyncio.wait_for(runs[1], _FOR_EVER)).status == "cancelled"


@pytest.mark.slow
async def test_hundreds_of_runs_that_only_wait_take_next_to_no_processor_time():
    cancels = [_ReadEvent() for _ in range(300)]
    runs = await _idle_runs(cancels)
    before = time.process_time()
    await asyncio.sleep(2)
    assert time.process_time() - before < 0.2
    for cancel in cancels:
        cancel.set()
    await asyncio.gather(*runs)


async def test_a_cancelled_error_of_the_nodes_own_is_its_failure():
    @node("gives-up", title="Gives up", description="For a test.")
    async def gives_up(text: str) -> str:
        other = asyncio.get_running_loop().create_future()
        other.cancel()
        await other
        return text

    run = await _both_ways(_graph(gives_up), {"text": "a"})
    assert run.cause is not None
    assert (run.status, run.cause.ctx["error"]) == ("failed", "CancelledError")


@pytest.mark.slow
async def test_a_node_that_will_not_be_cancelled_does_not_hold_the_run_for_ever(
    caplog: LogCaptureFixture,
):
    let_go = AsyncioEvent()

    @node("stubborn", title="Stubborn", description="For a test.")
    async def stubborn(ctx: Context[Seen], text: str) -> str:
        ctx.started.set()
        while not let_go.is_set():
            with contextlib.suppress(CancelledError):
                await let_go.wait()
        return text

    seen, cancel = Seen(), ThreadEvent()
    running = asyncio.create_task(_graph(stubborn).run({"text": "a"}, context=seen, cancel=cancel))
    await _started(seen)
    cancel.set()
    with caplog.at_level(logging.WARNING, "conductor"):
        assert (await asyncio.wait_for(running, 30)).status == "cancelled"
    assert "stubborn was cancelled and still runs" in caplog.text
    let_go.set()


@pytest.mark.slow
def test_a_plain_run_waits_once_for_the_clean_up_and_not_for_work_left_behind():
    let_go, cancel = ThreadEvent(), ThreadEvent()

    @node("stubborn")
    async def stubborn(text: str) -> str:
        cancel.set()
        while not let_go.is_set():
            with contextlib.suppress(CancelledError):
                await asyncio.sleep(0.05)
        return text

    @node("leaves")
    async def leaves(text: str) -> str:
        asyncio.get_running_loop().run_in_executor(None, let_go.wait, _FOR_EVER)
        return text

    began = time.monotonic()
    assert _graph(stubborn).run_sync({"text": "a"}, cancel=cancel).status == "cancelled"
    assert time.monotonic() - began < 7, "one limit of 5 seconds"
    began = time.monotonic()
    assert _graph(leaves).run_sync({"text": "a"}).status == "complete"
    assert time.monotonic() - began < 2
    let_go.set()


@pytest.mark.parametrize("raised", [SystemExit, KeyboardInterrupt])
def test_an_exit_raised_in_a_node_comes_out_of_the_call_and_spares_the_loop(raised: Any):
    @node("leave", title="Leave", description="For a test.")
    async def leave(text: str) -> str:
        raise raised

    with pytest.raises(raised):
        _graph(leave).run_sync({"text": "a"})

    async def app() -> str:
        with contextlib.suppress(raised):
            await _graph(leave).run({"text": "a"})
        return "the loop goes on"

    assert asyncio.run(app()) == "the loop goes on"


# -- declaring ------------------------------------------------------------------------------------------------------


def _refusal(declare: Any) -> tuple[str, tuple[Any, ...]]:
    with pytest.raises(NodeDeclarationError) as refused:
        declare()
    (problem,) = refused.value.problems
    return problem.type, problem.loc


def test_an_async_generator_is_refused():
    async def words(text: str) -> AsyncIterator[str]:
        yield text

    declare = node("words", title="Words", description="For a test.")
    assert _refusal(lambda: declare(words)) == ("async_generator", ("words",))


@pytest.mark.parametrize("hook", ["compute_added_inputs", "compute_outputs"])
def test_an_async_hook_is_refused(hook: str):
    async def ports(names: list[str]) -> dict[str, type]:
        return {}

    def form(names: list[str]) -> dict[str, str]:
        return {}

    def form_with_added(names: list[str], **values: str) -> str:
        return ""

    function: Any = form if hook == "compute_outputs" else form_with_added
    declare: Any = node("form", title="Form", description="For a test.", **{hook: ports})  # type: ignore[arg-type]
    assert _refusal(lambda: declare(function)) == ("hook_async", ("form",))


def test_a_partial_is_refused_as_for_a_def():
    async def shout(line: str, mark: str) -> str:
        return line + mark

    declare: Any = node("shout", title="Shout", description="For a test.")
    kind, _ = _refusal(lambda: declare(functools.partial(shout, mark="!")))
    assert kind == "invalid_declaration_argument"


def test_an_async_method_is_a_node():
    class Shouter:
        async def shout(self, line: str) -> str:
            return line.upper()

    shout = node("shout", title="Shout", description="For a test.")(Shouter().shout)
    assert _graph(shout).run_sync({"line": "a"}).outputs == {"result": "A"}


@pytest.mark.filterwarnings("ignore:coroutine .* was never awaited:RuntimeWarning")
@pytest.mark.parametrize("output", [str, Any])
def test_a_coroutine_a_node_returns_is_never_its_output(output: Any):
    """A decorator's wrapper, a graph run without ``_sync`` and an ``await`` left out all end the same way."""
    inner = _graph(join)

    async def fetch(url: str) -> str:
        return url

    @functools.wraps(fetch)
    def wrapped(url: str) -> object:
        return fetch(url)

    def runs_a_graph(url: str) -> object:
        return inner.run({"texts": [url]})

    async def leaves_out_await(url: str) -> object:
        return fetch(url)

    for function in (wrapped, runs_a_graph, leaves_out_await):
        function.__annotations__["return"] = output
        run = _graph(node("fetch")(function)).run_sync({"url": "a"})
        assert run.cause is not None and run.cause.type == "invalid_output"
        (error,) = run.cause.ctx["errors"]
        assert (error["type"], error["msg"]) == (
            "not_awaited",
            "the node returned a coroutine, and nothing awaited it. Write the node as an async def that awaits it",
        )


def test_check_registry_runs_an_async_nodes_examples():
    registry = NodeRegistry()

    @registry.node("sort", title="Sort", description="For a test.")
    async def sort(lines: list[str]) -> str:
        await asyncio.sleep(0)
        lines.sort()
        return lines[0]

    found = check_registry(registry, examples={"sort": [{"lines": ["b", "a"]}]})
    assert [(problem.type, problem.loc) for problem in found] == [
        ("changed_its_inputs", ("sort", 1))
    ]


# -- run and run_sync -----------------------------------------------------------------------------------------------


async def test_again_is_awaited_and_again_sync_is_plain():
    seen = Seen()
    graph = _graph(translate)
    run = await graph.run({"page": "a"}, context=seen)
    assert (await run.again({"page": "b"}, context=seen)).outputs == {"result": "B"}
    assert run.again_sync({"page": "c"}, context=seen).outputs == {"result": "C"}
    assert [loop is asyncio.get_running_loop() for loop in seen.loops] == [True, True, False]


async def test_an_estimate_calls_async_nodes_that_cost_nothing_and_has_a_plain_twin():
    seen: list[AbstractEventLoop] = []

    @node("files", policy=Policy(costs_nothing=True))
    async def files(most: int) -> Series[str]:
        seen.append(asyncio.get_running_loop())
        return [f"f{number}" for number in range(most)]

    ready = _graph(files, translate).with_inputs({"most": 2})
    progress = await ready.estimate()
    assert progress.nodes["translate"].total == 2
    assert await asyncio.to_thread(ready.estimate_sync) == progress
    assert seen[0] is asyncio.get_running_loop() is not seen[1]


# asyncio's own Runner keeps a SystemExit that is raised through it
@pytest.mark.parametrize(
    ("raised", "plainly"), [(ValueError, True), (ValueError, False), (SystemExit, True)]
)
def test_a_call_that_raised_keeps_no_context_until_the_cycle_collector_runs(
    raised: Any, plainly: bool, monkeypatch: MonkeyPatch
):
    # pytest keeps every log record, each with its traceback
    monkeypatch.setattr(logging.getLogger("conductor"), "disabled", True)

    @node("fail")
    async def fail(ctx: Context[Seen], text: str) -> str:
        raise raised("no")

    graph = _graph(fail)

    def failed() -> weakref.ref[Seen]:
        context = Seen()
        with contextlib.suppress(raised):
            if plainly:
                graph.run_sync({"text": "a"}, context=context)
            else:
                asyncio.run(graph.run({"text": "a"}, context=context))
        for thread in threading.enumerate():
            if thread.name.startswith("conductor-"):
                thread.join(_FOR_EVER)
        return weakref.ref(context)

    gc.collect()
    gc.disable()
    try:
        assert failed()() is None
    finally:
        gc.enable()
