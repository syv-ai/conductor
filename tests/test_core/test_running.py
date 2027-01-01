"""Tests for how a run goes.

They cover what a run's events say, how ``resume()`` and ``stream()`` end (complete, failed, cancelled or timed
out), and what a saved run keeps.

``resume()`` calls every node that is ready, and keeps the outcome of each call. It goes on until the run is
complete, waits for a person, fails or stops. ``run.stream()`` does the same and yields events, the last of them
``run_end``. Breaking out of the loop, cancelling the task that reads it, or setting ``cancel`` stops it.

A node's ``Policy`` decides how it is called. Either it is called one item at a time, on the thread that called
``resume()`` or on the one thread a stream makes such calls on, or on pool threads, with a timeout on each attempt.
"""

import asyncio
import contextlib
import contextvars
import gc
import logging
import math
import signal
import subprocess
import sys
import threading
import time
from asyncio import CancelledError
from asyncio import Event as AsyncioEvent
from collections.abc import Callable, Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, Token
from decimal import Decimal
from itertools import count
from logging import Handler, LogRecord
from threading import Barrier, Condition, Semaphore, Thread, Timer
from threading import Event as ThreadEvent
from typing import Annotated, Any, TypedDict, get_args
from weakref import finalize

import polars as pl
import pytest
from conductor import (
    RUN_ENDED_EARLY,
    RUN_ENDED_FOR_GOOD,
    RUN_GOING_ON,
    SKIPPED,
    Ask,
    Context,
    ExternalError,
    Graph,
    GraphRecord,
    InvalidCallError,
    NodeDefinition,
    NodeError,
    NodeRegistry,
    NoneInputCall,
    Policy,
    Run,
    RunStatus,
    Series,
    Table,
    check_limits,
    host_type,
    make_graph,
    node,
    subgraph,
)
from conductor.events import NodeComplete, NodeStart
from pydantic import AfterValidator, BaseModel, model_serializer
from pytest import MonkeyPatch

from tests.test_core.nodes import place, registry_of

#: The longest any test here waits for a run, a thread or an event.
BOUND = 10.0


@node("split", title="Split", description="For a test.")
def split(text: str) -> Series[str]:
    return text.split(",") if text else []


@node("join", title="Join", description="For a test.")
def join(texts: Series[str]) -> str:
    return "+".join(texts)


def _numbers(count: int) -> str:
    return ",".join(str(i) for i in range(count))


def _record(
    registry: NodeRegistry,
    nodes: Mapping[str, str],
    edges: Sequence[tuple[str, str]],
    constants: Mapping[str, Any],
) -> GraphRecord:
    """Returns ``make_graph`` of ``nodes``, joined by exactly ``edges``, with these ``constants``.

    ``nodes`` maps each node id to the id of its definition in ``registry``. ``constants`` are keyed by
    ``"node.input"``.
    """
    return make_graph(
        *((node_id, registry[definition_id]) for node_id, definition_id in nodes.items()),
        edges=list(edges),
        constants=constants,
    )


def _per_item(definition: Any, items: int, *more: Any) -> Any:
    """Returns a graph in which ``split`` returns ``items`` items, and ``definition``, as node ``slow``, is called once
    per item."""
    return Graph.compile(
        {
            "nodes": {
                "split": {"node": "split", "inputs": {"text": {"constant": _numbers(items)}}},
                "slow": {
                    "node": definition.id,
                    "inputs": {"text": {"sources": [{"node": "split", "output": "result"}]}},
                },
            }
        },
        registry_of(split, definition, *more),
    )


def _events(run: Any, **kwargs: Any) -> list[Any]:
    async def collect() -> list[Any]:
        return [event async for event in run.stream(**kwargs)]

    return asyncio.run(asyncio.wait_for(collect(), BOUND))


def _bounded(coroutine: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coroutine, BOUND))


def _count_twice(calls: list[Any]) -> tuple[int, int]:
    """Counts the calls after 0.3 seconds, and again after 0.6.

    The two counts are equal when no call was still running.
    """
    time.sleep(0.3)
    seen = len(calls)
    time.sleep(0.3)
    return seen, len(calls)


# -- what the events say ---------------------------------------------------------------------


@node("addresses", title="Addresses", description="For a test.")
def addresses(text: str) -> Series[str | None]:
    return [part or None for part in text.split(",")]


@node("send", title="Send", description="For a test.")
def send(email: str) -> str:
    return f"sent {email}"


def test_node_complete_counts_the_none_input_items_and_the_saved_run_lists_them():
    graph = Graph.compile(make_graph(addresses, send), registry_of(addresses, send))

    events = _events(graph.with_inputs({"text": "ida@a.dk,,al@a.dk"}))

    (mail,) = [e for e in events if e.type == "node_complete" and e.loc[0] == "send"]
    assert (mail.count.finished, mail.count.none_input, mail.reused) == (3, 1, 0)
    read_back = Run.from_json(events[-1].run.to_json(), graph)
    assert read_back.none_input_calls == [NoneInputCall(loc=("send", 1), input="email")]
    assert read_back.results["send"]["result"] == ["sent ida@a.dk", None, "sent al@a.dk"]
    assert read_back.status == "complete"


def test_a_diamond_runs_each_branch_once_and_joins_them():
    calls: list[str] = []

    @node("source", title="Source", description="For a test.")
    def source(text: str) -> str:
        calls.append("source")
        return text

    @node("left", title="Left", description="For a test.")
    def left(text: str) -> str:
        calls.append("left")
        return text.upper()

    @node("right", title="Right", description="For a test.")
    def right(text: str) -> str:
        calls.append("right")
        return text[::-1]

    @node("meet", title="Meet", description="For a test.")
    def meet(a: str, b: str) -> str:
        return f"{a}|{b}"

    graph = Graph.compile(
        make_graph(
            ("s", source),
            ("l", left),
            ("r", right),
            ("m", meet),
            edges=[
                ("s.result", "l.text"),
                ("s.result", "r.text"),
                ("l.result", "m.a"),
                ("r.result", "m.b"),
            ],
        ),
        registry_of(source, left, right, meet),
    )

    events = _events(graph.with_inputs({"text": "abc"}))

    assert events[-1].run.outputs == {"result": "ABC|cba"}
    assert sorted(calls) == ["left", "right", "source"]
    assert [e.loc[0] for e in events if e.type == "node_complete"][-1] == "m"


class _Count(TypedDict):
    n: int


@node("grow", title="Grow", description="For a test.")
def _grow(xs: list[str], counts: Table[_Count], seen: list[str] = ["a"]) -> str:
    """Breaks the rule that a node never changes a value it is given, on a constant, a table and a default."""
    xs.append("x")
    seen.append("x")
    counts[0, "n"] = counts[0, "n"] + 1
    return f"{len(xs)} {len(seen)} {counts[0, 'n']}"


def _growing() -> Graph[Any]:
    return Graph.compile(
        make_graph(
            _grow,
            constants={"grow.xs": ["a"], "grow.counts": [{"n": 1}]},
            inputs={"seen": "grow.seen"},
        ),
        registry_of(_grow),
    )


def test_a_node_that_changes_its_constants_and_a_default_changes_them_only_in_its_own_run():
    graph = _growing()

    runs = [graph.run_sync() for _ in range(3)]

    assert [run.outputs for run in runs] == [{"result": "2 2 2"}] * 3


def test_a_run_with_its_own_constants_still_reuses_a_call_of_an_earlier_run_of_the_graph():
    calls: list[str] = []

    @node("size", title="Size", description="For a test.")
    def size(xs: list[str], counts: Table[_Count]) -> int:
        calls.append("size")
        return len(xs) + counts.height

    graph = Graph.compile(
        make_graph(size, constants={"size.xs": ["a"], "size.counts": [{"n": 1}, {"n": 2}]}),
        registry_of(size),
    )
    first = graph.run_sync()

    again = graph.run_sync(previous=first)

    assert calls == ["size"]
    assert again.outputs == first.outputs == {"result": 3}


def test_a_failed_item_fails_the_node_naming_the_item_and_the_node_collecting_it_never_starts():
    @node("picky", title="Picky", description="For a test.")
    def picky(text: str) -> str:
        if text == "1":
            raise ValueError("not this one")
        return text

    graph = Graph.compile(
        make_graph(split, picky, join, constants={"split.text": "0,1,2"}),
        registry_of(split, picky, join),
    )

    events = _events(graph.with_inputs())

    (failed,) = [e for e in events if e.type == "node_failed"]
    assert (failed.loc[0], failed.cause.type, failed.cause.loc) == (
        "picky",
        "execution_failed",
        ("picky", 1),
    )
    assert not [e for e in events if getattr(e, "loc", None) == ("join",)]
    assert events[-1].run.status == "failed" and events[-1].run.results["join"]["result"] is None


def test_outputs_leave_out_a_skipped_output_and_a_failed_run_keeps_what_it_made():
    @node("only-short", title="Only short", description="For a test.")
    def only_short(text: str) -> str:
        return text if len(text) < 3 else SKIPPED

    @node("fails-on-c", title="Fails on c", description="For a test.")
    def fails_on_c(text: str) -> str:
        if text == "c":
            raise ValueError("no c")
        return text

    skipping = Graph.compile(
        make_graph(("o", only_short)),
        registry_of(only_short),
    )
    assert skipping.run_sync({"text": "long"}).outputs == {"result": None}
    assert skipping.run_sync({"text": "ab"}).outputs == {"result": "ab"}

    failing = Graph.compile(make_graph(split, fails_on_c), registry_of(split, fails_on_c))
    failed = failing.run_sync({"text": "a,b,c"})
    assert failed.status == "failed" and failed.results["fails-on-c"]["result"] == ["a", "b", None]


def test_progress_counts_items_between_start_and_complete_with_the_total_once_the_items_are_known():
    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        return text

    events = _events(_per_item(echo, 3).with_inputs())

    kinds = [(e.type, getattr(e, "loc", None)) for e in events]
    progress = [e for e in events if e.type == "node_progress" and e.loc[0] == "slow"]
    assert (
        progress and all(e.count.total == 3 for e in progress) and progress[-1].count.finished >= 1
    )
    assert (
        kinds.index(("node_start", ("slow",)))
        < kinds.index(("node_progress", ("slow",)))
        < kinds.index(("node_complete", ("slow",)))
    )


def test_a_fast_node_over_many_items_reports_progress_a_few_times_a_second_ending_on_its_last_count():
    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        return text

    started = time.monotonic()
    events = _events(_per_item(echo, 20_000).with_inputs())
    took = time.monotonic() - started

    progress = [e for e in events if e.type == "node_progress" and e.loc[0] == "slow"]
    assert len(progress) <= took / 0.25 + 2
    assert (progress[-1].count.finished, progress[-1].count.total) == (20_000, 20_000)
    complete = next(
        i for i, e in enumerate(events) if e.type == "node_complete" and e.loc[0] == "slow"
    )
    assert events.index(progress[-1]) < complete


def test_a_run_that_ends_waiting_reports_the_last_progress_of_the_node_that_waits():
    @node("maybe", title="Maybe", description="For a test.", asks=True)
    def maybe(text: str) -> str:
        if text == "ask":
            raise Ask("Is this right?")
        return text

    graph = Graph.compile(
        make_graph(split, maybe, constants={"split.text": "ask,b,c"}), registry_of(split, maybe)
    )

    events = _events(graph.with_inputs())

    last = [e for e in events if e.type == "node_progress" and e.loc[0] == "maybe"][-1]
    assert (last.count.finished, last.count.total) == (2, 3)
    assert events[-1].status == "waiting"


def test_a_node_in_a_loop_over_an_empty_series_reports_no_progress():
    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        return text

    events = _events(_per_item(echo, 0).with_inputs())

    assert not [e for e in events if e.type == "node_progress" and e.loc[0] == "slow"]
    assert events[-1].status == "complete" and events[-1].run.results["slow"]["result"] == []


# -- the policy a node is called by ------------------------------------------------------------


def test_the_policy_of_the_version_the_graph_is_pinned_at_is_the_one_a_run_obeys():
    calls: list[int] = []

    @node(
        "fetch",
        title="Fetch one",
        description="For a test.",
        policy=Policy(retries=2, retry_delay=0.01),
    )
    def fetch_one(text: str) -> str:
        calls.append(1)
        if len(calls) < 3:
            raise ExternalError("try again")
        return "one"

    @node(
        "fetch",
        title="Fetch two",
        description="For a test.",
        replaces=fetch_one,
        policy=Policy(retries=0),
    )
    def fetch_two(text: str) -> str:
        calls.append(2)
        raise ExternalError("never retried")

    registry = registry_of(fetch_two)
    pinned = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "f": {
                    "node": "fetch",
                    "version": 1,
                    "inputs": {"text": {"graph_input": "text"}},
                }
            },
            "outputs": {"result": {"node": "f", "output": "result"}},
        },
        registry,
    )
    newest = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "f": {
                    "node": "fetch",
                    "version": 2,
                    "inputs": {"text": {"graph_input": "text"}},
                }
            },
            "outputs": {"result": {"node": "f", "output": "result"}},
        },
        registry,
    )

    assert pinned.run_sync({"text": "x"}).outputs == {"result": "one"} and calls == [1, 1, 1]
    calls.clear()
    assert newest.run_sync({"text": "x"}).status == "failed" and calls == [2]


def test_nodes_at_concurrency_one_are_all_called_on_the_callers_thread():
    """A chain of 100 nodes over 20 items is called on one thread, the one that called ``run``."""
    seen: set[int] = set()

    @node("step", title="Step", description="For a test.")
    def step(text: str) -> str:
        seen.add(threading.get_ident())
        return text

    nodes = {"s": "split", **{f"n{i}": "step" for i in range(100)}}
    edges = [("s.result", "n0.text")] + [(f"n{i - 1}.result", f"n{i}.text") for i in range(1, 100)]
    registry = registry_of(split, step)
    graph = Graph.compile(_record(registry, nodes, edges, {"s.text": _numbers(20)}), registry)

    assert graph.run_sync().status == "complete"
    assert seen == {threading.get_ident()}


#: A context variable a host sets around a run, such as the id of a trace.
_SET_BY_HOST: ContextVar[str] = ContextVar("set_by_host", default="not set")


@pytest.mark.parametrize(
    "policy",
    [Policy(), Policy(concurrency=2), Policy(attempt_timeout=BOUND)],
    ids=["in order", "concurrency", "timeout"],
)
def test_a_call_sees_the_context_variables_of_the_code_that_resumes_or_streams_its_run_on_any_thread(
    policy: Policy,
) -> None:
    """A node reads what the host set around ``resume()`` or ``stream()``, on the run's thread or a pool thread.

    The scheduler's thread and each pool thread get a copy of the caller's context variables, as
    ``asyncio.to_thread`` gives them. So a trace's id or a run's id set by the host reaches every call.
    """
    seen: list[str] = []

    @node("read_variable", title="Read variable", description="For a test.", policy=policy)
    def read_variable(text: str) -> str:
        seen.append(_SET_BY_HOST.get())
        return text

    graph = Graph.compile(make_graph(read_variable), registry_of(read_variable))

    def resumed() -> None:
        _SET_BY_HOST.set("resumed")
        graph.run_sync({"text": "x"})

    async def streamed() -> None:
        _SET_BY_HOST.set("streamed")
        async for _ in graph.with_inputs({"text": "x"}).stream():
            pass

    contextvars.copy_context().run(resumed)
    asyncio.run(streamed())
    assert seen == ["resumed", "streamed"]


def _streamed(run: Run[Any], **settings: Any) -> Run[Any]:
    """Streams ``run`` to its end and returns the run of the last event."""
    return _events(run, **settings)[-1].run


@pytest.mark.parametrize("go", [Run.resume_sync, _streamed], ids=["resume", "stream"])
def test_a_call_made_in_order_sees_the_context_variables_the_calls_before_it_set(
    go: Callable[[Run[Any]], Run[Any]],
) -> None:
    """``opens`` sets a variable, as a tracer's span does, ``reads`` reads it, and ``closes`` resets it by its token.

    A token works only in the context it was made in, so the three calls share one. A call on a pool thread,
    ``pooled``, gets a copy of that context.
    """
    tokens: list[Token[str]] = []

    @node("opens", title="Opens", description="For a test.")
    def opens(text: str) -> str:
        tokens.append(_SET_BY_HOST.set("a span"))
        return text

    @node("reads", title="Reads", description="For a test.")
    def reads(text: str) -> str:
        return _SET_BY_HOST.get()

    @node("pooled", title="Pooled", description="For a test.", policy=Policy(concurrency=2))
    def pooled(text: str) -> str:
        return f"{text}, {_SET_BY_HOST.get()}"

    @node("closes", title="Closes", description="For a test.")
    def closes(text: str) -> str:
        _SET_BY_HOST.reset(tokens.pop())
        return f"{text}, {_SET_BY_HOST.get()}"

    graph = Graph.compile(
        make_graph(opens, reads, pooled, closes), registry_of(opens, reads, pooled, closes)
    )

    run = contextvars.copy_context().run(go, graph.with_inputs({"text": "x"}))
    assert run.outputs == {"result": "a span, a span, not set"}


def test_a_call_on_a_pool_thread_doesnt_see_a_variable_a_running_call_has_set_for_itself():
    """``b_own`` sets a variable while it runs, and puts it back before it returns. The second call of ``a_pooled``
    starts meanwhile, and must not see it."""
    set_now, seen = ThreadEvent(), ThreadEvent()

    @node(
        "a_pooled", title="Pooled", description="For a test.", policy=Policy(attempt_timeout=BOUND)
    )
    def a_pooled(n: int) -> str:
        if n == 0:
            set_now.wait(BOUND)
        else:
            seen.set()
        return _SET_BY_HOST.get()

    @node("b_own", title="Own", description="For a test.")
    def b_own(n: Series[int]) -> bool:
        token = _SET_BY_HOST.set("only during b_own")
        set_now.set()
        try:
            return seen.wait(BOUND / 2)
        finally:
            _SET_BY_HOST.reset(token)

    graph = make_graph(
        numbers,
        a_pooled,
        b_own,
        edges=[("numbers.result", "a_pooled.n"), ("numbers.result", "b_own.n")],
        outputs={"own": "b_own.result", "pooled": "a_pooled.result"},
    )
    prepared = Graph.compile(graph, registry_of(numbers, a_pooled, b_own)).with_inputs(
        {"n": [0, 1]}
    )

    assert _streamed(prepared).outputs == {"own": True, "pooled": ["not set", "not set"]}


def test_a_stream_makes_the_calls_of_nodes_without_threads_in_order_on_one_thread():
    """The calls come in the order ``resume()`` makes them, all on one thread."""
    calls: list[tuple[str, str]] = []
    threads: set[int] = set()

    def called(name: str, text: str) -> str:
        calls.append((name, text))
        threads.add(threading.get_ident())
        return text

    @node("first", title="First", description="For a test.")
    def first(text: str) -> str:
        return called("first", text)

    @node("second", title="Second", description="For a test.", policy=Policy(concurrency=1))
    def second(text: str) -> str:
        return called("second", text)

    graph = Graph.compile(
        make_graph(split, first, second, join), registry_of(split, first, second, join)
    )
    run = graph.with_inputs({"text": _numbers(20)})

    run.resume_sync()
    resumed = calls.copy()
    calls.clear()
    threads.clear()
    assert _streamed(run).status == "complete"
    assert calls == resumed and len(threads) == 1


def test_a_run_in_a_long_call_doesnt_hold_up_another_run_that_ends_a_call_it_waits_for():
    """Run ``busy`` waits for ``gate``, which run ``other`` is calling, and is in a call of ``long`` meanwhile.

    ``other`` lets the runs it wakes go first only if they can make a call now. ``busy`` can't: its ``long`` returns
    only once ``other`` has ended.
    """
    gate_called, long_called, other_ended = ThreadEvent(), ThreadEvent(), ThreadEvent()

    @node("gate", title="Gate", description="For a test.", policy=Policy(concurrency=1))
    def gate(text: str) -> bool:
        gate_called.set()
        return long_called.wait(BOUND)

    @node("long", title="Long", description="For a test.")
    def long(line: str) -> bool:
        time.sleep(0.05)  # until the run waits for this call
        long_called.set()
        return other_ended.wait(BOUND / 2)

    registry = registry_of(gate, long)
    other = Graph.compile(make_graph(gate), registry).with_inputs({"text": "x"})
    busy = Graph.compile(
        make_graph(gate, long, edges=[], outputs={"long": "long.result"}), registry
    ).with_inputs({"text": "x", "line": "y"})

    def end_other() -> None:
        _streamed(other)
        other_ended.set()

    thread = Thread(target=end_other)
    thread.start()
    assert gate_called.wait(BOUND)
    ended = _streamed(busy)
    thread.join(BOUND)
    assert ended.outputs == {"result": True, "long": True}


def test_a_call_that_fails_after_the_timeout_passed_fails_a_stream_as_it_fails_resume():
    @node("late", title="Late", description="For a test.")
    def late(text: str) -> str:
        time.sleep(0.2)
        raise NodeError("no")

    prepared = Graph.compile(make_graph(late), registry_of(late)).with_inputs({"text": "x"})

    assert prepared.resume_sync(timeout=0.01).status == "failed"
    assert _streamed(prepared, timeout=0.01).status == "failed"


def test_a_process_that_exits_doesnt_wait_for_a_streams_call_in_order():
    """The call would take a minute. Its thread is a daemon, so the process ends without it."""
    script = """
import asyncio, time
from conductor import Graph, NodeRegistry, make_graph

registry = NodeRegistry()

@registry.node("long", title="Long", description="For a test.")
def long(text: str) -> str:
    print("called", flush=True)
    time.sleep(60)
    return text

async def main():
    async for event in Graph.compile(make_graph(long), registry).with_inputs({"text": "x"}).stream():
        if event.type == "node_start":
            await asyncio.sleep(0.2)
            return

asyncio.run(main())
"""
    ended = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30, check=True
    )
    assert ended.stdout == "called\n"


def test_the_retry_delay_doubles_each_time_and_another_item_is_called_while_a_retry_waits():
    tries: dict[str, int] = {}
    finished: list[str] = []

    @node(
        "flaky",
        title="Flaky",
        description="For a test.",
        policy=Policy(concurrency=1, retries=3, retry_delay=0.02),
    )
    def flaky(text: str) -> str:
        tries[text] = tries.get(text, 0) + 1
        if text == "flaky" and tries[text] <= 3:
            raise ExternalError("try again")
        finished.append(text)
        return text

    graph = Graph.compile(
        make_graph(split, flaky, constants={"split.text": "flaky,steady"}),
        registry_of(split, flaky),
    )

    events = _events(graph.with_inputs())

    assert [e.delay for e in events if e.type == "node_retry"] == [0.02, 0.04, 0.08]
    assert finished == ["steady", "flaky"]


def test_an_instant_node_beside_forty_slow_items_does_not_time_out():
    """An attempt's timeout counts from when its call starts, never while it waits for a thread."""
    calls: list[str] = []

    @node("sleeper", title="Sleeper", description="For a test.", policy=Policy(concurrency=40))
    def sleeper(text: str) -> str:
        calls.append(text)
        time.sleep(0.5)
        return text

    @node("instant", title="Instant", description="For a test.", policy=Policy(attempt_timeout=0.1))
    def instant(texts: Series[str]) -> str:
        return "now"

    graph = Graph.compile(
        {
            "nodes": {
                "split": {"node": "split", "inputs": {"text": {"constant": _numbers(40)}}},
                "slow": {
                    "node": "sleeper",
                    "inputs": {"text": {"sources": [{"node": "split", "output": "result"}]}},
                },
                "i": {
                    "node": "instant",
                    "inputs": {"texts": {"sources": [{"node": "split", "output": "result"}]}},
                },
            },
            "outputs": {"result": {"node": "i", "output": "result"}},
        },
        registry_of(split, sleeper, instant),
    )

    run = graph.run_sync()

    assert run.status == "complete" and run.outputs["result"] == "now" and len(calls) == 40


def test_calls_returning_out_of_order_on_threads_are_listed_in_item_order_in_the_run_a_checkpoint_and_a_saved_run():
    """Calls on threads may return in any order, but a run always lists a node's calls in item order."""

    @node(
        "first-is-last",
        title="First is last",
        description="For a test.",
        policy=Policy(concurrency=4),
    )
    def first_is_last(text: str) -> str | None:
        if text == "0":
            time.sleep(0.3)  # the first item returns after all the others
        return None

    @node("needs-text", title="Needs text", description="For a test.")
    def needs_text(text: str) -> str:
        return text

    graph = Graph.compile(
        {
            "nodes": {
                "split": {"node": "split", "inputs": {"text": {"constant": _numbers(4)}}},
                "slow": {
                    "node": "first-is-last",
                    "inputs": {"text": {"sources": [{"node": "split", "output": "result"}]}},
                },
                "after": {
                    "node": "needs-text",
                    "inputs": {"text": {"sources": [{"node": "slow", "output": "result"}]}},
                },
            }
        },
        registry_of(split, first_is_last, needs_text),
    )
    in_item_order = [("after", 0), ("after", 1), ("after", 2), ("after", 3)]

    async def streamed() -> list[Any]:
        return [event async for event in graph.with_inputs().stream(checkpoint_every=0.0001)]

    events = asyncio.run(asyncio.wait_for(streamed(), BOUND))
    run = events[-1].run
    checkpoints = [event.run for event in events if event.type == "run_checkpoint"]

    assert [call.loc for call in run.none_input_calls] == in_item_order
    assert [
        call.loc for call in Run.from_json(run.to_json(), graph).none_input_calls
    ] == in_item_order
    assert checkpoints and all(
        [call.loc for call in checkpoint.none_input_calls]
        == sorted(call.loc for call in checkpoint.none_input_calls)
        for checkpoint in checkpoints
    )
    assert any(
        len(checkpoint.none_input_calls) > 1 for checkpoint in checkpoints
    )  # some checkpoint has later items before the first


@pytest.mark.parametrize("items", [None, 3])
def test_a_node_made_ready_by_each_of_its_two_upstream_nodes_is_called_once(items: int | None):
    """A node that each of two upstream nodes makes ready is still called only once.

    A call that returns on a thread makes the nodes after it ready. A call made ready twice is still one call.
    """
    calls: list[tuple[str, str]] = []

    @node(
        "from-a-thread",
        title="From a thread",
        description="For a test.",
        policy=Policy(concurrency=2),
    )
    def from_a_thread(text: str) -> str:
        time.sleep(0.01)
        return text

    @node("left", title="Left", description="For a test.")
    def left(text: str) -> str:
        return text + "a"

    @node("right", title="Right", description="For a test.")
    def right(text: str) -> str:
        return text + "b"

    @node("both", title="Both", description="For a test.")
    def both(left: str, right: str) -> str:
        calls.append((left, right))
        return left + right

    first, constants = (
        ({}, {"s.text": "x"})
        if items is None
        else ({"split": "split"}, {"split.text": _numbers(items)})
    )
    registry = registry_of(split, from_a_thread, left, right, both)
    graph = Graph.compile(
        _record(
            registry,
            {**first, "s": "from-a-thread", "a": "left", "b": "right", "r": "both"},
            [
                *([] if items is None else [("split.result", "s.text")]),
                ("s.result", "a.text"),
                ("s.result", "b.text"),
                ("a.result", "r.left"),
                ("b.result", "r.right"),
            ],
            constants,
        ),
        registry,
    )

    run = graph.run_sync()

    assert run.status == "complete"
    assert sorted(calls) == (
        [("xa", "xb")] if items is None else [(f"{i}a", f"{i}b") for i in range(items)]
    )


@pytest.mark.parametrize("concurrency", [1, 4])
@pytest.mark.parametrize("shape", ["chain", "per_item_then_collected"])
def test_one_resume_calls_every_node_its_own_calls_make_ready_and_another_resume_calls_nothing(
    shape: str, concurrency: int
):
    """One ``resume()`` completes a graph that asks no person, and a second ``resume()`` calls nothing.

    ``resume()`` tries each node after the nodes before it. So one call is enough, whether the first node is called on
    the caller's thread or on others.
    """
    calls: list[str] = []

    @node("first", title="First", description="For a test.", policy=Policy(concurrency=concurrency))
    def first(text: str) -> str:
        calls.append(f"first {text}")
        return text

    @node("then", title="Then", description="For a test.")
    def then(text: str) -> str:
        calls.append(f"then {text}")
        return text + "!"

    @node("last", title="Last", description="For a test.")
    def last(texts: Series[str]) -> str:
        calls.append("last")
        return "+".join(texts)

    if shape == "chain":
        nodes, constants = {"f": "first", **{f"t{i}": "then" for i in range(5)}}, {"f.text": "x"}
        edges = [("f.result", "t0.text"), *((f"t{i}.result", f"t{i + 1}.text") for i in range(4))]
        expected, outputs = 6, {"result": "x!!!!!"}
    else:
        nodes, constants = (
            {"split": "split", "f": "first", "t": "then", "l": "last"},
            {"split.text": _numbers(4)},
        )
        edges = [("split.result", "f.text"), ("f.result", "t.text"), ("t.result", "l.texts")]
        expected, outputs = 9, {"result": "0!+1!+2!+3!"}
    registry = registry_of(split, first, then, last)
    graph = Graph.compile(_record(registry, nodes, edges, constants), registry)

    run = graph.run_sync()

    assert run.status == "complete" and run.outputs == outputs and len(calls) == expected
    assert all(value is not None for values in run.results.values() for value in values.values())
    assert (
        run.resume_sync().outputs == outputs
        and Run.from_json(run.to_json(), graph).resume_sync().outputs == outputs
        and len(calls) == expected
    )


def test_a_run_has_no_deadline_by_default_and_a_slow_node_runs_to_the_end():
    @node("slow-second", title="Slow second", description="For a test.")
    def slow_second(text: str) -> str:
        time.sleep(1.0)
        return "done"

    graph = Graph.compile(
        make_graph(("s", slow_second)),
        registry_of(slow_second),
    )

    assert graph.run_sync({"text": "x"}).outputs == {"result": "done"}


class _AtOnce:
    """Counts how many calls of a node run at once.

    Each call waits, for at most ``seconds``, until more than ``cap`` calls are running. So calls that are allowed to
    overlap really do overlap. Calls that aren't allowed to show it by never getting there.

    Attributes:
        most: The most calls that ran at once.
        calls: How many calls were made.
    """

    def __init__(self, cap: int, seconds: float = 0.1) -> None:
        self.cap, self.seconds = cap, seconds
        self.now, self.most, self.calls = 0, 0, 0
        self.changed = Condition()

    def call(self, release: ThreadEvent | None = None) -> None:
        """Makes one call.

        It runs until more than ``cap`` calls run or ``seconds`` pass, then until ``release`` is set.
        """
        with self.changed:
            self.now, self.calls = self.now + 1, self.calls + 1
            self.most = max(self.most, self.now)
            self.changed.notify_all()
            self.changed.wait_for(lambda: self.now > self.cap, timeout=self.seconds)
        if release is not None:
            release.wait(BOUND)
        with self.changed:
            self.now -= 1
            self.changed.notify_all()

    def wait_until_running(self, calls: int) -> None:
        with self.changed:
            assert self.changed.wait_for(lambda: self.now == calls, timeout=BOUND), self.now


def _in_two_places(definition: Any, items: int) -> Graph:
    """Returns a graph in which ``split`` returns ``items`` items, and ``definition`` is called once per item in two
    places, ``a`` and ``b``."""
    return Graph.compile(
        make_graph(
            ("split", split),
            ("a", definition),
            ("b", definition),
            edges=[("split.result", "a.text"), ("split.result", "b.text")],
            constants={"split.text": _numbers(items)},
            outputs={"a": "a.result", "b": "b.result"},
        ),
        registry_of(split, definition),
    )


def _in_threads(*functions: Callable[[], Any]) -> list[Any]:
    """Calls each of ``functions`` on a thread of its own, all at once, and returns what each returned.

    If one of them raised, the error is raised again here.
    """
    returned: list[Any] = [None] * len(functions)
    raised: list[BaseException] = []

    def go(index: int) -> None:
        try:
            returned[index] = functions[index]()
        except BaseException as error:  # noqa: BLE001  raised again on the test's thread
            raised.append(error)

    threads = [Thread(target=go, args=(index,)) for index in range(len(functions))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(BOUND)
        assert not thread.is_alive()
    if raised:
        raise raised[0]
    return returned


@pytest.mark.parametrize("concurrency", [1, 2])
def test_concurrency_caps_the_calls_of_a_node_in_two_places_of_two_runs_at_once(concurrency: int):
    """``concurrency`` counts every call of the node in the whole process.

    That includes calls from two places in one graph, and from two runs at once.
    """
    at_once = _AtOnce(concurrency)

    @node(
        "capped", title="Capped", description="For a test.", policy=Policy(concurrency=concurrency)
    )
    def capped(text: str) -> str:
        at_once.call()
        return text

    graph = _in_two_places(capped, 3)

    def run() -> str:
        return graph.with_inputs().resume_sync(timeout=BOUND).status

    assert run() == "complete" and at_once.most == concurrency  # two places in one run
    at_once.most = 0
    assert _in_threads(run, run) == ["complete", "complete"]
    assert at_once.most == concurrency and at_once.calls == 3 * 2 + 3 * 2 * 2


def test_a_node_that_sets_no_concurrency_is_called_one_item_at_a_time_in_each_run_whatever_other_runs_do():
    """``Policy()`` sets no limit across runs.

    Each run calls the node one item at a time, but two runs at once may each be in a call of it.
    """
    at_once = _AtOnce(1)

    @node("free", title="Free", description="For a test.")
    def free(text: str) -> str:
        at_once.call()
        return text

    graph = _in_two_places(free, 3)

    def run() -> str:
        return graph.with_inputs().resume_sync(timeout=BOUND).status

    assert (
        run() == "complete" and at_once.most == 1
    )  # one item at a time in one run, in both places
    at_once.most = 0
    assert _in_threads(run, run) == ["complete", "complete"] and at_once.most == 2


@pytest.mark.parametrize("ends", ["cancelled", "timed_out"])
def test_a_run_waiting_for_calls_another_run_makes_starts_once_that_run_ends_early_and_its_calls_return(
    ends: str,
):
    """A run waiting for another run's calls starts once that run ends early and its calls return.

    Run ``first`` takes both calls that ``concurrency=2`` allows, and ends early while they run. Run ``second`` waits
    for them to return, then makes its own calls, two at a time.
    """
    at_once, release = _AtOnce(2, seconds=0.2), ThreadEvent()

    @node("held", title="Held", description="For a test.", policy=Policy(concurrency=2))
    def held(text: str) -> str:
        at_once.call(release)
        return text

    graph = _per_item(held, 4)
    first, second = graph.with_inputs(), graph.with_inputs()
    cancel: list[Callable[[], None]] = []

    async def stream_first() -> Any:
        stop, loop = AsyncioEvent(), asyncio.get_running_loop()
        cancel.append(lambda: loop.call_soon_threadsafe(stop.set))
        return [event async for event in first.stream(cancel=stop)][-1].run

    def run_first() -> Any:
        return (
            asyncio.run(stream_first()) if ends == "cancelled" else first.resume_sync(timeout=0.05)
        )

    def run_second() -> Any:
        at_once.wait_until_running(2)  # once first holds both calls
        return second.resume_sync(timeout=BOUND)

    def end_first() -> None:
        try:
            at_once.wait_until_running(2)
            if ends == "cancelled":
                cancel[0]()
            with at_once.changed:  # first ends, and neither run makes a third call
                assert not at_once.changed.wait_for(lambda: at_once.now > 2, timeout=0.2)
        finally:
            release.set()

    first_run, second_run, _ = _in_threads(run_first, run_second, end_first)

    assert (
        first_run.status == ends
        and sum(text is not None for text in first_run.results["slow"]["result"]) == 2
    )
    assert second_run.status == "complete" and second_run.results["slow"]["result"] == [
        "0",
        "1",
        "2",
        "3",
    ]
    assert at_once.most == 2 and at_once.calls == 2 + 4


def test_a_run_waiting_for_a_node_another_run_calls_calls_its_other_nodes_and_can_end_while_it_waits():
    """A run waiting for a node that another run is calling goes on with its other nodes, and can end while it waits.

    ``gate`` has ``concurrency=1`` and is called on each run's own thread. While run ``holder`` is in a call of
    ``gate``, run ``waiter`` calls ``other``. It then times out, still waiting for ``gate``, and its thread is never
    blocked. Once ``holder`` is done, ``waiter`` resumes and calls ``gate``.
    """
    holding, release = ThreadEvent(), ThreadEvent()
    gate_calls: list[str] = []

    @node("gate", title="Gate", description="For a test.", policy=Policy(concurrency=1))
    def gate(text: str) -> str:
        gate_calls.append(text)
        if text == "holder":
            holding.set()
            release.wait(BOUND)
        return text

    @node("other", title="Other", description="For a test.")
    def other(text: str) -> str:
        return text

    def graph_for(name: str) -> Graph:
        return Graph.compile(
            make_graph(
                ("gate", gate),
                ("other", other),
                edges=[],
                constants={"gate.text": name, "other.text": name},
                outputs={"gate": "gate.result", "other": "other.result"},
            ),
            registry_of(gate, other),
        )

    holder, waiter = graph_for("holder").with_inputs(), graph_for("waiter").with_inputs()

    def hold() -> Any:
        return holder.resume_sync()

    def wait() -> Any:
        assert holding.wait(BOUND)
        returned = waiter.resume_sync(timeout=0.1)
        release.set()
        return returned

    held, waited = _in_threads(hold, wait)

    assert (
        waited.status == "timed_out"
        and waited.results["other"]["result"] == "waiter"
        and waited.results["gate"]["result"] is None
    )
    assert held.status == "complete" and gate_calls == ["holder"]
    assert waited.resume_sync().status == "complete" and gate_calls == ["holder", "waiter"]


def _one_node_per_item(definition: Any) -> Graph:
    """Returns a graph in which ``split`` returns the items of the graph input ``text``, and ``definition``, as node
    ``slow``, is called once per item."""
    return Graph.compile(
        make_graph(
            ("split", split),
            ("slow", definition),
            edges=[("split.result", "slow.text")],
            outputs={"result": "slow.result"},
        ),
        registry_of(split, definition),
    )


def test_a_run_that_raises_out_of_resume_leaves_no_call_of_a_capped_node_counted():
    """When ``resume()`` raises, no call of a capped node is left counted.

    Calls handed to the pool but not yet on a thread are cancelled, and each is counted out. So a later run of the
    node isn't kept waiting for them.
    """

    @node("exits", title="Exits", description="For a test.", policy=Policy(concurrency=2))
    def exits(text: str) -> str:
        if text == "7":
            raise SystemExit("the node exits")
        return text

    graph = _one_node_per_item(exits)
    for _ in range(10):
        with pytest.raises(SystemExit):
            graph.with_inputs({"text": _numbers(40)}).resume_sync(timeout=BOUND)
    assert graph.with_inputs({"text": "a,b,c"}).resume_sync(timeout=2).status == "complete"


def test_a_run_woken_by_another_runs_call_stops_at_its_timeout_while_it_works_through_its_waiting_calls():
    """A run woken with 100 calls waiting still ends at its timeout, not after all 100.

    Whether to stop is checked before each waiting call starts.
    """
    holding, made = ThreadEvent(), []

    @node(
        "one-at-a-time",
        title="One at a time",
        description="For a test.",
        policy=Policy(concurrency=1),
    )
    def one_at_a_time(text: str) -> str:
        if text == "hold":
            holding.set()
            ThreadEvent().wait(0.3)  # holds the only call allowed, for 0.3 s
        else:
            made.append(text)
            ThreadEvent().wait(0.02)
        return text

    graph = _one_node_per_item(one_at_a_time)

    def second() -> Any:
        assert holding.wait(BOUND)
        return graph.with_inputs({"text": _numbers(100)}).resume_sync(timeout=0.6)

    _, second_run = _in_threads(lambda: graph.with_inputs({"text": "hold"}).resume_sync(), second)

    assert second_run.status == "timed_out" and 0 < len(made) < 50, len(made)


def test_a_run_that_calls_a_capped_node_on_its_own_thread_lets_a_run_waiting_for_it_have_a_turn():
    """Run ``busy`` calls the node 200 times, one at a time on its own thread. Run ``late`` asks for one call after
    ``busy``'s first and gets it within a few of ``busy``'s calls, not after all of them."""
    busy_calls, busy_started, late_done = [], ThreadEvent(), ThreadEvent()
    calls_before_late: list[int] = []

    @node("shared", title="Shared", description="For a test.", policy=Policy(concurrency=1))
    def shared(text: str) -> str:
        if text == "late":
            calls_before_late.append(len(busy_calls))
            late_done.set()
        else:
            busy_calls.append(text)
            busy_started.set()
            late_done.wait(0.002)  # each of busy's calls takes 2 ms until late's call is made
        return text

    graph = _one_node_per_item(shared)

    def late() -> Any:
        assert busy_started.wait(BOUND)
        return graph.with_inputs({"text": "late"}).resume_sync(timeout=BOUND)

    busy, late_run = _in_threads(
        lambda: graph.with_inputs({"text": _numbers(200)}).resume_sync(timeout=BOUND), late
    )

    assert busy.status == late_run.status == "complete"
    assert calls_before_late[0] < 10, calls_before_late


def test_a_run_cancelled_while_it_waits_for_another_runs_call_says_no_node_start_for_that_node():
    """``NodeStart`` comes only when a call of the node really starts.

    ``svc`` waits behind another run, and ``after`` sets the cancel. The stream then ends with no ``NodeStart`` for
    ``svc``.
    """
    holding, release = ThreadEvent(), ThreadEvent()
    cancel: list[Callable[[], None]] = []

    @node("svc", title="Svc", description="For a test.", policy=Policy(concurrency=1))
    def svc(text: str) -> str:
        if text == "hold":
            holding.set()
            release.wait(BOUND)
        return text

    @node("after", title="After", description="For a test.")
    def after(text: str) -> str:
        cancel[
            0
        ]()  # svc was tried before this, in graph order, and waits behind the run holding it
        return text

    holder = Graph.compile(
        make_graph(("svc", svc), outputs={"result": "svc.result"}), registry_of(svc)
    ).with_inputs({"text": "hold"})
    waiter = Graph.compile(
        make_graph(
            ("svc", svc),
            ("after", after),
            edges=[],
            constants={"svc.text": "wait", "after.text": "x"},
            outputs={"svc": "svc.result", "after": "after.result"},
        ),
        registry_of(svc, after),
    ).with_inputs()

    async def stream() -> list[Any]:
        stop, loop = AsyncioEvent(), asyncio.get_running_loop()
        cancel.append(lambda: loop.call_soon_threadsafe(stop.set))
        return [event async for event in waiter.stream(cancel=stop)]

    def wait() -> list[Any]:
        try:
            assert holding.wait(BOUND)
            return asyncio.run(stream())
        finally:
            release.set()

    _, events = _in_threads(holder.resume_sync, wait)

    assert events[-1].run.status == "cancelled"
    assert [event.loc for event in events if event.type == "node_start"] == [("after",)]


def _held_x() -> tuple[Any, ThreadEvent, ThreadEvent]:
    """Returns the node ``x`` and two events, ``holding`` and ``release``.

    ``x`` has ``concurrency=1``. Its call with the text ``"hold"`` sets ``holding``, then keeps the node busy until
    ``release`` is set.
    """
    holding, release = ThreadEvent(), ThreadEvent()

    @node("x", title="X", description="For a test.", policy=Policy(concurrency=1))
    def x(text: str) -> str:
        if text == "hold":
            holding.set()
            release.wait(BOUND)
        return text

    return x, holding, release


def _x_then(x: Any, y: Any) -> Graph:
    """Returns a graph of ``x`` and ``y`` side by side, with no edge. A run tries ``x`` first, then calls ``y``."""
    return Graph.compile(
        make_graph(
            ("x", x),
            ("y", y),
            edges=[],
            constants={"x.text": "first", "y.text": "y"},
            outputs={"x": "x.result", "y": "y.result"},
        ),
        registry_of(x, y),
    )


def test_a_run_woken_while_its_thread_is_busy_elsewhere_delays_no_run_that_asked_after_it():
    """A run woken while its thread is busy elsewhere doesn't delay a run that asked after it.

    Run ``first`` waits for ``x``, and meanwhile calls ``y`` on its own thread. ``y`` waits for run ``last`` to be
    done. ``last`` asks for ``x`` after ``first``, and gets it as soon as it is free.
    """
    x, holding, release = _held_x()
    first_in_y, last_done = ThreadEvent(), ThreadEvent()

    @node("y", title="Y", description="For a test.")
    def y(text: str) -> str:
        first_in_y.set()
        return "after last" if last_done.wait(3) else "last kept waiting"

    only_x = Graph.compile(make_graph(("x", x), outputs={"result": "x.result"}), registry_of(x))

    def run_first() -> Any:
        assert holding.wait(BOUND)
        return _x_then(x, y).with_inputs().resume_sync(timeout=BOUND)

    def run_last() -> Any:
        assert first_in_y.wait(BOUND)
        try:
            return only_x.with_inputs({"text": "last"}).resume_sync(timeout=BOUND)
        finally:
            last_done.set()

    def let_go() -> None:
        assert first_in_y.wait(BOUND)
        ThreadEvent().wait(0.1)  # last has asked for x by now
        release.set()

    _, first, last, _ = _in_threads(
        lambda: only_x.with_inputs({"text": "hold"}).resume_sync(timeout=BOUND),
        run_first,
        run_last,
        let_go,
    )

    assert last.status == first.status == "complete" and first.outputs["y"] == "after last"


def test_a_node_whose_function_runs_a_graph_using_a_capped_node_is_not_kept_from_it_by_the_run_it_was_called_by():
    """A node whose function runs a graph using a capped node isn't kept from it by its own outer run.

    Run ``first`` waits for ``x``, and meanwhile calls ``y``. ``y``'s function runs a graph that uses ``x``. That inner
    run gets ``x`` as soon as it is free, even though ``first`` asked before it.
    """
    x, holding, release = _held_x()
    inner_starts = ThreadEvent()
    only_x = Graph.compile(make_graph(("x", x), outputs={"result": "x.result"}), registry_of(x))

    @node("y", title="Y", description="For a test.")
    def y(text: str) -> str:
        inner_starts.set()
        return only_x.with_inputs({"text": "inner"}).resume_sync(timeout=3).status

    def run_first() -> Any:
        assert holding.wait(BOUND)
        return _x_then(x, y).with_inputs().resume_sync(timeout=BOUND)

    def let_go() -> None:
        assert inner_starts.wait(BOUND)
        ThreadEvent().wait(0.1)  # the inner run has asked for x by now
        release.set()

    _, first, _ = _in_threads(
        lambda: only_x.with_inputs({"text": "hold"}).resume_sync(timeout=BOUND), run_first, let_go
    )

    assert first.status == "complete" and first.outputs == {"x": "first", "y": "complete"}


def test_an_interrupt_inside_the_pools_submit_counts_the_call_out_once(monkeypatch: MonkeyPatch):
    """A ``KeyboardInterrupt`` inside ``ThreadPoolExecutor.submit`` counts the call out exactly once.

    The interrupt comes after the call was handed to a thread. Since the call is counted out once, a later run still
    has at most ``concurrency`` calls at once.
    """
    started, returned = ThreadEvent(), ThreadEvent()
    at_once = _AtOnce(1)

    @node(
        "counted-once",
        title="Counted once",
        description="For a test.",
        policy=Policy(concurrency=1, attempt_timeout=BOUND),
    )
    def counted_once(text: str) -> str:
        started.set()
        at_once.call()
        returned.set()
        return text

    submit = ThreadPoolExecutor.submit

    def interrupted(self: ThreadPoolExecutor, *args: Any, **kwargs: Any) -> Any:
        submit(self, *args, **kwargs)
        assert started.wait(BOUND)
        raise KeyboardInterrupt

    graph = _one_node_per_item(counted_once)
    monkeypatch.setattr(ThreadPoolExecutor, "submit", interrupted)
    with pytest.raises(KeyboardInterrupt):
        graph.with_inputs({"text": "a"}).resume_sync()
    monkeypatch.setattr(ThreadPoolExecutor, "submit", submit)
    assert returned.wait(BOUND)  # the interrupted call, on its thread
    at_once.most = 0

    def run() -> str:
        return graph.with_inputs({"text": "b"}).resume_sync(timeout=BOUND).status

    assert (
        _in_threads(run, run) == ["complete", "complete"] and at_once.most == 1
    )  # one pool thread each: the count decides


@pytest.mark.slow
def test_a_run_kept_waiting_for_a_capped_node_while_its_thread_is_busy_elsewhere_slows_no_other_run_of_it():
    """A run kept waiting for a capped node, while its thread is busy elsewhere, slows no other run of that node.

    Run ``hog`` makes 200 calls of ``x`` on its own thread. Run ``busy`` asks for ``x`` while ``hog`` has it, and then
    spends the rest of ``hog``'s run in ``y``. ``hog`` doesn't wait for ``busy`` after each call, so it takes about as
    long as it would alone.
    """
    hog_started, hog_done = ThreadEvent(), ThreadEvent()

    @node("x", title="X", description="For a test.", policy=Policy(concurrency=1))
    def x(text: str) -> str:
        hog_started.set()
        ThreadEvent().wait(0.001)
        return text

    @node("y", title="Y", description="For a test.")
    def y(text: str) -> str:
        hog_done.wait(BOUND)
        return text

    hog = _one_node_per_item(x)
    busy = _x_then(x, y)

    def timed_hog() -> float:
        started = time.monotonic()
        assert (
            hog.with_inputs({"text": _numbers(200)}).resume_sync(timeout=BOUND).status == "complete"
        )
        return time.monotonic() - started

    alone = timed_hog()
    hog_started.clear()

    def run_hog() -> float:
        try:
            return timed_hog()
        finally:
            hog_done.set()

    def run_busy() -> Any:
        assert hog_started.wait(BOUND)
        return busy.with_inputs().resume_sync(timeout=BOUND)

    with_busy, busy_run = _in_threads(run_hog, run_busy)

    assert busy_run.status == "complete"
    assert with_busy < alone + 0.5, (alone, with_busy)


# -- what a node may raise ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "raised",
    [CancelledError(), GeneratorExit(), BaseException("b"), StopIteration()],
    ids=lambda raised: type(raised).__name__,
)
def test_anything_a_node_raises_fails_its_call_and_ends_the_run(raised):
    @node("raises", title="Raises", description="For a test.")
    def raises(text: str) -> str:
        raise raised

    graph = Graph.compile(
        make_graph(("r", raises)),
        registry_of(raises),
    )

    run = graph.run_sync({"text": "x"})
    streamed = _events(graph.with_inputs({"text": "x"}))[-1].run

    for ended in (run, streamed):
        assert (ended.status, ended.cause.type, ended.cause.loc) == (
            "failed",
            "execution_failed",
            ("r",),
        )


def _broken_check(text: str) -> str:
    raise RuntimeError("a defect in a type's own check")


@pytest.mark.parametrize(
    "policy", [Policy(), Policy(concurrency=2)], ids=["on the run's thread", "on a pool thread"]
)
def test_a_defect_in_a_types_own_check_fails_the_call_and_the_stream_ends_with_the_run(
    policy: Policy,
) -> None:
    """A type whose own check raises something other than a refusal fails that call, as the node's own exception
    would, wherever the node is called. The stream ends with a ``RunEnd`` that carries the failed run.
    """

    @node("echo", title="Echo", description="For a test.", policy=policy)
    def echo(text: str) -> Annotated[str, AfterValidator(_broken_check)]:
        return text

    prepared = Graph.compile(make_graph(echo), registry_of(echo)).with_inputs({"text": "x"})
    events = _events(prepared)

    assert [event.type for event in events][-2:] == ["node_failed", "run_end"]
    assert (events[-1].run.status, events[-1].run.cause.type) == ("failed", "execution_failed")


# -- a failed run keeps the calls it already made ----------------------------------------------


def _item_zero_fails_at_once(concurrency: int, **policy: Any) -> tuple[Any, list[str], ThreadEvent]:
    """Returns the node ``mail``, the list of texts it was called with, and the event that releases it.

    Item 0 fails at once. Every other item waits for ``release``.
    """
    calls: list[str] = []
    release = ThreadEvent()

    @node(
        "mail",
        title="Mail",
        description="For a test.",
        policy=Policy(concurrency=concurrency, **policy),
    )
    def mail(text: str) -> str:
        calls.append(text)
        if text == "0":
            raise ValueError("this item can't be sent")
        release.wait(BOUND)
        return text

    return mail, calls, release


def _releasing_on_failure(
    prepared: Any, release: ThreadEvent, cancel: AsyncioEvent | None = None
) -> list[Any]:
    async def collect() -> list[Any]:
        seen = []
        async for event in prepared.stream(cancel=cancel):
            seen.append(event)
            if event.type == "node_failed":
                release.set()
        return seen

    try:
        return _bounded(collect())
    finally:
        release.set()


def test_an_item_failing_at_concurrency_one_starts_no_later_item():
    mail, calls, release = _item_zero_fails_at_once(concurrency=1)

    events = _releasing_on_failure(_per_item(mail, 5).with_inputs(), release)

    assert _count_twice(calls) == (1, 1) and calls == ["0"]
    assert (
        events[-1].run.status == "failed" and events[-1].run.results["slow"]["result"] == [None] * 5
    )


def _beside_a_call_on_the_scheduler_thread(
    threaded: Callable[[ThreadEvent], int], policy: Policy, own: Callable[[ThreadEvent], int]
) -> Run:
    """Runs a node called on threads beside one called on the scheduler's own thread, and returns the run.

    ``a_threaded`` comes first by id, so it is on its thread when ``b_own`` blocks the scheduler. Each function gets
    one shared event, so the test can order what the two do without timing them.
    """
    shared = ThreadEvent()

    @node("a_threaded", title="Threaded", description="For a test.", policy=policy)
    def a_threaded(n: int) -> int:
        return threaded(shared)

    @node("b_own", title="Own", description="For a test.")
    def b_own(m: int) -> int:
        return own(shared)

    graph = make_graph(
        a_threaded, b_own, edges=[], outputs={"a": "a_threaded.result", "b": "b_own.result"}
    )
    return Graph.compile(graph, registry_of(a_threaded, b_own)).run_sync({"n": 1, "m": 2})


def test_a_call_that_runs_past_its_attempt_timeout_times_out_while_the_scheduler_runs_another_call():
    """The scheduler sees the threaded call back only after ``b_own`` returns, but it came back after its deadline."""

    def late(back: ThreadEvent) -> int:
        time.sleep(0.3)
        back.set()
        return 1

    def own(back: ThreadEvent) -> int:
        assert back.wait(BOUND)
        time.sleep(0.05)  # the threaded call is on the queue by now
        return 2

    run = _beside_a_call_on_the_scheduler_thread(
        late, Policy(attempt_timeout=0.1, concurrency=2), own
    )

    assert (run.status, run.cause.type, run.cause.loc) == ("failed", "timeout", ("a_threaded",))


def test_a_call_back_before_its_attempt_timeout_isnt_timed_out_when_the_scheduler_sees_it_after():
    def in_time(back: ThreadEvent) -> int:
        back.set()
        return 1

    def own(back: ThreadEvent) -> int:
        assert back.wait(BOUND)
        time.sleep(0.3)  # past the threaded call's deadline
        return 2

    run = _beside_a_call_on_the_scheduler_thread(
        in_time, Policy(attempt_timeout=0.1, concurrency=2), own
    )

    assert (run.status, run.outputs) == ("complete", {"a": 1, "b": 2})


def test_a_retry_that_falls_due_while_the_scheduler_makes_its_own_calls_is_made_between_them():
    """``c_own`` is called for 20 items on the scheduler's own thread, one after another, so something is always
    ready. The retry of ``a_flaky`` falls due during them, and is made then, not once they are all done."""
    tries, retried = [], ThreadEvent()

    @node(
        "a_flaky",
        title="Flaky",
        description="For a test.",
        policy=Policy(retries=1, retry_delay=0.05, concurrency=2),
    )
    def a_flaky(n: int) -> int:
        tries.append(n)
        if len(tries) == 1:
            raise ExternalError("not yet")
        retried.set()
        return n

    @node("b_items", title="Items", description="For a test.")
    def b_items(count: int) -> Series[int]:
        return list(range(count))

    @node("c_own", title="Own", description="For a test.")
    def c_own(i: int) -> bool:
        time.sleep(0.03)
        return retried.is_set()

    graph = make_graph(
        a_flaky,
        b_items,
        c_own,
        edges=[("b_items.result", "c_own.i")],
        outputs={"seen": "c_own.result"},
    )
    run = Graph.compile(graph, registry_of(a_flaky, b_items, c_own)).run_sync({"n": 1, "count": 20})

    assert run.status == "complete" and any(run.outputs["seen"])


def test_the_arguments_of_a_call_that_returned_arent_kept_until_its_attempt_timeout():
    """``count`` is given a list collected for its call alone, and returns long before its ``attempt_timeout`` of 30
    seconds. Once it has, nothing holds that list, so ``after``, called next in the same run, finds no list equal
    to it.

    The run's outcomes hold each item, never that list, so only something kept from the call could hold it. A weak
    reference can't be used: a list can't have one, and every argument that can is held by the outcomes.
    """

    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return text.split(",")

    @node("shout", title="Shout", description="For a test.")
    def shout(line: str) -> str:
        return line.upper()

    @node(
        "count",
        title="Count",
        description="For a test.",
        policy=Policy(concurrency=2, attempt_timeout=30),
    )
    def count(texts: Series[str]) -> int:
        return len(texts)

    given = [f"timed-{letter}" for letter in "abcdefghij"]

    @node("after", title="After", description="For a test.")
    def after(n: int) -> int:
        gc.collect()
        counted = [line.upper() for line in given]
        return sum(
            type(kept) is list and kept is not counted and kept == counted
            for kept in gc.get_objects()
        )

    graph = Graph.compile(
        make_graph(lines, shout, count, after), registry_of(lines, shout, count, after)
    )

    assert graph.run_sync({"text": ",".join(given)}).outputs == {"result": 0}


@pytest.mark.parametrize("fails", ["by raising", "past its attempt_timeout"])
def test_a_call_on_a_thread_that_fails_after_a_hand_back_is_made_again_and_fails_the_run_with_no_hand_back(
    fails: str,
):
    """However a call fails once ``hand_back`` is set, the run is handed back without it, and its ``node_failed`` says
    so. The call fails every time, so the resume after, with no hand back asked, makes it again and ends ``failed``."""
    calls, release = [], ThreadEvent()

    @node("charge", title="Charge", description="For a test.", policy=Policy(attempt_timeout=0.4))
    def charge(x: int) -> int:
        calls.append(x)
        if fails == "by raising":
            time.sleep(0.2)
            raise NodeError("The card was refused.", type="refused")
        release.wait(BOUND)
        return x

    prepared = Graph.compile(make_graph(charge), registry_of(charge)).with_inputs({"x": 1})

    async def handed_back() -> list[Any]:
        hand_back, seen = AsyncioEvent(), []
        async for event in prepared.stream(hand_back=hand_back):
            seen.append(event)
            if event.type == "node_start":
                hand_back.set()
        return seen

    code = "refused" if fails == "by raising" else "timeout"
    try:
        seen = _bounded(handed_back())
        assert [event.type for event in seen][-2:] == ["node_failed", "run_checkpoint"]
        assert (seen[-2].cause.type, seen[-1].run.status, calls) == (code, "running", [1])
        failed = seen[-1].run.resume_sync()
    finally:
        release.set()
    assert (failed.status, failed.cause.type, calls) == ("failed", code, [1, 1])


def test_a_call_that_times_out_after_a_cancel_ends_the_run_cancelled_and_nothing_resumes_it():
    """The cancel came first, so the call's timeout ends the run as any other failure after a cancel does. The last
    checkpoint said ``cancelled`` already, and the ``run_end`` says the same."""
    calls, release = [], ThreadEvent()

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(question: str) -> bool:
        raise Ask("Go on?")

    @node("charge", title="Charge", description="For a test.", policy=Policy(attempt_timeout=0.4))
    def charge(x: int) -> int:
        calls.append(x)
        release.wait(BOUND)
        return x

    prepared = Graph.compile(
        make_graph(
            approve, charge, edges=[], outputs={"ok": "approve.result", "paid": "charge.result"}
        ),
        registry_of(approve, charge),
    ).with_inputs({"question": "q", "x": 1})

    async def cancelled_once_it_runs() -> list[Any]:
        cancel, seen = AsyncioEvent(), []
        async for event in prepared.stream(cancel=cancel, checkpoint_every=0):
            seen.append(event)
            if event.type == "node_start" and event.loc == ("charge",):
                cancel.set()
        return seen

    try:
        seen = _bounded(cancelled_once_it_runs())
    finally:
        release.set()

    ended = seen[-1]
    last_checkpoint = [event for event in seen if event.type == "run_checkpoint"][-1]
    assert last_checkpoint.run.status == "cancelled"
    assert (ended.status, ended.cause.type, ended.run.waiting) == ("cancelled", "run_cancelled", [])
    assert (ended.run.resume_sync().status, calls) == ("cancelled", [1])


def test_a_cancel_set_before_the_runs_own_timeout_passes_ends_the_run_cancelled():
    """Both are due when the call returns, and the run asks for the cancel first, so it can't be resumed."""
    cancel = ThreadEvent()

    @node("slow", title="Slow", description="For a test.")
    def slow(text: str) -> str:
        cancel.set()
        time.sleep(0.05)
        return text

    @node("after", title="After", description="For a test.")
    def after(text: str) -> str:
        return text

    graph = Graph.compile(
        make_graph(slow, after, edges=[("slow.result", "after.text")]), registry_of(slow, after)
    )
    ended = graph.run_sync({"text": "x"}, cancel=cancel, timeout=0.01)
    assert (ended.status, ended.resume_sync().status) == ("cancelled", "cancelled")


def _during_a_burst(
    gate: Callable[[], bool],
    *others: NodeDefinition,
    edges: list[tuple[str, str]],
    up_to: list[str] | None = None,
) -> Run:
    """Runs a graph in which eight waiting calls of a node with ``concurrency=1`` are made one after another on the
    scheduler's own thread, each by calling ``gate``, and returns the run.

    Another run holds the node's one place until this run has tried every call it can. ``others`` are the nodes beside
    it, and ``edges`` wires them, from ``numbers.result`` with the eight items. The run goes ``up_to`` the nodes named.
    """
    held, all_tried = ThreadEvent(), ThreadEvent()

    @node("gate", title="Gate", description="For a test.", policy=Policy(concurrency=1))
    def one_at_a_time(x: int) -> bool:
        if x < 0:
            held.set()
            return all_tried.wait(BOUND)
        return gate()

    @node("z-last", title="Last", description="For a test.")
    def last(xs: Series[int]) -> int:
        all_tried.set()  # nodes no edge puts in order are called in the order of their ids
        return len(xs)

    registry = registry_of(numbers, one_at_a_time, last, *others)
    graph = Graph.compile(
        make_graph(
            numbers,
            one_at_a_time,
            ("z", last),
            *others,
            edges=[("numbers.result", "gate.x"), ("numbers.result", "z.xs"), *edges],
            outputs={"gate": "gate.result", "z": "z.result"},
        ),
        registry,
    )
    holder = Graph.compile(make_graph(one_at_a_time), registry)
    holding = Thread(target=holder.run_sync, args=({"x": -1},))
    holding.start()
    assert held.wait(BOUND)
    run = graph.run_sync({"n": list(range(8))}, up_to=up_to)
    holding.join()
    assert run.status == ("complete" if up_to is None else "ready"), run.cause
    return run


def test_a_threaded_slot_is_filled_between_waiting_calls_on_the_scheduler_thread():
    """Each ``gate`` call lets one call of ``work`` end, and ends once that call is back. The slot it frees is filled
    before the next ``gate`` call, which waits for the start of the call that fills it."""
    started, may_end, back = [ThreadEvent() for _ in range(8)], Semaphore(0), Semaphore(0)
    calls, in_context = count(1), ContextVar[object]("in_context")

    class Held:
        """An object only the context of a ``work`` call holds, so it is gone once the call's thread is done with it."""

    def gate() -> bool:
        # the first ``gate`` call finds two calls of ``work`` started, and each later one finds one more
        assert started[min(next(calls), 7)].wait(BOUND)
        may_end.release()
        return back.acquire(timeout=BOUND)

    @node("work", title="Work", description="For a test.", policy=Policy(concurrency=2))
    def work(x: int) -> int:
        started[x].set()
        may_end.acquire(timeout=BOUND)
        held = Held()
        finalize(held, back.release)  # the result is on the run's queue by then
        in_context.set(held)
        return x

    run = _during_a_burst(gate, work, edges=[("numbers.result", "work.x")])

    assert run.outputs["gate"] == [True] * 8


def test_a_slot_on_a_thread_is_filled_before_the_last_waiting_call_on_the_scheduler_thread():
    """The first two calls of ``work`` return during the burst, and a ``gate`` call sees the third one start."""
    burst, third_started = ThreadEvent(), ThreadEvent()

    def gate() -> bool:
        burst.set()
        return third_started.wait(0.25)

    @node("work", title="Work", description="For a test.", policy=Policy(concurrency=2))
    def work(x: int) -> int:
        if x < 2:
            burst.wait(BOUND)
        else:
            third_started.set()
        return x

    run = _during_a_burst(gate, work, edges=[("numbers.result", "work.x")])

    assert run.outputs["result"] == list(range(8)) and any(run.outputs["gate"])


def test_a_ready_call_starts_before_the_last_of_another_nodes_waiting_calls():
    """``after`` gets its first item during the burst, and has a free slot. A ``gate`` call sees it start."""
    burst, after_started = ThreadEvent(), ThreadEvent()

    def gate() -> bool:
        burst.set()
        return after_started.wait(0.25)

    @node("work", title="Work", description="For a test.", policy=Policy(concurrency=2))
    def work(x: int) -> int:
        burst.wait(BOUND)
        return x

    @node("after", title="After", description="For a test.", policy=Policy(concurrency=2))
    def after(x: int) -> int:
        after_started.set()
        return x

    run = _during_a_burst(
        gate, work, after, edges=[("numbers.result", "work.x"), ("work.result", "after.x")]
    )

    assert any(run.outputs["gate"])


def test_a_burst_of_waiting_calls_makes_no_call_of_a_node_outside_up_to():
    """``after`` has an item ready after each ``gate`` call, and is on the scheduler's own thread as ``gate`` is."""
    called = []

    @node("after", title="After", description="For a test.", policy=Policy(concurrency=1))
    def after(x: bool) -> bool:
        called.append(x)
        return x

    run = _during_a_burst(
        lambda: True, after, edges=[("gate.result", "after.x")], up_to=["gate", "z"]
    )

    assert (run.results["gate"]["result"], called) == ([True] * 8, [])


def test_calls_on_the_scheduler_thread_take_turns_with_another_nodes_waiting_calls():
    """``flaky`` is ready once during the burst, fails, and is due again at once. Both of its calls are made on the
    scheduler's own thread, as the ``gate`` calls are, and neither waits for the last of them."""
    burst, worked, made = ThreadEvent(), ThreadEvent(), []

    def gate() -> bool:
        burst.set()
        worked.wait(BOUND)
        time.sleep(0.02)  # ``work`` is back by now, or the retry is due
        made.append("gate")
        return True

    @node("work", title="Work", description="For a test.", policy=Policy(concurrency=2))
    def work(xs: Series[int]) -> int:
        burst.wait(BOUND)
        worked.set()
        return len(xs)

    @node(
        "flaky",
        title="Flaky",
        description="For a test.",
        policy=Policy(retries=1, retry_delay=0.001),
    )
    def flaky(x: int) -> int:
        made.append("flaky")
        if made.count("flaky") == 1:
            raise ExternalError("not yet")
        return x

    _during_a_burst(
        gate, work, flaky, edges=[("numbers.result", "work.xs"), ("work.result", "flaky.x")]
    )

    assert made.count("flaky") == 2 and made[-1] == "gate", made


def test_retries_due_at_the_same_time_take_turns_with_the_calls_that_are_ready():
    """Every item of ``flaky`` fails once, so its retries fall due together. ``after`` is ready once the first has
    returned, and is called for it before the last retry is made."""
    made = []

    @node(
        "flaky",
        title="Flaky",
        description="For a test.",
        policy=Policy(retries=1, retry_delay=0.05),
    )
    def flaky(x: int) -> int:
        made.append(("flaky", x))
        if made.count(("flaky", x)) == 1:
            raise ExternalError("not yet")
        time.sleep(0.01)  # the other retries are due by the end of the first
        return x

    @node("after", title="After", description="For a test.")
    def after(x: int) -> int:
        made.append(("after", x))
        return x

    graph = Graph.compile(make_graph(numbers, flaky, after), registry_of(numbers, flaky, after))
    assert graph.run_sync({"n": list(range(8))}).status == "complete"

    assert made.index(("after", 0)) < made.index(("flaky", 7), 8), made


def test_a_retry_that_is_due_is_made_before_the_last_ready_call_of_another_node():
    """``flaky`` fails before the calls of ``plain``, which are all ready, and is due again at once."""
    made = []

    @node(
        "flaky", title="Flaky", description="For a test.", policy=Policy(retries=1, retry_delay=0)
    )
    def flaky(xs: Series[int]) -> int:
        made.append("flaky")
        if made.count("flaky") == 1:
            raise ExternalError("not yet")
        return len(xs)

    @node("plain", title="Plain", description="For a test.")
    def plain(x: int) -> int:
        made.append("plain")
        return x

    graph = Graph.compile(
        make_graph(
            numbers,
            flaky,
            plain,
            edges=[("numbers.result", "flaky.xs"), ("numbers.result", "plain.x")],
            outputs={"flaky": "flaky.result"},
        ),
        registry_of(numbers, flaky, plain),
    )
    assert graph.run_sync({"n": list(range(20))}).status == "complete"

    assert made.count("flaky") == 2 and made[-1] == "plain", made


def test_calls_that_keep_coming_back_from_threads_dont_hold_back_a_ready_call():
    """Each call of ``work`` fails, one at a time on a thread, and the run writes that to the log. The log waits for
    the next call, so whenever the run has taken in one call, the next is back. ``other`` returns while the third is
    logged, which makes ``after`` ready. It is called before the last of ``work``."""
    made, third, back = [], ThreadEvent(), Semaphore(0)

    class WaitsForTheNext(Handler):
        def emit(self, record: LogRecord) -> None:
            back.acquire(timeout=0.1)
            time.sleep(0.005)  # the call has set ``back``, and is put on the run's queue

    @node(
        "work",
        title="Work",
        description="For a test.",
        policy=Policy(attempt_timeout=BOUND, retries=1, retry_delay=0, retry_on=(ConnectionError,)),
    )
    def work(x: int) -> int:
        made.append(x)
        if x == 3:
            third.set()
        if x:
            back.release()
        if made.count(x) == 1:
            raise ConnectionError("not yet")
        return x

    @node("other", title="Other", description="For a test.", policy=Policy(concurrency=2))
    def other(xs: Series[int]) -> int:
        third.wait(BOUND)
        return len(xs)

    @node("after", title="After", description="For a test.")
    def after(x: int) -> int:
        made.append("after")
        return x

    graph = Graph.compile(
        make_graph(
            numbers,
            work,
            other,
            after,
            edges=[
                ("numbers.result", "work.x"),
                ("numbers.result", "other.xs"),
                ("other.result", "after.x"),
            ],
            outputs={"work": "work.result", "after": "after.result"},
        ),
        registry_of(numbers, work, other, after),
    )
    waits, logger = WaitsForTheNext(), logging.getLogger("conductor")
    logger.addHandler(waits)
    try:
        assert graph.run_sync({"n": list(range(20))}).status == "complete"
    finally:
        logger.removeHandler(waits)

    assert made.index("after") < made.index(19), made


def test_calls_that_end_in_another_run_dont_start_a_burst_of_waiting_calls():
    """While this run is in ``long``, another run makes eight calls of ``gate``, and each tells this run that one
    ended. This run's own eight calls of ``gate`` wait, and ``after`` is ready once ``long`` returns."""
    held, in_long, other_done, made = ThreadEvent(), ThreadEvent(), ThreadEvent(), []

    @node("gate", title="Gate", description="For a test.", policy=Policy(concurrency=1))
    def gate(x: int) -> int:
        if x < 0:
            held.set()
            in_long.wait(BOUND)
        else:
            made.append("gate")
        return x

    @node("long", title="Long", description="For a test.")
    def long(xs: Series[int]) -> int:
        in_long.set()
        other_done.wait(BOUND)
        return len(xs)

    @node("after", title="After", description="For a test.")
    def after(x: int) -> int:
        made.append("after")
        return x

    registry = registry_of(numbers, gate, long, after)
    other = Graph.compile(make_graph(numbers, gate), registry)
    graph = Graph.compile(
        make_graph(
            numbers,
            gate,
            long,
            after,
            edges=[
                ("numbers.result", "gate.x"),
                ("numbers.result", "long.xs"),
                ("long.result", "after.x"),
            ],
            outputs={"gate": "gate.result", "after": "after.result"},
        ),
        registry,
    )

    def run_the_other() -> None:
        other.run_sync({"n": [-1] * 8})
        other_done.set()

    running = Thread(target=run_the_other)
    running.start()
    assert held.wait(BOUND)
    assert graph.run_sync({"n": list(range(8))}).status == "complete"
    running.join()

    assert made.count("gate") == 8 and made.index("after") <= 1, made


class _SetAtTheNthAsk(ThreadEvent):
    """An event that is set from the ``nth`` time it is asked, or, with ``passing``, lets that many seconds go by then
    and is never set."""

    def __init__(self, nth: int, passing: float = 0) -> None:
        super().__init__()
        self.nth, self.passing, self.asked = nth, passing, 0

    def is_set(self) -> bool:
        self.asked += 1
        if self.passing:
            if self.asked == self.nth:
                time.sleep(self.passing)
            return False
        return self.asked >= self.nth


@pytest.mark.parametrize("how", ["cancelled", "running", "timed_out"])
def test_a_run_ends_whenever_it_is_stopped(how: str):
    """A run asks whether to stop before each call and between them. Whichever ask is the first to say so, by a cancel,
    a hand back or the run's ``timeout``, the run ends, with calls ready, waiting and due again."""

    def ended(nth: int) -> str:
        failed = set()

        @node(
            "flaky",
            title="Flaky",
            description="For a test.",
            policy=Policy(retries=1, retry_delay=0),
        )
        def flaky(x: int) -> int:
            if x not in failed:
                failed.add(x)
                raise ExternalError("not yet")
            return x

        prepared = Graph.compile(
            make_graph(numbers, flaky), registry_of(numbers, flaky)
        ).with_inputs({"n": [0, 1, 2, 3]})
        statuses: list[str] = []

        def run() -> None:
            if how == "cancelled":
                statuses.append(prepared.resume_sync(cancel=_SetAtTheNthAsk(nth)).status)
            elif how == "running":
                statuses.append(_events(prepared, hand_back=_SetAtTheNthAsk(nth))[-1].run.status)
            else:
                cancel = _SetAtTheNthAsk(nth, passing=0.11)
                statuses.append(prepared.resume_sync(cancel=cancel, timeout=0.1).status)

        running = Thread(target=run, daemon=True)  # so one that hangs doesn't hold the tests
        running.start()
        running.join(BOUND)
        assert statuses, f"the run never ended, stopped at ask {nth}"
        return statuses[0]

    stopped = [ended(nth) for nth in range(1, 31)]

    assert stopped[0] == how and set(stopped) == {how, "complete"}, stopped


def _failed_beside_a_call_that_hangs() -> tuple[Run, float, bool]:
    """Runs two items: one fails and the other hangs past its attempt timeout.

    Returns the run, how long it took, and whether the hanging call had returned when the run did.
    """
    release, returned, both_started = ThreadEvent(), ThreadEvent(), Barrier(2)

    @node(
        "hangs-or-fails",
        title="Hangs or fails",
        description="For a test.",
        policy=Policy(concurrency=2, attempt_timeout=0.2),
    )
    def hangs_or_fails(text: str) -> str:
        both_started.wait(BOUND)
        if text == "0":
            raise ValueError("no")
        release.wait(BOUND)
        returned.set()
        return text

    started = time.monotonic()
    try:
        run = _per_item(hangs_or_fails, 2).run_sync()
        took, waited_for_the_call = time.monotonic() - started, returned.is_set()
    finally:
        release.set()
    return run, took, waited_for_the_call


def test_a_call_timing_out_after_the_run_failed_leaves_the_first_failure_standing():
    run, _, waited_for_the_call = _failed_beside_a_call_that_hangs()

    assert (run.status, run.cause.type, waited_for_the_call) == (
        "failed",
        "execution_failed",
        False,
    )


@pytest.mark.slow
def test_a_failed_run_waits_for_a_call_still_running_no_longer_than_its_attempt_timeout():
    _, took, _ = _failed_beside_a_call_that_hangs()

    assert 0.15 < took < 1.0, took


def test_a_question_or_a_second_failure_from_a_call_still_running_after_a_failure_is_kept_or_logged():
    """A call still running after a failure keeps its question, or logs its own failure.

    A person's question is kept like any finished call. A second failure goes to the log, not onto the run.
    """
    release, all_started = ThreadEvent(), Barrier(4)

    @node(
        "mixed", title="Mixed", description="For a test.", policy=Policy(concurrency=4), asks=True
    )
    def mixed(text: str) -> str:
        all_started.wait(BOUND)
        if text == "0":
            raise ValueError("first")
        release.wait(BOUND)
        if text == "1":
            raise Ask("Send it?")
        if text == "2":
            raise ValueError("second")
        return text

    events = _releasing_on_failure(_per_item(mixed, 4).with_inputs(), release)

    run = events[-1].run
    assert run.status == "failed" and run.cause.loc == ("slow", 0)
    assert [e.type for e in events].count("node_failed") == 1
    assert [place(w) for w in run.waiting] == ["slow@1"]
    assert run.results["slow"]["result"] == [None, None, None, "3"]


def test_no_retry_starts_once_the_run_has_failed():
    release, both_started = ThreadEvent(), Barrier(2)
    calls: list[str] = []

    @node(
        "flaky-beside-a-failure",
        title="Flaky",
        description="For a test.",
        policy=Policy(concurrency=2, retries=3, retry_delay=0.01),
    )
    def flaky(text: str) -> str:
        calls.append(text)
        both_started.wait(BOUND)
        if text == "0":
            raise ValueError("no")
        release.wait(BOUND)
        raise ExternalError("try again")

    events = _releasing_on_failure(_per_item(flaky, 2).with_inputs(), release)

    assert _count_twice(calls)[0] == 2 and sorted(calls) == ["0", "1"]
    assert events[-1].run.cause.type == "execution_failed" and not [
        e for e in events if e.type == "node_retry"
    ]


# -- leaving, cancelling, timing out -----------------------------------------------------------


def _sleeper(seconds: float, calls: list[str]) -> Any:
    @node("sleeper", title="Sleeper", description="For a test.")
    def sleeper(text: str) -> str:
        calls.append(text)
        time.sleep(seconds)
        return text

    return sleeper


async def _closing_the_stream(prepared: Run) -> None:
    events = prepared.stream()
    async for event in events:
        if event.type == "node_start" and event.loc[0] == "slow":
            break
    await events.aclose()  # type: ignore[attr-defined]


async def _cancelling_the_reader(prepared: Run) -> None:
    started = AsyncioEvent()

    async def consume() -> None:
        async for event in prepared.stream():
            if event.type == "node_start" and event.loc[0] == "slow":
                started.set()

    consumer = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), BOUND)
    consumer.cancel()
    await asyncio.gather(consumer, return_exceptions=True)


@pytest.mark.parametrize(
    "stop",
    [_closing_the_stream, _cancelling_the_reader],
    ids=["closing-the-stream-after-one-event", "cancelling-the-task-that-reads-it"],
)
def test_a_reader_that_stops_reading_the_stream_stops_the_rest(
    stop: Callable[[Run], Coroutine[Any, Any, None]],
):
    calls: list[str] = []
    prepared = _per_item(_sleeper(0.05, calls), 20).with_inputs()

    _bounded(stop(prepared))
    seen, later = _count_twice(calls)

    assert later == seen and seen <= 2, seen


@pytest.mark.slow
def test_a_cancel_set_mid_run_ends_the_run_cancelled_at_once():
    calls: list[str] = []
    prepared = _per_item(_sleeper(0.05, calls), 20).with_inputs()

    async def go() -> tuple[list[Any], float]:
        cancel, seen, set_at = AsyncioEvent(), [], 0.0
        async for event in prepared.stream(cancel=cancel):
            seen.append(event)
            if event.type == "node_start" and event.loc[0] == "slow":
                cancel.set()
                set_at = time.monotonic()
        return seen, time.monotonic() - set_at

    seen, after = _bounded(go())

    assert seen[-1].type == "run_end" and seen[-1].status == "cancelled"
    assert not [e for e in seen if e.type == "node_complete" and e.loc[0] == "slow"]
    assert after < 0.3 and len(calls) < 20, (after, len(calls))


def test_a_cancel_given_to_resume_ends_the_run_cancelled_before_the_next_call_and_a_resume_calls_nothing():
    """``resume(cancel=)`` stops as ``stream(cancel=)`` does: no new call once the event is set.

    The first call of ``slow`` sets the event, so no other item is called, and the call that set it is kept. The run
    has ended for good, so a resume without the event calls nothing either.
    """
    cancel, calls = ThreadEvent(), []

    @node("cancels", title="Cancels", description="For a test: sets the cancel on its first call.")
    def cancels(text: str) -> str:
        calls.append(text)
        cancel.set()
        return text

    stopped = _per_item(cancels, 3).with_inputs().resume_sync(cancel=cancel)
    assert (stopped.status, stopped.cause.type, len(calls)) == ("cancelled", "run_cancelled", 1)

    resumed = stopped.resume_sync()
    assert (resumed.status, resumed.cause, len(calls)) == ("cancelled", stopped.cause, 1)
    assert resumed.results["slow"]["result"] == ["0", None, None]


def test_a_cancel_set_while_outcomes_of_the_previous_run_are_reused_ends_the_run_before_the_remaining_items():
    """A cancel set while the previous run's outcomes are being reused ends the run before the remaining items.

    The second run calls ``echo`` for no item, since each item's outcome from the previous run is reused. To decide
    that, it writes each item out to compare it with the previous one. The test sets the cancel from inside the
    tenth such write, and blocks there until the event loop has set it. So the cancel is set while 90 items are
    still to go.
    """
    writes: list[Callable[[], None]] = []

    @host_type("Line", title="Line")
    class Line(BaseModel, frozen=True):
        text: str

        @model_serializer
        def written(self) -> dict[str, str]:
            for write in writes:
                write()
            return {"text": self.text}

    @node("echo", title="Echo", description="For a test.")
    def echo(line: Line) -> str:
        return line.text

    @node("source", title="Source", description="For a test.")
    def source(tag: int = 0) -> Series[Line]:
        return [Line(text=str(n)) for n in range(100)]

    graph = Graph.compile(
        make_graph(source, echo, defaults={"source.tag": 0}), registry_of(source, echo)
    )
    prepared = graph.run_sync({"tag": 0}).with_inputs({"tag": 1})

    async def go() -> Any:
        loop, cancel, cancel_is_set = asyncio.get_running_loop(), AsyncioEvent(), ThreadEvent()
        written_so_far = 0

        def set_the_cancel() -> None:
            cancel.set()
            cancel_is_set.set()

        def cancel_at_the_tenth_write() -> None:
            nonlocal written_so_far
            written_so_far += 1
            if written_so_far == 10:
                loop.call_soon_threadsafe(set_the_cancel)
                assert cancel_is_set.wait(5)

        writes.append(cancel_at_the_tenth_write)
        last = None
        async for event in prepared.stream(cancel=cancel):
            last = event
        return last

    ended = _bounded(go())

    assert ended.status == "cancelled"
    assert (
        len([r for r in ended.run.results["echo"]["result"] if r is not None]) == 10
    )  # the item being written, and none after it


def test_exactly_one_run_end_comes_last_when_a_call_returns_after_a_cancel():
    release = ThreadEvent()

    @node("late", title="Late", description="For a test.", policy=Policy(concurrency=2))
    def late(text: str) -> str:
        release.wait(BOUND)
        return text

    prepared = _per_item(
        late, 4
    ).with_inputs()  # two calls on threads when the cancel comes, two never started

    async def go() -> list[Any]:
        cancel, seen = AsyncioEvent(), []
        async for event in prepared.stream(cancel=cancel):
            seen.append(event)
            if event.type == "node_start" and event.loc[0] == "slow":
                cancel.set()
                release.set()
        await asyncio.sleep(0.1)
        return seen

    try:
        seen = _bounded(go())
    finally:
        release.set()

    assert [e.type for e in seen].count("run_end") == 1 and seen[-1].type == "run_end"
    assert seen[-1].status == "cancelled"


def test_a_cancel_during_a_retry_delay_ends_the_run_before_every_attempt_has_run():
    calls: list[int] = []

    @node(
        "flaky", title="Flaky", description="For a test.", policy=Policy(retries=5, retry_delay=0.2)
    )
    def flaky(text: str) -> str:
        calls.append(1)
        raise ExternalError("try again")

    prepared = Graph.compile(
        make_graph(("f", flaky)),
        registry_of(flaky),
    ).with_inputs({"text": "x"})

    async def go() -> Any:
        cancel, last = AsyncioEvent(), None
        async for event in prepared.stream(cancel=cancel):
            if event.type == "node_retry":
                cancel.set()
            last = event
        return last

    ended = _bounded(go())

    assert ended.status == "cancelled" and len(calls) < 6


def _stopped_in_the_call(stop: str, then: Callable[[], Any]) -> Any:
    """Runs ``lines`` then ``echo`` with ``max_items=2``, and returns the run as it ended.

    In its first call, ``lines`` stops the run and then does ``then``. When ``stop`` is ``"cancel"`` or
    ``"hand_back"`` it sets that event of the stream. Otherwise it sleeps past ``timeout``. The node is called one item
    at a time, so whether to stop isn't checked again before the call ends.
    """
    stop_now: list[Callable[[], None]] = []

    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        if stop_now:  # the first call only
            stop_now.pop()()
        return then()

    @node("echo", title="Echo", description="For a test.")
    def echo(line: str) -> str:
        return line

    prepared = Graph.compile(make_graph(lines, echo), registry_of(lines, echo)).with_inputs(
        {"text": "x"}, max_items=2
    )

    async def stream_with_an_event() -> Any:
        event = ThreadEvent()
        stop_now.append(event.set)
        return [event async for event in prepared.stream(**{stop: event})][-1].run

    if stop in ("cancel", "hand_back"):
        return _bounded(stream_with_an_event())
    stop_now.append(lambda: time.sleep(0.05))
    return prepared.resume_sync(timeout=0.01)


@pytest.mark.parametrize(
    ("stop", "ends", "cause"),
    [
        ("cancel", "cancelled", "run_cancelled"),
        ("hand_back", "running", None),
        ("timeout", "stopped", "item_limit"),
    ],
)
def test_a_series_over_the_item_limit_leaves_the_run_as_the_host_asked_and_after_the_timeout_stopped(
    stop: str, ends: str, cause: str | None
):
    """A call that returns too long a series ends the run by the rule a failed call does: as the host asked by then, a
    cancel or a hand back, and else at the item limit. The call's outcome is kept."""
    ended = _stopped_in_the_call(stop, lambda: ["a", "b", "c"])

    assert (ended.status, ended.cause.type if ended.cause else None) == (ends, cause)
    assert ended.results["lines"]["result"] == ["a", "b", "c"]


def test_a_resume_of_a_run_stopped_at_the_item_limit_whose_cancel_is_set_ends_it_cancelled():
    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return text.split(",")

    @node("shout", title="Shout", description="For a test.")
    def shout(line: str) -> str:
        return line.upper()

    graph = Graph.compile(make_graph(lines, shout), registry_of(lines, shout))
    stopped = graph.run_sync({"text": "a,b,c"}, max_items=2)
    cancel = ThreadEvent()
    cancel.set()

    assert (stopped.status, stopped.resume_sync(cancel=cancel).status) == ("stopped", "cancelled")


def test_a_call_past_its_deadline_as_the_scheduler_returns_from_the_call_that_cancelled_ends_the_run_cancelled():
    """``b_cancels`` runs on the scheduler's own thread, so the scheduler hears of the timeout of ``a_held``, on a
    thread of its own, before it has asked for the cancel once. The cancel was set by then all the same."""
    cancel, release = ThreadEvent(), ThreadEvent()

    @node("a_held", title="Held", description="For a test.", policy=Policy(attempt_timeout=0.05))
    def held(x: int) -> int:
        release.wait(BOUND)
        return x

    @node("b_cancels", title="Cancels", description="For a test.")
    def cancels(y: int) -> int:
        cancel.set()
        time.sleep(0.2)
        return y

    graph = Graph.compile(
        make_graph(
            held, cancels, edges=[], outputs={"x": "a_held.result", "y": "b_cancels.result"}
        ),
        registry_of(held, cancels),
    )
    # a_held is given up on 0.05 s after it starts, and b_cancels goes on for longer, however slow the machine is
    try:
        ended = graph.run_sync({"x": 1, "y": 1}, cancel=cancel)
    finally:
        release.set()

    assert (ended.status, ended.cause.type) == ("cancelled", "run_cancelled")


def test_a_node_looped_over_an_empty_series_completes_with_no_node_start():
    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return text.splitlines()

    @node("shout", title="Shout", description="For a test.")
    def shout(line: str) -> str:
        return line.upper()

    prepared = Graph.compile(make_graph(lines, shout), registry_of(lines, shout)).with_inputs(
        {"text": ""}
    )

    async def events() -> list[Any]:
        return [event async for event in prepared.stream()]

    started = [event.loc for event in _bounded(events()) if isinstance(event, NodeStart)]
    assert started == [("lines",)]


def test_a_series_reused_over_the_item_limit_starts_its_node_before_it_completes():
    """A reused outcome comes without a call, so it starts its node when it is written, even when its series is
    over the item limit and stops the run. Only a node never called completes with no ``node_start``."""

    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return text.splitlines()

    @node("shout", title="Shout", description="For a test.")
    def shout(line: str) -> str:
        return line.upper()

    graph = Graph.compile(make_graph(lines, shout), registry_of(lines, shout))
    again = graph.run_sync({"text": "a\nb\nc"}).with_max_items(2).with_inputs()

    async def events() -> list[Any]:
        return [event async for event in again.stream()]

    streamed = _bounded(events())
    assert [
        (type(event).__name__, event.loc)
        for event in streamed
        if isinstance(event, NodeStart | NodeComplete)
    ] == [
        ("NodeStart", ("lines",)),
        ("NodeComplete", ("lines",)),
    ]
    assert (streamed[-1].run.status, streamed[-1].run.cause.type) == ("stopped", "item_limit")


@pytest.mark.parametrize(
    ("stop", "ends", "cause"),
    [
        ("cancel", "cancelled", "run_cancelled"),
        ("hand_back", "running", None),
        ("timeout", "failed", "no_lines"),
    ],
)
def test_a_call_that_fails_after_the_host_stopped_the_run_leaves_it_as_the_host_asked_and_after_the_timeout_failed(
    stop: str, ends: str, cause: str | None
):
    """A call that fails after a cancel ends the run ``cancelled``, one that fails after a hand back leaves it
    ``running``, and one that fails after the timeout ends it ``failed``.

    A node can be told of the host's event, and a node that stops a slow call then raises. So a failure after it is
    the stop's doing. Nothing tells a node that the timeout passed, so a failure after it is the node's own. It ends
    the run ``failed``, with the node's cause. Either way the call has no outcome. So a resume makes it again, unless
    the run was cancelled, which ended it for good.
    """
    calls: list[str] = []

    def fail_the_first_time() -> list[str]:
        calls.append("lines")
        if len(calls) == 1:
            raise NodeError("no lines", type="no_lines")
        return ["a"]

    ended = _stopped_in_the_call(stop, fail_the_first_time)

    assert (ended.status, ended.cause.type if ended.cause else None) == (ends, cause)
    resumed = ended.resume_sync()
    if stop == "cancel":
        assert (resumed.status, calls) == ("cancelled", ["lines"])
        return
    assert (resumed.status, resumed.outputs, calls) == (
        "complete",
        {"result": ["a"]},
        ["lines", "lines"],
    )


def test_a_call_longer_than_the_timeout_that_fails_ends_the_run_failed_on_every_resume():
    """Each resume makes the call again, and it runs past the timeout again. The run reports the node's own failure."""
    calls: list[str] = []

    @node("slow", title="Slow", description="For a test.")
    def slow(text: str) -> str:
        calls.append(text)
        time.sleep(0.05)
        raise NodeError("refused", type="refused")

    ended = Graph.compile(make_graph(slow), registry_of(slow)).run_sync({"text": "x"}, timeout=0.01)
    again = ended.resume_sync(timeout=0.01)

    assert [(run.status, run.cause.type) for run in (ended, again)] == [("failed", "refused")] * 2
    assert calls == ["x", "x"]


def test_running_a_graph_under_a_running_event_loop_ends_as_it_does_outside_one():
    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        return text

    graph = Graph.compile(make_graph(split, echo, join), registry_of(split, echo, join))

    async def inside() -> Any:
        return graph.run_sync({"text": "a,b"})

    assert (
        _bounded(inside()).outputs == graph.run_sync({"text": "a,b"}).outputs == {"result": "a+b"}
    )


# -- what a saved run keeps --------------------------------------------------------------------


class Contact(TypedDict):
    name: str
    email: str


@node("contact-records", title="Contact records", description="For a test.")
def contact_records(table: Table[Contact]) -> Series[Contact]:
    return table.to_dicts()


def test_a_table_with_a_null_cell_reads_back_from_a_saved_run():
    class Reachable(TypedDict):
        name: str
        email: str | None

    @node("contacts", title="Contacts", description="For a test.")
    def contacts(text: str) -> Table[Reachable]:
        return pl.DataFrame({"name": ["ida", "bo"], "email": ["ida@a.dk", None]})

    @node("records", title="Records", description="For a test.")
    def records(table: Table[Reachable]) -> Series[Reachable]:
        return table.to_dicts()

    graph = Graph.compile(
        make_graph(
            ("c", contacts),
            ("r", records),
            ("m", send),
            edges=[("c.result", "r.table"), ("r.result.email", "m.email")],
        ),
        registry_of(contacts, records, send),
    )
    run = graph.run_sync({"text": "x"})

    read_back = Run.from_json(run.to_json(), graph)

    assert read_back.results["c"]["result"].to_dicts() == [
        {"name": "ida", "email": "ida@a.dk"},
        {"name": "bo", "email": None},
    ]
    assert read_back.none_input_calls == [NoneInputCall(loc=("m", 1), input="email")]


def test_node_start_comes_first_for_a_node_whose_items_are_reused_from_the_previous_run():
    """``node_start`` is still the first event about a node whose items are reused from the previous run.

    A run given new inputs after an answered run reuses the earlier items before it calls the new one.
    """

    @node("read", title="Read", description="For a test.")
    def read(text: str) -> Series[str]:
        return text.split(",")

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        if name == "ida":
            return True
        raise Ask(f"Approve {name}?")

    graph = Graph.compile(make_graph(read, approve), registry_of(read, approve))
    paused = graph.run_sync({"text": "ida,bo"})
    answered = paused.with_answers(paused.waiting[0], True).resume_sync()

    events = _events(answered.with_inputs({"text": "ida,bo,eva"}))
    about_approve = [e.type for e in events if getattr(e, "loc", None) == ("approve",)]
    assert about_approve[0] == "node_start", about_approve
    assert about_approve.count("node_start") == 1


def test_a_series_over_the_item_limit_returned_after_a_failure_leaves_the_failure_the_cause():
    @node("boom", title="Boom", description="For a test.", policy=Policy(concurrency=2))
    def boom(text: str) -> str:
        raise ValueError("no")

    @node("many", title="Many", description="For a test.", policy=Policy(concurrency=2))
    def many(text: str) -> Series[str]:
        time.sleep(0.2)
        return ["a", "b", "c", "d"]

    graph = Graph.compile(
        make_graph(
            ("b", boom),
            ("m", many),
            edges=[],
            inputs={"b_text": "b.text", "m_text": "m.text"},
            outputs={"b_result": "b.result", "m_result": "m.result"},
        ),
        registry_of(boom, many),
    )
    run = graph.run_sync({"b_text": "x", "m_text": "y"}, max_items=2)

    assert (run.status, run.cause.type) == ("failed", "execution_failed")


def test_a_call_past_its_timeout_that_returns_before_the_run_ends_is_kept_and_never_called_again():
    effects: list[str] = []

    @node(
        "late",
        title="Late",
        description="For a test.",
        policy=Policy(attempt_timeout=0.2, concurrency=2),
    )
    def late(text: str) -> str:
        time.sleep(0.4)
        effects.append(text)
        return text

    @node("long", title="Long", description="For a test.", policy=Policy(concurrency=2))
    def long(text: str) -> str:
        time.sleep(0.9)
        return text

    graph = Graph.compile(
        make_graph(
            ("l", late),
            ("o", long),
            edges=[],
            inputs={"l_text": "l.text", "o_text": "o.text"},
            outputs={"l_result": "l.result", "o_result": "o.result"},
        ),
        registry_of(late, long),
    )
    run = graph.run_sync({"l_text": "mail", "o_text": "x"})
    assert (run.status, run.cause, run.outputs) == (
        "complete",
        None,
        {"l_result": "mail", "o_result": "x"},
    ) and effects == ["mail"]

    resumed = run.resume_sync()

    assert resumed.status == "complete" and effects == ["mail"]


@node("numbers", title="Numbers", description="For a test.")
def numbers(n: list[int]) -> Series[int]:
    """The graph input as a series, so a node wired to it is called once per item."""
    return n


def _counting_llm(calls: list[int], seconds: float) -> Any:
    @node("llm", title="Llm", description="For a test.", policy=Policy(concurrency=4))
    def llm(n: int) -> int:
        time.sleep(seconds)
        calls.append(n)
        return n * 2

    return llm


def test_a_stream_offers_checkpoints_and_resuming_the_last_one_repeats_only_the_calls_in_flight():
    calls: list[int] = []
    llm = _counting_llm(calls, 0.005)
    graph = Graph.compile(make_graph(numbers, llm), registry_of(numbers, llm))

    async def until_killed() -> tuple[str, int]:
        saved, start = None, time.monotonic()
        async for event in graph.with_inputs({"n": list(range(400))}).stream(checkpoint_every=0.05):
            if event.type == "run_checkpoint":
                assert event.run.status == "running"
                assert set(event.model_dump(mode="json")) == {"at", "type"}
                saved = event.run.to_json()
            if time.monotonic() - start > 0.25 and saved is not None:
                break  # the process dies here
        return saved, len(calls)

    saved, before = _bounded(until_killed())
    time.sleep(0.1)  # the calls on the abandoned stream's threads return
    calls.clear()
    kept = sum(r is not None for r in Run.from_json(saved, graph).results["llm"]["result"])
    resumed = Run.from_json(saved, graph).resume_sync()

    assert 0 < kept <= before < 400
    assert resumed.status == "complete" and resumed.results["llm"]["result"] == [
        n * 2 for n in range(400)
    ]
    assert len(calls) == 400 - kept  # only the calls the checkpoint has no outcome for


def test_checkpoint_every_zero_yields_a_checkpoint_after_every_outcome_recorded_to_a_host_that_keeps_up():
    @node("double", title="Double", description="For a test.")
    def double(n: int) -> int:
        time.sleep(0.05)  # long enough for the host to take each checkpoint before the next outcome
        return n * 2

    graph = Graph.compile(make_graph(numbers, double), registry_of(numbers, double))

    async def kept_at_each_checkpoint() -> list[int]:
        return [
            sum(r is not None for r in event.run.results["double"]["result"] or [])
            async for event in graph.with_inputs({"n": [1, 2, 3]}).stream(checkpoint_every=0)
            if event.type == "run_checkpoint"
        ]

    # one after numbers' call, then one after each call of double, each with one more outcome
    assert _bounded(kept_at_each_checkpoint()) == [0, 1, 2, 3]


def test_a_host_that_falls_behind_gets_fewer_checkpoints_each_with_the_run_as_it_was_when_the_last_was_taken():
    @node("double", title="Double", description="For a test.")
    def double(n: int) -> int:
        return n * 2

    graph = Graph.compile(make_graph(numbers, double), registry_of(numbers, double))

    async def kept_at_each_checkpoint() -> list[int]:
        kept = []
        async for event in graph.with_inputs({"n": list(range(200))}).stream(checkpoint_every=0):
            if event.type == "run_checkpoint":
                kept.append(sum(r is not None for r in event.run.results["double"]["result"] or []))
                await asyncio.sleep(0.01)  # a host that takes a while to save each one
        return kept

    kept = _bounded(kept_at_each_checkpoint())
    assert len(kept) < 50 and kept == sorted(kept)


def test_a_host_that_saves_each_checkpoint_in_its_loop_gets_the_run_as_it_is_once_the_save_is_done():
    calls: list[int] = []

    @node("step", title="Step", description="For a test.")
    def step(n: int) -> int:
        time.sleep(0.01)
        calls.append(n)
        return n

    graph = Graph.compile(make_graph(numbers, step), registry_of(numbers, step))

    async def kept_and_called() -> list[tuple[int, int]]:
        seen = []
        async for event in graph.with_inputs({"n": list(range(30))}).stream(checkpoint_every=0):
            if event.type == "run_checkpoint":
                kept = sum(r is not None for r in event.run.results["step"]["result"] or [])
                await asyncio.sleep(0.05)  # the save
                seen.append((kept, len(calls)))
        return seen

    seen = _bounded(kept_and_called())
    # each checkpoint is made once the last save is done, so it has what was called by then, give or take the call
    # whose outcome was being written
    assert len(seen) > 2
    for (_, called_by_the_end_of_a_save), (kept_by_the_next, _) in zip(seen, seen[1:]):
        assert kept_by_the_next >= called_by_the_end_of_a_save - 1


def test_a_checkpoint_owed_while_the_host_saved_comes_while_a_long_call_runs_not_after_it():
    @node("paid", title="Paid", description="For a test.", policy=Policy(concurrency=3))
    def paid(n: int) -> int:
        time.sleep([0.01, 0.02, 1.0][n])
        return n

    graph = Graph.compile(make_graph(numbers, paid), registry_of(numbers, paid))

    async def saved() -> list[tuple[float, int]]:
        started, seen = time.monotonic(), []
        async for event in graph.with_inputs({"n": [0, 1, 2]}).stream(checkpoint_every=0):
            if event.type == "run_checkpoint":
                kept = sum(r is not None for r in event.run.results["paid"]["result"] or [])
                await asyncio.sleep(0.05)  # the save, during which both quick calls come back
                seen.append((time.monotonic() - started, kept))
        return seen

    seen = _bounded(saved())
    # both quick outcomes are saved well before the long call is back, at a second
    assert any(kept == 2 and at < 0.5 for at, kept in seen), seen


def _one_long(long_call: ThreadEvent, policy: Policy) -> Graph:
    """Returns a graph whose node ``paid`` returns at once for 0, and for 1 only once ``long_call`` is set.

    The call for 1 returns whether the event was set in time.
    """

    @node("paid", title="Paid", description="For a test.", policy=policy)
    def paid(n: int) -> bool:
        return n == 0 or long_call.wait(BOUND / 2)

    return Graph.compile(make_graph(numbers, paid), registry_of(numbers, paid))


@pytest.mark.parametrize(
    "policy",
    [Policy(), Policy(concurrency=1), Policy(concurrency=2)],
    ids=["in order", "one in the process", "on pool threads"],
)
def test_an_outcome_recorded_inside_the_interval_is_in_a_checkpoint_before_a_long_call_is_back(
    policy: Policy,
):
    """The long call returns only once the host has the quick call's outcome, so it says whether that came first."""
    saved = ThreadEvent()

    async def end() -> Run[Any]:
        run = _one_long(saved, policy).with_inputs({"n": [0, 1]})
        async for event in run.stream(checkpoint_every=0.3):
            if event.type == "run_checkpoint" and event.run.results["paid"]["result"][0]:
                saved.set()
        return event.run

    assert _bounded(end()).outputs == {"result": [True, True]}


def test_an_outcome_is_in_a_checkpoint_while_calls_made_one_at_a_time_are_retried():
    """``paid`` succeeds only once the host has the outcome of ``numbers``. Until then each call is retried at once,
    and the first call runs out of retries while others are still to be tried, so the run never just waits."""
    saved = ThreadEvent()

    @node(
        "paid",
        title="Paid",
        description="For a test.",
        policy=Policy(retries=9, retry_delay=0),
    )
    def paid(n: int) -> int:
        if not saved.wait(0.05):
            raise ExternalError("not saved yet")
        return n

    graph = Graph.compile(make_graph(numbers, paid), registry_of(numbers, paid))

    async def end() -> Run[Any]:
        async for event in graph.with_inputs({"n": list(range(20))}).stream(checkpoint_every=0.3):
            if event.type == "run_checkpoint":
                saved.set()
        return event.run

    assert _bounded(end()).status == "complete"


def test_a_stopped_run_waiting_for_a_long_call_hands_over_an_outcome_recorded_after_its_stop_checkpoint():
    """Both calls are on threads when the run is cancelled. The quick one returns after the checkpoint made as the run
    stopped, and the long one only once the host has the quick one's outcome. The third call is never made, so the run ends
    cancelled."""
    both_started, cancel, stopped, saved = Barrier(2), ThreadEvent(), ThreadEvent(), ThreadEvent()

    @node("paid", title="Paid", description="For a test.", policy=Policy(concurrency=2))
    def paid(n: int) -> bool:
        both_started.wait(BOUND)
        cancel.set()
        return (stopped if n == 0 else saved).wait(BOUND / 2)

    graph = Graph.compile(make_graph(numbers, paid), registry_of(numbers, paid))

    async def end() -> Run[Any]:
        async for event in graph.with_inputs({"n": [0, 1, 2]}).stream(
            cancel=cancel, checkpoint_every=0.3
        ):
            if event.type == "run_checkpoint" and event.run.status == "cancelled":
                stopped.set()
                if event.run.results["paid"]["result"][0]:
                    saved.set()
        return event.run

    ended = _bounded(end())
    assert ended.status == "cancelled" and ended.results["paid"]["result"] == [True, True, None]


def _movable_clock(monkeypatch: MonkeyPatch) -> Callable[[float], None]:
    """Returns a function that moves the clock on by some seconds, for the run and the event loop alike.

    So a test that uses it runs without ``_bounded``, whose limit goes by the same clock.
    """
    clock, moved = time.monotonic, [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock() + moved[0])

    def move(seconds: float) -> None:
        moved[0] += seconds

    return move


def test_the_interval_counts_from_when_the_host_has_taken_the_last_checkpoint(
    monkeypatch: MonkeyPatch,
):
    """The host takes the whole interval to save the first checkpoint. The calls after it take no time, so none of
    them brings a second one."""
    move_clock, saved = _movable_clock(monkeypatch), ThreadEvent()

    @node("paid", title="Paid", description="For a test.")
    def paid(n: int) -> bool:
        if n == 0:
            move_clock(60)
        return n == 0 or saved.wait(BOUND)

    graph = Graph.compile(make_graph(numbers, paid), registry_of(numbers, paid))

    async def checkpoints() -> int:
        seen = 0
        async for event in graph.with_inputs({"n": list(range(20))}).stream(checkpoint_every=60):
            if event.type == "run_checkpoint":
                seen += 1
                move_clock(60)
                saved.set()
        assert event.run.outputs == {"result": [True] * 20}
        return seen

    assert asyncio.run(checkpoints()) == 1


def test_an_outcome_recorded_while_the_host_saves_is_in_a_checkpoint_once_the_interval_has_passed_since(
    monkeypatch: MonkeyPatch,
):
    """The host saves the first checkpoint until the long call has begun, so the outcome of call 1 is recorded
    meanwhile. The long call moves the clock on until the host has that outcome, and returns whether it got it."""
    move_clock, long_call_began, saved = _movable_clock(monkeypatch), ThreadEvent(), ThreadEvent()

    @node("paid", title="Paid", description="For a test.")
    def paid(n: int) -> bool:
        if n == 0:
            move_clock(60)
        if n < 2:
            return True
        long_call_began.set()
        for _ in range(100):
            if saved.wait(0.1):
                return True
            move_clock(60)
        return False

    graph = Graph.compile(make_graph(numbers, paid), registry_of(numbers, paid))

    async def end() -> Run[Any]:
        first = True
        async for event in graph.with_inputs({"n": [0, 1, 2]}).stream(checkpoint_every=60):
            if event.type == "run_checkpoint":
                if first:
                    await asyncio.to_thread(long_call_began.wait, BOUND)
                    first = False
                elif event.run.results["paid"]["result"] == [True, True, None]:
                    saved.set()
        return event.run

    assert asyncio.run(end()).outputs == {"result": [True, True, True]}


@pytest.mark.parametrize(
    ("checkpoint_every", "expected_kept"),
    [(0, {0, 1, 2, 3}), (60, {0})],
    ids=["after every outcome", "not before the interval has passed"],
)
def test_a_stopped_run_keeps_to_checkpoint_every_while_the_host_still_saves_the_checkpoint_before(
    checkpoint_every: float, expected_kept: set[int]
):
    """The three calls come back while the host saves the checkpoint made as the run stopped, which has none of them."""
    began, cancel, stopped = Barrier(3), ThreadEvent(), ThreadEvent()

    @node("paid", title="Paid", description="For a test.", policy=Policy(concurrency=3))
    def paid(n: int) -> int:
        began.wait(BOUND)
        cancel.set()
        stopped.wait(BOUND)
        return n

    graph = Graph.compile(make_graph(numbers, paid), registry_of(numbers, paid))

    async def kept_once_stopped() -> list[int]:
        kept = []
        async for event in graph.with_inputs({"n": [0, 1, 2, 3]}).stream(
            cancel=cancel, checkpoint_every=checkpoint_every
        ):
            if event.type == "run_checkpoint" and event.run.status == "cancelled":
                kept.append(sum(r is not None for r in event.run.results["paid"]["result"]))
                stopped.set()
                await asyncio.sleep(0.1)  # the calls come back meanwhile
        return kept

    assert set(_bounded(kept_once_stopped())) == expected_kept


def test_no_second_checkpoint_comes_while_a_run_waits_and_records_nothing():
    long_call = ThreadEvent()

    async def with_the_quick_outcome_alone() -> int:
        seen = 0
        graph = _one_long(long_call, Policy(concurrency=2))
        async for event in graph.with_inputs({"n": [0, 1]}).stream(checkpoint_every=0.01):
            if event.type == "run_checkpoint":
                if event.run.results["paid"]["result"] == [True, None]:
                    seen += 1
                    Timer(0.3, long_call.set).start()  # many intervals later
        return seen

    assert _bounded(with_the_quick_outcome_alone()) == 1


def test_no_checkpoint_comes_before_the_interval_has_passed():
    long_call = ThreadEvent()

    async def kinds() -> list[str]:
        seen = []
        graph = _one_long(long_call, Policy(concurrency=2))
        async for event in graph.with_inputs({"n": [0, 1]}).stream(checkpoint_every=60):
            seen.append(event.type)
            if event.type == "node_start":
                Timer(0.3, long_call.set).start()  # the scheduler wakes several times meanwhile
        return seen

    assert "run_checkpoint" not in _bounded(kinds())


def test_a_run_that_fails_while_a_checkpoint_is_owed_yields_one_failed_checkpoint_before_the_long_call_is_back():
    """The host saves the first checkpoint until call 2 has failed, so the outcomes of calls 0 and 1 owe one meanwhile.
    Call 3 returns only once the host has saved the failed checkpoint."""
    saving, failing, failed_saved = ThreadEvent(), ThreadEvent(), ThreadEvent()

    @node("paid", title="Paid", description="For a test.", policy=Policy(concurrency=4))
    def paid(n: int) -> int:
        (failed_saved if n == 3 else saving).wait(BOUND)
        if n == 2:
            time.sleep(0.3)  # long after calls 0 and 1 are back
            failing.set()
            raise RuntimeError("boom")
        return n

    graph = Graph.compile(make_graph(numbers, paid), registry_of(numbers, paid))

    async def checkpoints() -> list[tuple[str, bool]]:
        seen = []
        async for event in graph.with_inputs({"n": [0, 1, 2, 3]}).stream(checkpoint_every=0):
            if event.type == "run_checkpoint":
                results = event.run.results["paid"]["result"] or []
                seen.append((event.run.status, len(results) == 4 and results[3] is not None))
                saving.set()
                await asyncio.to_thread(failing.wait, BOUND)
                await asyncio.sleep(0.05)
                if event.run.status == "failed":
                    failed_saved.set()
        return seen

    seen = _bounded(checkpoints())
    # (status, whether the long call is back): the run fails once, before the long call is back
    assert [status for status, long_call_back in seen if not long_call_back].count("failed") == 1, (
        seen
    )


def test_the_checkpoint_made_as_a_run_stops_with_calls_on_threads_comes_though_another_waits_to_be_taken():
    calls: list[int] = []
    llm = _counting_llm(calls, 0.3)
    graph = Graph.compile(make_graph(numbers, llm), registry_of(numbers, llm))
    cancel = ThreadEvent()

    async def statuses() -> list[str]:
        seen = []
        async for event in graph.with_inputs({"n": [1, 2, 3, 4]}).stream(
            cancel=cancel, checkpoint_every=0
        ):
            if event.type == "run_start":
                # the host takes nothing for a while: the checkpoint after numbers waits, and the run is cancelled
                Timer(0.1, cancel.set).start()
                await asyncio.sleep(0.2)
            elif event.type == "run_checkpoint":
                seen.append(event.run.status)
        return seen

    seen = _bounded(statuses())
    assert seen[0] == "running" and "cancelled" in seen


def test_a_run_read_back_from_a_checkpoint_announces_complete_only_the_nodes_not_announced_before_it():
    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return text.split(",")

    @node("shout", title="Shout", description="For a test.", policy=Policy(concurrency=2))
    def shout(line: str) -> str:
        time.sleep(0.05)
        return line.upper()

    graph = Graph.compile(make_graph(lines, shout), registry_of(lines, shout))

    async def completed(run: Run) -> list[tuple[list[str], Run | None]]:
        """Returns the nodes announced complete before each checkpoint, with the checkpoint, and then in all."""
        announced: list[str] = []
        seen: list[tuple[list[str], Run | None]] = []
        async for event in run.stream(checkpoint_every=0.01):
            if event.type == "node_complete":
                announced.append(event.loc[0])
            elif event.type == "run_checkpoint":
                seen.append((list(announced), event.run))
        return [*seen, (announced, None)]

    *checkpoints, (in_all, _) = _bounded(completed(graph.with_inputs({"text": "a,b,c"})))

    assert any(before for before, _ in checkpoints)  # a node is announced before some checkpoint
    for before, checkpoint in checkpoints:
        read_back = Run.from_json(checkpoint.to_json(), graph)
        ((after, _),) = _bounded(completed(read_back))[-1:]
        assert sorted(before + after) == sorted(in_all) == ["lines", "shout"], (before, after)


def test_a_checkpoint_is_running_while_calls_go_on_and_read_back_is_what_its_outcomes_say():
    @node("q", title="Q", description="For a test.", asks=True)
    def q(n: int) -> int:
        if n == 0:
            raise Ask("?")
        time.sleep(0.02)
        return n

    graph = Graph.compile(make_graph(numbers, q), registry_of(numbers, q))

    async def copies() -> list[Run[Any]]:
        return [
            event.run
            async for event in graph.with_inputs({"n": [0, 1, 2, 3]}).stream(checkpoint_every=0.005)
            if event.type in ("run_checkpoint", "run_end")
        ]

    *checkpoints, end = _bounded(copies())
    assert (
        checkpoints and {c.status for c in checkpoints} == {"running"} and end.status == "waiting"
    )
    read_back = [
        Run.from_json(c.to_json(), graph) for c in checkpoints
    ]  # the process that made them is gone
    assert {r.status for r in read_back} == {"waiting"} and '"running"' not in checkpoints[
        -1
    ].to_json()


def test_a_run_whose_every_call_returned_is_complete_though_the_timeout_passed_while_it_waited_for_a_thread():
    calls: list[int] = []
    llm = _counting_llm(calls, 0.1)
    graph = Graph.compile(make_graph(numbers, llm), registry_of(numbers, llm))
    run = graph.with_inputs({"n": [1]}).resume_sync(timeout=0.02)
    assert (run.status, run.cause, run.outputs) == (
        "complete",
        None,
        {"result": [2]},
    ) and calls == [1]


def test_a_cancelled_stream_with_calls_on_threads_yields_a_checkpoint_before_waiting_for_them():
    calls: list[int] = []
    llm = _counting_llm(calls, 0.3)
    graph = Graph.compile(make_graph(numbers, llm), registry_of(numbers, llm))

    async def cancelled() -> list[Any]:
        cancel, seen = AsyncioEvent(), []
        async for event in graph.with_inputs({"n": [1, 2, 3, 4, 5, 6]}).stream(
            cancel=cancel, checkpoint_every=60
        ):
            seen.append(event)
            if event.type == "node_start" and event.loc[0] == "llm":
                cancel.set()
        return seen

    seen = _bounded(cancelled())
    kinds = [e.type for e in seen]
    (checkpoint,) = [e for e in seen if e.type == "run_checkpoint"]
    assert kinds[-1] == "run_end" and seen[-1].run.status == "cancelled"
    assert (
        checkpoint.run.status == "cancelled"
        and checkpoint.run.results["llm"]["result"] == [None] * 6
    )  # taken when the cancel was set, before the calls in flight returned
    assert 0 < sum(v is not None for v in seen[-1].run.results["llm"]["result"]) == len(calls) < 6


def test_a_stream_handed_back_keeps_the_calls_in_flight_and_ends_with_a_checkpoint_of_a_running_run_and_no_run_end():
    calls: list[int] = []
    llm = _counting_llm(calls, 0.3)
    graph = Graph.compile(make_graph(numbers, llm), registry_of(numbers, llm))

    async def handed_back() -> list[Any]:
        hand_back, seen = AsyncioEvent(), []
        async for event in graph.with_inputs({"n": [1, 2, 3, 4, 5, 6]}).stream(hand_back=hand_back):
            seen.append(event)
            if event.type == "node_start" and event.loc[0] == "llm":
                hand_back.set()
        return seen

    seen = _bounded(handed_back())
    assert "run_end" not in [e.type for e in seen] and seen[-1].type == "run_checkpoint"
    left = seen[-1].run
    assert (
        left.status == "running"
        and 0 < sum(v is not None for v in left.results["llm"]["result"]) == len(calls) < 6
    )  # the calls in flight returned and are kept

    calls.clear()
    resumed = Run.from_json(
        left.to_json(), graph
    ).resume_sync()  # another process resumes it, repeating no call
    assert resumed.status == "complete" and resumed.results["llm"]["result"] == [2, 4, 6, 8, 10, 12]
    assert len(calls) == 6 - sum(v is not None for v in left.results["llm"]["result"])


def test_a_run_that_finds_a_hand_back_and_a_cancel_set_is_handed_back_with_the_call_that_went_on():
    hand_back, cancel = ThreadEvent(), ThreadEvent()

    @node("ask-both")
    def ask_both(text: str) -> str:
        hand_back.set()
        cancel.set()
        return text + "!"

    @node("after")
    def after(text: str) -> str:
        raise AssertionError("no call starts once the run is asked to stop")

    graph = Graph.compile(make_graph(ask_both, after), registry_of(ask_both, after))

    async def last() -> Any:
        stream = graph.stream({"text": "a"}, cancel=cancel, hand_back=hand_back)
        return [event async for event in stream][-1]

    handed_back = _bounded(last())
    assert (handed_back.type, handed_back.run.status) == ("run_checkpoint", "running")
    assert handed_back.run.results["ask-both"]["result"] == "a!"
    assert handed_back.run.with_cancel().status == "cancelled"


def test_a_run_that_finds_a_cancel_alone_ends_cancelled_though_a_hand_back_is_set_after():
    """The call is cancelled once the run has found the ``cancel``, and only then sets ``hand_back``."""
    hand_back, cancel = ThreadEvent(), ThreadEvent()

    @node("cancelled")
    async def cancelled(text: str) -> str:
        cancel.set()
        try:
            await asyncio.sleep(60)
        finally:
            hand_back.set()
        return text

    graph = Graph.compile(make_graph(cancelled), registry_of(cancelled))

    async def last() -> Any:
        stream = graph.stream({"text": "a"}, cancel=cancel, hand_back=hand_back)
        return [event async for event in stream][-1]

    ended = _bounded(last())
    assert (ended.type, ended.run.status) == ("run_end", "cancelled")


def test_a_plain_run_with_a_cancel_needs_no_thread(monkeypatch: MonkeyPatch):
    """It runs where none can start, as when the interpreter shuts down."""

    @node("shout")
    def shout(text: str) -> str:
        return text + "!"

    def refused(thread: Thread) -> None:
        raise RuntimeError("can't start new thread")

    graph = Graph.compile(make_graph(shout), registry_of(shout))
    monkeypatch.setattr(Thread, "start", refused)
    assert graph.run_sync({"text": "a"}, cancel=ThreadEvent()).outputs == {"result": "a!"}


@pytest.mark.skipif(not hasattr(signal, "pthread_kill"), reason="it sends a signal to one thread")
@pytest.mark.parametrize("limits", [{}, {"timeout": 60.0}, {"cancel": ThreadEvent()}])
def test_a_ctrl_c_that_another_thread_gets_ends_a_plain_run_that_waits_for_a_call(
    limits: dict[str, Any],
):
    """Python raises it on the main thread, once that thread wakes. The call goes on until the test lets it go."""
    release = ThreadEvent()

    @node("held", policy=Policy(concurrency=2))
    def held(text: str) -> str:
        time.sleep(0.2)  # until the run waits for this call
        signal.pthread_kill(threading.get_ident(), signal.SIGINT)
        release.wait(BOUND)
        return text

    began = time.monotonic()
    # a process a shell started in the background ignores a Ctrl-C
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            Graph.compile(make_graph(held), registry_of(held)).run_sync({"text": "a"}, **limits)
        assert time.monotonic() - began < BOUND / 2
    finally:
        release.set()
        signal.signal(signal.SIGINT, before)


@pytest.mark.parametrize("asked", [("hand_back",), ("cancel",), ("hand_back", "cancel")])
def test_a_run_whose_every_call_is_done_is_complete_whatever_asked_it_to_stop(
    asked: tuple[str, ...],
):
    """It is asked during its last call, and then again in a stream of the run that is complete."""
    events = {name: ThreadEvent() for name in asked}

    @node("last-call")
    def last_call(text: str) -> str:
        for event in events.values():
            event.set()
        return text

    graph = Graph.compile(make_graph(last_call), registry_of(last_call))

    async def last(run: Run[Any]) -> Any:
        return [event async for event in run.stream(**events)][-1]

    ended = _bounded(last(graph.with_inputs({"text": "a"})))
    assert (ended.type, ended.status, ended.run.outputs) == ("run_end", "complete", {"result": "a"})
    again = _bounded(last(ended.run))
    assert (again.type, again.status) == ("run_end", "complete")


def test_a_host_that_stops_a_run_between_the_reads_of_its_events_gets_it_handed_back():
    """The host sets ``hand_back`` and then ``cancel``. Here both are set just after the run has read the first of them,
    so a run that read ``hand_back`` first would find ``cancel`` set alone."""

    class StopsOnceRead(ThreadEvent):
        def is_set(self) -> bool:
            was_set = super().is_set()
            hand_back.set()
            cancel.set()
            return was_set

    cancel, hand_back = StopsOnceRead(), StopsOnceRead()
    graph = Graph.compile(make_graph(numbers), registry_of(numbers))

    async def last() -> Any:
        stream = graph.stream({"n": [1]}, cancel=cancel, hand_back=hand_back)
        return [event async for event in stream][-1]

    assert _bounded(last()).run.status == "running"


@pytest.mark.parametrize(
    ("every", "error"),
    [
        (-1, "greater_than_equal"),
        (math.inf, "finite_number"),
        (True, "bool_is_not_a_number"),
        ("5", "float_type"),
    ],
)
def test_checkpoint_every_is_a_number_of_seconds_of_zero_or_more(every: Any, error: str) -> None:
    graph = Graph.compile(make_graph(split), registry_of(split))
    with pytest.raises(InvalidCallError) as refused:
        graph.with_inputs({"text": "a"}).stream(checkpoint_every=every)
    assert [
        (p.type, p.loc, [p.ctx["limit"], *(e["type"] for e in p.ctx["errors"])])
        for p in refused.value.problems
    ] == [
        (
            "invalid_limit",
            ("checkpoint_every",),
            ["checkpoint_every", error],
        ),
    ]


def test_check_limits_takes_the_limits_a_run_takes() -> None:
    check_limits()
    check_limits(max_items=1, timeout=0.5, checkpoint_every=0)
    check_limits(max_items=None, timeout=None, checkpoint_every=None)


@pytest.mark.parametrize(
    ("limits", "refused"),
    [
        ({"timeout": 0}, [("invalid_limit", "timeout", "greater_than")]),
        (
            {"checkpoint_every": -1},
            [("invalid_limit", "checkpoint_every", "greater_than_equal")],
        ),
        ({"max_items": True}, [("invalid_limit", "max_items", "bool_is_not_a_number")]),
        ({"timeout": True}, [("invalid_limit", "timeout", "bool_is_not_a_number")]),
        (
            {"max_items": 0, "timeout": -1},
            [
                ("invalid_limit", "max_items", "greater_than_equal"),
                ("invalid_limit", "timeout", "greater_than"),
            ],
        ),
    ],
)
def test_check_limits_refuses_what_a_run_refuses_with_its_problems(
    limits: dict[str, Any], refused: list[tuple[str, str, str]]
) -> None:
    with pytest.raises(InvalidCallError) as error:
        check_limits(**limits)
    assert [
        (p.type, p.ctx["limit"], p.ctx["errors"][0]["type"]) for p in error.value.problems
    ] == refused


@pytest.mark.parametrize("timeout", [0, -1, math.nan, True, "5"])
def test_a_timeout_of_resume_or_stream_that_is_not_a_number_of_seconds_above_zero_is_refused(
    timeout: Any,
) -> None:
    graph = Graph.compile(make_graph(split), registry_of(split))
    for call in (
        lambda run: run.resume_sync(timeout=timeout),
        lambda run: run.stream(timeout=timeout),
    ):
        with pytest.raises(InvalidCallError) as refused:
            call(graph.with_inputs({"text": "a"}))
        assert [(p.type, p.loc, p.ctx["limit"]) for p in refused.value.problems] == [
            ("invalid_limit", ("timeout",), "timeout")
        ]
        assert "value" not in refused.value.problems[0].ctx


@pytest.mark.parametrize("event", [True, "stop", object()])
def test_a_cancel_or_hand_back_that_is_not_an_event_is_refused_at_the_call(event: Any) -> None:
    graph = Graph.compile(make_graph(split), registry_of(split))
    calls: list[tuple[str, Callable[[], Any]]] = [
        ("cancel", lambda: graph.run_sync({"text": "a"}, cancel=event)),
        ("cancel", lambda: graph.with_inputs({"text": "a"}).resume_sync(cancel=event)),
        ("cancel", lambda: graph.with_inputs({"text": "a"}).stream(cancel=event)),
        ("hand_back", lambda: graph.with_inputs({"text": "a"}).stream(hand_back=event)),
    ]
    for limit, call in calls:
        with pytest.raises(InvalidCallError) as refused:
            call()
        assert [
            (p.type, p.loc, p.ctx["limit"], p.ctx["expected"]) for p in refused.value.problems
        ] == [("invalid_limit", (limit,), limit, "asyncio.Event | threading.Event")]
        assert "value" not in refused.value.problems[0].ctx


def test_every_limit_refused_at_one_call_is_an_invalid_limit_of_its_own_in_the_order_of_the_limits():
    graph = Graph.compile(make_graph(split), registry_of(split))
    with pytest.raises(InvalidCallError) as refused:
        graph.with_inputs({"text": "a"}).stream(checkpoint_every=True, timeout=0)
    assert [(p.type, p.ctx) for p in refused.value.problems] == [
        (
            "invalid_limit",
            {
                "limit": "timeout",
                "expected": "0 < float < inf",
                "errors": [
                    {
                        "type": "greater_than",
                        "loc": [],
                        "msg": "Input should be greater than 0",
                        "ctx": {"gt": 0.0},
                    }
                ],
            },
        ),
        (
            "invalid_limit",
            {
                "limit": "checkpoint_every",
                "expected": "0 <= float < inf",
                "errors": [
                    {
                        "type": "bool_is_not_a_number",
                        "loc": [],
                        "msg": "a yes or no is not a number",
                    }
                ],
            },
        ),
    ]


def test_seconds_given_as_a_decimal_are_read_as_a_float_and_the_run_keeps_that_float():
    graph = Graph.compile(make_graph(split), registry_of(split))
    assert graph.with_inputs({"text": "a"}).resume_sync(timeout=Decimal("1.5")).status == "complete"

    async def streamed() -> list[Any]:
        async with contextlib.aclosing(
            graph.with_inputs({"text": "a"}).stream(
                timeout=Decimal("2"), checkpoint_every=Decimal("0.01")
            )
        ) as events:
            return [event async for event in events]

    assert asyncio.run(streamed())[-1].run.status == "complete"


def test_each_checkpoint_of_a_run_reusing_the_previous_runs_outcomes_resumes_without_a_call():
    """A checkpoint keeps the reusable outcomes that aren't reused yet.

    That holds whether the checkpoint is saved after the stream ended or straight away.
    """
    calls: list[int] = []
    llm = _counting_llm(calls, 0.0005)
    graph = Graph.compile(make_graph(numbers, llm), registry_of(numbers, llm))
    first = graph.run_sync({"n": list(range(300))})
    calls.clear()

    async def checkpoints() -> list[tuple[Any, str]]:
        return [
            (e.run, e.run.to_json())
            async for e in first.with_inputs().stream(checkpoint_every=0)
            if e.type == "run_checkpoint"
        ]

    taken = _bounded(checkpoints())
    kept = [sum(r is not None for r in run.results["llm"]["result"] or []) for run, _ in taken]
    # the first outcome recorded is numbers', so the first checkpoint has none of llm's reused yet; the outcomes are
    # reused faster than the host takes each checkpoint, so how many more are made depends on the machine
    assert kept[0] == 0 and calls == []
    for snapshot, saved_straight_away in taken:
        for saved in (snapshot.to_json(), saved_straight_away):
            assert Run.from_json(saved, graph).resume_sync().results == first.results
    assert calls == []


def test_a_failed_stream_with_calls_on_threads_yields_a_checkpoint_saying_it_failed():
    @node("flaky", title="Flaky", description="For a test.", policy=Policy(concurrency=4))
    def flaky(n: int) -> int:
        if n == 0:
            raise RuntimeError("boom")
        time.sleep(0.3)
        return n

    graph = Graph.compile(make_graph(numbers, flaky), registry_of(numbers, flaky))

    async def streamed() -> list[Any]:
        return [
            e
            async for e in graph.with_inputs({"n": [1, 2, 0, 3, 4, 5]}).stream(checkpoint_every=60)
        ]

    seen = _bounded(streamed())
    (checkpoint,) = [e for e in seen if e.type == "run_checkpoint"]
    assert (checkpoint.run.status, checkpoint.run.cause.type) == ("failed", "execution_failed")
    assert seen[-1].type == "run_end" and seen[-1].status == "failed"


def test_a_none_into_a_subgraph_node_makes_its_inner_nodes_none_input_calls_as_in_one_graph():
    @node("words", title="Words", description="For a test.")
    def words(text: str) -> Series[str | None]:
        return [None if w == "_" else w for w in text.split()]

    @node("upper", title="Upper", description="For a test.")
    def upper(text: str) -> str:
        return text.upper()

    inner = subgraph(
        "twice",
        GraphRecord.model_validate(
            {
                "inputs": {"text": {}},
                "nodes": {
                    "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                    "v": {
                        "node": "upper",
                        "inputs": {"text": {"sources": [{"node": "u", "output": "result"}]}},
                    },
                },
                "outputs": {"result": {"node": "v", "output": "result"}},
            }
        ),
        title="Twice",
        description="For a test.",
    )
    graph = Graph.compile(
        make_graph(("w", words), ("sub", inner)),
        registry_of(words, upper, inner),
    )
    events = _events(graph.with_inputs({"text": "a _ b _"}))

    complete = {
        e.loc: (e.count.finished, e.count.none_input) for e in events if e.type == "node_complete"
    }
    assert complete == {
        ("w",): (1, 0),
        ("sub", "u"): (4, 2),
        ("sub", "v"): (4, 2),
        ("sub",): (8, 4),
    }  # the subgraph node is never called: its count is its inner nodes' added up
    assert events[-1].run.none_input_calls == [
        NoneInputCall(loc=("sub", 1, "u"), input="text"),
        NoneInputCall(loc=("sub", 3, "u"), input="text"),
        NoneInputCall(loc=("sub", 1, "v"), input="text"),
        NoneInputCall(loc=("sub", 3, "v"), input="text"),
    ]
    assert events[-1].run.results["sub"] == {"result": ["A", None, "B", None]}


def test_each_status_is_in_one_of_three_groups_going_on_ended_early_and_ended_for_good():
    """A host groups runs by status, such as in SQL, by the three groups, so none restates which status is which. A
    run that isn't started is going on, one whose call failed ended early, and one that completed ended for good."""
    groups = (RUN_GOING_ON, RUN_ENDED_EARLY, RUN_ENDED_FOR_GOOD)
    assert sorted(status for group in groups for status in group) == sorted(get_args(RunStatus))

    @node("fails", title="Fails", description="For a test.")
    def fails(text: str) -> str:
        raise NodeError("The service is down.", type="service_down")

    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        return text

    echoes = Graph.compile(make_graph(echo), registry_of(echo))
    failing = Graph.compile(make_graph(fails), registry_of(fails))
    assert echoes.with_inputs({"text": "a"}).status in RUN_GOING_ON
    assert failing.run_sync({"text": "a"}).status in RUN_ENDED_EARLY
    assert echoes.run_sync({"text": "a"}).status in RUN_ENDED_FOR_GOOD


# --- graph.stream -----------------------------------------------------------


async def test_a_graph_streams_the_run_it_makes_of_its_inputs_with_every_argument_of_both() -> None:
    @node("words", title="Words", description="For a test.")
    def words(text: str) -> Series[str]:
        return text.split()

    @node("loud", title="Loud", description="For a test.")
    def loud(ctx: Context[str], word: str) -> str:
        return word.upper() + ctx

    registry: NodeRegistry[str] = NodeRegistry(context_type=str)
    registry.add(words, loud)
    graph = Graph.compile(make_graph(words, loud), registry)

    short = [e async for e in graph.stream({"text": "a b"}, context="!", checkpoint_every=0)]
    ready = graph.with_inputs({"text": "a b"})
    long = [e async for e in ready.stream(context="!", checkpoint_every=0)]
    # when a checkpoint is made depends on when the last was taken, so only that there is one is compared
    assert {e.type for e in short} == {e.type for e in long} >= {"run_checkpoint", "run_end"}
    assert short[-1].run.outputs == {"result": ["A!", "B!"]}

    first = short[-1].run
    again = [
        e
        async for e in graph.stream({"text": "a b"}, previous=first, forget=["words"], context="!")
    ]
    assert {e.loc for e in again if e.type == "node_start"} == {("words",), ("loud",)}
    only = [e async for e in graph.stream({"text": "a b"}, up_to=iter(["words"]), context="!")]
    assert only[-1].run.status == "ready"
    stopped = [e async for e in graph.stream({"text": "a b"}, max_items=1, context="!")]
    assert stopped[-1].run.status == "stopped"


def test_a_graph_refuses_a_wrong_stream_at_the_call_before_any_event() -> None:
    @node("words", title="Words", description="For a test.")
    def words(text: str) -> str:
        return text

    graph = Graph.compile(make_graph(words), registry_of(words))
    for wrong, kind in (
        (lambda: graph.stream(), "missing_input"),
        (lambda: graph.stream({"text": "a"}, timeout=0), "invalid_limit"),
        (lambda: graph.stream({"text": "a"}, up_to=["b"]), "node_not_in_graph"),
    ):
        with pytest.raises(InvalidCallError) as refused:
            wrong()
        assert refused.value.problems[0].type == kind
