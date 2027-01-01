"""When each event says it happened (``at``), and how long a node's calls took (``node_complete.seconds``).

The tests of ``seconds`` compare it with the shortest time the calls can have taken, and with the time the whole stream
took. So a slow machine doesn't fail them.
"""

import asyncio
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from threading import Barrier
from threading import Event as ThreadEvent
from typing import Any

import pytest
from conductor import (
    Ask,
    ExternalError,
    Graph,
    NodeRegistry,
    Policy,
    Run,
    Series,
    emit,
    make_graph,
    node,
    subgraph,
)
from conductor.events import Event, NodeComplete, NodeEmitted, NodeStart, RunCheckpoint
from pydantic import BaseModel, TypeAdapter

from tests.test_core.nodes import registry_of


@node("lines", title="Lines", description="For a test.")
def lines(text: str) -> Series[str]:
    return text.splitlines()


def _calling(call: Callable[[str], str], policy: Policy, *, items: int = 1) -> Run[Any]:
    """Returns a run that calls ``call`` once per item, as the node ``slow``."""

    @node("slow", title="Slow", description="For a test.", policy=policy)
    def slow(line: str) -> str:
        return call(line)

    graph = Graph.compile(make_graph(lines, slow), registry_of(lines, slow))
    return graph.with_inputs({"text": "\n".join(str(item) for item in range(items))})


def _streamed(run: Run[Any], **settings: Any) -> list[Any]:
    async def collect() -> list[Any]:
        return [event async for event in run.stream(**settings)]

    return asyncio.run(collect())


def _timed(run: Run[Any]) -> tuple[list[Any], float]:
    """Streams ``run``, and returns its events and how many seconds the stream took."""
    start = time.monotonic()
    return _streamed(run), time.monotonic() - start


def _seconds(events: list[Any]) -> dict[str, float]:
    """Returns the ``seconds`` of each node that completed, by its path."""
    return {"/".join(event.loc): event.seconds for event in events if event.type == "node_complete"}


# -- at -----------------------------------------------------------------------------------------------


def test_every_event_says_when_it_happened_in_utc():
    class PageRead(BaseModel):
        page: int

    registry = NodeRegistry(event_type=PageRead)
    failed = ThreadEvent()

    @registry.node(
        "read", title="Read", description="For a test.", policy=Policy(retries=1, retry_delay=0.0)
    )
    def read(text: str) -> Series[str]:
        emit(PageRead(page=1))
        if not failed.is_set():
            failed.set()
            raise ExternalError("busy")
        return [text, text]

    @registry.node(
        "check", title="Check", description="For a test.", policy=Policy(on_failure="skip")
    )
    def check(line: str) -> str:
        raise ExternalError("gone")

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(line: str) -> bool:
        raise Ask("Approve?")

    record = make_graph(
        read,
        check,
        approve,
        edges=[("read.result", "check.line"), ("read.result", "approve.line")],
        outputs={"checked": "check.result", "approved": "approve.result"},
    )
    run = Graph.compile(record, registry).with_inputs({"text": "a"})

    before = datetime.now(UTC)
    events = _streamed(run, checkpoint_every=0)
    after = datetime.now(UTC)

    assert {event.type for event in events} == {
        "run_start",
        "node_start",
        "node_emitted",
        "node_progress",
        "node_complete",
        "node_failed",
        "node_retry",
        "node_waiting",
        "run_checkpoint",
        "run_end",
    }
    assert {event.at.utcoffset() for event in events} == {timedelta(0)}
    assert all(before <= event.at <= after for event in events)


def test_an_event_read_late_says_when_it_happened():
    """The host leaves every event but the first unread until the last call is over, and then notes the time."""
    called = ThreadEvent()

    def call(line: str) -> str:
        called.set()
        return line

    async def read_late() -> tuple[datetime, list[Event]]:
        late, read_at = [], None
        async for event in _calling(call, Policy()).stream():
            if read_at is None:
                await asyncio.to_thread(called.wait, 5)
                read_at = datetime.now(UTC)
            late.append(event)
        assert read_at is not None
        return read_at, late

    read_at, events = asyncio.run(read_late())
    starts = [event for event in events if event.type == "node_start"]

    assert len(starts) == 2
    assert all(start.at is not None and start.at <= read_at for start in starts)


def test_a_handed_back_runs_last_checkpoint_says_when_it_was_made():
    hand_back = ThreadEvent()
    hand_back.set()

    last = _streamed(_calling(str, Policy()), hand_back=hand_back)[-1]

    assert isinstance(last, RunCheckpoint) and last.at is not None


# -- seconds ------------------------------------------------------------------------------------------


def test_seconds_counts_every_attempt_and_not_the_delay_before_a_retry():
    attempts: list[str] = []

    def fails_once(line: str) -> str:
        attempts.append(line)
        time.sleep(0.05)
        if len(attempts) == 1:
            raise ExternalError("busy")
        return line

    events, elapsed = _timed(_calling(fails_once, Policy(retries=1, retry_delay=0.2)))

    assert 0.1 <= _seconds(events)["slow"] <= elapsed - 0.2


def test_seconds_leaves_out_the_wait_for_a_place():
    """Four calls are made one at a time, on pool threads. With its wait for a place, each would count from the start
    of the first, and the sum would be more than the whole stream took."""

    def call(line: str) -> str:
        time.sleep(0.05)
        return line

    policy = Policy(concurrency=1, attempt_timeout=30)
    events, elapsed = _timed(_calling(call, policy, items=4))

    assert 0.2 <= _seconds(events)["slow"] <= elapsed


def test_calls_that_run_at_once_each_count_in_full():
    together = Barrier(3)

    def call(line: str) -> str:
        together.wait(5)
        time.sleep(0.1)
        return line

    events = _streamed(_calling(call, Policy(concurrency=3), items=3))

    assert _seconds(events)["slow"] >= 0.3


def test_a_subgraph_node_has_the_seconds_of_the_nodes_inside_it():
    @node("nap", title="Nap", description="For a test.")
    def nap(line: str) -> str:
        time.sleep(0.02)
        return line

    @node("again", title="Again", description="For a test.")
    def again(line: str) -> str:
        time.sleep(0.01)
        return line

    inner = subgraph("inner", make_graph(nap, again), title="Inner", description="For a test.")
    graph = Graph.compile(make_graph(lines, inner), registry_of(lines, nap, again, inner))

    seconds = _seconds(_streamed(graph.with_inputs({"text": "a\nb"})))

    assert seconds["inner/nap"] >= 0.04 and seconds["inner/again"] >= 0.02
    assert seconds["inner"] == pytest.approx(seconds["inner/nap"] + seconds["inner/again"])


def test_a_reused_call_counts_nothing():
    first = _calling(lambda line: time.sleep(0.01) or line, Policy()).resume_sync()

    events = _streamed(first.graph.with_inputs({"text": "0"}, previous=first))

    assert _seconds(events) == {"lines": 0.0, "slow": 0.0}


def test_a_call_an_earlier_stream_made_counts_nothing_in_the_stream_that_completes_its_node():
    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(line: str) -> bool:
        time.sleep(0.01)
        raise Ask("Approve?")

    graph = Graph.compile(make_graph(approve), registry_of(approve))
    waiting = _streamed(graph.with_inputs({"line": "a"}))[-1].run

    events = _streamed(waiting.with_answers("approve", True))

    assert _seconds(events) == {"approve": 0.0}


def test_an_attempt_given_up_counts_until_then_though_its_function_goes_on():
    release = ThreadEvent()

    def hangs(line: str) -> str:
        release.wait(30)
        return line

    try:
        events = _streamed(_calling(hangs, Policy(attempt_timeout=0.1, on_failure="skip")))
        assert 0.1 <= _seconds(events)["slow"] < 10
    finally:
        release.set()


def test_an_attempt_given_up_whose_return_is_used_counts_once_until_it_returned():
    """The call returns once the host has heard that it was given up. If the time before that were counted twice, the
    sum would be more than the whole stream took."""
    given_up, took = ThreadEvent(), list[float]()

    def late(line: str) -> str:
        start = time.monotonic()
        assert given_up.wait(30)
        took.append(time.monotonic() - start)
        return line

    run = _calling(late, Policy(attempt_timeout=0.5, retries=1, retry_delay=30))

    async def release_once_given_up() -> list[Any]:
        events = []
        async for event in run.stream():
            events.append(event)
            if event.type == "node_retry":
                given_up.set()
        return events

    start = time.monotonic()
    events = asyncio.run(release_once_given_up())
    elapsed = time.monotonic() - start

    assert events[-1].status == "complete" and len(took) == 1
    assert took[0] <= _seconds(events)["slow"] <= elapsed


def test_an_attempt_given_up_that_returns_while_the_run_is_ending_counts_until_it_returned():
    """The run is handed back once ``late`` is given up, while ``other`` runs. The first checkpoint says that the run
    has stopped, and lets ``late`` return. The second has its outcome, and lets ``other`` return."""
    hand_back, stopped, late_is_back = ThreadEvent(), ThreadEvent(), ThreadEvent()
    took: list[float] = []

    @node(
        "late",
        title="Late",
        description="For a test.",
        policy=Policy(attempt_timeout=0.1, retries=1, retry_delay=30),
    )
    def late(a: str) -> str:
        start = time.monotonic()
        assert stopped.wait(30)
        time.sleep(0.1)
        took.append(time.monotonic() - start)
        return a

    @node("other", title="Other", description="For a test.", policy=Policy(concurrency=2))
    def other(b: str) -> str:
        assert late_is_back.wait(30)
        return b

    record = make_graph(
        late, other, edges=[], outputs={"late": "late.result", "other": "other.result"}
    )
    run = Graph.compile(record, registry_of(late, other)).with_inputs({"a": "x", "b": "y"})

    async def hand_it_back() -> list[Any]:
        events, checkpoints = [], 0
        async for event in run.stream(hand_back=hand_back, checkpoint_every=0):
            events.append(event)
            if event.type == "node_retry":
                hand_back.set()
            elif event.type == "run_checkpoint":
                checkpoints += 1
                (stopped if checkpoints == 1 else late_is_back).set()
        return events

    start = time.monotonic()
    events = asyncio.run(hand_it_back())
    elapsed = time.monotonic() - start

    assert events[-1].type == "run_checkpoint" and len(took) == 1
    assert took[0] <= _seconds(events)["late"] <= elapsed


# -- as JSON ------------------------------------------------------------------------------------------


def test_the_times_are_written_as_json_and_read_back():
    at = datetime(2026, 12, 26, 9, 30, 0, 250000, tzinfo=UTC)
    (complete,) = [
        event.model_copy(update={"at": at, "seconds": 1.25})
        for event in _streamed(_calling(str, Policy()))
        if isinstance(event, NodeComplete) and event.loc == ("slow",)
    ]

    written = complete.model_dump(mode="json")

    assert (written["at"], written["seconds"]) == ("2026-12-26T09:30:00.250000Z", 1.25)
    assert TypeAdapter(Event).validate_json(complete.model_dump_json()) == complete


@pytest.mark.parametrize(
    "stored",
    [
        '{"type":"run_start","waiting":[]}',
        '{"loc":["a"],"type":"node_start"}',
        '{"loc":["a"],"type":"node_emitted","call":["a",0],"event":{"page":1}}',
        '{"loc":["a"],"type":"node_complete","count":{"finished":1,"waiting":0,"skipped":0,"none_input":0,'
        '"known":1,"total":1},"reused":0}',
        '{"type":"run_checkpoint"}',
        '{"type":"run_end","status":"complete","cause":null}',
    ],
)
def test_an_event_that_3_0_stored_is_read_and_says_no_time(stored: str):
    """The texts are as conductor 3.0.1 wrote them. A made-up time would be worse than none."""
    event: Any = TypeAdapter(Event).validate_json(stored)

    assert event.at is None
    assert not isinstance(event, NodeComplete) or event.seconds is None


def test_a_streamed_event_without_its_times_equals_one_made_by_hand():
    """How a host's test compares a whole event, as the upgrade guide says."""
    events = _streamed(_calling(str, Policy()))
    start, complete = (
        next(event for event in events if event.type == kind and event.loc == ("slow",))
        for kind in ("node_start", "node_complete")
    )

    assert start.model_copy(update={"at": None}) == NodeStart(loc=("slow",))
    assert complete.model_copy(update={"at": None, "seconds": None}) == NodeComplete(
        loc=("slow",), count=complete.count
    )


def test_a_time_with_no_time_zone_is_refused():
    with pytest.raises(ValueError, match="timezone"):
        NodeEmitted(at=datetime(2026, 12, 26), loc=("a",), call=("a",), event=1)
