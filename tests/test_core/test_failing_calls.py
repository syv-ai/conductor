"""Tests for a call that fails: when it is tried again, and how long that takes.

A call past its ``attempt_timeout`` is given up, but Python can't stop its thread. So most tests here have a function
that goes on after the run gave up on it, until the test lets it return.
"""

import asyncio
import time
from asyncio import Event as AsyncioEvent
from collections.abc import Callable
from threading import Event as ThreadEvent
from threading import Lock, Thread, Timer
from typing import Any

import pytest
from conductor import (
    Graph,
    NodeRegistry,
    Policy,
    Run,
    Series,
    emit,
    make_graph,
)
from conductor.events import NodeEmitted, NodeRetry
from pydantic import BaseModel

#: The longest any test here waits for a run, a thread or an event.
BOUND = 10.0


@pytest.fixture
def release() -> Any:
    """An event a hanging call waits for. It is set when the test ends, so no thread is left behind."""
    event = ThreadEvent()
    yield event
    event.set()


def _registry(**settings: Any) -> NodeRegistry:
    """Returns a registry with ``split``, which makes one item per letter."""
    registry = NodeRegistry(**settings)

    @registry.node("split", title="Split", description="For a test.")
    def split(letters: str) -> Series[str]:
        return list(letters)

    return registry


def _graph(call: Callable[[str], str], policy: Policy, *, per_item: bool = False) -> Graph[Any]:
    """Returns a graph of one node, ``slow``, that calls ``call``: once, or once per letter of ``letters``."""
    registry = _registry()

    @registry.node("slow", title="Slow", description="For a test.", policy=policy)
    def slow(text: str) -> str:
        return call(text)

    if per_item:
        return Graph.compile(make_graph(registry["split"], slow), registry)
    return Graph.compile(make_graph(slow), registry)


def _stream(run: Run[Any], **settings: Any) -> list[Any]:
    async def collect() -> list[Any]:
        return [event async for event in run.stream(**settings)]

    return asyncio.run(asyncio.wait_for(collect(), BOUND))


# -- a retry after an attempt_timeout ----------------------------------------------------------------


@pytest.mark.parametrize("policy", [{}, {"concurrency": 2}])
def test_a_call_past_its_attempt_timeout_is_made_again_beside_the_attempt_given_up(
    release: ThreadEvent, policy: dict[str, Any]
):
    """The first attempt hangs until the test ends, so the second can only run beside it."""
    attempts: list[str] = []

    def hangs_once(text: str) -> str:
        attempts.append(text)
        if len(attempts) == 1:
            release.wait(BOUND)
            return "late"
        return "in time"

    graph = _graph(hangs_once, Policy(attempt_timeout=0.1, retries=1, retry_delay=0.0, **policy))
    events = _stream(graph.with_inputs({"text": "a"}))

    run = events[-1].run
    assert (run.status, run.outputs, len(attempts)) == ("complete", {"result": "in time"}, 2)
    (retry,) = [event for event in events if isinstance(event, NodeRetry)]
    assert (retry.attempt, retry.retries, retry.cause.type) == (1, 1, "timeout")
    assert retry.cause.loc == ("slow",)


def test_a_call_that_times_out_on_every_attempt_fails_without_waiting_for_any(release: ThreadEvent):
    attempts: list[str] = []

    def hangs(text: str) -> str:
        attempts.append(text)
        release.wait(BOUND)
        return text

    policy = Policy(attempt_timeout=0.05, retries=2, retry_delay=0.01)
    run = _graph(hangs, policy).run({"text": "a"})

    assert (run.status, run.cause and run.cause.type, len(attempts)) == ("failed", "timeout", 3)
    assert not release.is_set()


def test_what_a_given_up_attempt_returns_is_used_if_its_retry_has_not_begun():
    """The retry isn't due for a minute, and the function returns long before that. It is called once."""
    attempts: list[str] = []

    def a_little_late(text: str) -> str:
        attempts.append(text)
        time.sleep(0.2)
        return "late"

    policy = Policy(attempt_timeout=0.05, retries=1, retry_delay=60.0)
    run = _graph(a_little_late, policy).run({"text": "a"}, timeout=BOUND)

    assert (run.status, run.outputs, len(attempts)) == ("complete", {"result": "late"}, 1)


def test_a_given_up_attempt_that_raises_changes_nothing_and_its_retry_is_made():
    attempts: list[str] = []

    def raises_late(text: str) -> str:
        attempts.append(text)
        if len(attempts) == 1:
            time.sleep(0.15)
            raise KeyError(text)
        return "in time"

    policy = Policy(attempt_timeout=0.05, retries=1, retry_delay=0.4)
    run = _graph(raises_late, policy).run({"text": "a"})

    assert (run.status, run.outputs, len(attempts)) == ("complete", {"result": "in time"}, 2)


def test_what_a_given_up_attempt_returns_and_emits_is_dropped_once_the_next_has_begun():
    class Note(BaseModel):
        text: str

    registry, second_began, first_returned = (
        _registry(event_type=Note),
        ThreadEvent(),
        ThreadEvent(),
    )
    attempts: list[str] = []

    @registry.node(
        "slow",
        title="Slow",
        description="For a test.",
        policy=Policy(attempt_timeout=0.3, retries=1, retry_delay=0.0),
    )
    def slow(text: str) -> str:
        attempts.append(text)
        if len(attempts) == 1:
            emit(Note(text="first, before"))
            assert second_began.wait(BOUND)
            emit(Note(text="first, after"))
            first_returned.set()
            return "first"
        second_began.set()
        assert first_returned.wait(BOUND)
        time.sleep(0.05)  # the first attempt is back by now
        emit(Note(text="second"))
        return "second"

    events = _stream(Graph.compile(make_graph(slow), registry).with_inputs({"text": "a"}))

    assert events[-1].run.outputs == {"result": "second"}
    emitted = [event.event.text for event in events if isinstance(event, NodeEmitted)]
    assert emitted == ["first, before", "second"]


def test_with_concurrency_one_no_two_attempts_run_at_once_and_a_late_return_is_used():
    running, most, lock = 0, 0, Lock()

    def a_little_late(text: str) -> str:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.3)
        with lock:
            running -= 1
        return text.upper()

    policy = Policy(concurrency=1, attempt_timeout=0.2, retries=2, retry_delay=0.0)
    run = _graph(a_little_late, policy, per_item=True).run({"letters": "abc"})

    assert (run.status, run.outputs, most) == ("complete", {"result": ["A", "B", "C"]}, 1)


@pytest.mark.parametrize("retries", [0, 3])
def test_a_run_ends_though_given_up_attempts_hold_every_place_for_ever(
    release: ThreadEvent, retries: int
):
    """No attempt can start any more, whichever item it is for, and none is retried further."""

    def hangs(text: str) -> str:
        release.wait(BOUND)
        return text

    policy = Policy(concurrency=2, attempt_timeout=0.1, retries=retries, retry_delay=0.0)
    began = time.monotonic()
    run = _graph(hangs, policy, per_item=True).run({"letters": "abcd"})

    assert (run.status, run.cause and run.cause.type) == ("failed", "timeout")
    assert time.monotonic() - began < BOUND / 2


def test_a_run_ends_though_attempts_another_run_gave_up_hold_every_place(release: ThreadEvent):
    """The second run waits for the place while the first still wants its call, then for ``attempt_timeout`` more."""
    calls: list[str] = []
    began = ThreadEvent()

    def hangs(text: str) -> str:
        calls.append(text)
        began.set()
        release.wait(BOUND)
        return text

    graph = _graph(hangs, Policy(concurrency=1, attempt_timeout=0.3))
    runs: dict[str, Run[Any]] = {}
    first = Thread(target=lambda: runs.update(a=graph.run({"text": "a"})))
    first.start()
    assert began.wait(BOUND)
    asked = time.monotonic()
    runs["b"] = graph.run({"text": "b"})
    waited = time.monotonic() - asked
    first.join(BOUND)

    assert [runs[name].cause and runs[name].cause.type for name in "ab"] == ["timeout", "timeout"]
    assert calls == ["a"]
    assert 0.3 <= waited < BOUND / 2


def test_a_wait_goes_on_once_a_given_up_attempt_returns(release: ThreadEvent):
    calls: list[str] = []
    began = ThreadEvent()

    def hangs_for_a(text: str) -> str:
        calls.append(text)
        began.set()
        if text == "a":
            release.wait(BOUND)
        return text

    graph = _graph(hangs_for_a, Policy(concurrency=1, attempt_timeout=0.5))
    first = Thread(target=lambda: graph.run({"text": "a"}))
    first.start()
    assert began.wait(BOUND)
    Timer(0.7, release.set).start()  # given up at 0.5, so the second run waits until 1.0

    assert graph.run({"text": "b"}).outputs == {"result": "b"}
    assert calls == ["a", "b"]
    first.join(BOUND)


def test_a_wait_behind_calls_still_wanted_never_times_out():
    """Eight calls, one at a time, take 0.1 seconds each. The last waits 0.7 seconds, and its timeout is 0.3."""

    def quick(text: str) -> str:
        time.sleep(0.1)
        return text

    policy = Policy(concurrency=1, attempt_timeout=0.3)
    run = _graph(quick, policy, per_item=True).run({"letters": "abcdefgh"})

    assert (run.status, run.outputs) == ("complete", {"result": list("abcdefgh")})


@pytest.mark.parametrize("stop", ["cancel", "hand_back", "timeout"])
def test_a_stop_ends_the_wait_for_a_retry(release: ThreadEvent, stop: str):
    def hangs(text: str) -> str:
        release.wait(BOUND)
        return text

    policy = Policy(attempt_timeout=0.05, retries=1, retry_delay=60.0)
    prepared = _graph(hangs, policy).with_inputs({"text": "a"})

    async def stopped() -> Any:
        event = AsyncioEvent()
        settings: dict[str, Any] = {"timeout": 0.3} if stop == "timeout" else {stop: event}
        last: Any = None
        async for last in prepared.stream(**settings):
            if last.type == "node_retry":
                event.set()
        return last

    last = asyncio.run(asyncio.wait_for(stopped(), BOUND))
    ended = {"cancel": "cancelled", "hand_back": "running", "timeout": "timed_out"}[stop]
    assert last.run.status == ended
