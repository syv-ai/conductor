"""Tests for a call that fails: when it is tried again, and how long that takes.

A call past its ``attempt_timeout`` is given up, but Python can't stop its thread. So most tests here have a function
that goes on after the run gave up on it, until the test lets it return.
"""

import asyncio
import time
from asyncio import Event as AsyncioEvent
from collections.abc import Callable
from contextlib import suppress
from datetime import timedelta
from threading import TIMEOUT_MAX, Lock, Thread, Timer, current_thread
from threading import Event as ThreadEvent
from typing import Any

import pytest
from conductor import (
    ExternalError,
    Graph,
    NodeError,
    NodeRegistry,
    Policy,
    ProblemCatalogue,
    Run,
    Series,
    emit,
    make_graph,
)
from conductor.events import NodeEmitted, NodeRetry
from pydantic import BaseModel, ValidationError
from pytest import LogCaptureFixture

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


def _stream(
    run: Run[Any], on: Callable[[Any], object] = lambda event: None, **settings: Any
) -> list[Any]:
    """Returns the events of ``run.stream(**settings)``, after calling ``on`` with each as it came."""

    async def collect() -> list[Any]:
        events = []
        async for event in run.stream(**settings):
            events.append(event)
            on(event)
        return events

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
    events = _stream(Run(graph, {"text": "a"}))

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
    run = _graph(hangs, policy).run_sync({"text": "a"})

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
    run = _graph(a_little_late, policy).run_sync({"text": "a"}, timeout=BOUND)

    assert (run.status, run.outputs, len(attempts)) == ("complete", {"result": "late"}, 1)


def test_a_retry_that_a_late_return_made_needless_is_never_made():
    """The retry would fall due while another node still runs, so it would be made if it were only forgotten."""
    attempts: list[str] = []
    registry = _registry()

    @registry.node(
        "slow",
        title="Slow",
        description="For a test.",
        policy=Policy(attempt_timeout=0.1, retries=1, retry_delay=0.3),
    )
    def slow(text: str) -> str:
        attempts.append(text)
        time.sleep(0.2)
        return "late"

    @registry.node("other", title="Other", description="For a test.", policy=Policy(concurrency=2))
    def other(word: str) -> str:
        time.sleep(0.8)
        return word

    outputs = {"text": "slow.result", "word": "other.result"}
    graph = Graph.compile(make_graph(slow, other, edges=[], outputs=outputs), registry)
    run = graph.run_sync({"text": "a", "word": "b"})

    assert (run.outputs, attempts) == ({"text": "late", "word": "b"}, ["a"])


def test_a_given_up_attempt_that_raises_changes_nothing_and_its_retry_is_made():
    attempts: list[str] = []

    def raises_late(text: str) -> str:
        attempts.append(text)
        if len(attempts) == 1:
            time.sleep(0.15)
            raise KeyError(text)
        return "in time"

    policy = Policy(attempt_timeout=0.05, retries=1, retry_delay=0.4)
    run = _graph(raises_late, policy).run_sync({"text": "a"})

    assert (run.status, run.outputs, len(attempts)) == ("complete", {"result": "in time"}, 2)


@pytest.mark.parametrize("second_fails", [False, True], ids=["second-returns", "second-raises"])
def test_what_a_given_up_attempt_returns_and_emits_is_dropped_once_the_next_has_begun(
    second_fails: bool,
):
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
        if second_fails:
            raise KeyError(text)
        return "second"

    events = _stream(Run(Graph.compile(make_graph(slow), registry), {"text": "a"}))

    run = events[-1].run
    assert (run.status, run.results["slow"]) == (
        ("failed", {"result": None}) if second_fails else ("complete", {"result": "second"})
    )
    emitted = [event.event.text for event in events if isinstance(event, NodeEmitted)]
    assert emitted == ["first, before", "second"]


@pytest.mark.parametrize(
    ("policy", "handed_back", "status"),
    [
        ({}, False, "failed"),
        ({}, True, "running"),
        ({"retries": 1}, True, "running"),
        ({"on_failure": "skip"}, True, "running"),
        ({"retries": 1, "retry_delay": 0.0, "concurrency": 1}, False, "failed"),
    ],
    ids=["failed", "handed-back", "retries-left", "skip", "retry-without-a-place"],
)
def test_what_a_call_returns_after_it_failed_is_dropped_while_the_run_is_ending(
    release: ThreadEvent, policy: dict[str, Any], handed_back: bool, status: str
):
    """A ``node_failed`` stands, and the next ``resume()`` makes the call again. In the last case
    the call fails because its retry never got the place that the first attempt holds."""
    graph, calls = _late_beside_another(release, Policy(attempt_timeout=0.4, **policy))
    started, asked = set(), ThreadEvent()

    def on(event: Any) -> None:
        if event.type == "node_start":
            started.add(event.loc)
            if len(started) == 2:
                asked.set()
        elif event.type == "node_failed":
            release.set()

    settings = {"hand_back": asked} if handed_back else {}
    events = _stream(Run(graph, {"text": "a", "word": "b"}), on, **settings)

    run = events[-1].run
    (failed,) = [event for event in events if event.type == "node_failed"]
    assert (failed.loc, failed.cause.type) == (("late",), "timeout")
    assert (run.status, run.results["late"], run.results["other"]) == (
        status,
        {"result": None},
        {"result": "b"},
    )
    assert run.resume_sync().outputs == {"text": "a", "word": "b"}
    assert calls == ["a", "a"]


@pytest.mark.parametrize(("stop", "status"), [("cancel", "cancelled"), ("timeout", "timed_out")])
def test_what_a_call_returns_after_it_failed_in_a_run_that_had_stopped_is_dropped(
    release: ThreadEvent, stop: str, status: str
):
    """No event tells of the failure, so the call is let go a while after its ``attempt_timeout``. It had a retry left,
    which a run that has stopped doesn't make."""
    graph, calls = _late_beside_another(release, Policy(attempt_timeout=0.6, retries=1))
    started, cancel = set(), ThreadEvent()

    def on(event: Any) -> None:
        if event.type == "node_start":
            started.add(event.loc)
            if len(started) == 2:
                cancel.set()
                Timer(1.0, release.set).start()

    settings: dict[str, Any] = {"cancel": cancel} if stop == "cancel" else {"timeout": 0.3}
    run = _stream(Run(graph, {"text": "a", "word": "b"}), on, **settings)[-1].run

    assert (run.status, run.results["late"], run.results["other"]) == (
        status,
        {"result": None},
        {"result": "b"},
    )
    again = run.again_sync() if stop == "cancel" else run.resume_sync()
    assert (again.outputs, calls) == ({"text": "a", "word": "b"}, ["a", "a"])


def test_what_a_skipped_call_returns_after_it_failed_is_dropped_while_the_run_is_ending(
    release: ThreadEvent,
):
    policy = Policy(attempt_timeout=0.1, on_failure="skip")
    graph, _ = _late_beside_another(release, policy)
    hand_back = ThreadEvent()

    def on(event: Any) -> None:
        if event.type == "node_failed":
            hand_back.set()
            release.set()

    run = _stream(Run(graph, {"text": "a", "word": "b"}), on, hand_back=hand_back)[-1].run

    assert (run.status, run.outputs) == ("complete", {"text": None, "word": "b"})
    assert [problem.type for problem in run.failed_calls] == ["timeout"]


def _late_beside_another(release: ThreadEvent, policy: Policy) -> tuple[Graph[Any], list[str]]:
    """Returns a graph of ``late``, which returns once ``release`` is set, beside ``other``, and the calls of ``late``.

    ``other`` returns after the thread of the first call of ``late`` has ended. So that call is back while the run still
    waits for ``other``. The thread does end: it is let go when the call is given up.
    """
    calls: list[str] = []
    threads: list[Thread] = []
    began, registry = ThreadEvent(), _registry()

    @registry.node("late", title="Late", description="For a test.", policy=policy)
    def late(text: str) -> str:
        calls.append(text)
        threads.append(current_thread())
        began.set()
        assert release.wait(BOUND)
        return text

    @registry.node("other", title="Other", description="For a test.", policy=Policy(concurrency=2))
    def other(word: str) -> str:
        assert began.wait(BOUND)
        threads[0].join(BOUND)
        return word

    outputs = {"text": "late.result", "word": "other.result"}
    return Graph.compile(make_graph(late, other, edges=[], outputs=outputs), registry), calls


def test_with_concurrency_one_no_two_attempts_run_at_once_and_a_late_return_is_used():
    running, most, lock = 0, 0, Lock()
    calls: list[str] = []

    def a_little_late(text: str) -> str:
        nonlocal running, most
        with lock:
            calls.append(text)
            running += 1
            most = max(most, running)
        time.sleep(0.3)
        with lock:
            running -= 1
        return text.upper()

    policy = Policy(concurrency=1, attempt_timeout=0.2, retries=2, retry_delay=0.0)
    run = _graph(a_little_late, policy, per_item=True).run_sync({"letters": "abc"})

    assert (run.status, run.outputs, most) == ("complete", {"result": ["A", "B", "C"]}, 1)
    assert calls == ["a", "b", "c"]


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
    run = _graph(hangs, policy, per_item=True).run_sync({"letters": "abcd"})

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
    first = Thread(target=lambda: runs.update(a=graph.run_sync({"text": "a"})))
    first.start()
    assert began.wait(BOUND)
    asked = time.monotonic()
    runs["b"] = graph.run_sync({"text": "b"})
    waited = time.monotonic() - asked
    first.join(BOUND)

    assert [runs[name].cause and runs[name].cause.type for name in "ab"] == ["timeout", "timeout"]
    assert calls == ["a"]
    assert 0.3 <= waited < BOUND / 2


@pytest.mark.parametrize("raises", [True, False])
def test_a_run_ends_though_the_run_whose_attempt_holds_the_place_died_or_is_busy(
    release: ThreadEvent, raises: bool
):
    """The run that made the hanging call never gives up on it: another node of it ends the run with a ``SystemExit``,
    or keeps its thread. The second run ends all the same."""
    began, over = ThreadEvent(), ThreadEvent()
    registry = _registry()

    @registry.node(
        "hangs",
        title="Hangs",
        description="For a test.",
        policy=Policy(concurrency=1, attempt_timeout=0.3),
    )
    def hangs(text: str) -> str:
        began.set()
        release.wait(BOUND)
        return text

    @registry.node("other", title="Other", description="For a test.")
    def other(word: str) -> str:
        assert began.wait(BOUND)
        if raises:
            raise SystemExit
        over.wait(BOUND)
        return word

    outputs = {"text": "hangs.result", "word": "other.result"}
    both = Graph.compile(make_graph(hangs, other, edges=[], outputs=outputs), registry)

    def first() -> None:
        with suppress(SystemExit):
            both.run_sync({"text": "a", "word": "b"})

    thread = Thread(target=first)
    thread.start()
    assert began.wait(BOUND)
    asked = time.monotonic()
    run = Graph.compile(make_graph(hangs), registry).run_sync({"text": "b"})
    waited = time.monotonic() - asked
    over.set()
    thread.join(BOUND)

    assert (run.status, run.cause and run.cause.type) == ("failed", "timeout")
    assert waited < BOUND / 2


def test_a_call_waits_its_own_attempt_timeout_however_long_the_places_have_been_held(
    release: ThreadEvent,
):
    """The place has been held for four times ``attempt_timeout`` when the second run asks for it."""
    calls: list[str] = []

    def hangs(text: str) -> str:
        calls.append(text)
        release.wait(BOUND)
        return text

    graph = _graph(hangs, Policy(concurrency=1, attempt_timeout=0.3))
    assert graph.run_sync({"text": "a"}).status == "failed"
    time.sleep(0.9)
    asked = time.monotonic()
    run = graph.run_sync({"text": "b"})

    assert (run.status, calls) == ("failed", ["a"])
    assert 0.3 <= time.monotonic() - asked < BOUND / 2


def test_a_wait_behind_the_longest_attempt_timeout_goes_on_until_the_place_is_free(
    release: ThreadEvent,
):
    """Two such timeouts together are more than a thread can wait, and nothing else could end the second run's wait."""
    began = ThreadEvent()

    def holds(text: str) -> str:
        began.set()
        release.wait(BOUND)
        return text

    graph = _graph(holds, Policy(concurrency=1, attempt_timeout=TIMEOUT_MAX))
    first = Thread(target=lambda: graph.run_sync({"text": "a"}))
    first.start()
    assert began.wait(BOUND)
    Timer(0.3, release.set).start()

    assert graph.run_sync({"text": "b"}).outputs == {"result": "b"}
    first.join(BOUND)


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
    first = Thread(target=lambda: graph.run_sync({"text": "a"}))
    first.start()
    assert began.wait(BOUND)
    Timer(0.7, release.set).start()  # given up at 0.5, so the second run waits until 1.0

    assert graph.run_sync({"text": "b"}).outputs == {"result": "b"}
    assert calls == ["a", "b"]
    first.join(BOUND)


def test_a_wait_behind_calls_still_wanted_never_times_out():
    """Eight calls, one at a time, take 0.1 seconds each. The last waits 0.7 seconds, and its timeout is 0.3."""

    def quick(text: str) -> str:
        time.sleep(0.1)
        return text

    policy = Policy(concurrency=1, attempt_timeout=0.3)
    run = _graph(quick, policy, per_item=True).run_sync({"letters": "abcdefgh"})

    assert (run.status, run.outputs) == ("complete", {"result": list("abcdefgh")})


@pytest.mark.parametrize("stop", ["cancel", "hand_back", "timeout"])
def test_a_stop_ends_the_wait_for_a_retry(release: ThreadEvent, stop: str):
    def hangs(text: str) -> str:
        release.wait(BOUND)
        return text

    policy = Policy(attempt_timeout=0.05, retries=1, retry_delay=60.0)
    prepared = Run(_graph(hangs, policy), {"text": "a"})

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


# -- an ExternalError that says how long to wait -----------------------------------------------------


def _asked_to_wait(retry_after: Any, policy: Policy) -> tuple[list[Any], list[float]]:
    """Streams a node whose first attempt raises with ``retry_after``. Returns the events and when each attempt was."""
    attempts: list[float] = []

    def busy_once(text: str) -> str:
        attempts.append(time.monotonic())
        if len(attempts) == 1:
            raise ExternalError("Too many requests.", retry_after=retry_after)
        return text

    return _stream(Run(_graph(busy_once, policy), {"text": "a"})), attempts


@pytest.mark.parametrize(
    ("retry_after", "retry_delay", "waited"), [(0.3, 0.0, 0.3), (0, 60.0, 0.0), (None, 0.2, 0.2)]
)
def test_the_next_attempt_waits_as_long_as_the_service_said(
    retry_after: float | None, retry_delay: float, waited: float
):
    events, attempts = _asked_to_wait(retry_after, Policy(retries=1, retry_delay=retry_delay))

    assert events[-1].run.status == "complete"
    assert [event.delay for event in events if isinstance(event, NodeRetry)] == [waited]
    assert waited <= attempts[1] - attempts[0] < waited + BOUND / 2


def test_a_retry_after_counts_as_one_of_the_policys_retries():
    events, attempts = _asked_to_wait(60.0, Policy(retries=0))

    assert (events[-1].status, events[-1].cause.type, len(attempts)) == (
        "failed",
        "external_failed",
        1,
    )


@pytest.mark.parametrize("retry_after", [-1, float("nan"), float("inf"), "30", True])
def test_a_retry_after_that_is_no_number_of_seconds_is_refused_where_the_error_is_made(
    retry_after: Any,
):
    with pytest.raises(ValidationError):
        ExternalError("Too many requests.", retry_after=retry_after)

    events, attempts = _asked_to_wait(retry_after, Policy(retries=1))
    assert (events[-1].cause.type, len(attempts)) == ("execution_failed", 1)


def test_a_retry_after_too_long_for_a_thread_to_wait_is_cut_to_what_it_can():
    """The run waits for the retry with nothing that could stop it, until another node fails and ends it."""
    registry = _registry()

    @registry.node("busy", title="Busy", description="For a test.", policy=Policy(retries=1))
    def busy(text: str) -> str:
        raise ExternalError("Too many requests.", retry_after=1e300)

    @registry.node("ends", title="Ends", description="For a test.", policy=Policy(concurrency=2))
    def ends(word: str) -> str:
        time.sleep(0.3)
        raise NodeError("Over.", type="over")

    outputs = {"text": "busy.result", "word": "ends.result"}
    graph = Graph.compile(make_graph(busy, ends, edges=[], outputs=outputs), registry)
    inputs = {"text": "a", "word": "b"}

    ended = graph.run_sync(inputs)
    assert (ended.status, ended.cause and ended.cause.type) == ("failed", "over")
    (retry,) = [event for event in _stream(Run(graph, inputs)) if event.type == "node_retry"]
    assert retry.delay == TIMEOUT_MAX


def test_a_problem_a_package_declares_can_say_how_long_to_wait():
    problems = ProblemCatalogue()

    @problems.problem
    def quota_used(*, limit: int) -> str:
        return f"The service takes {limit} calls a minute."

    error = ExternalError.from_problem(quota_used(limit=5), retry_after=12.5)

    assert (error.retry_after, error.problems[0].type) == (12.5, "quota_used")
    assert ExternalError.from_problem(quota_used(limit=5)).retry_after is None


class _SetsItItself(ExternalError):
    """A host's own error, which had a ``retry_after`` before ``ExternalError`` did."""

    def __init__(self, message: str, wait: Any, *, before: bool = False) -> None:
        if before:
            self.retry_after = wait
        super().__init__(message)
        if not before:
            self.retry_after = wait


class _ReadsIt(ExternalError):
    """A host's own error with a ``retry_after`` nothing can set. A negative wait raises."""

    def __init__(self, message: str, wait: Any) -> None:
        super().__init__(message)
        self.wait = wait

    @property
    def retry_after(self) -> Any:  # type: ignore[override]
        if self.wait == -1:
            raise KeyError("no header")
        return self.wait


@pytest.mark.parametrize(
    "error",
    [
        lambda: _SetsItItself("Busy.", 0.2),
        lambda: _SetsItItself("Busy.", 0.2, before=True),
        lambda: _ReadsIt("Busy.", 0.2),
    ],
)
def test_a_retry_after_a_subclass_gives_itself_is_waited_for(error: Callable[[], ExternalError]):
    assert _retry_delay_after(error) == 0.2


@pytest.mark.parametrize(
    "error",
    [
        lambda: _SetsItItself("Busy.", "30"),
        lambda: _SetsItItself("Busy.", timedelta(seconds=30)),
        lambda: _SetsItItself("Busy.", float("nan")),
        lambda: _SetsItItself("Busy.", -5),
        lambda: _ReadsIt("Busy.", "30"),
        lambda: _ReadsIt("Busy.", -1),
    ],
)
def test_a_subclass_whose_retry_after_is_no_number_of_seconds_is_retried_by_the_policy(
    error: Callable[[], ExternalError], caplog: LogCaptureFixture
):
    assert _retry_delay_after(error) == 0.01
    assert "the policy's delay holds" in caplog.text


def test_a_wrong_retry_after_is_logged_once_per_class_and_run_with_a_traceback_only_if_reading_it_raised(
    caplog: LogCaptureFixture,
):
    def busy(letter: str) -> str:
        raise _SetsItItself("Busy.", "30") if letter == "a" else _ReadsIt("Busy.", -1)

    policy = Policy(retries=2, retry_delay=0.0, on_failure="skip")
    graph = _graph(busy, policy, per_item=True)
    for _ in range(2):
        caplog.clear()
        graph.run_sync({"letters": "aabb"})
        odd = [each for each in caplog.records if "retry_after" in each.getMessage()]
        assert [(each.args, each.exc_info is not None) for each in odd] == [
            (("_SetsItItself",), False),
            (("_ReadsIt",), True),
        ]


def _retry_delay_after(error: Callable[[], ExternalError]) -> float:
    """Returns the delay of the one retry of a call that raises ``error()`` the first time, once its run is complete."""
    attempts: list[str] = []

    def busy_once(text: str) -> str:
        attempts.append(text)
        if len(attempts) == 1:
            raise error()
        return text

    policy = Policy(retries=1, retry_delay=0.01)
    events = _stream(Run(_graph(busy_once, policy), {"text": "a"}))
    assert (events[-1].status, len(attempts)) == ("complete", 2)
    (retry,) = [event for event in events if isinstance(event, NodeRetry)]
    return retry.delay
