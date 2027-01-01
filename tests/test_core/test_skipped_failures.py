"""Tests for ``Policy(on_failure="skip")``: a failed call is left out, and the run goes on without it.

Most tests run ``split -> work -> join``. ``split`` makes one item per letter, ``work`` fails for the letters a test
names, and ``join`` gets what is left.
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event as ThreadEvent
from typing import Any

import pytest
from conductor import (
    SKIPPED,
    Ask,
    ExternalError,
    Graph,
    InvalidCallError,
    NodeError,
    NodeRegistry,
    Policy,
    Run,
    Series,
    emit,
    make_graph,
    subgraph,
)
from pydantic import BaseModel
from pytest import LogCaptureFixture

#: The longest any test here waits for a run or a thread.
BOUND = 10.0

SKIP = Policy(on_failure="skip")


class Note(BaseModel):
    text: str


class Letters:
    """``split -> work -> join``, and the letters ``work`` was called with.

    Attributes:
        failing: The letters ``work`` fails for. A test changes it between runs.
        calls: Each letter ``work`` was called with.
        joined: Each list ``join`` was called with.
        registry: The registry with the three nodes.
        graph: The compiled graph. Its output is ``join``'s.
    """

    def __init__(
        self,
        failing: str = "",
        policy: Policy = SKIP,
        fail: Callable[[str], object] | None = None,
    ) -> None:
        self.failing, self.calls, self.joined = set(failing), [], []
        self.registry = NodeRegistry(event_type=Note)

        @self.registry.node("split", title="Split", description="For a test.")
        def split(letters: str) -> Series[str]:
            return list(letters)

        @self.registry.node("work", title="Work", description="For a test.", policy=policy)
        def work(letter: str) -> str:
            self.calls.append(letter)
            if letter in self.failing:
                if fail is not None:
                    return fail(letter)  # type: ignore[return-value]
                raise NodeError("No such letter.", type="no_letter", ctx={"letter": letter})
            return letter.upper()

        @self.registry.node("join", title="Join", description="For a test.")
        def join(texts: Series[str]) -> str:
            self.joined.append(texts)
            return "+".join(texts)

        self.graph = Graph.compile(make_graph(split, work, join), self.registry)


def _stream(run: Run[Any], **settings: Any) -> list[Any]:
    async def collect() -> list[Any]:
        return [event async for event in run.stream(**settings)]

    return asyncio.run(asyncio.wait_for(collect(), BOUND))


def _failures(run: Run[Any]) -> list[tuple[str, tuple[str | int, ...]]]:
    return [(problem.type, problem.loc) for problem in run.failed_calls]


# -- what a skipped failure does to the run ----------------------------------------------------------


def test_a_failed_item_is_left_out_and_the_run_keeps_its_problem_and_goes_on():
    run = Letters("bd").graph.run_sync({"letters": "abcd"})

    assert (run.status, run.cause, run.outputs) == ("complete", None, {"result": "A+C"})
    assert run.results["work"]["result"] == ["A", None, "C", None]
    assert _failures(run) == [("no_letter", ("work", 1)), ("no_letter", ("work", 3))]
    assert (run.failed_calls[0].msg, run.failed_calls[0].ctx) == (
        "No such letter.",
        {"letter": "b"},
    )
    count = run.progress.nodes["work"]
    assert (count.finished, count.skipped, count.total) == (4, 2, 4)


def test_a_run_is_complete_though_every_call_failed():
    run = Letters("ab").graph.run_sync({"letters": "ab"})

    assert (run.status, run.cause, len(run.failed_calls)) == ("complete", None, 2)


def test_without_the_policy_the_first_failure_ends_the_run_and_is_its_cause_alone():
    run = Letters("b", Policy()).graph.run_sync({"letters": "abc"})

    assert (run.status, run.cause and run.cause.loc) == ("failed", ("work", 1))
    assert run.failed_calls == []
    assert (
        Letters("b", Policy(on_failure="fail")).graph.run_sync({"letters": "abc"}).cause
        == run.cause
    )


def test_outside_a_loop_what_depends_on_the_failed_call_is_left_out_and_the_rest_runs():
    registry = NodeRegistry()

    @registry.node("lines", title="Lines", description="For a test.", policy=SKIP)
    def lines(text: str) -> Series[str]:
        raise KeyError(text)

    @registry.node("shout", title="Shout", description="For a test.")
    def shout(line: str) -> str:
        return line.upper()

    @registry.node("size", title="Size", description="For a test.")
    def size(word: str) -> int:
        return len(word)

    record = make_graph(
        lines,
        shout,
        size,
        edges=[("lines.result", "shout.line")],
        outputs={"shouted": "shout.result", "size": "size.result"},
    )
    run = Graph.compile(record, registry).run_sync({"text": "abc", "word": "abc"})

    assert (run.status, run.outputs) == ("complete", {"shouted": None, "size": 3})
    assert _failures(run) == [("execution_failed", ("lines",))]
    assert run.progress.nodes["shout"].total == 0


def _returns_a_number(_: str) -> object:
    return 3


def _raises(error: Callable[[], BaseException]) -> Callable[[str], object]:
    def fail(_: str) -> object:
        raise error()

    return fail


def _emits_a_wrong_value(letter: str) -> object:
    emit(letter)
    return letter


def _is_slow(letter: str) -> object:
    time.sleep(0.3)
    return letter


@pytest.mark.parametrize(
    ("fail", "code", "attempts"),
    [
        (_raises(lambda: NodeError("No.")), "node_error", 1),
        (_raises(lambda: ExternalError("Down.")), "external_failed", 3),
        (_raises(lambda: KeyError("x")), "execution_failed", 1),
        (_raises(lambda: Ask("Which?")), "ask_not_declared", 1),
        (_returns_a_number, "invalid_output", 1),
        (_emits_a_wrong_value, "invalid_event", 1),
        (_is_slow, "timeout", 3),
    ],
)
def test_every_kind_of_failure_is_skipped_once_the_retries_are_used_up(
    fail: Callable[[str], object], code: str, attempts: int
):
    policy = Policy(on_failure="skip", retries=2, retry_delay=0.0, attempt_timeout=0.1)
    letters = Letters("b", policy, fail)
    run = _stream(letters.graph.with_inputs({"letters": "abc"}))[-1].run

    assert (run.status, run.outputs) == ("complete", {"result": "A+C"})
    assert _failures(run) == [(code, ("work", 1))]
    assert letters.calls.count("b") == attempts


def test_a_value_an_edge_cannot_give_is_a_failure_of_the_call_it_goes_to():
    @dataclass(frozen=True)
    class Box:
        item: Any

    registry = NodeRegistry()

    @registry.node("boxes", title="Boxes", description="For a test.")
    def boxes(count: int) -> Series[Any]:
        return [{"item": "a"} if number else {} for number in range(count)]

    @registry.node("open", title="Open", description="For a test.", policy=SKIP)
    def open_box(item: Any) -> str:
        return str(item)

    record = make_graph(boxes, ("open", open_box), edges=[("boxes.result.item", "open.item")])
    graph = Graph.compile(record, registry)
    run = graph.run_sync({"count": 2})

    assert (run.status, _failures(run)) == (
        "complete",
        [("invalid_edge_value_no_such_field", ("open", 0))],
    )


# -- what is never skipped ---------------------------------------------------------------------------


def test_a_series_over_the_item_limit_stops_the_run_whatever_the_policy():
    registry = NodeRegistry()

    @registry.node("split", title="Split", description="For a test.", policy=SKIP)
    def split(letters: str) -> Series[str]:
        return list(letters)

    @registry.node("work", title="Work", description="For a test.", policy=SKIP)
    def work(letter: str) -> str:
        return letter

    graph = Graph.compile(make_graph(split, work), registry)
    run = graph.run_sync({"letters": "abcd"}, max_items=3)

    assert (run.status, run.cause and run.cause.type) == ("stopped", "item_limit")
    assert run.failed_calls == []


@pytest.mark.parametrize(("stop", "status"), [("cancel", "cancelled"), ("hand_back", "running")])
def test_a_call_that_fails_once_the_host_asked_the_run_to_stop_is_not_skipped(
    stop: str, status: str
):
    """A node that hears the stop raises to end its slow call. That is no failure of the item, so the call is made
    again when the run goes on."""
    asked = ThreadEvent()

    def stops(letter: str) -> object:
        asked.set()
        raise NodeError("Told to stop.")

    letters = Letters("b", SKIP, stops)
    last = _stream(letters.graph.with_inputs({"letters": "abc"}), **{stop: asked})[-1].run

    assert (last.status, last.failed_calls) == (status, [])
    letters.failing.clear()
    assert (last.again_sync() if stop == "cancel" else last.resume_sync()).outputs == {
        "result": "A+B+C"
    }


@pytest.mark.parametrize("retries", [0, 1])
def test_a_call_that_never_got_a_place_is_not_skipped_and_the_next_resume_makes_it(retries: int):
    """One slow item holds the only place. The items behind it haven't failed, so the run ends ``failed`` and keeps
    them, whether the slow item is skipped by then or still has a retry."""
    release = ThreadEvent()

    def hang(letter: str) -> object:
        release.wait(BOUND)
        return letter

    policy = Policy(
        on_failure="skip", concurrency=1, attempt_timeout=0.2, retries=retries, retry_delay=0
    )
    letters = Letters("b", policy, hang)
    began = time.monotonic()
    try:
        run = letters.graph.run_sync({"letters": "abcde"})
        assert time.monotonic() - began < BOUND / 2
    finally:
        release.set()

    assert (run.status, run.cause and run.cause.type) == ("failed", "timeout")
    assert run.cause is not None and run.cause.loc == ("work", 2)
    assert _failures(run) == ([] if retries else [("timeout", ("work", 1))])
    assert letters.calls == ["a", "b"]

    letters.failing.clear()
    resumed = run.resume_sync()
    joined = "A+B+C+D+E" if retries else "A+C+D+E"
    assert (resumed.status, resumed.outputs) == ("complete", {"result": joined})


# -- the events and the log --------------------------------------------------------------------------


def test_each_skipped_failure_has_a_node_failed_and_its_node_completes():
    events = _stream(Letters("bd").graph.with_inputs({"letters": "abcd"}))

    failed = [event for event in events if event.type == "node_failed"]
    assert [event.cause for event in failed] == events[-1].run.failed_calls
    assert {event.loc for event in failed} == {("work",)}
    (completed,) = [e for e in events if e.type == "node_complete" and e.loc == ("work",)]
    assert (completed.count.finished, completed.count.skipped) == (4, 2)
    assert events.index(completed) > events.index(failed[-1])
    assert (events[-1].status, events[-1].cause) == ("complete", None)


def test_a_node_with_skipped_failures_is_logged_once(caplog: LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger="conductor"):
        run = Letters("bd").graph.run_sync({"letters": "abcd"})
        run.resume_sync()

    assert [record.getMessage() for record in caplog.records] == [
        "work failed for 2 items, and the run went on without them. See run.failed_calls."
    ]


# -- the next run ------------------------------------------------------------------------------------


@pytest.mark.parametrize("saved", [False, True])
def test_a_new_run_tries_the_failed_call_again_and_reuses_the_rest(saved: bool):
    letters = Letters("b")
    run = letters.graph.run_sync({"letters": "abc"})
    if saved:
        run = Run.from_json(run.to_json(), letters.graph)
    letters.calls.clear()

    still_failing = run.again_sync()
    assert (letters.calls, _failures(still_failing)) == (["b"], [("no_letter", ("work", 1))])
    assert letters.joined == [["A", "C"]]  # its list is the same, so its result is reused

    letters.failing.clear()
    for again in (
        still_failing.again_sync(),
        still_failing.with_inputs().resume_sync(),
        letters.graph.run_sync({"letters": "abc"}, previous=still_failing),
    ):
        assert (again.outputs, again.failed_calls) == ({"result": "A+B+C"}, [])
    assert letters.calls == ["b"] * 4


def test_resume_never_tries_a_skipped_failure_again():
    letters = Letters("b")
    run = letters.graph.run_sync({"letters": "abc"})
    letters.calls.clear()
    letters.failing.clear()

    assert run.resume_sync().outputs == {"result": "A+C"}
    assert letters.calls == []


# -- subgraphs, and a node that asks -----------------------------------------------------------------


def test_a_failure_inside_a_subgraph_is_named_by_its_path_and_leaves_out_the_subgraphs_item():
    letters = Letters("b")
    inner = subgraph(
        "loud", make_graph(letters.registry["work"]), title="Loud", description="For a test."
    )
    letters.registry.add(inner)
    graph = Graph.compile(
        make_graph(letters.registry["split"], inner, letters.registry["join"]), letters.registry
    )
    run = graph.run_sync({"letters": "abc"})

    assert (run.status, run.outputs) == ("complete", {"result": "A+C"})
    assert _failures(run) == [("no_letter", ("loud", 1, "work"))]
    assert Run.from_json(run.to_json(), graph).failed_calls == run.failed_calls


def test_a_failure_inside_a_subgraph_is_a_gap_in_its_results_and_its_path_can_be_forgotten():
    letters = Letters("b")

    @letters.registry.node("mark", title="Mark", description="For a test.")
    def mark(text: str, sign: str = "!") -> str:
        letters.calls.append(text)
        return text + sign

    loud = subgraph(
        "loud", make_graph(letters.registry["work"], mark), title="Loud", description="For a test."
    )
    letters.registry.add(loud)
    nodes = (letters.registry["split"], loud, letters.registry["join"])
    graph = Graph.compile(make_graph(*nodes), letters.registry)
    run = graph.run_sync({"letters": "abc"})

    for each in (run, Run.from_json(run.to_json(), graph)):
        assert each.results["loud/work"] == {"result": ["A", None, "C"]}
        assert each.results["loud/mark"] == {"result": ["A!", None, "C!"]}
        assert json.loads(each.results_to_json()) == each.results
        assert each.inputs == {"letters": "abc"}
        # what is forgotten is called again, and so is the call that failed
        for forgotten, called in (
            ([], ["b"]),
            (["loud/work"], ["a", "b", "c"]),
            (["loud/mark"], ["b", "A", "C"]),
        ):
            for start in (
                lambda ids, of=each: of.with_inputs(forget=ids).resume_sync(),
                lambda ids, of=each: of.again_sync(forget=ids),
                lambda ids, of=each: graph.run_sync(of.inputs, previous=of, forget=ids),
            ):
                letters.calls.clear()
                again = start(forgotten)
                assert sorted(letters.calls) == sorted(called)
                assert (again.results, again.failed_calls) == (run.results, run.failed_calls)

    letters.failing.clear()
    mended = run.again_sync(forget=["loud/mark"])
    assert (mended.results["loud/work"], mended.failed_calls) == ({"result": ["A", "B", "C"]}, [])


def test_a_node_that_asks_waits_for_its_questions_and_skips_the_call_that_fails():
    registry, broken = NodeRegistry(), {"b"}

    @registry.node("split", title="Split", description="For a test.")
    def split(letters: str) -> Series[str]:
        return list(letters)

    @registry.node("approve", title="Approve", description="For a test.", asks=True, policy=SKIP)
    def approve(letter: str) -> bool:
        if letter in broken:
            raise NodeError("No such letter.", type="no_letter")
        raise Ask(f"Approve {letter}?")

    graph = Graph.compile(make_graph(split, approve), registry)
    run = graph.run_sync({"letters": "abc"})
    assert (run.status, [each.loc for each in run.waiting]) == (
        "waiting",
        [("approve", 0), ("approve", 2)],
    )
    run = run.with_answers({waiting.id: True for waiting in run.waiting}).resume_sync()
    assert (run.status, run.outputs) == ("complete", {"result": [True, None, True]})

    broken.clear()
    again = run.again_sync()
    assert (again.status, [each.loc for each in again.waiting]) == ("waiting", [("approve", 1)])


# -- the saved form ----------------------------------------------------------------------------------


def test_a_saved_run_keeps_its_skipped_failures_and_a_checkpoint_does_too():
    def fails_slowly(_: str) -> object:
        time.sleep(0.1)  # so the checkpoint after the first failure is taken before the second
        raise NodeError("No such letter.")

    letters = Letters("bd", SKIP, fails_slowly)
    events = _stream(letters.graph.with_inputs({"letters": "abcd"}), checkpoint_every=0)
    run = events[-1].run
    back = Run.from_json(run.to_json(), letters.graph)

    assert (back.status, back.failed_calls, back.results) == (
        "complete",
        run.failed_calls,
        run.results,
    )
    assert back.to_json() == run.to_json()
    assert any(
        event.type == "run_checkpoint" and len(event.run.failed_calls) == 1 for event in events
    )


def test_a_run_without_a_skipped_failure_is_saved_with_no_key_for_one():
    """A conductor that doesn't know the key refuses it, so it is there only where it has something to say."""
    saved = json.loads(Letters().graph.run_sync({"letters": "ab"}).to_json())
    assert all("failed" not in outcomes for outcomes in saved["outcomes"].values())


@pytest.mark.parametrize(
    "failed",
    [
        {"0": {"type": "x", "msg": "On a call that is done."}},
        {"9": {"type": "x", "msg": "On a call that does not exist."}},
        {"1": {"type": "x"}},
        {"1": {"type": "x", "msg": 5}},
        {"1": {"type": "x", "msg": "With a key no problem has.", "why": "x"}},
        {"1": "x"},
    ],
)
def test_a_saved_run_with_a_failure_no_run_writes_is_refused(failed: object):
    letters = Letters("b")
    saved = json.loads(letters.graph.run_sync({"letters": "abc"}).to_json())
    saved["outcomes"]["work"]["failed"] = failed

    with pytest.raises(InvalidCallError) as refused:
        Run.from_json(json.dumps(saved), letters.graph)
    assert refused.value.problems[0].type == "saved_run_unreadable"


# -- how a graph's outputs are described -------------------------------------------------------------


def test_outputs_that_a_skipped_failure_leaves_out_are_described_as_ones_a_branch_leaves_out():
    letters = Letters()
    nodes = [letters.registry[name] for name in ("split", "work", "join")]
    outputs = {"each": "work.result", "joined": "join.result"}
    described = Graph.compile(make_graph(*nodes, outputs=outputs), letters.registry).outputs

    assert (described["each"].required, described["joined"].required) == (True, True)
    text_or_null = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert described["each"].json_schema == {"type": "array", "items": text_or_null}

    alone = Graph.compile(make_graph(letters.registry["work"]), letters.registry).outputs["result"]
    assert (alone.required, alone.json_schema) == (False, text_or_null)


def test_every_branch_of_a_node_that_may_fail_may_be_left_out_and_so_may_what_joins_them():
    @dataclass(frozen=True)
    class Way:
        low: int = SKIPPED
        high: int = SKIPPED

    registry = NodeRegistry()

    @registry.node("route", title="Route", description="For a test.", policy=SKIP)
    def route(n: int) -> Way:
        if n == 0:
            raise NodeError("Not zero.")
        return Way(low=n) if n < 10 else Way(high=n)

    @registry.node("show", title="Show", description="For a test.")
    def show(n: int) -> str:
        return str(n)

    record = make_graph(route, show, edges=[("route.low", "show.n"), ("route.high", "show.n")])
    graph = Graph.compile(record, registry)

    assert not graph.outputs["result"].required
    assert [graph.run_sync({"n": n}).outputs["result"] for n in (0, 1, 20)] == [None, "1", "20"]
