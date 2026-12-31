"""Tests for ``RunError``: what a run can't give, since it isn't complete or JSON can't write a value in it.

Nothing a caller gave is wrong then, so it is no ``InvalidCallError``. ``_ENDED`` and ``_GOING_ON`` have a run of every
status but ``complete``.
"""

import copy
import pickle
import time
import traceback
from asyncio import run as run_async
from collections.abc import Callable
from threading import Barrier
from threading import Event as ThreadEvent
from typing import Any

import pytest
from conductor import (
    Ask,
    ExternalError,
    Graph,
    InvalidCallError,
    NodeError,
    NodeRegistry,
    Policy,
    Run,
    RunError,
    Series,
    make_graph,
)
from conductor.events import RunCheckpoint, RunEnd
from pydantic import ValidationError

registry = NodeRegistry()


@registry.node("split", title="Split", description="For a test.")
def split(text: str) -> Series[str]:
    return text.split()


@registry.node("work", title="Work", description="For a test.")
def work(word: str) -> str:
    if word.startswith("bad"):
        raise ValueError(f"private {word}")
    return word


@registry.node("approve", title="Approve", description="For a test.", asks=True)
def approve(text: str) -> bool:
    raise Ask(f"Send {text}?")


@registry.node("slow", title="Slow", description="For a test.")
def slow(text: str) -> str:
    time.sleep(0.02)
    return text


@registry.node("last", title="Last", description="For a test.")
def last(text: str) -> str:
    return text


WORDS = Graph.compile(make_graph(split, work), registry)
ASKING = Graph.compile(make_graph(approve), registry)
TWO = Graph.compile(make_graph(slow, last), registry)


def _cancelled() -> Run[Any]:
    cancel = ThreadEvent()
    cancel.set()
    return TWO.run({"text": "a"}, cancel=cancel)


def _declined() -> Run[Any]:
    waiting = ASKING.run({"text": "a"})
    return waiting.with_decline(waiting.waiting[0], reason="No")


async def _handed_back() -> Run[Any]:
    hand_back = ThreadEvent()
    hand_back.set()
    events = [event async for event in TWO.with_inputs({"text": "a"}).stream(hand_back=hand_back)]
    assert isinstance(events[-1], RunCheckpoint)
    return events[-1].run


_ENDED: dict[str, Callable[[], Run[Any]]] = {
    "failed": lambda: WORDS.run({"text": "a bad"}),
    "stopped": lambda: WORDS.run({"text": "a b"}, max_items=1),
    "timed_out": lambda: TWO.run({"text": "a"}, timeout=0.001),
    "cancelled": _cancelled,
    "declined": _declined,
}
_GOING_ON: dict[str, Callable[[], Run[Any]]] = {
    "ready": lambda: TWO.with_inputs({"text": "a"}),
    "waiting": lambda: ASKING.run({"text": "a"}),
    "running": lambda: run_async(_handed_back()),
}
_READS: dict[str, Callable[[Run[Any]], object]] = {
    "outputs": lambda run: run.outputs,
    "outputs_to_json": lambda run: run.outputs_to_json(),
}


def _refused(run: Run[Any]) -> RunError:
    """The error that reading the outputs of ``run`` raises."""
    with pytest.raises(RunError) as refused:
        run.outputs
    return refused.value


@pytest.mark.parametrize("read", _READS.values(), ids=_READS)
@pytest.mark.parametrize("status", _ENDED)
def test_the_outputs_of_a_run_that_ended_raise_with_the_problem_that_ended_it(
    status: str, read: Callable[[Run[Any]], object]
) -> None:
    """The problem is ``run.cause`` itself, and the text begins with where and why the run ended."""
    run = _ENDED[status]()
    assert run.status == status and run.cause is not None

    with pytest.raises(RunError) as refused:
        read(run)

    assert refused.value.problems == [run.cause]
    assert str(refused.value).endswith(run.cause.msg)


@pytest.mark.parametrize("read", _READS.values(), ids=_READS)
@pytest.mark.parametrize("status", _GOING_ON)
def test_the_outputs_of_a_run_going_on_raise_with_its_status(
    status: str, read: Callable[[Run[Any]], object]
) -> None:
    run = _GOING_ON[status]()
    assert run.status == status

    with pytest.raises(RunError) as refused:
        read(run)

    (problem,) = refused.value.problems
    assert (problem.type, problem.loc, problem.ctx) == (
        "run_not_complete",
        ("outputs",),
        {"status": status},
    )
    assert refused.value.__cause__ is None


def test_it_is_no_validation_error_and_a_wrong_input_still_is() -> None:
    """A host answers a ``ValidationError`` as a caller's fault, and a run that didn't complete is none."""
    assert not issubclass(RunError, ValueError)
    assert not issubclass(RunError, InvalidCallError)
    with pytest.raises(ValidationError) as refused:
        WORDS.run({"text": 1})
    assert type(refused.value) is InvalidCallError


def test_the_text_begins_with_the_call_that_failed_and_quotes_nothing_private() -> None:
    refused = _refused(WORDS.run({"text": "a bad"}))

    assert str(refused).startswith("work.1: The node raised ValueError. ")
    assert "private" not in str(refused) + repr(refused) + str(refused.problems)


def test_the_text_of_a_problem_of_the_whole_run_is_its_message_alone() -> None:
    run = _cancelled()

    assert run.cause is not None and str(_refused(run)) == run.cause.msg


def test_the_nodes_own_exception_is_the_cause_with_its_traceback() -> None:
    cause = _refused(WORDS.run({"text": "a bad"})).__cause__

    assert type(cause) is ValueError and str(cause) == "private bad"
    assert "work" in [frame.name for frame in traceback.extract_tb(cause.__traceback__)]


def test_a_node_error_is_the_cause_too() -> None:
    raised = NodeError("No paper.", code="no_paper")
    nodes = NodeRegistry()

    @nodes.node("print", title="Print", description="For a test.")
    def print_(text: str) -> str:
        raise raised

    refused = _refused(Graph.compile(make_graph(print_), nodes).run({"text": "a"}))

    assert refused.__cause__ is raised
    assert str(refused) == "print: No paper." and refused.problems[0].type == "no_paper"


def test_when_several_calls_fail_the_cause_is_of_the_call_the_problem_names() -> None:
    """All three calls are on threads at once and raise. The first one back ends the run."""
    nodes, together = NodeRegistry(), Barrier(3)
    nodes.add(split)

    @nodes.node("fail", title="Fail", description="For a test.", policy=Policy(concurrency=3))
    def fail(word: str) -> str:
        together.wait(timeout=10)
        raise ValueError(word)

    run = Graph.compile(make_graph(split, fail), nodes).run({"text": "0 1 2"})

    refused = _refused(run)
    assert refused.problems[0].loc == ("fail", int(str(refused.__cause__)))


def test_a_call_that_was_retried_gives_its_last_exception() -> None:
    nodes, attempts = NodeRegistry(), iter(range(10))

    @nodes.node(
        "fetch", title="Fetch", description="For a test.", policy=Policy(retries=2, retry_delay=0)
    )
    def fetch(url: str) -> str:
        raise ExternalError(f"Attempt {next(attempts)}")

    run = Graph.compile(make_graph(fetch), nodes).run({"url": "a"})

    assert str(_refused(run).__cause__) == "Attempt 2"


def test_a_failure_inside_a_subgraph_is_named_by_its_path_and_keeps_its_exception() -> None:
    nodes = NodeRegistry()
    nodes.add_subregistry(registry)
    inner = nodes.subgraph("inner", title="Inner", description="For a test.")(
        make_graph(split, work)
    )
    run = Graph.compile(make_graph(inner), nodes).run({"text": "a bad"})

    refused = _refused(run)
    assert str(refused).startswith("inner.work.1: ")
    assert str(refused.__cause__) == "private bad"


def test_a_call_past_its_attempt_timeout_raised_nothing_so_there_is_no_cause() -> None:
    nodes, release = NodeRegistry(), ThreadEvent()

    @nodes.node(
        "hang", title="Hang", description="For a test.", policy=Policy(attempt_timeout=0.01)
    )
    def hang(text: str) -> str:
        release.wait(timeout=10)
        return text

    try:
        run = Graph.compile(make_graph(hang), nodes).run({"text": "a"})
    finally:
        release.set()

    refused = _refused(run)
    assert refused.problems[0].type == "timeout" and refused.__cause__ is None


def test_a_run_read_back_has_the_problem_and_no_exception() -> None:
    """Only the process the node failed in has its exception. A saved run has nothing of it."""
    run = WORDS.run({"text": "a bad"})
    saved = run.to_json()
    read_back = Run.from_json(saved, WORDS)

    refused = _refused(read_back)
    assert refused.problems == [run.cause] and refused.__cause__ is None
    assert "private" not in saved and read_back.to_json() == saved


def test_each_run_made_from_a_failed_one_has_its_own_failure() -> None:
    failed = WORDS.run({"text": "a bad"})

    assert str(_refused(failed.again({"text": "bad2"})).__cause__) == "private bad2"
    assert _refused(failed.with_inputs({"text": "a"})).__cause__ is None
    assert failed.again({"text": "a b"}).outputs == {"result": ["a", "b"]}
    assert _refused(failed.with_cancel()).__cause__ is None
    assert str(_refused(failed).__cause__) == "private bad"  # the first run is as it was


def test_a_failed_run_keeps_its_exception_through_an_answer() -> None:
    """The run is ``failed`` until a ``resume()`` tries again, so what it failed with is still why."""
    run = Graph.compile(
        make_graph(
            approve, work, edges=[], outputs={"sent": "approve.result", "word": "work.result"}
        ),
        registry,
    ).run({"text": "a", "word": "bad"})
    answered = run.with_answers(run.waiting[0], True)

    assert answered.status == "failed"
    assert str(_refused(answered).__cause__) == "private bad"


def test_the_run_a_stream_ends_with_has_the_exception_and_its_event_has_nothing_of_it() -> None:
    async def last_event() -> RunEnd:
        events = [event async for event in WORDS.with_inputs({"text": "bad"}).stream()]
        assert isinstance(events[-1], RunEnd)
        return events[-1]

    ended = run_async(last_event())

    assert str(_refused(ended.run).__cause__) == "private bad"
    assert "private" not in ended.model_dump_json()


def test_a_copy_of_the_run_and_a_pickled_error_keep_the_problem() -> None:
    """A pickled exception has no ``__cause__``, as Python pickles any, so nothing private leaves the process."""
    run = WORDS.run({"text": "a bad"})
    refused = _refused(run)
    pickled = pickle.dumps(refused)

    assert str(_refused(copy.copy(run)).__cause__) == "private bad"
    assert b"private bad" not in pickled
    for copied in (pickle.loads(pickled), copy.deepcopy(refused)):
        assert type(copied) is RunError
        assert (copied.problems, str(copied)) == (refused.problems, str(refused))


def test_a_node_that_reads_the_outputs_of_a_failed_inner_run_fails_with_the_whole_chain() -> None:
    nodes = NodeRegistry()

    @nodes.node("outer", title="Outer", description="For a test.")
    def outer(text: str) -> str:
        return str(WORDS.run({"text": text}).outputs)

    run = Graph.compile(make_graph(outer), nodes).run({"text": "bad"})

    assert run.cause is not None and run.cause.ctx == {"error": "RunError"}
    inner = _refused(run).__cause__
    assert type(inner) is RunError and str(inner.__cause__) == "private bad"


@pytest.mark.parametrize(
    "write",
    [Run.to_json, Run.outputs_to_json, Run.results_to_json],
    ids=lambda write: write.__name__,
)
def test_a_value_a_node_returned_that_json_cant_write_is_the_runs_fault(
    write: Callable[[Run[Any]], str],
) -> None:
    """A caller's input and a person's answer are refused where they are given, so only a node can have made it."""
    nodes = NodeRegistry()

    @nodes.node("opaque", title="Opaque", description="For a test.")
    def opaque(text: Any) -> Any:
        return object()

    graph = Graph.compile(make_graph(opaque), nodes)
    with pytest.raises(RunError) as refused:
        write(graph.run({"text": "a"}))

    (problem,) = refused.value.problems
    assert problem.type == "run_unwritable"
    assert str(refused.value) == f"{'.'.join(map(str, problem.loc))}: {problem.msg}"
    with pytest.raises(InvalidCallError):
        graph.run({"text": object()})


def test_a_waiting_call_whose_input_a_node_spoiled_cant_be_shown() -> None:
    """``ask`` waits on the list that ``spoil`` is given too, and ``spoil`` then puts an object into it."""
    nodes = NodeRegistry()

    @nodes.node("give", title="Give", description="For a test.")
    def give(text: str) -> list[Any]:
        return [text]

    @nodes.node("ask", title="Ask", description="For a test.", asks=True)
    def ask(items: list[Any]) -> bool:
        raise Ask("Sure?")

    @nodes.node("spoil", title="Spoil", description="For a test.")
    def spoil(items: list[Any]) -> int:
        items.append(object())
        return len(items)

    graph = Graph.compile(
        make_graph(
            give,
            ask,
            spoil,
            edges=[("give.result", "ask.items"), ("give.result", "spoil.items")],
            outputs={"sure": "ask.result", "count": "spoil.result"},
        ),
        nodes,
    )
    run = graph.run({"text": "a"}, up_to=["ask"]).resume()

    with pytest.raises(RunError) as refused:
        run.waiting
    assert [problem.type for problem in refused.value.problems] == ["question_unwritable"]
