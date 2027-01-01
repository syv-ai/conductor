"""Tests for ``RunError``: what a run can't give, since it isn't complete or JSON can't write a value in it.

Nothing a caller gave is wrong then, so it is no ``InvalidCallError``. ``_ENDED`` and ``_GOING_ON`` have a run of every
status but ``complete``.
"""

import copy
import gc
import logging
import pickle
import time
from asyncio import run as run_async
from collections.abc import Callable
from concurrent.futures import Future
from threading import Barrier
from threading import Event as ThreadEvent
from threading import enumerate as threads_now
from traceback import format_exception
from typing import Any
from weakref import ref

import pytest
from conductor import (
    Ask,
    Context,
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
from pytest import LogCaptureFixture, MonkeyPatch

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
    return TWO.run_sync({"text": "a"}, cancel=cancel)


def _declined() -> Run[Any]:
    waiting = ASKING.run_sync({"text": "a"})
    return waiting.decline(waiting.waiting[0], reason="No")


async def _handed_back() -> Run[Any]:
    hand_back = ThreadEvent()
    hand_back.set()
    events = [event async for event in Run(TWO, {"text": "a"}).stream(hand_back=hand_back)]
    assert isinstance(events[-1], RunCheckpoint)
    return events[-1].run


_ENDED: dict[str, Callable[[], Run[Any]]] = {
    "failed": lambda: WORDS.run_sync({"text": "a bad"}),
    "stopped": lambda: WORDS.run_sync({"text": "a b"}, max_items=1),
    "timed_out": lambda: TWO.run_sync({"text": "a"}, timeout=0.001),
    "cancelled": _cancelled,
    "declined": _declined,
}
_GOING_ON: dict[str, Callable[[], Run[Any]]] = {
    "ready": lambda: Run(TWO, {"text": "a"}),
    "waiting": lambda: ASKING.run_sync({"text": "a"}),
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
        WORDS.run_sync({"text": 1})
    assert type(refused.value) is InvalidCallError


def test_the_text_begins_with_the_call_that_failed_and_quotes_nothing_private() -> None:
    refused = _refused(WORDS.run_sync({"text": "a bad"}))

    assert str(refused).startswith("work.1: The node raised ValueError. ")
    assert "private" not in str(refused) + repr(refused) + str(refused.problems)


def test_the_text_of_a_problem_of_the_whole_run_is_its_message_alone() -> None:
    run = _cancelled()

    assert run.cause is not None and str(_refused(run)) == run.cause.msg


def test_it_is_raised_from_the_nodes_traceback_which_the_log_has_too(
    caplog: LogCaptureFixture,
) -> None:
    """A developer who reads the outputs sees where the node failed, and what that was raised from."""
    nodes = NodeRegistry()

    @nodes.node("read", title="Read", description="For a test.")
    def read(text: str) -> int:
        try:
            return int(text)
        except ValueError as error:
            raise LookupError("private") from error

    refused = _refused(Graph.compile(make_graph(read), nodes).run_sync({"text": "a"}))

    shown = "".join(format_exception(refused))
    for seen in (str(refused.__cause__), shown, caplog.text):
        assert "return int(text)" in seen and 'raise LookupError("private")' in seen
    assert shown.index("raise LookupError") < shown.index("run.outputs")


class _Held:
    """An object a test can follow with a weak reference."""


class _Keeps(Exception):
    """An exception that holds another in an attribute, as ``tenacity.RetryError`` holds a ``Future``."""

    def __init__(self, held: object) -> None:
        super().__init__("kept")
        self.held = held


def _in_a_future(error: Exception) -> Exception:
    future: Future[None] = Future()
    future.set_exception(error)
    return _Keeps(future)


@pytest.mark.parametrize(
    "wrapped",
    [
        lambda error: error,
        lambda error: ExceptionGroup("two", [error, KeyError("b")]),
        lambda error: LookupError([error]),
        _in_a_future,
    ],
    ids=["alone", "in a group", "in its args", "in a future"],
)
@pytest.mark.parametrize("how", ["def", "async, plainly", "async, awaited"])
def test_a_failed_run_holds_nothing_of_the_call_or_of_the_run_it_was_resumed_from(
    wrapped: Callable[[Exception], Exception], how: str, monkeypatch: MonkeyPatch
) -> None:
    """A host tries a failed run again until it works. The run it has then holds no run, context or variable of the
    tries before, nor of the function that resumed it, however the exception holds others."""
    # pytest keeps every log record, each with its traceback
    monkeypatch.setattr(logging.getLogger("conductor"), "disabled", True)
    nodes = NodeRegistry(context_type=_Held)

    @nodes.node("fail", title="Fail", description="For a test.")
    def fail(ctx: Context[_Held], text: str) -> str:
        try:
            raise ValueError("inner")
        except ValueError as error:
            caught = error
        raise wrapped(caught)

    @nodes.node("fail-async")
    async def fail_async(ctx: Context[_Held], text: str) -> str:
        return fail(ctx, text)

    graph = Graph.compile(make_graph(fail if how == "def" else fail_async), nodes)
    freed: list[ref[Any]] = []

    def tried(run: Run[_Held]) -> Run[_Held]:
        context, of_the_caller = _Held(), _Held()
        after = (
            run_async(run.resume(context=context))
            if how == "async, awaited"
            else run.resume_sync(context=context)
        )
        for thread in threads_now():
            if thread.name.startswith(
                "conductor-"
            ):  # the run is handed over just before its threads end
                thread.join(10)
        freed.extend([ref(run), ref(context), ref(of_the_caller)])
        return after

    run = Run(graph, {"text": "a"})
    for _ in range(5):
        run = tried(run)
    gc.collect()

    assert run.status == "failed" and _refused(run).__cause__ is not None
    assert [held() for held in freed] == [None] * 15


def test_an_exception_is_left_as_the_node_raised_it() -> None:
    """The node may share it with the host, as one of a module or of a ``Future``, and the host may be handling another."""
    nodes, down = NodeRegistry(), ValueError("down")
    down.__cause__ = below = KeyError("below")

    @nodes.node("fail", title="Fail", description="For a test.")
    def fail(text: str) -> str:
        raise down

    try:
        raise LookupError("the host's")
    except LookupError as handled:
        Graph.compile(make_graph(fail), nodes).run_sync({"text": "a"})
        assert handled.__traceback__ is not None and down.__context__ is handled

    assert down.__traceback__ is not None and down.__cause__ is below
    assert (down.args, vars(down)) == (("down",), {})


class _Unprintable(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no text")


class _Unreadable:
    """An object whose missing names can't be asked for, which Python does to explain a ``NameError``."""

    def __getattr__(self, name: str) -> object:
        raise RuntimeError(name)

    def look(self) -> object:
        return missing_name  # type: ignore[name-defined]  # noqa: F821


def _raise(error: Exception) -> None:
    raise error


def _recurse(text: str) -> None:
    _recurse(text)


@pytest.mark.parametrize(
    ("fail", "shown"),
    [
        (lambda: _raise(_Unprintable()), "_Unprintable"),
        (lambda: _Unreadable().look(), "NameError"),
        (lambda: _recurse("a"), "RecursionError"),
        (lambda: _raise(ValueError("x" * 1_000_000)), "x" * 1_000_000),
    ],
    ids=["no text", "a name can't be explained", "too deep", "a long text"],
)
def test_an_exception_that_is_hard_to_show_still_fails_the_run_as_any_does(
    fail: Callable[[], object], shown: str, monkeypatch: MonkeyPatch
) -> None:
    # pytest's own log handler raises what formatting a record raises, where any other prints it
    monkeypatch.setattr(logging.getLogger("conductor"), "disabled", True)
    nodes = NodeRegistry()

    @nodes.node("fail", title="Fail", description="For a test.")
    def fail_(text: str) -> str:
        fail()
        return text

    run = Graph.compile(make_graph(fail_), nodes).run_sync({"text": "a"})

    assert run.cause is not None and run.cause.type == "execution_failed"
    text = str(_refused(run).__cause__)
    assert (
        shown in text and len(text) < len(shown) + 10_000
    )  # a recursion's frames are counted, not listed


@pytest.mark.parametrize("grouped", [False, True], ids=["alone", "in a group"])
def test_a_run_tried_again_while_its_error_is_handled_shows_the_new_failure_alone(
    caplog: LogCaptureFixture, grouped: bool
) -> None:
    """Python hangs the error the host is handling on what the node raises, and that error shows the failure before. Were
    it shown too, each try would show every one before it, and so would the log."""
    nodes = NodeRegistry()

    @nodes.node("fail", title="Fail", description="For a test.")
    def fail(text: str) -> str:
        try:
            raise KeyError("inner")
        except KeyError as error:
            raise ExceptionGroup("two", [error]) if grouped else ValueError("outer") from error

    run = Graph.compile(make_graph(fail), nodes).run_sync({"text": "a"})
    first, logged = str(_refused(run).__cause__), []
    for _ in range(4):
        caplog.clear()
        try:
            run.outputs
        except RunError:
            run = run.resume_sync()
        logged.append(len(caplog.text))

    assert "inner" in first and str(_refused(run).__cause__).count("inner") == first.count("inner")
    assert logged[-1] == logged[0]


def test_only_the_failure_that_ends_the_run_is_formatted() -> None:
    """Not an attempt made again, nor a call the run goes on without. A ``NodeError`` isn't logged, so its text is read
    for the traceback alone."""
    nodes, read = NodeRegistry(), []

    class Counted(ExternalError):
        def __str__(self) -> str:
            read.append(self)
            return "down"

    @nodes.node(
        "skipped",
        title="Skipped",
        description="For a test.",
        policy=Policy(on_failure="skip", retries=2, retry_delay=0),
    )
    def skipped(text: str) -> str:
        raise Counted("down")

    @nodes.node(
        "fetch", title="Fetch", description="For a test.", policy=Policy(retries=2, retry_delay=0)
    )
    def fetch(url: str) -> str:
        raise Counted("down")

    run = Graph.compile(make_graph(skipped), nodes).run_sync({"text": "a"})
    assert run.status == "complete" and read == []
    Graph.compile(make_graph(fetch), nodes).run_sync({"url": "a"})
    assert len(set(map(id, read))) == 1


def test_a_node_error_which_isnt_logged_shows_its_traceback_too() -> None:
    nodes = NodeRegistry()

    @nodes.node("print", title="Print", description="For a test.")
    def print_(text: str) -> str:
        raise NodeError("No paper.", type="no_paper")

    refused = _refused(Graph.compile(make_graph(print_), nodes).run_sync({"text": "a"}))

    assert 'raise NodeError("No paper."' in str(refused.__cause__)
    assert str(refused) == "print: No paper." and refused.problems[0].type == "no_paper"


def _raised_in(refused: RunError) -> str:
    """The last line of the node's traceback that ``refused`` is raised from: the exception, as Python prints it."""
    return str(refused.__cause__).strip().split("\n")[-1]


def test_when_several_calls_fail_the_cause_is_of_the_call_the_problem_names() -> None:
    """All three calls are on threads at once and raise. The first one back ends the run."""
    nodes, together = NodeRegistry(), Barrier(3)
    nodes.add(split)

    @nodes.node("fail", title="Fail", description="For a test.", policy=Policy(concurrency=3))
    def fail(word: str) -> str:
        together.wait(timeout=10)
        raise ValueError(word)

    run = Graph.compile(make_graph(split, fail), nodes).run_sync({"text": "0 1 2"})

    refused = _refused(run)
    assert refused.problems[0].loc == (
        "fail",
        int(_raised_in(refused).removeprefix("ValueError: ")),
    )


def test_a_call_that_was_retried_gives_its_last_exception() -> None:
    nodes, attempts = NodeRegistry(), iter(range(10))

    @nodes.node(
        "fetch", title="Fetch", description="For a test.", policy=Policy(retries=2, retry_delay=0)
    )
    def fetch(url: str) -> str:
        raise ExternalError(f"Attempt {next(attempts)}")

    run = Graph.compile(make_graph(fetch), nodes).run_sync({"url": "a"})

    assert _raised_in(_refused(run)).endswith("ExternalError: Attempt 2")


def test_a_failure_inside_a_subgraph_is_named_by_its_path_and_keeps_its_traceback() -> None:
    nodes = NodeRegistry()
    nodes.add_subregistry(registry)
    inner = nodes.subgraph(
        "inner", make_graph(split, work), title="Inner", description="For a test."
    )
    run = Graph.compile(make_graph(inner), nodes).run_sync({"text": "a bad"})

    refused = _refused(run)
    assert str(refused).startswith("inner.work.1: ")
    assert _raised_in(refused) == "ValueError: private bad"


def test_a_call_past_its_attempt_timeout_raised_nothing_so_there_is_no_cause() -> None:
    nodes, release = NodeRegistry(), ThreadEvent()

    @nodes.node(
        "hang", title="Hang", description="For a test.", policy=Policy(attempt_timeout=0.01)
    )
    def hang(text: str) -> str:
        release.wait(timeout=10)
        return text

    try:
        run = Graph.compile(make_graph(hang), nodes).run_sync({"text": "a"})
    finally:
        release.set()

    refused = _refused(run)
    assert refused.problems[0].type == "timeout" and refused.__cause__ is None


def test_a_run_read_back_has_the_problem_and_no_traceback() -> None:
    """Only the process the node failed in has the traceback. A saved run has nothing of it."""
    run = WORDS.run_sync({"text": "a bad"})
    saved = run.to_json()
    read_back = Run.from_json(saved, WORDS)

    refused = _refused(read_back)
    assert refused.problems == [run.cause] and refused.__cause__ is None
    assert "private" not in saved + repr(run) + repr(run.cause) and read_back.to_json() == saved


def test_each_run_made_from_a_failed_one_has_its_own_failure() -> None:
    failed = WORDS.run_sync({"text": "a bad"})

    assert _raised_in(_refused(failed.again_sync({"text": "bad2"}))) == "ValueError: private bad2"
    assert (
        _refused(Run(failed.graph, {**failed.inputs, "text": "a"}, previous=failed)).__cause__
        is None
    )
    assert failed.again_sync({"text": "a b"}).outputs == {"result": ["a", "b"]}
    assert _refused(failed.cancel()).__cause__ is None
    assert _raised_in(_refused(failed)) == "ValueError: private bad"  # the first run is as it was


def test_a_failed_run_keeps_its_traceback_through_an_answer() -> None:
    """The run is ``failed`` until a ``resume()`` tries again, so what it failed with is still why."""
    run = Graph.compile(
        make_graph(
            approve, work, edges=[], outputs={"sent": "approve.result", "word": "work.result"}
        ),
        registry,
    ).run_sync({"text": "a", "word": "bad"})
    answered = run.answer(run.waiting[0], True)

    assert answered.status == "failed"
    assert _raised_in(_refused(answered)) == "ValueError: private bad"


def test_the_run_a_stream_ends_with_has_the_traceback_and_its_event_has_nothing_of_it() -> None:
    async def last_event() -> RunEnd:
        events = [event async for event in Run(WORDS, {"text": "bad"}).stream()]
        assert isinstance(events[-1], RunEnd)
        return events[-1]

    ended = run_async(last_event())

    assert _raised_in(_refused(ended.run)) == "ValueError: private bad"
    assert "private" not in ended.model_dump_json()


def test_a_copy_of_the_run_and_a_pickled_error_keep_the_problem() -> None:
    """A pickled exception has no ``__cause__``, as Python pickles any, so nothing private leaves the process."""
    run = WORDS.run_sync({"text": "a bad"})
    refused = _refused(run)
    pickled = pickle.dumps(refused)

    assert _raised_in(_refused(copy.copy(run))) == "ValueError: private bad"
    assert b"private bad" not in pickled
    for copied in (pickle.loads(pickled), copy.deepcopy(refused)):
        assert type(copied) is RunError
        assert (copied.problems, str(copied)) == (refused.problems, str(refused))


def test_a_node_that_reads_the_outputs_of_a_failed_inner_run_fails_with_the_whole_chain() -> None:
    nodes = NodeRegistry()

    @nodes.node("outer", title="Outer", description="For a test.")
    def outer(text: str) -> str:
        return str(WORDS.run_sync({"text": text}).outputs)

    run = Graph.compile(make_graph(outer), nodes).run_sync({"text": "bad"})

    assert run.cause is not None and run.cause.ctx == {"error": "RunError"}
    chain = str(_refused(run).__cause__)
    assert chain.index("ValueError: private bad") < chain.index("RunError: work.0: The node raised")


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
        write(graph.run_sync({"text": "a"}))

    (problem,) = refused.value.problems
    assert problem.type == "run_unwritable"
    assert str(refused.value) == f"{'.'.join(map(str, problem.loc))}: {problem.msg}"
    with pytest.raises(InvalidCallError):
        graph.run_sync({"text": object()})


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
    run = graph.run_sync({"text": "a"}, up_to=["ask"]).resume_sync()
    seen: list[str] = []

    async def stream() -> None:
        async for event in run.stream():
            seen.append(event.type)

    for read in (lambda: run.waiting, lambda: run_async(stream())):
        with pytest.raises(RunError) as refused:
            read()
        (problem,) = refused.value.problems
        assert (problem.type, problem.loc) == ("question_unwritable", ("ask",))
    assert seen == []


def test_an_answer_a_node_spoiled_cant_be_shown_and_the_error_names_its_call() -> None:
    nodes = NodeRegistry()
    nodes.add(split)

    @nodes.node("pick", title="Pick", description="For a test.", asks=True)
    def pick(word: str) -> list[Any]:
        raise Ask("Which?")

    @nodes.node("spoil", title="Spoil", description="For a test.")
    def spoil(items: list[Any]) -> int:
        items.append(object())
        return len(items)

    run = Graph.compile(make_graph(split, pick, spoil), nodes).run_sync({"text": "a"})
    spoiled = run.answer(run.waiting[0], ["x"]).resume_sync()

    with pytest.raises(RunError) as refused:
        spoiled.asked
    (problem,) = refused.value.problems
    assert (problem.type, problem.loc, problem.ctx) == (
        "run_unwritable",
        ("asked", "pick", 0, "result"),
        {"where": "pick@0.result"},
    )


def test_an_input_the_run_keeps_is_the_callers_to_give_again() -> None:
    """``again`` makes a new run of the run's inputs, so one its type refuses by now is named, and can be given."""
    nodes = NodeRegistry()

    @nodes.node("spoil", title="Spoil", description="For a test.")
    def spoil(items: list[int]) -> int:
        items.append("no number")  # type: ignore[arg-type]
        return 1

    run = Graph.compile(make_graph(spoil), nodes).run_sync({"items": [1]})

    with pytest.raises(InvalidCallError) as refused:
        run.again_sync()
    assert [(problem.type, problem.loc) for problem in refused.value.problems] == [
        ("invalid_input", ("inputs", "items"))
    ]
    assert run.again_sync({"items": [2]}).status == "complete"
