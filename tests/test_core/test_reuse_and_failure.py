"""Tests for how a run fails, and for what ``run.again`` reuses from the previous run.

When a node fails, the failure is a problem on the run, never an exception out of it. Only an outside service's
failure is retried, and a failure never quotes a value.

``again`` runs the graph once more, and calls a node only for the items whose arguments changed since the previous
run. So when one row of a CSV is edited, only one mail is sent again.
"""

import asyncio
import functools
import importlib
import json
import logging
import runpy
import sys
import time
import uuid
from asyncio import Event as AsyncioEvent
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from random import Random
from typing import Annotated, Any, Literal, TypedDict
from zipfile import ZipFile

import polars as pl
import pytest
from conductor import (
    SKIPPED,
    Ask,
    ExternalError,
    FunctionDefinition,
    Graph,
    GraphInputRecord,
    GraphRecord,
    InvalidCallError,
    NodeError,
    Param,
    Policy,
    ProblemCatalogue,
    Run,
    Series,
    Table,
    host_type,
    make_graph,
    node,
    subgraph,
)
from pydantic import AfterValidator, BaseModel, ValidationError
from pytest import MonkeyPatch

from tests.test_core.nodes import place, printed_in_processes, registry_of


def _record(
    nodes: Mapping[str, FunctionDefinition],
    edges: Sequence[tuple[str, str]] = (),
    constants: Mapping[str, Any] | None = None,
) -> GraphRecord:
    """Returns ``make_graph`` of ``nodes`` by id, joined by exactly ``edges``, with ``constants`` keyed by
    ``"node.input"``."""
    return make_graph(*nodes.items(), edges=list(edges), constants=constants or {})


def _alone(definition: Any, **values: Any) -> Any:
    """Returns a graph of one node, ``n``, with these constants."""
    return Graph.compile(
        _record(
            {"n": definition}, constants={f"n.{name}": value for name, value in values.items()}
        ),
        registry_of(definition),
    )


@node("each", title="Each", description="For a test.")
def _each(items: list[str]) -> Series[str]:
    """Returns the graph input list as a series, so a node wired to it is called once per item."""
    return items


def _events(run: Any, **kwargs: Any) -> list[Any]:
    async def collect() -> list[Any]:
        return [event async for event in run.stream(**kwargs)]

    return asyncio.run(collect())


# -- failures ---------------------------------------------------------------------


def test_a_code_fingerprint_is_the_same_on_every_compile_and_names_the_loop_the_node_is_inside():
    """A node's code fingerprint is the same on every compile, and changes with the loop the node is inside.

    A call's fingerprint, which a saved run writes and a waiting call's id is made from, contains it. So compiling
    the same record again must give the same one. The same node inside a loop over another output gets another.
    """

    @node("words", title="Words", description="For a test.")
    def words(text: str) -> Series[str]:
        return text.split()

    @node("letters", title="Letters", description="For a test.")
    def letters(text: str) -> Series[str]:
        return list(text)

    @node("upper", title="Upper", description="For a test.")
    def upper(text: str) -> str:
        return text.upper()

    def digest(first: Any) -> str:
        graph = Graph.compile(make_graph(first, upper), registry_of(first, upper))
        return json.loads(graph.run_sync({"text": "a"}).to_json())["outcomes"]["upper"][
            "fingerprints"
        ][0]

    assert digest(words) == digest(words) != digest(letters)


def test_a_foreign_exception_runs_once_and_is_execution_failed_and_quotes_nothing(caplog):
    """An error from the node's own code is a bug, so it is never retried and its text stays out of the problem.

    ``{}['missing']`` under ``Policy(retries=3)`` is called once, with no retry. The problem says only that the node
    failed. The error's text goes to the log.
    """
    calls: list[int] = []

    @node(
        "buggy",
        title="Buggy",
        description="For a test.",
        policy=Policy(retries=3, retry_delay=0.01),
    )
    def buggy(text: str = "") -> str:
        calls.append(1)
        return {}["the secret"]  # type: ignore[no-any-return]

    with caplog.at_level(logging.ERROR, logger="conductor"):
        events = _events(_alone(buggy).with_inputs())

    assert len(calls) == 1 and not [e for e in events if e.type == "node_retry"]
    (failed,) = [e for e in events if e.type == "node_failed"]
    assert (failed.cause.type, failed.cause.msg, failed.cause.loc, failed.cause.ctx) == (
        "execution_failed",
        "The node raised KeyError. Its developer can find the details in the conductor log. It isn't retried: only an"
        " ExternalError, or a class in Policy(retry_on=), is.",
        ("n",),
        {"error": "KeyError"},
    )
    assert "secret" not in json.dumps([e.model_dump(mode="json") for e in events])
    assert "the secret" in caplog.text  # the error's text goes to the log, with its traceback
    assert events[-1].run.status == "failed" and events[-1].run.cause == failed.cause


@pytest.mark.parametrize("concurrency", [1, 2])
def test_a_node_error_a_wrong_output_and_an_ask_are_never_retried_whatever_retry_on_names(
    concurrency,
):
    calls: list[str] = []
    policy = Policy(retries=3, retry_delay=0.01, retry_on=(BaseException,), concurrency=concurrency)

    @node("own", title="Own", description="For a test.", policy=policy)
    def own(text: str = "") -> str:
        calls.append("own")
        raise NodeError("The document could not be read.", type="unreadable")

    @node("wrong", title="Wrong", description="For a test.", policy=policy)
    def wrong(text: str = "") -> int:
        calls.append("wrong")
        return "not a number"  # type: ignore[return-value]

    @node("asks", title="Asks", description="For a test.", policy=policy, asks=True)
    def asks(text: str = "") -> str:
        calls.append("asks")
        raise Ask("Which?")

    causes = [_alone(definition).run_sync().cause for definition in (own, wrong)]

    assert [c.type for c in causes] == ["unreadable", "invalid_output"] and _alone(
        asks
    ).run_sync().status == "waiting"
    assert calls == ["own", "wrong", "asks"]


def test_a_foreign_exception_named_in_retry_on_is_external_and_retries():
    calls: list[int] = []

    @node(
        "flaky",
        title="Flaky",
        description="For a test.",
        policy=Policy(retries=2, retry_delay=0.01, retry_on=(ConnectionError,)),
    )
    def flaky(text: str = "") -> str:
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("socket closed")
        return "ok"

    events = _events(_alone(flaky).with_inputs())

    retries = [e for e in events if e.type == "node_retry"]
    assert len(calls) == 3 and [(e.attempt, e.retries, e.loc[0]) for e in retries] == [
        (1, 2, "n"),
        (2, 2, "n"),
    ]
    assert (
        retries[0].cause.type == "external_failed"
        and retries[0].cause.msg == "A call to an outside service failed."
    )
    assert events[-1].run.outputs == {"result": "ok"}


def test_an_exhausted_external_failure_is_external_failed_without_its_text():
    calls: list[int] = []

    @node(
        "down",
        title="Down",
        description="For a test.",
        policy=Policy(retries=2, retry_delay=0.01, retry_on=(ConnectionError,)),
    )
    def down(text: str = "") -> str:
        calls.append(1)
        raise ConnectionError("socket closed")

    run = _alone(down).run_sync()

    assert len(calls) == 3 and run.status == "failed"
    assert (run.cause.type, run.cause.msg) == (
        "external_failed",
        "A call to an outside service failed.",
    )


@node("double", title="Double", description="For a test.")
def _double(n: int) -> int:
    return 2 * n


def _runs_another_graph(given: Mapping[str, Any], policy: Policy) -> FunctionDefinition:
    """Returns a node whose function runs a graph of ``double`` with ``given``, and lets its ``InvalidCallError``
    escape."""
    inner = Graph.compile(make_graph(_double), registry_of(_double))

    @node("outer", title="Outer", description="For a test.", policy=policy)
    def outer(text: str = "") -> int:
        return inner.run_sync(given).outputs["result"]  # type: ignore[no-any-return]

    return outer


@pytest.mark.parametrize("concurrency", [1, 2])
@pytest.mark.parametrize(
    "given", [{"n": "many"}, {"n": "many", "colour": "red"}], ids=["one problem", "two problems"]
)
def test_an_invalid_call_error_the_node_lets_escape_is_its_own_failure_not_a_refusal(
    given, concurrency
):
    """An ``InvalidCallError`` that a node lets escape is the node's own failure, not a refusal of the run.

    The node's code called ``graph.run`` wrongly. That is a bug in the node, so the run fails with
    ``execution_failed``, however many problems the error has.
    """
    run = _alone(_runs_another_graph(given, Policy(concurrency=concurrency))).run_sync()

    assert (run.status, run.cause.type, run.cause.loc, run.cause.ctx) == (
        "failed",
        "execution_failed",
        ("n",),
        {"error": "InvalidCallError"},
    )


def test_an_invalid_call_error_the_node_raises_is_retried_when_retry_on_names_value_error():
    """An ``InvalidCallError`` from a node's code is retried when ``retry_on`` names ``ValueError``.

    ``InvalidCallError`` is a ``ValueError``. So it is retried like any other exception that ``retry_on`` names.
    """
    calls: list[int] = []
    outer = _runs_another_graph({"n": "many"}, Policy())

    @node(
        "counted",
        title="Counted",
        description="For a test.",
        policy=Policy(retries=2, retry_delay=0.01, retry_on=(ValueError,)),
    )
    def counted(text: str = "") -> int:
        calls.append(1)
        return outer.function(text)  # type: ignore[no-any-return]

    run = _alone(counted).run_sync()

    assert len(calls) == 3 and (run.status, run.cause.type) == ("failed", "external_failed")


def test_an_external_failure_the_node_raised_retries_and_keeps_its_message():
    """An ``ExternalError`` is retried, and keeps the message the node wrote.

    A node raises ``ExternalError`` when something outside it failed, like a service that is down. The message the
    node wrote is what people read.
    """
    calls: list[int] = []

    @node(
        "bank", title="Bank", description="For a test.", policy=Policy(retries=1, retry_delay=0.01)
    )
    def bank(text: str = "") -> str:
        calls.append(1)
        raise ExternalError("Nationalbanken svarede ikke.")

    run = _alone(bank).run_sync()

    assert len(calls) == 2
    assert (run.cause.type, run.cause.msg) == ("external_failed", "Nationalbanken svarede ikke.")


def test_a_node_error_runs_once_and_keeps_its_message_code_and_ctx():
    calls: list[int] = []

    @node(
        "strict",
        title="Strict",
        description="For a test.",
        policy=Policy(retries=3, retry_delay=0.01),
    )
    def strict(text: str = "") -> str:
        calls.append(1)
        raise NodeError("Dokumentet kunne ikke læses.", type="unreadable", ctx={"pages": 0})

    events = _events(_alone(strict).with_inputs())

    (failed,) = [e for e in events if e.type == "node_failed"]
    assert len(calls) == 1
    assert failed.cause.model_dump(mode="json") == {
        "type": "unreadable",
        "loc": ["n"],
        "msg": "Dokumentet kunne ikke læses.",
        "ctx": {"pages": 0},
    }


_FAILURES = ProblemCatalogue()


@_FAILURES.problem
def unreadable(*, pages: int) -> str:
    """A document has no page that can be read.

    Args:
        pages: How many pages could be read.
    """
    return f"The document could not be read: {pages} pages."


@_FAILURES.problem
def unreadable_page(page: int, /) -> str:
    """A page of a document can't be read, with the page as its ``loc``.

    Args:
        page: The page.
    """
    return f"Page {page} could not be read."


@pytest.mark.parametrize("error_class", [NodeError, ExternalError])
def test_a_node_error_made_from_a_declared_problem_fails_the_call_with_that_problem(
    error_class: type[NodeError],
) -> None:
    """A node package raises its declared kinds as they are, so a call's cause is the kind's type, message and ctx.

    ``ExternalError.from_problem`` makes an ``ExternalError``, which is retried.
    """
    calls: list[int] = []

    @node(
        "read", title="Read", description="For a test.", policy=Policy(retries=1, retry_delay=0.01)
    )
    def read(path: str = "") -> str:
        calls.append(1)
        raise error_class.from_problem(unreadable(pages=0))

    run = _alone(read).run_sync()

    assert type(error_class.from_problem(unreadable(pages=0))) is error_class
    assert len(calls) == (2 if error_class is ExternalError else 1)
    assert run.cause is not None
    assert run.cause.model_dump(mode="json") == {
        "type": "unreadable",
        "loc": ["n"],
        "msg": "The document could not be read: 0 pages.",
        "ctx": {"pages": 0},
    }


def test_a_problem_with_a_loc_is_refused_as_a_node_error_since_conductor_fills_in_the_calls() -> (
    None
):
    with pytest.raises(TypeError, match="unreadable_page: a node's problem has no loc"):
        NodeError.from_problem(unreadable_page(3))


@pytest.mark.parametrize("ctx", [{"handle": object()}, {"pages": {1, 2}}, {"pages": (1, 2)}])
def test_a_node_error_whose_ctx_has_no_json_form_is_refused_where_the_node_raises_it_so_the_run_still_saves(
    ctx: dict[str, Any],
) -> None:
    @node("read", title="Read", description="For a test.")
    def read(path: str = "") -> str:
        raise NodeError("The document could not be read.", type="unreadable", ctx=ctx)

    with pytest.raises(ValidationError):
        NodeError("The document could not be read.", ctx=ctx)
    with pytest.raises(ValidationError):
        ExternalError("The service did not answer.", ctx=ctx)

    events = _events(_alone(read).with_inputs())
    run = _alone(read).run_sync()

    assert (run.status, run.cause.type, run.cause.loc) == ("failed", "execution_failed", ("n",))
    assert json.loads(run.to_json())["ended_early"]["cause"]["ctx"] == {"error": "ValidationError"}
    assert [json.loads(event.model_dump_json())["type"] for event in events][-2:] == [
        "node_failed",
        "run_end",
    ]


def test_a_validation_error_the_node_raised_is_never_retried():
    calls: list[int] = []

    class Strict(BaseModel):
        n: int

    @node(
        "parse",
        title="Parse",
        description="For a test.",
        policy=Policy(retries=3, retry_delay=0.01),
    )
    def parse(text: str = "") -> int:
        calls.append(1)
        return Strict.model_validate({"n": text}).n

    run = _alone(parse, text="not a number").run_sync()

    assert len(calls) == 1 and (run.cause.type, run.cause.ctx) == (
        "execution_failed",
        {"error": "ValidationError"},
    )


@pytest.mark.parametrize("threaded", [False, True], ids=["inline", "on-a-thread"])
@pytest.mark.parametrize("checked", ["input", "output"])
def test_an_exception_from_a_type_s_own_validator_fails_that_call_and_keeps_the_others(
    checked: str, threaded: bool
):
    """A type's validator that raises something other than a ``ValueError`` fails the one call it checks, as the
    node's own exception would. The run ends ``failed`` and keeps every other call, so resuming makes none of them
    again."""
    calls: list[str] = []
    broken = {"on": True}

    def picky(line: str) -> str:
        if line == "bad" and broken["on"]:
            raise KeyError(line)
        return line

    Picky = Annotated[str, AfterValidator(picky)]
    policy = Policy(concurrency=2) if threaded else Policy()

    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[Any]:
        return text.split(",")

    if checked == "input":

        @node("check", title="Check", description="For a test.", policy=policy)
        def check(line: Picky) -> str:
            calls.append(line)
            return line
    else:

        @node("check", title="Check", description="For a test.", policy=policy)
        def check(line: str) -> Picky:
            calls.append(line)
            return line

    graph = Graph.compile(
        make_graph(lines, check, constants={"lines.text": "a,b,bad,c"}),
        registry_of(lines, check),
    )
    events = _events(graph.with_inputs())
    calls.clear()
    failed = graph.run_sync()
    made_first = [line for line in calls if line != "bad"]
    again = failed.resume_sync()
    broken["on"] = False
    resumed = Run.from_json(again.to_json(), graph).resume_sync()

    assert events[-1].type == "run_end" and events[-1].run.status == "failed"
    assert (failed.status, failed.cause.type, failed.cause.loc, failed.cause.ctx) == (
        "failed",
        "execution_failed",
        ("check", 2),
        {"error": "KeyError"},
    )
    assert (again.status, again.cause.loc) == ("failed", ("check", 2))
    assert resumed.status == "complete"
    assert resumed.results["check"]["result"] == ["a", "b", "bad", "c"]
    assert made_first and all(calls.count(line) == 1 for line in "abc")


def test_a_policy_out_of_bounds_or_of_another_type_is_refused():
    nan, inf = float("nan"), float("inf")
    for wrong in (
        {"concurrency": 0},
        {"retries": -1},
        {"retries": 1.5},
        {"retry_delay": -1},
        {"attempt_timeout": 0},
        {"attempt_timeout": nan},
        {"attempt_timeout": inf},
        {"retry_delay": nan},
        {"retry_delay": inf},
        {"retry_delay": 1e10},
        {"attempt_timeout": 1e10},
        {"retries": True},
        {"retries": "2"},
        {"concurrency": 1.0},
        {"retry_delay": "1"},
        {"reuse_when_inputs_match": 1},
    ):
        with pytest.raises(ValidationError):
            Policy(**wrong)
    assert (
        Policy(retry_delay=2, attempt_timeout=5).attempt_timeout == 5
    )  # a whole number of seconds is a number


def test_a_keyword_a_policy_does_not_have_is_refused():
    """A misspelt setting raises, as Param, Ask and @node do, instead of leaving a node without it."""
    for wrong in ({"timeout": 0.2}, {"retry": 3}, {"max_retries": 5}):
        with pytest.raises(ValidationError, match="Unexpected keyword argument"):
            Policy(**wrong)


def test_a_failed_call_is_logged_at_its_place_as_the_runs_cause_names_it(caplog):
    """A call in no loop is logged by its node alone, and a call in a loop with the item's number."""

    @node("half")
    def half(n: int) -> int:
        return 10 // n

    registry = registry_of(half)
    once = Graph.compile(make_graph(half), registry)
    looped = Graph.compile(
        {
            "inputs": {"n": {"type": "Series[int]"}},
            "nodes": {"half": {"node": "half", "inputs": {"n": {"graph_input": "n"}}}},
        },
        registry,
    )

    with caplog.at_level(logging.ERROR, logger="conductor"):
        once.run_sync({"n": 0})
        looped.run_sync({"n": [1, 2, 0]})

    assert [record.getMessage() for record in caplog.records] == [
        "node 'half' failed",
        "node 'half@2' failed",
    ]


@pytest.mark.parametrize("listened", [False, True])
def test_a_retried_failure_is_logged_whether_or_not_the_run_is_streamed(listened: bool, caplog):
    """One scheduler, with or without a listener: the failure a retry follows goes to the log either way, as a
    warning that counts the attempts and says when the next is due."""
    tries: list[int] = []

    @node(
        "bank",
        title="Bank",
        description="For a test.",
        policy=Policy(retries=1, retry_delay=0, retry_on=(ConnectionError,)),
    )
    def bank(n: int) -> int:
        tries.append(n)
        if len(tries) == 1:
            raise ConnectionError("the bank is down")
        return n

    prepared = Graph.compile(make_graph(bank), registry_of(bank)).with_inputs({"n": 1})

    async def streamed() -> Any:
        return [event async for event in prepared.stream()][-1].run

    with caplog.at_level(logging.WARNING, logger="conductor"):
        run = asyncio.run(streamed()) if listened else prepared.resume_sync()

    (record,) = caplog.records
    assert run.status == "complete" and "the bank is down" in caplog.text
    # the attempt that is retried reads as a warning that says so, not as the call's end
    assert record.levelname == "WARNING" and record.getMessage().endswith(
        "on attempt 1 of 2; the next attempt is due in 0.0 seconds"
    )


def test_more_than_a_thousand_retries_with_no_delay_keep_retrying_until_the_call_succeeds():
    """The delay doubles at each retry. From the 1025th, two to that power is past what a float holds, and the delay
    stops growing at ``LONGEST_WAIT``, so the run goes on."""
    tries: list[int] = []

    @node(
        "poll", title="Poll", description="For a test.", policy=Policy(retries=2000, retry_delay=0)
    )
    def poll(n: int) -> int:
        tries.append(n)
        if len(tries) <= 1100:
            raise ExternalError("not yet")
        return len(tries)

    run = Graph.compile(make_graph(poll), registry_of(poll)).run_sync({"n": 1})

    assert (run.status, run.outputs) == ("complete", {"result": 1101})


def test_a_failed_item_is_retried_alone():
    """A node that runs per item retries only the item that failed. The items that completed aren't run again."""
    calls: list[str] = []

    @node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    @node(
        "flaky-on-b",
        title="Flaky on b",
        description="For a test.",
        policy=Policy(retries=2, retry_delay=0.01),
    )
    def flaky_on_b(text: str) -> str:
        calls.append(text)
        if text == "b" and calls.count("b") == 1:
            raise ExternalError("transient")
        return text.upper()

    graph = Graph.compile(
        make_graph(split, flaky_on_b, constants={"split.text": "a,b,c"}),
        registry_of(split, flaky_on_b),
    )

    assert graph.run_sync().results["flaky-on-b"]["result"] == ["A", "B", "C"]
    assert sorted(calls) == ["a", "b", "b", "c"]


def test_a_flaky_node_in_one_branch_retries_while_the_other_branch_completes():
    calls = {"a": 0, "b": 0}

    @node(
        "flaky-a",
        title="Flaky a",
        description="For a test.",
        policy=Policy(retries=2, retry_delay=0.01),
    )
    def flaky_a(text: str) -> str:
        calls["a"] += 1
        if calls["a"] == 1:
            raise ExternalError("first try")
        return f"A:{text}"

    @node("fast-b", title="Fast b", description="For a test.")
    def fast_b(text: str) -> str:
        calls["b"] += 1
        return f"B:{text}"

    @node("join-two", title="Join two", description="For a test.")
    def join_two(a: str, b: str) -> str:
        return f"{a}+{b}"

    record = _record(
        {"n1": flaky_a, "n2": fast_b, "n3": join_two},
        [("n1.result", "n3.a"), ("n2.result", "n3.b")],
        constants={"n1.text": "x", "n2.text": "y"},
    )
    graph = Graph.compile(record, registry_of(flaky_a, fast_b, join_two))

    assert graph.run_sync().outputs == {"result": "A:x+B:y"}
    assert calls == {"a": 2, "b": 1}


def test_a_run_that_failed_resumes_from_its_json_calling_only_what_had_not_finished():
    calls: list[str] = []
    broken = {"on": True}

    @node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    @node("mail", title="Mail", description="For a test.")
    def mail(to: str) -> str:
        calls.append(to)
        if to == "b" and broken["on"]:
            raise ValueError("smtp down")
        return f"sent {to}"

    graph = Graph.compile(
        make_graph(split, mail, constants={"split.text": "a,b,c"}), registry_of(split, mail)
    )
    failed = graph.run_sync()
    broken["on"] = False
    resumed = Run.from_json(failed.to_json(), graph).resume_sync()

    assert failed.status == "failed" and failed.cause.loc == ("mail", 1)
    assert resumed.results["mail"]["result"] == ["sent a", "sent b", "sent c"]
    assert calls.count("a") == 1 and calls.count("b") == 2


def test_a_run_handed_back_keeps_the_calls_it_finished_and_resume_calls_none_of_them_again():
    calls: list[str] = []

    @node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    @node("count-calls", title="Count calls", description="For a test.")
    def count_calls(text: str) -> str:
        calls.append(text)
        return text

    graph = Graph.compile(
        make_graph(split, count_calls, constants={"split.text": "a,b,c,d"}),
        registry_of(split, count_calls),
    )

    async def hand_back_after_two() -> Any:
        hand_back = AsyncioEvent()
        last = None
        async for event in graph.with_inputs().stream(hand_back=hand_back):
            if len(calls) >= 2:
                hand_back.set()
            last = event
        return last.run  # type: ignore[union-attr]

    stopped = asyncio.run(hand_back_after_two())
    finished = Run.from_json(stopped.to_json(), graph).resume_sync()

    assert finished.results["count-calls"]["result"] == ["a", "b", "c", "d"]
    assert sorted(calls) == ["a", "b", "c", "d"]


# -- running again ----------------------------------------------------------------


def _mails() -> tuple[Any, list[str]]:
    """Returns a graph that mails each address of a list, and the list of mails it sends."""
    sent: list[str] = []

    @node("mail", title="Mail", description="For a test.")
    def mail(to: str) -> str:
        sent.append(to)
        return f"sent {to}"

    @node("confirm", title="Confirm", description="For a test.")
    def confirm(receipt: str) -> str:
        sent.append(f"confirm {receipt}")
        return receipt.upper()

    graph = Graph.compile(
        _record(
            {"each": _each, "mail": mail, "confirm": confirm},
            [("each.result", "mail.to"), ("mail.result", "confirm.receipt")],
        ),
        registry_of(_each, mail, confirm),
    )
    return graph, sent


def test_a_changed_item_is_called_again_at_every_downstream_node_and_nothing_else_is():
    graph, sent = _mails()
    first = graph.run_sync({"items": ["ida", "bo", "al"]})
    sent.clear()

    again = first.again_sync({"items": ["ida", "bob", "al"]})

    assert sent == ["bob", "confirm sent bob"]
    assert again.results["confirm"]["result"] == ["SENT IDA", "SENT BOB", "SENT AL"]


def test_an_item_inserted_first_or_a_duplicate_taken_out_reuses_the_other_items():
    graph, sent = _mails()
    first = graph.run_sync({"items": ["ida", "ida", "bo"]})
    sent.clear()

    assert first.again_sync({"items": ["eva", "ida", "bo"]}).results["mail"]["result"] == [
        "sent eva",
        "sent ida",
        "sent bo",
    ]
    assert sent == ["eva", "confirm sent eva"]
    sent.clear()
    first.again_sync({"items": ["ida", "bo"]})
    assert sent == []


def test_a_run_with_changed_inputs_streams_and_a_node_entirely_reused_says_how_much():
    graph, sent = _mails()
    first = graph.run_sync({"items": ["ida", "bo"]})
    sent.clear()

    events = _events(first.with_inputs({"items": ["ida", "bo", "al"]}))

    completed = {e.loc[0]: e.reused for e in events if e.type == "node_complete"}
    assert sent == ["al", "confirm sent al"] and completed == {"each": 0, "mail": 2, "confirm": 2}
    assert events[-1].run.results["confirm"]["result"] == ["SENT IDA", "SENT BO", "SENT AL"]


def test_a_series_input_reordered_is_called_again_and_one_unchanged_is_reused():
    calls: list[list[str]] = []

    @node("join-texts", title="Join texts", description="For a test.")
    def join_texts(texts: Series[str]) -> str:
        calls.append(list(texts))
        return "+".join(texts)

    graph = Graph.compile(_record({"j": join_texts}), registry_of(join_texts))
    first = graph.run_sync({"texts": ["a", "b"]})

    first.again_sync({"texts": ["a", "b"]})
    first.again_sync({"texts": ["b", "a"]})

    assert calls == [["a", "b"], ["b", "a"]]


def test_a_dict_given_again_in_another_key_order_is_reused():
    calls: list[Any] = []

    @node("take-mapping", title="Take mapping", description="For a test.")
    def take_mapping(value: dict[str, Any] | None) -> int:
        calls.append(value)
        return 1

    graph = Graph.compile(_record({"t": take_mapping}), registry_of(take_mapping))
    first = Run.from_json(graph.run_sync({"value": {"a": 1, "b": 2}}).to_json(), graph)
    first.again_sync({"value": {"b": 2, "a": 1}})

    assert calls == [{"a": 1, "b": 2}]


def test_values_that_compare_equal_but_differ_in_type_are_never_reused_for_each_other():
    calls: list[Any] = []

    @node("echo-any", title="Echo any", description="For a test.")
    def echo_any(value: Any) -> str:
        calls.append(value)
        return repr(value)

    graph = Graph.compile(_record({"e": echo_any}), registry_of(echo_any))
    run = graph.run_sync({"value": 1})
    for value in (1, "1", True, 1.0, [1], {"a": 1}):
        run = run.again_sync({"value": value})

    assert calls == [1, "1", True, 1.0, [1], {"a": 1}]


def test_a_value_with_no_json_form_is_called_again_and_never_fails_the_run():
    calls: list[Any] = []

    @host_type("Opaque", title="Opaque")
    class Opaque:
        """A host's value pydantic carries but has no JSON form for."""

        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
            from pydantic_core import core_schema

            return core_schema.is_instance_schema(cls)

    @node("make", title="Make", description="For a test.")
    def make(text: str) -> Opaque:
        return Opaque()

    @node("use", title="Use", description="For a test.")
    def use(thing: Opaque) -> str:
        calls.append(thing)
        return "used"

    graph = Graph.compile(make_graph(make, use), registry_of(make, use))
    first = graph.run_sync({"text": "a"})
    again = first.again_sync({"text": "a"})

    assert again.status == "complete" and again.outputs == {"result": "used"}
    assert len(calls) == 2


class Colour:
    """A host's value pydantic can write only by its own class's schema, as pydantic-extra-types' ``Color`` is."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Colour) and other.name == self.name

    __hash__ = None  # type: ignore[assignment]

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        from pydantic_core import core_schema

        from_text = core_schema.no_info_after_validator_function(cls, core_schema.str_schema())
        return core_schema.json_or_python_schema(
            json_schema=from_text,
            python_schema=core_schema.union_schema(
                [core_schema.is_instance_schema(cls), from_text]
            ),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda colour: colour.name
            ),
        )


host_type("Colour", title="Colour")(Colour)


def test_a_value_written_by_its_own_class_is_hashed_by_it_and_reused():
    """A call's arguments are written by their class's own schema to be hashed, as a value is written everywhere
    else, so a call given a ``Colour`` again is reused, and an asking call's id ends with its fingerprint."""
    calls: list[str] = []

    @node("paint", title="Paint", description="For a test.")
    def paint(colour: Colour) -> str:
        calls.append(colour.name)
        return colour.name

    @node("pick-shade", title="Pick shade", description="For a test.", asks=True)
    def pick_shade(colour: Colour) -> str:
        raise Ask("Which shade?")

    graph = Graph.compile(_record({"p": paint}), registry_of(paint))
    first = Run.from_json(graph.run_sync({"colour": "red"}).to_json(), graph)
    first.again_sync({"colour": "red"})
    first.again_sync({"colour": "blue"})
    asking = Graph.compile(_record({"s": pick_shade}), registry_of(pick_shade)).run_sync(
        {"colour": "red"}
    )

    assert calls == ["red", "blue"]
    assert graph.run_sync({"colour": "red"}).outputs == {"result": "red"}
    assert asking.waiting[0].inputs == {"colour": "red"}
    assert "~" in asking.waiting[0].id


def test_an_answer_stays_with_its_item_when_an_item_is_inserted_first_and_an_edited_item_asks_again():
    run = _approvals().run_sync({"items": ["ida", "bo"]})
    run = run.with_answers("a@0", True).with_answers("a@1", False).resume_sync()

    moved = run.again_sync({"items": ["eva", "ida", "bo"]})
    edited = run.again_sync({"items": ["ida", "bob"]})

    assert [place(w) for w in moved.waiting] == ["a@0"] and moved.results["a"]["result"] == [
        None,
        True,
        False,
    ]
    assert [w.inputs["name"] for w in edited.waiting] == ["bob"] and edited.results["a"][
        "result"
    ] == [True, None]


def test_a_table_output_reads_back_by_its_own_column_types_whatever_graphs_came_before():
    """Each table output checks its own columns.

    A graph that was compiled and freed earlier never passes its column types on to another.
    """
    import weakref
    from datetime import date
    from typing import TypedDict

    import polars as pl

    class Dated(TypedDict):
        v: date

    class Texts(TypedDict):
        v: str

    def outs(kind: str) -> dict[str, Any]:
        from conductor import Table

        return {"result": Table[Dated] if kind == "date" else Table[Texts]}

    @node("mk", title="Mk", description="For a test.", compute_outputs=outs)
    def mk(kind: str) -> dict[str, Any]:
        return {
            "result": pl.DataFrame({"v": [date(2020, 1, 1)] if kind == "date" else ["2020-01-01"]})
        }

    registry = registry_of(mk)
    for i in range(60):
        kind = "date" if i % 2 == 0 else "str"
        graph = Graph.compile(
            {"nodes": {"m": {"node": "mk", "inputs": {"kind": {"constant": kind}}}}},
            registry,
        )
        value = Run.from_json(graph.run_sync().to_json(), graph).results["m"]["result"]["v"][0]
        assert isinstance(value, date) == (kind == "date"), (i, value)
        freed = weakref.ref(graph)
        del graph
        assert freed() is None, i  # freed at once, so the next graph can get the same id


# -- what again reuses, item by item -----------------------------------------------------------


@node("docs", title="Docs", description="For a test.")
def _docs(text: str) -> Series[str]:
    return text.split("|") if text else []


class _Line(TypedDict):
    word: str


@node("line-records", title="Line records", description="For a test.")
def _line_records(table: Table[_Line]) -> Series[_Line]:
    return table.to_dicts()


def test_a_document_inserted_first_is_the_only_one_read_and_the_others_lines_move_with_them():
    read: list[str] = []
    upper_calls: list[str] = []

    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Table[_Line]:
        read.append(text)
        return pl.DataFrame({"word": text.split(",")})

    @node("shout", title="Shout", description="For a test.")
    def shout(word: str) -> str:
        upper_calls.append(word)
        return word.upper()

    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "d": {"node": "docs", "inputs": {"text": {"graph_input": "text"}}},
                "l": {
                    "node": "lines",
                    "inputs": {"text": {"sources": [{"node": "d", "output": "result"}]}},
                },
                "r": {
                    "node": "line-records",
                    "inputs": {"table": {"sources": [{"node": "l", "output": "result"}]}},
                },
                "s": {
                    "node": "shout",
                    "inputs": {
                        "word": {"sources": [{"node": "r", "output": "result", "field": "word"}]}
                    },
                },
            },
        },
        registry_of(_docs, lines, _line_records, shout),
    )
    first = graph.run_sync({"text": "a,b|c"})
    read.clear()
    upper_calls.clear()

    again = first.again_sync({"text": "x|a,b|c"})

    assert read == ["x"] and upper_calls == ["x"]
    assert again.results["s"]["result"] == [["X"], ["A", "B"], ["C"]]


def _filtered(threshold_default: int = 2) -> tuple[Any, list[str], list[str]]:
    """Returns a graph that reads CSV text into a table, and keeps the rows older than a ``min`` the caller gives.

    A last node joins the names that are left into one text. Also returns the lists of calls of the filter and of
    that last node.
    """
    filtered: list[str] = []
    counted: list[str] = []

    class Row(TypedDict):
        name: str
        age: int

    @node("read-rows", title="Read rows", description="For a test.")
    def read_rows(text: str) -> Table[Row]:
        return pl.read_csv(StringIO(text))

    @node("threshold", title="Threshold", description="For a test.")
    def threshold(min: int = threshold_default) -> int:
        return min

    @node("older-than", title="Older than", description="For a test.")
    def older_than(rows: pl.DataFrame, min: int) -> Table[Row]:
        filtered.append("called")
        return rows.filter(pl.col("age") > min)

    @node("names", title="Names", description="For a test.")
    def names(rows: pl.DataFrame) -> str:
        counted.append("called")
        return ",".join(rows["name"])

    graph = Graph.compile(
        make_graph(
            ("r", read_rows),
            ("t", threshold),
            ("f", older_than),
            ("n", names),
            edges=[("r.result", "f.rows"), ("t.result", "f.min"), ("f.result", "n.rows")],
            defaults={"t.min": threshold_default},
        ),
        registry_of(read_rows, threshold, older_than, names),
    )
    return graph, filtered, counted


def test_a_row_the_filter_drops_inserted_first_leaves_the_reader_of_the_filtered_table_uncalled():
    graph, filtered, counted = _filtered()
    first = graph.run_sync({"text": "name,age\nida,30\nbo,40\n"})
    filtered.clear()
    counted.clear()

    again = first.again_sync({"text": "name,age\neva,1\nida,30\nbo,40\n"})

    assert filtered == ["called"] and counted == []
    assert again.outputs == {"result": "ida,bo"}


def test_equal_tables_from_two_filter_settings_reuse_the_downstream_reader():
    graph, filtered, counted = _filtered()
    first = graph.run_sync({"text": "name,age\nida,30\nbo,40\n", "min": 2})
    counted.clear()

    again = first.again_sync({"min": 10})

    assert filtered == ["called", "called"] and counted == []
    assert again.outputs == {"result": "ida,bo"}


def test_a_reused_series_and_items_called_afresh_line_up_item_by_item_after_a_document_is_inserted_first():
    @node("words", title="Words", description="For a test.")
    def words(text: str) -> Series[str]:
        return text.split(",")

    @node(
        "stamp",
        title="Stamp",
        description="For a test.",
        policy=Policy(reuse_when_inputs_match=False),
    )
    def stamp(word: str) -> str:
        return f"<{word}>"

    @node("show", title="Show", description="For a test.")
    def show(words: Series[str], stamps: Series[str]) -> str:
        return ";".join(f"{w}={s}" for w, s in zip(words, stamps, strict=True))

    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "d": {"node": "docs", "inputs": {"text": {"graph_input": "text"}}},
                "w": {
                    "node": "words",
                    "inputs": {"text": {"sources": [{"node": "d", "output": "result"}]}},
                },
                "t": {
                    "node": "stamp",
                    "inputs": {"word": {"sources": [{"node": "w", "output": "result"}]}},
                },
                "s": {
                    "node": "show",
                    "inputs": {
                        "words": {"sources": [{"node": "w", "output": "result"}]},
                        "stamps": {"sources": [{"node": "t", "output": "result"}]},
                    },
                },
            },
        },
        registry_of(_docs, words, stamp, show),
    )
    first = graph.run_sync({"text": "a,b|c"})

    again = first.again_sync({"text": "x,y,z|a,b|c"})

    assert first.results["s"]["result"] == ["a=<a>;b=<b>", "c=<c>"]
    assert again.results["s"]["result"] == ["x=<x>;y=<y>;z=<z>", "a=<a>;b=<b>", "c=<c>"]


@pytest.mark.parametrize("rows", ["a,b", "a,b,c,d", "x,y,z"], ids=["fewer", "more", "same-count"])
def test_again_with_changed_items_upstream_of_a_subgraph_gives_its_inner_constant_node_to_every_item(
    rows,
):
    @node("label", title="Label", description="For a test.")
    def label(prefix: str) -> str:
        return prefix + ":"

    @node("pair", title="Pair", description="For a test.")
    def pair(text: str, tag: str) -> str:
        return tag + text

    @node("same", title="Same", description="For a test.")
    def same(text: str) -> str:
        return text

    inner = subgraph(
        "tagged",
        GraphRecord.model_validate(
            {
                "inputs": {"text": {}},
                "nodes": {
                    "same": {"node": "same", "inputs": {"text": {"graph_input": "text"}}},
                    "label": {"node": "label", "inputs": {"prefix": {"constant": "p"}}},
                    "pair": {
                        "node": "pair",
                        "inputs": {
                            "text": {"sources": [{"node": "same", "output": "result"}]},
                            "tag": {"sources": [{"node": "label", "output": "result"}]},
                        },
                    },
                },
                "outputs": {"result": {"node": "pair", "output": "result"}},
            }
        ),
        title="Tagged",
        description="For a test.",
    )
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "d": {"node": "docs", "inputs": {"text": {"graph_input": "text"}}},
                "t": {
                    "node": "tagged",
                    "inputs": {"text": {"sources": [{"node": "d", "output": "result"}]}},
                },
            },
        },
        registry_of(_docs, same, label, pair, inner),
    )
    first = graph.run_sync({"text": "a|b|c"})

    again = first.again_sync({"text": rows.replace(",", "|")})
    direct = graph.run_sync({"text": rows.replace(",", "|")})

    assert again.status == "complete" and again.results == direct.results
    assert again.results["t"]["result"] == [f"p:{r}" for r in rows.split(",")]


def test_an_input_given_again_overrides_the_first_value_and_the_previous_run_is_unchanged():
    graph, sent = _mails()
    first = graph.run_sync({"items": ["ida"]})

    prepared = first.with_inputs({"items": ["bo"]})
    again = prepared.resume_sync()

    assert "items" in graph.inputs
    assert first.inputs != prepared.inputs and first.results["mail"]["result"] == ["sent ida"]
    assert again.results["mail"]["result"] == ["sent bo"]


def _csv_mails() -> tuple[Any, list[str]]:
    """Returns a graph that sends a ``body`` (by default ``hej``) to each email in a CSV of names and emails.

    Also returns the list of mails it sends.
    """
    sent: list[str] = []

    class Person(TypedDict):
        name: str
        email: str

    @node("read-people", title="Read people", description="For a test.")
    def read_people(text: str) -> Table[Person]:
        return pl.read_csv(StringIO(text))

    @node("people", title="People", description="For a test.")
    def people(table: Table[Person]) -> Series[Person]:
        return table.to_dicts()

    @node("body", title="Body text", description="For a test.")
    def body_text(body: str = "hej") -> str:
        return body

    @node("send-body", title="Send body", description="For a test.")
    def send_body(email: str, body: str) -> str:
        sent.append(email)
        return f"{body} {email}"

    graph = Graph.compile(
        {
            "inputs": {"text": {}, "body": {"default": "hej"}},
            "nodes": {
                "r": {"node": "read-people", "inputs": {"text": {"graph_input": "text"}}},
                "p": {
                    "node": "people",
                    "inputs": {"table": {"sources": [{"node": "r", "output": "result"}]}},
                },
                "b": {
                    "node": "body",
                    "inputs": {"body": {"graph_input": "body"}},
                },
                "m": {
                    "node": "send-body",
                    "inputs": {
                        "email": {"sources": [{"node": "p", "output": "result", "field": "email"}]},
                        "body": {"sources": [{"node": "b", "output": "result"}]},
                    },
                },
            },
        },
        registry_of(read_people, people, body_text, send_body),
    )
    return graph, sent


def test_a_sorted_csv_or_an_edit_to_a_column_nothing_reads_sends_no_mail_and_a_changed_body_sends_every_one():
    graph, sent = _csv_mails()
    first = graph.run_sync({"text": "name,email\nida,i@a.dk\nbo,b@a.dk\n"})
    sent.clear()

    sorted_ = first.again_sync({"text": "name,email\nbo,b@a.dk\nida,i@a.dk\n"})
    renamed = first.again_sync({"text": "name,email\nIda,i@a.dk\nBo,b@a.dk\n"})
    assert sent == []
    assert sorted_.results["m"]["result"] == ["hej b@a.dk", "hej i@a.dk"]
    assert renamed.results["m"]["result"] == ["hej i@a.dk", "hej b@a.dk"]

    new_body = first.again_sync({"body": "hi"})

    assert sent == ["i@a.dk", "b@a.dk"] and new_body.results["m"]["result"] == [
        "hi i@a.dk",
        "hi b@a.dk",
    ]


def test_a_document_inserted_first_in_a_nested_loop_calls_only_its_own_items():
    calls: list[str] = []

    @node("words", title="Words", description="For a test.")
    def words(text: str) -> Series[str]:
        return text.split(",")

    @node("shout", title="Shout", description="For a test.")
    def shout(text: str) -> str:
        calls.append(text)
        return text.upper()

    graph = Graph.compile(make_graph(_docs, words, shout), registry_of(_docs, words, shout))
    first = graph.run_sync({"text": "a,b|c"})
    calls.clear()

    again = first.again_sync({"text": "x,y|a,b|c"})

    assert calls == ["x", "y"]
    assert again.results["shout"]["result"] == [["X", "Y"], ["A", "B"], ["C"]]


def _approvals() -> Any:
    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        raise Ask(f"Approve {name}?")

    return Graph.compile(
        _record({"each": _each, "a": approve}, [("each.result", "a.name")]),
        registry_of(_each, approve),
    )


def test_each_item_still_waiting_after_again_is_announced_on_the_stream():
    run = _approvals().run_sync({"items": ["ida", "bo"]})

    events = _events(run.with_inputs({"items": ["eva", "ida", "bo"]}))

    assert [place(e.waiting) for e in events if e.type == "node_waiting"] == ["a@0", "a@1", "a@2"]
    assert events[-1].status == "waiting"


def test_an_again_that_fails_before_it_reaches_the_old_items_still_reuses_them_on_resume():
    broken = {"on": True}
    sent: list[str] = []

    @node("mail-or-fail", title="Mail or fail", description="For a test.")
    def mail_or_fail(to: str) -> str:
        sent.append(to)
        if to == "eva" and broken["on"]:
            raise ValueError("smtp down")
        return f"sent {to}"

    graph = Graph.compile(
        _record({"each": _each, "m": mail_or_fail}, [("each.result", "m.to")]),
        registry_of(_each, mail_or_fail),
    )
    first = graph.run_sync({"items": ["ida", "bo"]})
    sent.clear()

    failed = first.again_sync({"items": ["eva", "ida", "bo"]})
    assert failed.status == "failed" and sent == ["eva"]
    broken["on"] = False
    resumed = Run.from_json(failed.to_json(), graph).resume_sync()

    assert sent == ["eva", "eva"] and resumed.results["m"]["result"] == [
        "sent eva",
        "sent ida",
        "sent bo",
    ]


def test_an_again_handed_back_before_the_node_runs_then_resumed_sends_only_the_new_mail():
    graph, sent = _mails()
    first = graph.run_sync({"items": ["ida", "bo"]})
    sent.clear()
    hand_back = AsyncioEvent()
    hand_back.set()

    stopped = _events(first.with_inputs({"items": ["ida", "bo", "al"]}), hand_back=hand_back)[
        -1
    ].run
    assert stopped.status == "running"
    resumed = Run.from_json(stopped.to_json(), graph).resume_sync()

    assert sent == ["al", "confirm sent al"] and resumed.results["confirm"]["result"] == [
        "SENT IDA",
        "SENT BO",
        "SENT AL",
    ]


def test_after_an_answered_question_again_with_one_item_added_sends_one_mail():
    sent: list[str] = []

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> str:
        raise Ask(f"Mail {name}?")

    @node("mail", title="Mail", description="For a test.")
    def mail(to: str) -> str:
        sent.append(to)
        return f"sent {to}"

    graph = Graph.compile(
        _record(
            {"each": _each, "a": approve, "m": mail},
            [("each.result", "a.name"), ("a.result", "m.to")],
        ),
        registry_of(_each, approve, mail),
    )
    run = (
        graph.run_sync({"items": ["ida", "bo"]})
        .with_answers("a@0", "ida@a.dk")
        .with_answers("a@1", "bo@a.dk")
        .resume_sync()
    )
    sent.clear()

    again = run.again_sync({"items": ["ida", "bo", "al"]})
    assert [place(w) for w in again.waiting] == ["a@2"]
    done = again.with_answers("a@2", "al@a.dk").resume_sync()

    assert sent == ["al@a.dk"] and done.results["m"]["result"] == [
        "sent ida@a.dk",
        "sent bo@a.dk",
        "sent al@a.dk",
    ]


def test_a_third_run_reuses_what_the_second_had_itself_reused():
    graph, sent = _mails()
    second = graph.run_sync({"items": ["ida", "bo"]}).again_sync({"items": ["ida", "bo", "al"]})
    sent.clear()

    third = second.again_sync({"items": ["ida", "bo", "al", "eva"]})

    assert sent == ["eva", "confirm sent eva"] and third.results["mail"]["result"][:2] == [
        "sent ida",
        "sent bo",
    ]


def test_again_handed_back_and_resumed_reuses_what_again_run_to_the_end_reuses():
    rng = Random(7)
    graph, sent = _mails()
    names = ["ida", "bo", "al", "eva", "kim"]
    items = ["ida", "bo"]
    run = graph.run_sync({"items": items})
    hand_back = AsyncioEvent()
    hand_back.set()
    for _ in range(20):
        edited = list(items)
        choice = rng.randrange(3)
        if choice == 0:
            edited.insert(rng.randrange(len(edited) + 1), rng.choice(names))
        elif choice == 1 and edited:
            edited.pop(rng.randrange(len(edited)))
        else:
            rng.shuffle(edited)
        sent.clear()
        direct = run.again_sync({"items": edited})
        direct_calls = sorted(sent)
        sent.clear()
        stopped = _events(run.with_inputs({"items": edited}), hand_back=hand_back)[-1].run
        through = Run.from_json(stopped.to_json(), graph).resume_sync()
        assert sorted(sent) == direct_calls and through.results == direct.results
        run, items = direct, edited


def test_a_call_that_returned_skipped_is_an_outcome_again_reuses_live_and_after_from_json():
    """A call that returned ``SKIPPED`` has an outcome, which ``again`` reuses like any other.

    The node after it is skipped again. This holds on the live run and on one read back from JSON.
    """
    calls: list[str] = []

    @node("only-long", title="Only long", description="For a test.")
    def only_long(text: str) -> str:
        calls.append(text)
        return text if len(text) > 2 else SKIPPED

    @node("shout", title="Shout", description="For a test.")
    def shout(text: str) -> str:
        return text.upper()

    graph = Graph.compile(
        _record(
            {"each": _each, "o": only_long, "s": shout},
            [("each.result", "o.text"), ("o.result", "s.text")],
        ),
        registry_of(_each, only_long, shout),
    )
    first = graph.run_sync({"items": ["a", "abc", "b"]})
    assert first.results["o"] == {"result": [None, "abc", None]} and first.results["s"] == {
        "result": [None, "ABC", None]
    }
    assert calls == ["a", "abc", "b"]

    events = _events(first.with_inputs())
    again = events[-1].run
    read_back_again = Run.from_json(first.to_json(), graph).again_sync()

    assert calls == ["a", "abc", "b"]
    assert [
        (e.count.finished, e.reused)
        for e in events
        if e.type == "node_complete" and e.loc == ("o",)
    ] == [(3, 3)]
    assert (
        again.results == first.results == read_back_again.results and first.none_input_calls == []
    )
    nothing_long = _events(graph.with_inputs({"items": ["a", "b"]}))
    assert [
        (e.loc, e.count.finished, e.count.skipped)
        for e in nothing_long
        if e.type == "node_complete" and e.loc != ("each",)
    ] == [
        (("o",), 2, 2),
        (("s",), 2, 2),
    ]  # every call ended with no value, whether the node was called or not


def test_a_first_run_reports_no_reuse():
    graph, _ = _mails()

    events = _events(graph.with_inputs({"items": ["ida", "bo"]}))

    assert {e.loc[0]: e.reused for e in events if e.type == "node_complete"} == {
        "each": 0,
        "mail": 0,
        "confirm": 0,
    }


def test_a_run_with_changed_inputs_not_yet_started_shows_no_results():
    graph, sent = _mails()
    first = graph.run_sync({"items": ["ida"]})
    sent.clear()

    prepared = first.with_inputs({"items": ["ida", "bo"]})

    assert prepared.status == "ready" and sent == []
    assert prepared.results == {
        "each": {"result": None},
        "mail": {"result": None},
        "confirm": {"result": None},
    }  # no series returned yet, so no results


def test_an_input_is_compared_for_reuse_as_its_type_reads_it_so_2_and_2_0_are_one_float():
    calls: list[float] = []

    @node("half", title="Half", description="For a test.")
    def half(x: float) -> float:
        calls.append(x)
        return x / 2

    graph = Graph.compile(_record({"h": half}), registry_of(half))
    first = graph.run_sync({"x": 2})

    again = first.again_sync({"x": 2.0})

    assert calls == [2.0] and again.outputs == {"result": 1.0}


def test_a_table_column_its_row_type_doesnt_name_reads_back_from_json_as_written():
    import datetime as dt
    import math

    import polars as pl
    from conductor import Table

    @node("mixed", title="Mixed", description="For a test.")
    def mixed(text: str) -> Table:
        return pl.DataFrame(
            {"when": [dt.date(2026, 1, 1)], "at": [dt.time(1, 2)], "x": [math.nan], "n": [1]}
        )

    graph = Graph.compile(_record({"m": mixed}), registry_of(mixed))
    frame = Run.from_json(graph.run_sync({"text": "a"}).to_json(), graph).results["m"]["result"]

    assert frame.schema == pl.Schema(
        {"when": pl.Date, "at": pl.Time, "x": pl.Float64, "n": pl.Int64}
    )
    assert math.isnan(frame["x"][0])


def _alone_node() -> Any:
    @node("n", title="N", description="For a test.")
    def n(text: str = "") -> str:
        return text

    return n


def test_waiting_items_and_a_saved_run_keep_node_then_item_order_whatever_threads_did():
    import random

    @node(
        "slow-ask",
        title="Slow ask",
        description="For a test.",
        policy=Policy(concurrency=4),
        asks=True,
    )
    def slow_ask(text: str) -> str:
        import time

        time.sleep(random.random() * 0.02)
        raise Ask(f"{text}?")

    @node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    graph = Graph.compile(make_graph(split, slow_ask), registry_of(split, slow_ask))
    for _ in range(3):
        run = graph.run_sync({"text": ",".join("abcdefgh")})
        assert [place(w) for w in run.waiting] == [f"slow-ask@{i}" for i in range(8)]
        assert [
            question["prompt"]
            for question in json.loads(run.to_json())["outcomes"]["slow-ask"]["questions"].values()
        ] == [f"{letter}?" for letter in "abcdefgh"]


def test_a_saved_run_that_does_not_fit_is_refused_naming_where_and_never_with_a_raw_error():
    @node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        return text

    graph = Graph.compile(make_graph(split, echo), registry_of(split, echo))
    saved = json.loads(graph.run_sync({"text": "a,b,c"}).to_json())
    for tamper, at in (
        (lambda s: s["outcomes"]["echo"]["states"].append(None), "outcomes.echo"),
        (lambda s: s["outcomes"]["echo"]["outputs"]["result"].pop(), "outcomes.echo"),
        (lambda s: s["outcomes"]["echo"]["outputs"].pop("result"), "outcomes.echo.outputs.result"),
        (
            lambda s: s["outcomes"]["echo"]["outputs"]["result"].__setitem__(0, 5),
            "outcomes.echo.outputs.result.0",
        ),
    ):
        copy = json.loads(json.dumps(saved))
        tamper(copy)
        with pytest.raises(InvalidCallError) as refused:
            Run.from_json(json.dumps(copy), graph)
        (problem,) = refused.value.problems
        assert (problem.type, problem.ctx["where"]) == ("saved_run_unreadable", at), problem


# -- identical items, generations, waiting items and forgetting --------------------------------


def _answered(names: list[str], answers: list[bool]) -> Any:
    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        raise Ask(f"Mail {name}?")

    graph = Graph.compile(
        _record({"each": _each, "a": approve}, [("each.result", "a.name")]),
        registry_of(_each, approve),
    )
    run = graph.run_sync({"items": names})
    return run.with_answers(
        {w.id: answer for w, answer in zip(run.waiting, answers, strict=True)}
    ).resume_sync()


def test_identical_items_keep_their_own_answers_kth_to_kth_when_an_item_is_inserted_above():
    """Identical items keep their own answers, in order, when an item is added above them.

    Bo is answered yes, Bo no, Al yes. With Eva added at the top, the first Bo is still yes and the second still no.
    """
    run = _answered(["bo", "bo", "al"], [True, False, True])

    moved = run.again_sync({"items": ["eva", "bo", "bo", "al"]})

    assert [place(w) for w in moved.waiting] == ["a@0"] and moved.results["a"]["result"] == [
        None,
        True,
        False,
        True,
    ]
    assert run.again_sync({"items": ["bo", "bo", "al"]}).results["a"]["result"] == [
        True,
        False,
        True,
    ]


def test_identical_answered_items_keep_their_answers_in_order_when_they_all_move_and_through_json():
    run = _answered(["bo", "al", "bo"], [True, True, False])

    moved = Run.from_json(run.to_json(), run.graph).again_sync({"items": ["al", "bo", "bo"]})

    assert moved.results["a"]["result"] == [True, True, False] and moved.waiting == []


def test_a_third_identical_item_is_asked_and_two_previous_answers_cover_only_two_items():
    run = _answered(["bo", "bo"], [True, False])

    more = run.again_sync({"items": ["bo", "bo", "bo"]})

    assert [place(w) for w in more.waiting] == ["a@2"] and more.results["a"]["result"] == [
        True,
        False,
        None,
    ]


@pytest.mark.parametrize("through_json", [False, True])
def test_a_node_that_may_ask_reuses_each_return_once_in_item_order_and_calls_again_for_an_identical_item_beyond_them(
    through_json: bool,
) -> None:
    """``stamp`` may ask, but it returned for both "bo"s without asking.

    The run goes again with "al" above them and a third "bo". The two "bo"s keep their own returns, first to first. The
    third "bo" is called, just as a third answer would be asked for.
    """
    counter = iter(range(1, 100))
    calls: list[str] = []

    @node("stamp", title="Stamp", description="For a test.", asks=True)
    def stamp(name: str) -> str:
        calls.append(name)
        return f"{name}{next(counter)}"

    graph = Graph.compile(
        _record({"each": _each, "s": stamp}, [("each.result", "s.name")]), registry_of(_each, stamp)
    )
    first = graph.run_sync({"items": ["bo", "bo"]})
    calls.clear()

    moved = first.with_inputs({"items": ["al", "bo", "bo", "bo"]})
    moved = (Run.from_json(moved.to_json(), graph) if through_json else moved).resume_sync()

    assert (
        moved.results["s"]["result"] == ["al3", "bo1", "bo2", "bo4"]
        and calls == ["al", "bo"]
        and moved.waiting == []
    )


def test_identical_lines_answered_differently_under_documents_keep_their_documents_when_the_documents_swap():
    @node("lines", title="Lines", description="For a test.")
    def lines(doc: str) -> Series[str]:
        return ["x", "x"]

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(line: str) -> bool:
        raise Ask(f"{line}?")

    graph = Graph.compile(
        _record(
            {"each": _each, "l": lines, "a": approve},
            [("each.result", "l.doc"), ("l.result", "a.line")],
        ),
        registry_of(_each, lines, approve),
    )
    run = graph.run_sync({"items": ["d1", "d2"]})
    answers = dict(zip([w.id for w in run.waiting], [True, False, False, True], strict=True))
    done = run.with_answers(answers).resume_sync()

    swapped = done.again_sync({"items": ["d2", "d1"]})

    assert done.results["a"]["result"] == [[True, False], [False, True]]
    assert (
        swapped.results["a"]["result"] == [[False, True], [True, False]] and swapped.waiting == []
    )  # d2's lines, then d1's


def test_identical_items_share_one_outcome_and_a_third_reuses_it_without_a_call():
    calls: list[str] = []

    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        calls.append(text)
        return text.upper()

    graph = Graph.compile(
        _record({"each": _each, "e": echo}, [("each.result", "e.text")]), registry_of(_each, echo)
    )
    run = graph.run_sync({"items": ["a", "a"]})
    calls.clear()

    assert (
        run.again_sync({"items": ["a", "a", "a"]}).results["e"]["result"] == ["A", "A", "A"]
        and calls == []
    )


def test_each_item_keeps_its_own_outcome_through_a_run_made_and_never_resumed_as_through_one_run_again():
    returned = iter(["first", "second"])

    @node("tag", title="Tag", description="For a test.")
    def tag(text: str) -> str:
        return f"{text} {next(returned)}"

    graph = Graph.compile(
        _record({"each": _each, "t": tag}, [("each.result", "t.text")]), registry_of(_each, tag)
    )
    run = graph.run_sync({"items": ["a", "a"]})
    assert run.results["t"]["result"] == ["a first", "a second"]

    edited_and_reverted = run.with_inputs({"items": ["b"]}).with_inputs({"items": ["a", "a"]})

    assert edited_and_reverted.resume_sync().results["t"]["result"] == ["a first", "a second"]
    saved = Run.from_json(run.with_inputs({"items": ["b"]}).to_json(), graph)
    assert saved.again_sync({"items": ["a", "a"]}).results["t"]["result"] == ["a first", "a second"]


def test_a_saved_run_reuses_what_the_same_run_in_memory_reuses():
    returned = iter(["first", "second", "third", "fourth", "fifth"])

    @node("tag", title="Tag", description="For a test.")
    def tag(text: str) -> str:
        if text == "boom":
            raise RuntimeError("boom")
        return f"{text} {next(returned)}"

    graph = Graph.compile(
        _record({"each": _each, "t": tag}, [("each.result", "t.text")]), registry_of(_each, tag)
    )
    run = graph.run_sync({"items": ["a", "a"]})
    assert run.results["t"]["result"] == ["a first", "a second"]
    # t gets an outcome of its own at (0,) and isn't complete, so its reusable outcomes stay
    failed = run.with_inputs({"items": ["b", "boom"]}).resume_sync()
    assert failed.status == "failed"
    edited = failed.with_inputs({"items": ["a", "a"]})
    saved = edited.to_json()

    in_memory = edited.resume_sync().results["t"]["result"]

    assert Run.from_json(saved, graph).resume_sync().results["t"]["result"] == in_memory


def test_an_answer_survives_an_edit_and_its_revert_while_the_edited_item_still_waits_and_mails_once():
    """An answer survives an edit and its revert while the edited item still waits, and only one mail is sent.

    Run A is answered. Run B changes Bo, and waits. Run C reverts to A's input. Bo keeps A's answer and isn't mailed
    twice. The node wasn't complete in B, so A's outcome that B didn't use is still there for C to reuse.
    """
    sent: list[str] = []

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> str:
        raise Ask(f"Mail {name}?")

    @node("mail", title="Mail", description="For a test.")
    def mail(to: str) -> str:
        sent.append(to)
        return f"sent {to}"

    graph = Graph.compile(
        _record(
            {"each": _each, "a": approve, "m": mail},
            [("each.result", "a.name"), ("a.result", "m.to")],
        ),
        registry_of(_each, approve, mail),
    )
    first = graph.run_sync({"items": ["ida", "bo"]})
    a = first.with_answers({w.id: f"{w.inputs['name']}@a.dk" for w in first.waiting}).resume_sync()
    b = a.again_sync({"items": ["ida", "bob"]})
    assert [w.inputs["name"] for w in b.waiting] == ["bob"]
    sent.clear()

    c = Run.from_json(b.to_json(), graph).again_sync({"items": ["ida", "bo"]})

    assert (
        c.status == "complete"
        and c.results["m"]["result"] == ["sent ida@a.dk", "sent bo@a.dk"]
        and sent == []
    )


def test_an_edit_after_a_failed_run_still_reuses_the_outcomes_the_failed_run_had_not_reached():
    calls: list[str] = []

    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        calls.append(text)
        if text == "boom":
            raise ValueError("no")
        return text.upper()

    graph = Graph.compile(
        _record({"each": _each, "e": echo}, [("each.result", "e.text")]), registry_of(_each, echo)
    )
    first = graph.run_sync({"items": ["a", "b", "c"]})
    failed = first.again_sync({"items": ["boom", "b", "c"]})
    assert failed.status == "failed"
    calls.clear()

    fixed = failed.again_sync({"items": ["a", "b", "c"]})

    assert (
        fixed.status == "complete"
        and calls == []
        and fixed.results["e"]["result"] == ["A", "B", "C"]
    )


def test_an_outcome_a_complete_node_did_not_reuse_is_dropped_so_an_edit_undone_two_runs_later_calls_again():
    calls: list[str] = []

    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        calls.append(text)
        return text.upper()

    graph = Graph.compile(
        _record({"each": _each, "e": echo}, [("each.result", "e.text")]), registry_of(_each, echo)
    )
    # echo is complete on b, so its outcome for a is dropped
    second = graph.run_sync({"items": ["a"]}).again_sync({"items": ["b"]})
    calls.clear()

    assert second.again_sync({"items": ["a", "b"]}).results["e"]["result"] == [
        "A",
        "B",
    ] and calls == ["a"]


def test_a_waiting_call_moves_with_its_item_and_is_not_asked_again():
    asked: list[str] = []

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        asked.append(name)
        raise Ask(f"Mail {name}?")

    graph = Graph.compile(
        _record({"each": _each, "a": approve}, [("each.result", "a.name")]),
        registry_of(_each, approve),
    )
    run = graph.run_sync({"items": ["ida", "bo"]})
    asked.clear()

    moved = run.again_sync({"items": ["eva", "ida", "bo"]})

    assert asked == ["eva"] and [(place(w), w.inputs["name"]) for w in moved.waiting] == [
        ("a@0", "eva"),
        ("a@1", "ida"),
        ("a@2", "bo"),
    ]


def test_a_waiting_call_moves_with_its_item_through_an_again_handed_back():
    asked: list[str] = []

    @node(
        "approve",
        title="Approve",
        description="For a test.",
        policy=Policy(concurrency=2),
        asks=True,
    )
    def approve(name: str) -> bool:
        asked.append(name)
        raise Ask(f"Mail {name}?")

    graph = Graph.compile(
        _record({"each": _each, "a": approve}, [("each.result", "a.name")]),
        registry_of(_each, approve),
    )
    run = graph.run_sync({"items": ["ida", "bo"]})
    hand_back = AsyncioEvent()
    hand_back.set()
    stopped = _events(run.with_inputs({"items": ["eva", "ida", "bo"]}), hand_back=hand_back)[-1].run
    asked.clear()

    resumed = Run.from_json(stopped.to_json(), graph).resume_sync()

    assert asked == ["eva"] and [w.inputs["name"] for w in resumed.waiting] == ["eva", "ida", "bo"]


def test_an_answer_to_a_call_whose_item_moved_is_answer_stale_naming_the_question_there_and_where_its_own_went():
    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        raise Ask(f"Mail {name}?")

    graph = Graph.compile(
        _record({"each": _each, "a": approve}, [("each.result", "a.name")]),
        registry_of(_each, approve),
    )
    first = graph.run_sync({"items": ["ida", "bo"]})
    (_, bo) = first.waiting
    moved = first.again_sync({"items": ["ida", "al", "bo"]})

    with pytest.raises(InvalidCallError) as refused:
        moved.with_answers(bo.id, True)  # bo's id names a@1, where al's question waits
    (problem,) = refused.value.problems
    current = moved.waiting[1].id
    moved_to = moved.waiting[2].id  # bo's question waits at a@2
    assert (problem.type, problem.loc, problem.ctx) == (
        "answer_stale",
        ("answers", bo.id),
        {"waiting_id": bo.id, "current": current, "moved_to": moved_to},
    )
    assert moved.with_answers("a@1", True).results["a"]["result"] == [
        None,
        True,
        None,
    ]  # an id without its question's fingerprint answers whatever waits at that call


def test_an_answer_meant_for_one_page_is_never_taken_by_another_page_with_the_same_line():
    """A waiting id tells two pages with the same line apart, as reuse does.

    The person answers the line ``a`` of the page ``a,x``. The pages are then swapped, so the call at that place is
    the line ``a`` of the other page. The answer is refused, and points to where its own page's line went.
    """

    @node("lines", title="Lines", description="For a test.")
    def lines(page: str) -> Series[str]:
        return page.split(",")

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(line: str) -> bool:
        raise Ask(f"Approve {line}?")

    graph = Graph.compile(
        _record(
            {"each": _each, "l": lines, "a": approve},
            [("each.result", "l.page"), ("l.result", "a.line")],
        ),
        registry_of(_each, lines, approve),
    )
    first = graph.run_sync({"items": ["a,y", "a,x"]})
    meant = next(w for w in first.waiting if w.loc == ("a", 1, 0))
    swapped = first.again_sync({"items": ["a,x", "a,y"]})

    with pytest.raises(InvalidCallError) as refused:
        swapped.with_answers(meant.id, True)
    (problem,) = refused.value.problems
    assert (problem.type, problem.ctx["moved_to"]) == (
        "answer_stale",
        next(w.id for w in swapped.waiting if w.loc == ("a", 0, 0)),
    )


def test_an_answer_stays_with_its_item_when_the_node_reads_the_item_only_through_another_node():
    """An answer belongs to the call's item in every loop, even an item the node that asks doesn't take.

    ``approve`` gets a page's length, not the page, so the pages ``ab`` and ``cd`` give it the same argument. The
    person answers for ``ab``. Once the pages are swapped, ``ab``'s answer goes with ``ab``, and ``cd`` still waits.
    """

    @node("size", title="Size", description="For a test.")
    def size(page: str) -> int:
        return len(page)

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(n: int) -> bool:
        raise Ask(f"Approve a page of {n}?")

    graph = Graph.compile(
        _record(
            {"each": _each, "s": size, "a": approve},
            [("each.result", "s.page"), ("s.result", "a.n")],
        ),
        registry_of(_each, size, approve),
    )
    first = graph.run_sync({"items": ["ab", "cd"]})
    answered = first.with_answers(next(w.id for w in first.waiting if w.loc == ("a", 0)), True)

    swapped = answered.again_sync({"items": ["cd", "ab"]})

    assert [w.loc for w in swapped.waiting] == [("a", 0)]
    assert swapped.results["a"]["result"] == [None, True]


class _Opaque:
    """A value JSON can't write, as a ``Series[Any]`` may carry."""


def test_a_call_that_asks_inside_a_loop_over_items_json_cant_write_waits_with_an_id_that_names_just_the_call():
    """An item that can't be hashed leaves the call with no fingerprint, as an argument that can't be does.

    The call is never reused, and its waiting id has no ``~`` part. The run still waits, and the id answers it.
    """

    @node("opaque", title="Opaque", description="For a test.")
    def opaque(n: int) -> Series[Any]:
        return [_Opaque() for _ in range(n)]

    @node("one-line", title="One line", description="For a test.")
    def one_line(page: Any) -> Series[str]:
        return ["a"]

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(line: str) -> bool:
        raise Ask(f"Approve {line}?")

    graph = Graph.compile(
        _record(
            {"p": opaque, "l": one_line, "a": approve},
            [("p.result", "l.page"), ("l.result", "a.line")],
            constants={"p.n": 2},
        ),
        registry_of(opaque, one_line, approve),
    )
    run = graph.run_sync()

    assert run.status == "waiting"
    assert [w.id for w in run.waiting] == ["a@0@0", "a@1@0"]
    assert run.with_answers("a@0@0", True).waiting[0].id == "a@1@0"


def test_an_upgraded_node_asks_again_with_its_new_prompt_under_another_waiting_id():
    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        raise Ask(f"Mail {name}?")

    @node("approve", title="Approve v2", description="For a test.", replaces=approve, asks=True)
    def approve_v2(name: str) -> bool:
        raise Ask(f"Send to {name}?")

    record = GraphRecord.model_validate(
        {
            "inputs": {"name": {}},
            "nodes": {
                "a": {"node": "approve", "version": 1, "inputs": {"name": {"graph_input": "name"}}}
            },
        }
    )
    old = Graph.compile(record, registry_of(approve_v2)).run_sync({"name": "ida"})
    (waiting,) = old.waiting
    newer = registry_of(approve_v2).upgrade(record, "a")
    graph = Graph.compile(newer, registry_of(approve_v2))
    run = graph.run_sync({"name": "ida"})

    assert [w.prompt for w in run.waiting] == ["Send to ida?"] and run.waiting[0].id != waiting.id


def test_a_node_redeclared_under_its_id_and_version_with_other_code_is_called_again_on_a_saved_run():
    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        return text.upper()

    @node("echo", title="Echo changed", description="For a test.")
    def echo_changed(text: str) -> str:
        return text.lower()

    record = {
        "inputs": {"text": {}},
        "nodes": {"e": {"node": "echo", "inputs": {"text": {"graph_input": "text"}}}},
        "outputs": {"result": {"node": "e", "output": "result"}},
    }
    saved = Graph.compile(record, registry_of(echo)).run_sync({"text": "Ab"}).to_json()

    again = Run.from_json(saved, Graph.compile(record, registry_of(echo_changed))).again_sync(
        {"text": "Ab"}
    )

    assert again.results["e"]["result"] == "ab"


#: One node, ``ask``, written four ways. Each is written to a file of its own, so its code is read from its source, and
#: the functions inside have the same names in all four.
_ASK = {
    "without docstrings": """
def ask(name: str) -> bool:
    def polite(text: str) -> str:
        return text.title()

    class Note:
        pass

    raise Ask(f"Mail {polite(name)}?")
""",
    "with docstrings": '''
def ask(name: str) -> bool:
    """Asks whether to mail the person."""
    def polite(text: str) -> str:
        """Returns the text in title case."""
        return text.title()

    class Note:
        """A note."""

    raise Ask(f"Mail {polite(name)}?")
''',
    "with other docstrings": '''
def ask(name: str) -> bool:
    """Asks a person whether a mail goes to ``name``."""
    def polite(text: str) -> str:
        """``"ida"`` gives ``"Ida"``."""
        return text.title()

    class Note:
        """Another note."""

    raise Ask(f"Mail {polite(name)}?")
''',
    "with another message": '''
def ask(name: str) -> bool:
    """Asks whether to mail the person."""
    def polite(text: str) -> str:
        """Returns the text in title case."""
        return text.title()

    class Note:
        """A note."""

    raise Ask(f"Send to {polite(name)}?")
''',
}


def _waiting_id(source: str, folder: Path) -> str:
    """Returns the id of the call that the node ``ask`` written as ``source`` leaves waiting for ``name="ida"``.

    The source is written to a file in ``folder`` and run from there, as a module of a host's would be.
    """
    path = folder / f"ask_{len(list(folder.iterdir()))}.py"
    path.write_text(f"from conductor import Ask\n{source}")
    function = runpy.run_path(str(path))["ask"]
    record = {
        "inputs": {"name": {}},
        "nodes": {"a": {"node": "ask", "inputs": {"name": {"graph_input": "name"}}}},
    }
    (waiting,) = (
        Graph.compile(
            record,
            registry_of(node("ask", title="Ask", description="For a test.", asks=True)(function)),
        )
        .run_sync({"name": "ida"})
        .waiting
    )
    return waiting.id


def test_a_docstring_of_a_node_or_of_a_function_or_class_inside_it_is_not_part_of_its_code(
    tmp_path: Path,
):
    """Adding or changing a docstring keeps a waiting call's id, but a different message gives a different id."""
    ids = {way: _waiting_id(source, tmp_path) for way, source in _ASK.items()}

    assert ids["without docstrings"] == ids["with docstrings"] == ids["with other docstrings"]
    assert ids["with another message"] != ids["with docstrings"]


def _code(function: Any) -> str:
    """Returns the fingerprint a saved run of a graph of ``function`` alone records for its one call, as the node
    ``echo``. The call takes its defaults, so the fingerprint changes only with the node's code fingerprint."""
    definition = node("echo", title="Echo", description="For a test.")(function)
    return _call_fingerprint(_alone(definition).run_sync())


def _call_fingerprint(run: Any) -> str:
    """Returns the fingerprint a saved run of ``run`` records for the one call of its node ``n``."""
    return json.loads(run.to_json())["outcomes"]["n"]["fingerprints"][0]


def _code_from_file(source: str, folder: Path) -> str:
    """Returns the ``_code`` of the function ``echo`` written as ``source`` in a file of its own in ``folder``."""
    path = folder / f"echo_{len(list(folder.iterdir()))}.py"
    path.write_text(source)
    return _code(runpy.run_path(str(path))["echo"])


def _echo(text: str = "ab") -> str:
    return text.upper() + "!"


def test_a_code_fingerprint_is_read_from_the_source_so_every_python_version_gives_the_same_one():
    """A node's code fingerprint is a hash of its parsed source, so it's the same on every Python version.

    The value below is the fingerprint of its one call, which hashes the code fingerprint with the call's
    arguments, both the same on every version. Python 3.12 and 3.13 give it, though bytecode differs between the two.
    """
    assert _code(_echo) == "f7bf8bb3501a7a1f8a08c42c"


def test_a_comment_a_line_break_or_the_name_of_a_node_is_not_part_of_its_code(tmp_path: Path):
    """The code is the parsed source written out again, so only what Python would run counts."""
    plain = """
def echo(text: str = "ab") -> str:
    return text.upper() + "!"
"""
    reworded = """
def other_name(
    text: str = "ab",  # the text to shout
) -> str:

    # louder
    return (text.upper()
            + "!")

echo = other_name
"""
    another_mark = plain.replace('"!"', '"?"')

    assert _code_from_file(plain, tmp_path) == _code_from_file(reworded, tmp_path)
    assert _code_from_file(plain, tmp_path) != _code_from_file(another_mark, tmp_path)


def test_a_file_replaced_after_node_declared_its_function_keeps_the_code_fingerprint(
    tmp_path: Path,
):
    """The source is read when ``@node`` declares the function, so a deploy that replaces the file later changes nothing.

    The replaced file has other code at the function's line, and fewer lines than the old one.
    """
    path = tmp_path / "echo_module.py"
    path.write_text('\n\ndef echo(text: str = "ab") -> str:\n    return text.upper() + "!"\n')
    declared = node("echo", title="Echo", description="For a test.")(
        runpy.run_path(str(path))["echo"]
    )
    path.write_text("x = 1\n")

    assert _call_fingerprint(_alone(declared).run_sync()) == _code(_echo)


def test_a_function_defined_inside_another_with_a_string_at_the_left_margin_has_its_source_read():
    """A nested function's source is indented, and a string in it may start at column 0. Both are read."""

    def first(text: str = "ab") -> str:
        return (
            text
            + """
!"""
        )

    def second(text: str = "ab") -> str:
        return (
            text
            + """
?"""
        )

    assert _code(first) != _code(second)


def test_a_lambda_and_a_function_made_by_exec_are_hashed_by_their_bytecode():
    """A lambda's source is its whole line, and an ``exec``'d function has none, so both are hashed by bytecode.

    So two lambdas on one line get two codes, and an ``exec``'d function's code changes with its constants.
    """
    upper, lower = (lambda text: text.upper()), (lambda text: text.lower())
    for function in (upper, lower):
        function.__annotations__ = {"text": str, "return": str}
        function.__defaults__ = ("ab",)

    def made(mark: str) -> Any:
        namespace: dict[str, Any] = {}
        exec(f"def echo(text: str = 'ab') -> str:\n    return text + {mark!r}", namespace)
        return namespace["echo"]

    assert _code(upper) != _code(lower)
    assert _code(made("!")) == _code(made("!")) != _code(made("?"))


def _made_under_a_file_name(path: Path, mark: str) -> Any:
    """Returns a function ``echo`` made by ``exec`` from a text compiled under ``path``'s name, as some tools do."""
    namespace: dict[str, Any] = {}
    text = f"def echo(text: str = 'ab') -> str:\n    return text + {mark!r}\n"
    exec(compile(text, str(path), "exec"), namespace)
    return namespace["echo"]


@pytest.mark.parametrize(
    "lines",
    [
        "this is not python:\n    nor this\n",
        "this is not (python:\n",
        "x = 1\ny = 2\n",
        # ``inspect.getsource`` would read another function's lines, so two such functions would share a code
        "def other(text: str = 'ab') -> str:\n    return text\n",
    ],
    ids=["does-not-parse", "does-not-tokenize", "has-no-def", "defines-another-function"],
)
def test_a_function_whose_lines_are_not_its_own_is_hashed_by_its_bytecode_from_node(
    tmp_path: Path, lines: str
):
    """A function whose file has other text at its lines, Python or not, is declared, and hashed by its bytecode.

    ``@node`` works the code out when it declares the function, so nothing about it can fail later, when a run is
    saved.
    """
    path = tmp_path / "not_python.py"
    path.write_text(lines)

    assert _code(_made_under_a_file_name(path, "!")) != _code(_made_under_a_file_name(path, "?"))


def _shout_factory(id: str) -> Any:
    """Returns a function made by a node factory, which names it after the node's id once it is defined."""

    def run(text: str = "ab") -> str:
        """Shouts."""
        return text.upper()

    run.__name__ = id
    return run


def _yell_factory(id: str) -> Any:
    """``_shout_factory`` with another docstring."""

    def run(text: str = "ab") -> str:
        """Yells."""
        return text.upper()

    run.__name__ = id
    return run


def test_a_function_a_factory_renames_is_hashed_by_its_source():
    """A factory that sets ``__name__`` after the def keeps the parsed source, so another docstring keeps the code.

    The def's name is checked against the name the code was compiled with, which renaming doesn't change. Hashed by
    its bytecode instead, the two would differ, since bytecode keeps the docstring.
    """
    assert _code(_shout_factory("shout")) == _code(_yell_factory("yell"))


def test_a_partial_is_refused_at_node():
    """``@node`` reads a function's type hints, which a ``functools.partial`` doesn't have.

    A node made from a partial is written as a ``def`` that calls it, and that ``def``'s source is its code.
    """
    with pytest.raises(TypeError):
        node("echo", title="Echo", description="For a test.")(functools.partial(_echo, "ab"))


def test_a_node_redeclared_with_another_docstring_is_reused_on_a_saved_run_and_with_another_constant_is_not():
    calls: list[str] = []

    @node("echo", title="Echo", description="For a test.")
    def echo(text: str) -> str:
        """Returns the text in capitals."""
        calls.append("echo")
        return text.upper() + "!"

    @node("echo", title="Echo", description="For a test.")
    def echo_documented(text: str) -> str:
        """``"ab"`` gives ``"AB!"``."""
        calls.append("echo")
        return text.upper() + "!"

    @node("echo", title="Echo", description="For a test.")
    def echo_other_mark(text: str) -> str:
        """Returns the text in capitals."""
        calls.append("echo")
        return text.upper() + "?"

    record = {
        "inputs": {"text": {}},
        "nodes": {"e": {"node": "echo", "inputs": {"text": {"graph_input": "text"}}}},
        "outputs": {"result": {"node": "e", "output": "result"}},
    }
    saved = Graph.compile(record, registry_of(echo)).run_sync({"text": "ab"}).to_json()
    Run.from_json(saved, Graph.compile(record, registry_of(echo_documented))).again_sync(
        {"text": "ab"}
    )
    assert calls == ["echo"]

    again = Run.from_json(saved, Graph.compile(record, registry_of(echo_other_mark))).again_sync(
        {"text": "ab"}
    )
    assert calls == ["echo", "echo"] and again.results["e"]["result"] == "AB?"


# -- what a node uses from its own package ------------------------------------------

_PROMPT_CHAIN = """
from conductor import node

PROMPT = {prompt!r}

@node("a", title="A", description="For a test.")
def a(text: str) -> str:
    called("a")
    return text + "a"

@node("b", title="B", description="For a test.")
def b(text: str) -> str:
    called("b")
    return text + "b"

@node("c", title="C", description="For a test.")
def c(text: str) -> str:
    called("c")
    return (PROMPT + ": " + text).lower()

@node("d", title="D", description="For a test.")
def d(text: str) -> str:
    called("d")
    return text + "!"
"""


def _module_from_file(source: str, folder: Path, **names: Any) -> dict[str, Any]:
    """Runs ``source`` as a file of its own in ``folder``, as a deploy loads a module, and returns its names.

    ``names`` are set in the module before it runs. The module's source doesn't define them, so they don't enter a
    code fingerprint.
    """
    path = folder / f"module_{len(list(folder.iterdir()))}.py"
    path.write_text(source)
    return runpy.run_path(str(path), init_globals=names)


def test_a_changed_module_constant_calls_its_node_again_and_the_nodes_after_it_only_if_its_output_changed(
    tmp_path: Path,
):
    """A node that reads a module constant, such as a prompt, is called again after a deploy that changes it.

    ``a`` and ``b`` come before ``c`` and are reused. ``d`` is reused by what it receives, so it is called again
    when ``c`` returns something new, and reused when ``c`` happens to return what it returned before.
    """
    calls: list[str] = []

    def graph(prompt: str) -> Graph:
        module = _module_from_file(
            _PROMPT_CHAIN.format(prompt=prompt), tmp_path, called=calls.append
        )
        definitions = [module[name] for name in "abcd"]
        return Graph.compile(make_graph(*definitions), registry_of(*definitions))

    saved = graph("Summarise").run_sync({"text": "x"}).to_json()
    calls.clear()

    reworded = Run.from_json(saved, graph("Summarise briefly")).again_sync({"text": "x"})
    assert calls == ["c", "d"]
    assert reworded.results["d"]["result"] == "summarise briefly: xab!"
    calls.clear()

    same_output = Run.from_json(saved, graph("SUMMARISE")).again_sync({"text": "x"})
    assert calls == ["c"]
    assert same_output.results["d"]["result"] == "summarise: xab!"


_PACKAGE = {
    "prompts.py": """
import uuid

SUMMARY = {summary!r}
STARTED = str(uuid.uuid4())
""",
    "helpers.py": """
def frame(text):
    return {open!r} + tidy(text) + "]"

def tidy(text):
    return tidy(text[1:]) if text.startswith({strip!r}) else text
""",
    "nodes.py": """
from conductor import node

from . import prompts
from .helpers import frame

@node("c", title="C", description="For a test.")
def c(text: str) -> str:
    return frame(prompts.SUMMARY + text) + closing() + prompts.STARTED[:0]

def closing():
    return {close!r}
""",
}


def _imported_package(
    folder: Path, monkeypatch: MonkeyPatch, files: Mapping[str, str], zipped: bool = False
) -> str:
    """Writes ``files`` as a package of its own in ``folder``, imports its module ``nodes``, and returns its name.

    Each package gets a new name, so each is imported afresh, as a new process imports a package after a deploy. A
    zipped package is written into a zip file of its own. Its modules leave ``sys.modules`` when the test ends.
    """
    name = f"package_{uuid.uuid4().hex}"
    texts = {"__init__.py": "", **files}
    if zipped:
        path = folder / f"{name}.zip"
        with ZipFile(path, "w") as archive:
            for file, text in texts.items():
                archive.writestr(f"{name}/{file}", text)
        monkeypatch.syspath_prepend(str(path))
    else:
        (folder / name).mkdir()
        for file, text in texts.items():
            (folder / name / file).write_text(text)
        monkeypatch.syspath_prepend(str(folder))
    importlib.import_module(f"{name}.nodes")
    for module in [module for module in sys.modules if module.partition(".")[0] == name]:
        # Put back through monkeypatch, which then removes it when the test ends.
        monkeypatch.setitem(sys.modules, module, sys.modules.pop(module))
    return name


def _package_node(folder: Path, monkeypatch: MonkeyPatch, **values: str) -> Any:
    """Imports a package made from ``_PACKAGE`` with ``values``, and returns its node ``c``.

    ``c`` reads two constants of the module ``prompts``, calls ``frame``, which calls ``tidy``, which calls itself,
    and calls ``closing``, defined below it.
    """
    files = {file: text.format(**values) for file, text in _PACKAGE.items()}
    return sys.modules[f"{_imported_package(folder, monkeypatch, files)}.nodes"].c


_C_ALONE = {
    "inputs": {"text": {}},
    "nodes": {"c": {"node": "c", "inputs": {"text": {"graph_input": "text"}}}},
    "outputs": {"result": {"node": "c", "output": "result"}},
}


@pytest.mark.parametrize(
    ("changed", "result"),
    [
        ({"summary": "Sum: "}, "[Sum: x]"),
        ({"open": "<"}, "<Brief: x]"),
        ({"strip": "B"}, "[rief: x]"),
        ({"close": "."}, "[Brief: x]."),
    ],
    ids=[
        "module-constant-read-as-an-attribute",
        "helper-it-calls",
        "helper-its-helper-calls",
        "helper-defined-below-it",
    ],
)
def test_a_changed_definition_of_the_nodes_own_package_calls_it_again(
    tmp_path: Path, monkeypatch: MonkeyPatch, changed: dict[str, str], result: str
):
    """A node's code covers the definitions of its own package it uses, and what they use, wherever they are defined.

    The package imported again unchanged gives the same code fingerprint, though ``prompts.STARTED``, which ``c``
    reads, is a new ``uuid4()`` on each import: a constant counts by its source, not its value. ``tidy`` calls
    itself, and reading it ends.
    """
    values = {"summary": "Brief: ", "open": "[", "strip": " ", "close": ""}

    first = Graph.compile(_C_ALONE, registry_of(_package_node(tmp_path, monkeypatch, **values)))
    unchanged = Graph.compile(_C_ALONE, registry_of(_package_node(tmp_path, monkeypatch, **values)))
    changed_graph = Graph.compile(
        _C_ALONE, registry_of(_package_node(tmp_path, monkeypatch, **{**values, **changed}))
    )

    done = first.run_sync({"text": "x"})
    assert _call_fingerprint_of(done, "c") == _call_fingerprint_of(
        unchanged.run_sync({"text": "x"}), "c"
    )
    again = Run.from_json(done.to_json(), changed_graph).again_sync({"text": "x"})
    assert done.outputs == {"result": "[Brief: x]"} and again.outputs == {"result": result}


def _call_fingerprint_of(run: Any, node_id: str) -> str:
    """Returns the fingerprint a saved run of ``run`` records for the one call of its node ``node_id``."""
    return json.loads(run.to_json())["outcomes"][node_id]["fingerprints"][0]


def test_a_definition_of_another_package_is_not_part_of_a_nodes_code(
    tmp_path: Path, monkeypatch: MonkeyPatch
):
    """What a node uses from another top-level package is left out of its code, as a library's code is.

    ``c`` uses ``MARK`` from a package of its own and from another package. Only the change to its own changes its
    code fingerprint.
    """

    def code(own_mark: str, other_mark: str) -> str:
        other = _imported_package(tmp_path, monkeypatch, {"nodes.py": f"MARK = {other_mark!r}\n"})
        own = _imported_package(
            tmp_path,
            monkeypatch,
            {
                "marks.py": f"MARK = {own_mark!r}\n",
                "nodes.py": f"""
from conductor import node

from {other}.nodes import MARK as OTHER
from .marks import MARK

@node("c", title="C", description="For a test.")
def c(text: str) -> str:
    return text + MARK + OTHER
""",
            },
        )
        node_c = sys.modules[f"{own}.nodes"].c
        return _call_fingerprint_of(
            Graph.compile(_C_ALONE, registry_of(node_c)).run_sync({"text": "x"}), "c"
        )

    assert code("!", "?") == code("!", "#") != code("#", "?")


def _code_of(
    folder: Path, monkeypatch: MonkeyPatch, files: Mapping[str, str], zipped: bool = False
) -> str:
    """Returns the fingerprint of the one call of the node ``c`` of a package made of ``files``, on ``"x"``."""
    node_c = sys.modules[f"{_imported_package(folder, monkeypatch, files, zipped)}.nodes"].c
    return _call_fingerprint_of(
        Graph.compile(_C_ALONE, registry_of(node_c)).run_sync({"text": "x"}), "c"
    )


_HEADER = "from conductor import node\n"
_NODE_C = '@node("c", title="C", description="For a test.")\n'

_SUFFIX = """
import functools

def suffix(mark):
    def wrap(function):
        @functools.wraps(function)
        def call(text):
            return function(text) + mark
        return call
    return wrap
"""

_UP_AND_LOW = (
    _HEADER
    + "from .m import low, up\n"
    + _NODE_C
    + "def c(text: str) -> str:\n    return up(text) + low(text)\n"
)
_CALLS_H = (
    _HEADER + "from .m import h\n" + _NODE_C + "def c(text: str) -> str:\n    return h(text)\n"
)

#: Packages whose node ``c`` uses ``MARK`` in another way each, written with ``_marked``.
_MARKED_PACKAGES = {
    "argument-of-a-helpers-decorator": {
        "m.py": _SUFFIX + "\n@suffix(MARK)\ndef h(s):\n    return s\n",
        "nodes.py": _CALLS_H,
    },
    "body-of-a-helpers-decorator": {
        "m.py": "def loud(function):\n    return lambda s: function(s) + MARK\n\n@loud\ndef h(s):\n    return s\n",
        "nodes.py": _CALLS_H,
    },
    "decorator-of-the-node": {
        "nodes.py": _HEADER
        + _SUFFIX
        + _NODE_C
        + "@suffix(MARK)\ndef c(text: str) -> str:\n    return text\n",
    },
    "import-inside-the-node": {
        "m.py": "P = MARK\n",
        "nodes.py": _HEADER
        + _NODE_C
        + "def c(text: str) -> str:\n    from .m import P\n\n    return text + P\n",
    },
    "line-separator-in-a-literal-above": {
        "m.py": "INTRO = 'a\u2028b'\n\nP = MARK\n\ndef h(s):\n    return s + P\n",
        "nodes.py": _CALLS_H,
    },
    "star-import-of-a-star-import": {
        "a.py": "from .b import *\n",
        "b.py": "P = MARK\n",
        "nodes.py": _HEADER
        + "from .a import *\n"
        + _NODE_C
        + "def c(text: str) -> str:\n    return text + P\n",
    },
    "star-import": {
        "m.py": "P = MARK\n",
        "nodes.py": _HEADER
        + "from .m import *\n"
        + _NODE_C
        + "def c(text: str) -> str:\n    return text + P\n",
    },
}


def _marked(files: Mapping[str, str], mark: str) -> dict[str, str]:
    """Returns ``files`` with ``MARK`` written as the literal ``mark``."""
    return {file: text.replace("MARK", repr(mark)) for file, text in files.items()}


@pytest.mark.parametrize(
    ("before", "after"),
    [
        *[(_marked(files, "!"), _marked(files, "?")) for files in _MARKED_PACKAGES.values()],
        (
            {
                "m.py": "def up(s):\n    return s.upper()\n\ndef low(s):\n    return s.lower()\n",
                "nodes.py": _UP_AND_LOW,
            },
            {
                "m.py": "def up(s):\n    return s.lower()\n\ndef low(s):\n    return s.upper()\n",
                "nodes.py": _UP_AND_LOW,
            },
        ),
    ],
    ids=[*_MARKED_PACKAGES, "bodies-of-two-helpers-swapped"],
)
def test_a_change_to_what_a_node_uses_changes_its_code(
    tmp_path: Path, monkeypatch: MonkeyPatch, before: dict[str, str], after: dict[str, str]
):
    """What a node uses counts with its decorators and its name, through any import, so each change here is seen.

    A helper's decorator counts with its arguments and, when it is of the own package, its body. The node's own
    decorators count too, all but its ``@node`` line. An import inside the node's body and ``from .m import *`` are
    followed. Each definition keeps its name, so swapping the bodies of two helpers is a change.
    """
    assert _code_of(tmp_path, monkeypatch, before) != _code_of(tmp_path, monkeypatch, after)


def test_a_comment_a_docstring_or_the_layout_of_a_helper_is_not_part_of_a_nodes_code(
    tmp_path: Path, monkeypatch: MonkeyPatch
):
    """A definition a node uses is written out from its parsed source, as the node's own code is.

    So rewording a helper's docstring or comment, or breaking its line, keeps the code fingerprint.
    """
    plain = 'def h(s):\n    """Doc."""\n    return s + \'!\'  # note\n'
    reworded = (
        'def h(s):\n    """Doc, reworded."""\n    # louder\n    return (s\n            + \'!\')\n'
    )

    def code(helpers: str) -> str:
        return _code_of(tmp_path, monkeypatch, {"m.py": helpers, "nodes.py": _CALLS_H})

    assert code(plain) == code(reworded)


def test_a_zipped_package_is_read_through_its_loader(tmp_path: Path, monkeypatch: MonkeyPatch):
    """A package imported from a zip file has its modules read from the zip, so a changed constant in it counts."""
    files = {
        "prompts.py": "SUMMARY = MARK\n",
        "nodes.py": _HEADER
        + "from .prompts import SUMMARY\n"
        + _NODE_C
        + "def c(text: str) -> str:\n    return SUMMARY + text\n",
    }

    def code(mark: str) -> str:
        return _code_of(tmp_path, monkeypatch, _marked(files, mark), zipped=True)

    assert code("!") == code("!") != code("?")


def test_a_huge_definition_the_node_does_not_use_is_never_written_out(
    tmp_path: Path, monkeypatch: MonkeyPatch
):
    """Only the definitions a node uses are written out, so a huge one beside them raises nothing and counts for nothing.

    ``BIG`` is a sum of 3,000 strings, which Python compiles, but which ``ast.unparse`` recurses too deep to write.
    """
    nodes = (
        _HEADER + "from .m import P\n" + _NODE_C + "def c(text: str) -> str:\n    return P + text\n"
    )
    big = "BIG = " + " + ".join(["'a'"] * 3000) + "\n"

    with_big = _code_of(tmp_path, monkeypatch, {"nodes.py": nodes, "m.py": big + "P = 'x'\n"})

    assert with_big == _code_of(tmp_path, monkeypatch, {"nodes.py": nodes, "m.py": "P = 'x'\n"})


_STAMP = """
import os

from conductor import node

SEED = os.environ["PYTHONHASHSEED"]

@node("stamp", title="Stamp", description="For a test.")
def stamp(text: str) -> str:
    return text + SEED
"""

_STAMP_FINGERPRINT = """
import json
import runpy

from conductor import Graph, NodeRegistry, make_graph

stamp = runpy.run_path({path!r})["stamp"]
registry = NodeRegistry()
registry.add(stamp)
run = Graph.compile(make_graph(stamp), registry).run_sync({{"text": "a"}})
print(json.loads(run.to_json())["outcomes"]["stamp"]["fingerprints"][0])
"""


def test_a_constant_worked_out_from_the_process_gives_the_same_fingerprint_in_every_process(
    tmp_path: Path,
):
    """A constant counts by its source, so one whose value differs from process to process keeps the fingerprint.

    ``SEED`` is read from the environment, which differs in each process here, and a reuse or a waiting id taken in
    one process holds in another, as on another worker of the same deploy.
    """
    path = tmp_path / "stamp.py"
    path.write_text(_STAMP)

    printed = printed_in_processes(_STAMP_FINGERPRINT.format(path=str(path)), ("1", "2"))

    assert len(printed) == 1


@pytest.mark.parametrize(
    ("before", "after", "given"),
    [
        (list[int], list[str], []),
        (Literal["a", "b"], Literal["a"], "a"),
    ],
    ids=["list-item", "literal-values"],
)
def test_a_node_redeclared_with_the_same_code_and_another_input_type_is_called_again_on_a_saved_run(
    before: Any, after: Any, given: Any
):
    calls: list[Any] = []

    def take(value: Any) -> str:
        calls.append(value)
        return "take"

    def declared(input_type: Any) -> Any:
        take.__annotations__["value"] = input_type
        return node("take", title="Take", description="For a test.")(take)

    record = {
        "inputs": {"value": {}},
        "nodes": {"m": {"node": "take", "inputs": {"value": {"graph_input": "value"}}}},
    }
    saved = (
        Graph.compile(record, registry_of(declared(before))).run_sync({"value": given}).to_json()
    )

    Run.from_json(saved, Graph.compile(record, registry_of(declared(after)))).again_sync(
        {"value": given}
    )

    assert calls == [given, given]


def test_a_node_redeclared_with_the_same_code_to_no_longer_ask_is_called_again_and_never_takes_the_answers():
    """A node redeclared with ``asks`` turned off is called again, and never takes the earlier answers.

    ``approve`` asks through a helper, so turning ``asks`` off leaves its code as it was. Bo was answered yes, and then
    no. With "al" added above, the answers must not land on the wrong Bo, so every call is made again.
    """
    asking = {"on": True}
    calls: list[str] = []

    def decide(name: str) -> bool:
        if asking["on"]:
            raise Ask(f"Mail {name}?")
        return True

    def approve(name: str) -> bool:
        calls.append(name)
        return decide(name)

    def graph_of(definition: FunctionDefinition) -> Graph:
        return Graph.compile(
            _record({"each": _each, "a": definition}, [("each.result", "a.name")]),
            registry_of(_each, definition),
        )

    may_ask = node("approve", title="Approve", description="For a test.", asks=True)(approve)
    never_asks = node("approve", title="Approve", description="For a test.")(approve)
    first = graph_of(may_ask).run_sync({"items": ["bo", "bo"]})
    answered = first.with_answers(
        {w.id: answer for w, answer in zip(first.waiting, [True, False], strict=True)}
    ).resume_sync()
    asking["on"] = False
    calls.clear()

    again = (
        graph_of(never_asks)
        .with_inputs({"items": ["al", "bo", "bo"]}, previous=answered)
        .resume_sync()
    )

    assert again.results["a"]["result"] == [True, True, True] and calls == ["al", "bo", "bo"]


def test_a_node_redeclared_to_take_none_is_called_for_the_item_that_was_a_none_input():
    class Row(TypedDict):
        name: str
        email: str | None

    @node("rows", title="Rows", description="For a test.")
    def rows(text: str) -> Table[Row]:
        return pl.DataFrame(
            {"name": ["ida", "bo"], "email": ["i@a.dk", None]},
            schema={"name": pl.String, "email": pl.String},
        )

    @node("records", title="Records", description="For a test.")
    def records(table: Table[Row]) -> Series[Row]:
        return table.to_dicts()

    @node("send", title="Send", description="For a test.")
    def send(email: str) -> str:
        return f"to {email}"

    @node("send", title="Send or none", description="For a test.")
    def send_or_none(email: str | None) -> str:
        return f"to {email}"

    record = {
        "inputs": {"text": {}},
        "nodes": {
            "r": {"node": "rows", "inputs": {"text": {"graph_input": "text"}}},
            "p": {
                "node": "records",
                "inputs": {"table": {"sources": [{"node": "r", "output": "result"}]}},
            },
            "s": {
                "node": "send",
                "inputs": {
                    "email": {"sources": [{"node": "p", "output": "result", "field": "email"}]}
                },
            },
        },
    }
    saved = (
        Graph.compile(record, registry_of(rows, records, send)).run_sync({"text": "x"}).to_json()
    )

    again = Run.from_json(
        saved, Graph.compile(record, registry_of(rows, records, send_or_none))
    ).again_sync()

    assert again.results["s"]["result"] == ["to i@a.dk", "to None"]


def test_identical_items_finishing_out_of_order_after_forget_both_reuse_the_previous_outcome():
    calls: list[str] = []

    @node("a", title="A", description="For a test.", policy=Policy(concurrency=2))
    def a(text: str) -> Series[str]:
        return ["x"]

    @node("c", title="C", description="For a test.", policy=Policy(concurrency=2))
    def c(text: str) -> str:
        if text == "p":
            time.sleep(0.3)  # so the second item's arguments are ready first
        return "c"

    @node("b", title="B", description="For a test.")
    def b(x: str, y: str) -> str:
        calls.append(x + y)
        return x + y

    @node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    graph = Graph.compile(
        make_graph(
            split,
            a,
            c,
            b,
            edges=[
                ("split.result", "a.text"),
                ("split.result", "c.text"),
                ("a.result", "b.x"),
                ("c.result", "b.y"),
            ],
        ),
        registry_of(split, a, c, b),
    )
    first = graph.run_sync({"text": "p,q"})
    calls.clear()

    again = first.with_inputs(forget=["a", "c"]).resume_sync()

    assert (
        again.status == "complete"
        and again.results["b"] == {"result": [["xc"], ["xc"]]}
        and calls == []
    )


def _counted() -> tuple[Any, list[str]]:
    calls: list[str] = []

    @node("fetch", title="Fetch", description="For a test.")
    def fetch(text: str) -> str:
        calls.append(f"fetch {text}")
        return text.upper()

    @node("show", title="Show", description="For a test.")
    def show(text: str) -> str:
        calls.append(f"show {text}")
        return f"<{text}>"

    graph = Graph.compile(
        _record(
            {"each": _each, "f": fetch, "s": show},
            [("each.result", "f.text"), ("f.result", "s.text")],
        ),
        registry_of(_each, fetch, show),
    )
    return graph, calls


def test_forget_runs_a_node_again_though_nothing_changed_and_a_reader_that_receives_the_same_is_reused():
    graph, calls = _counted()
    run = graph.run_sync({"items": ["a", "b"]})
    calls.clear()

    again = run.with_inputs(forget=["f"]).resume_sync()

    assert calls == ["fetch a", "fetch b"] and again.results == run.results
    assert run.with_inputs(forget=[]).resume_sync().results == run.results and calls == [
        "fetch a",
        "fetch b",
    ]


def test_forget_is_not_started_survives_json_and_refuses_a_node_the_graph_lacks():
    graph, calls = _counted()
    run = graph.run_sync({"items": ["a"]})
    forgotten = run.with_inputs(forget=["f"])
    calls.clear()

    assert forgotten.status == "ready" and forgotten.results["f"] == {"result": None}
    assert Run.from_json(
        forgotten.to_json(), graph
    ).resume_sync().status == "complete" and calls == ["fetch a"]
    with pytest.raises(InvalidCallError) as refused:
        run.with_inputs(forget=["nope"])
    assert [(p.type, p.loc) for p in refused.value.problems] == [
        ("node_not_in_graph", ("forget", 0))
    ]


def test_a_forgotten_nodes_table_is_not_written_in_the_saved_run():
    @node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    graph = Graph.compile(_record({"s": split}), registry_of(split))
    run = graph.run_sync({"text": "a,b"})

    written = json.loads(run.with_inputs(forget=["s"]).to_json())

    assert "s" not in written["outcomes"] and "s" not in written.get("reusable", {})


def test_identical_answered_items_keep_their_answers_across_an_again_handed_back_as_across_one_to_the_end():
    run = _answered(["bo", "bo", "al"], [True, False, True])
    direct = run.again_sync({"items": ["eva", "bo", "bo", "al"]})
    hand_back = AsyncioEvent()
    hand_back.set()
    stopped = _events(run.with_inputs({"items": ["eva", "bo", "bo", "al"]}), hand_back=hand_back)[
        -1
    ].run

    through = Run.from_json(stopped.to_json(), run.graph).resume_sync()

    assert through.results == direct.results and direct.results["a"] == {
        "result": [None, True, False, True]
    }
    assert (
        [w.inputs for w in through.waiting]
        == [w.inputs for w in direct.waiting]
        == [{"name": "eva"}]
    )


def test_a_saved_run_of_a_node_redeclared_to_collect_its_loop_is_refused_naming_the_node():
    @node("count", title="Count", description="For a test.")
    def count(text: str) -> int:
        return len(text)

    @node("count", title="Count all", description="For a test.")
    def count_all(text: Series[str]) -> int:
        return len(text)

    @node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    record = {
        "inputs": {"text": {}},
        "nodes": {
            "s": {"node": "split", "inputs": {"text": {"graph_input": "text"}}},
            "c": {
                "node": "count",
                "inputs": {"text": {"sources": [{"node": "s", "output": "result"}]}},
            },
        },
    }
    saved = Graph.compile(record, registry_of(split, count)).run_sync({"text": "ab,c"}).to_json()

    with pytest.raises(InvalidCallError) as refused:
        Run.from_json(saved, Graph.compile(record, registry_of(split, count_all)))

    assert [(p.type, p.ctx["where"]) for p in refused.value.problems] == [
        ("saved_run_unreadable", "outcomes.c")
    ]


def test_identical_items_reuse_previous_answers_in_item_order_whatever_thread_finished_first():
    """Identical items reuse earlier answers in item order, whichever thread finished first.

    Item 1's upstream call finishes before item 0's, so item 1 is tried first. It still reuses the second answer.
    """
    from threading import Event as ThreadEvent

    first_done = ThreadEvent()

    @node(
        "fetch",
        title="Fetch",
        description="For a test.",
        policy=Policy(concurrency=2, reuse_when_inputs_match=False),
    )
    def fetch(name: str) -> str:
        if name == "bo-0":
            assert first_done.wait(timeout=10)  # item 0 comes back after item 1
        else:
            first_done.set()
        return "bo"

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        raise Ask(f"Mail {name}?")

    graph = Graph.compile(
        _record(
            {"each": _each, "f": fetch, "a": approve},
            [("each.result", "f.name"), ("f.result", "a.name")],
        ),
        registry_of(_each, fetch, approve),
    )
    first = graph.run_sync({"items": ["bo-0", "bo-1"]})
    answered = first.with_answers({w.id: w.loc[1:] == (0,) for w in first.waiting}).resume_sync()
    assert answered.results["a"]["result"] == [True, False]

    for _ in range(3):
        first_done.clear()
        again = answered.again_sync({"items": ["bo-0", "bo-1"]})
        assert again.results["a"]["result"] == [True, False] and again.waiting == []


def test_a_node_that_may_ask_on_threads_reuses_each_return_once_in_item_order_whatever_thread_finished_first():
    """``stamp`` may ask and runs on threads. It returned for two "bo"s without asking.

    The run goes again with "al" above them and a third "bo", and the second "bo" is fetched before the first. The two
    "bo"s still keep their own returns, first to first, and the third is called.
    """
    from threading import Event as ThreadEvent
    from threading import Lock

    first_fetched, counter, lock = ThreadEvent(), iter(range(1, 100)), Lock()
    calls: list[str] = []

    @node(
        "fetch",
        title="Fetch",
        description="For a test.",
        policy=Policy(concurrency=4, reuse_when_inputs_match=False),
    )
    def fetch(name: str) -> str:
        if name == "bo-0":
            assert first_fetched.wait(timeout=10)  # the first "bo" comes back after the second
        elif name == "bo-1":
            first_fetched.set()
        return name.split("-")[0]

    @node(
        "stamp", title="Stamp", description="For a test.", asks=True, policy=Policy(concurrency=4)
    )
    def stamp(name: str) -> str:
        with lock:
            calls.append(name)
            return f"{name}{next(counter)}"

    graph = Graph.compile(
        _record(
            {"each": _each, "f": fetch, "s": stamp},
            [("each.result", "f.name"), ("f.result", "s.name")],
        ),
        registry_of(_each, fetch, stamp),
    )
    first = graph.run_sync({"items": ["bo-0", "bo-1"]})
    returned = first.results["s"]["result"]

    for _ in range(3):
        first_fetched.clear()
        calls.clear()
        again = first.again_sync({"items": ["al", "bo-0", "bo-1", "bo-2"]})
        al, *reused, third = again.results["s"]["result"]
        assert (
            reused == returned
            and al.startswith("al")
            and third.startswith("bo")
            and third not in returned
        )
        assert sorted(calls) == ["al", "bo"] and again.waiting == []


@pytest.mark.parametrize(
    ("name", "results", "asked"), [("bo", [True, False], []), ("zz", [None, True], ["a@0"])]
)
def test_an_identical_item_waits_for_an_earlier_one_whose_upstream_asks_a_person_before_it_takes_an_answer(
    name: str, results: list[Any], asked: list[str]
) -> None:
    """An identical item waits to take an answer while an earlier item's upstream node is asking a person.

    Two items "x" both reach ``approve`` as "bo", and are answered yes, then no. ``pre`` is then forgotten, so it
    asks again for both. Told "bo" for the second "x" first, ``approve`` there takes no answer until the first "x"
    is told too. Told "bo", the first "x" takes yes and the second no. Told "zz", the first is asked, and the second
    is the first "bo" and takes yes.
    """

    @node("pre", title="Pre", description="For a test.", asks=True)
    def pre(name: str) -> str:
        raise Ask("Which name?")

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        raise Ask(f"Mail {name}?")

    graph = Graph.compile(
        _record(
            {"each": _each, "p": pre, "a": approve},
            [("each.result", "p.name"), ("p.result", "a.name")],
        ),
        registry_of(_each, pre, approve),
    )
    first = graph.run_sync({"items": ["x", "x"]})
    named = first.with_answers({w.id: "bo" for w in first.waiting}).resume_sync()
    answered = named.with_answers({w.id: place(w) == "a@0" for w in named.waiting}).resume_sync()

    again = answered.with_inputs(forget=["p"]).resume_sync()
    second_told = again.with_answers(again.waiting[1], "bo").resume_sync()
    assert (
        second_told.status == "waiting"
        and [place(w) for w in second_told.waiting] == ["p@0"]
        and second_told.results["a"]["result"] == [None, None]
    )

    told = second_told.with_answers(second_told.waiting[0], name).resume_sync()
    assert told.results["a"]["result"] == results and [place(w) for w in told.waiting] == asked


def test_identical_pages_keep_their_own_answers_when_the_first_pages_lines_come_back_last():
    """Identical pages keep their own answers, even when the first page's lines come back last.

    Two equal pages each have the line "a", answered yes on page 0 and no on page 1. On the next run, page 0's lines
    come back from their thread after page 1's. Page 1's line takes no answer until page 0's lines are known.
    """
    from threading import Event as ThreadEvent
    from threading import Lock

    second_returned, calls, lock = ThreadEvent(), [], Lock()

    @node(
        "split",
        title="Split",
        description="For a test.",
        policy=Policy(concurrency=2, reuse_when_inputs_match=False),
    )
    def split(page: str) -> Series[str]:
        with lock:
            calls.append(page)
            first_of_the_run = len(calls) % 2 == 1
        if first_of_the_run:
            assert second_returned.wait(timeout=10)  # page 0 comes back after page 1
        else:
            second_returned.set()
        return ["a"]

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(line: str) -> bool:
        raise Ask(f"Mail {line}?")

    graph = Graph.compile(
        _record(
            {"each": _each, "s": split, "a": approve},
            [("each.result", "s.page"), ("s.result", "a.line")],
        ),
        registry_of(_each, split, approve),
    )
    first = graph.run_sync({"items": ["p", "p"]})
    answered = first.with_answers({w.id: place(w) == "a@0@0" for w in first.waiting}).resume_sync()
    assert answered.results["a"]["result"] == [[True], [False]]

    for _ in range(3):
        second_returned.clear()
        again = answered.again_sync()
        assert again.results["a"]["result"] == [[True], [False]] and again.waiting == []


def test_again_with_the_same_inputs_keeps_the_waiting_questions_of_two_nodes_and_calls_nothing():
    """``again`` with the same inputs keeps the questions of two nodes waiting, and calls nothing.

    The graph is ``split -> ask_a -> ask_b``. ``a@0`` waits, and so do ``b@1`` and ``b@2``. ``again`` keeps all three.
    """
    calls: list[str] = []

    @node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split()

    @node("ask_a", title="Ask a", description="For a test.", asks=True)
    def ask_a(text: str) -> str:
        calls.append(f"a {text}")
        raise Ask(f"A {text}?")

    @node("ask_b", title="Ask b", description="For a test.", asks=True)
    def ask_b(text: str) -> str:
        calls.append(f"b {text}")
        raise Ask(f"B {text}?")

    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "s": {"node": "split", "inputs": {"text": {"graph_input": "text"}}},
                "a": {
                    "node": "ask_a",
                    "inputs": {"text": {"sources": [{"node": "s", "output": "result"}]}},
                },
                "b": {
                    "node": "ask_b",
                    "inputs": {"text": {"sources": [{"node": "a", "output": "result"}]}},
                },
            },
        },
        registry_of(split, ask_a, ask_b),
    )
    first = graph.run_sync({"text": "x y z"})
    second = first.with_answers({"a@1": "Y", "a@2": "Z"}).resume_sync()
    waiting = [w.id for w in second.waiting]
    assert [w.split("~")[0] for w in waiting] == ["a@0", "b@1", "b@2"]
    calls.clear()

    again = second.again_sync()

    assert [w.id for w in again.waiting] == waiting and calls == []
    assert again.with_answers({waiting[1]: "y", waiting[2]: "z"}).results["b"]["result"] == [
        None,
        "y",
        "z",
    ]


def test_an_inner_nodes_wrong_output_fails_where_the_node_is_inside_and_names_the_nodes_own_output():
    @node("a", title="A", description="For a test.")
    def a(x: str) -> int:
        return "not an int"  # type: ignore[return-value]

    @node("b", title="B", description="For a test.")
    def b(y: str) -> int:
        return 1

    box = subgraph(
        "sub",
        make_graph(a, b, edges=[], outputs={"a": "a.result", "b": "b.result"}),
        title="Sub",
        description="For a test.",
    )
    graph = Graph.compile(make_graph(box), registry_of(a, b, box))
    run = graph.run_sync({"x": "q", "y": "w"})

    assert list(graph.outputs) == ["a", "b"]
    assert (run.status, run.cause.type, run.cause.loc, run.cause.ctx["output"]) == (
        "failed",
        "invalid_output",
        ("sub", "a"),
        "result",
    )


def test_a_saved_run_stays_the_same_size_over_one_row_edits_at_ten_thousand_rows():
    """A saved run stays the same size over many one-row edits of a 10,000-row input.

    A node that completes drops the reusable outcomes it didn't reuse. So the saved run doesn't pile up the outcomes
    of every earlier run.
    """

    class Line(TypedDict):
        name: str
        text: str

    @node("read_lines", title="Read lines", description="For a test.")
    def read_lines(csv: str) -> Table[Line]:
        return pl.read_csv(StringIO(csv))

    @node("records", title="Records", description="For a test.")
    def records(table: Table[Line]) -> Series[Line]:
        return table.to_dicts()

    @node("enrich", title="Enrich", description="For a test.")
    def enrich(name: str, text: str) -> str:
        return f"{name}: {text[:20]}"

    graph = Graph.compile(
        {
            "inputs": {"csv": {}},
            "nodes": {
                "read": {"node": "read_lines", "inputs": {"csv": {"graph_input": "csv"}}},
                "records": {
                    "node": "records",
                    "inputs": {"table": {"sources": [{"node": "read", "output": "result"}]}},
                },
                "enrich": {
                    "node": "enrich",
                    "inputs": {
                        "name": {
                            "sources": [{"node": "records", "output": "result", "field": "name"}]
                        },
                        "text": {
                            "sources": [{"node": "records", "output": "result", "field": "text"}]
                        },
                    },
                },
            },
        },
        registry_of(read_lines, records, enrich),
    )
    csv = "name,text\n" + "".join(f"p{i},some text for row {i}\n" for i in range(10_000))
    run = graph.run_sync({"csv": csv})
    sizes = []
    for edit in range(5):
        run = Run.from_json(run.to_json(), graph).again_sync(
            {"csv": csv.replace("p5,", f"p5v{edit},", 1)}
        )
        sizes.append(len(run.to_json()))

    assert run.status == "complete" and max(sizes) - min(sizes) < 100, sizes


def test_an_edited_graph_reuses_the_previous_runs_outcomes_of_the_nodes_the_edit_left_unchanged():
    """An edited graph reuses the previous run's outcomes for the nodes the edit left alone.

    The author changes the last node's prompt. Its 300 calls run again, but the 300 calls before it don't.
    """
    calls: list[str] = []

    @node("enrich", title="Enrich", description="For a test.")
    def enrich(text: str) -> str:
        calls.append(f"enrich {text}")
        return text.upper()

    @node("summarize", title="Summarize", description="For a test.")
    def summarize(text: str, prompt: str) -> str:
        calls.append(f"summarize {text}")
        return f"{prompt}: {text}"

    registry = registry_of(_each, enrich, summarize)

    def drawn(prompt: str) -> Any:
        return Graph.compile(
            _record(
                {"each": _each, "e": enrich, "s": summarize},
                [("each.result", "e.text"), ("e.result", "s.text")],
                constants={"s.prompt": prompt},
            ),
            registry,
        )

    texts = [f"t{i}" for i in range(300)]
    first = drawn("Short").run_sync({"items": texts})
    calls.clear()
    edited = drawn("Long")
    assert edited.fingerprint != first.graph.fingerprint

    second = edited.with_inputs(
        {"items": texts}, previous=Run.from_json(first.to_json(), first.graph)
    ).resume_sync()

    assert second.results["s"]["result"][0] == "Long: T0" and calls == [
        f"summarize T{i}" for i in range(300)
    ]
    calls.clear()
    assert (
        edited.with_inputs({"items": texts}, previous=second).resume_sync().results
        == second.results
        and calls == []
    )


def test_an_edited_node_in_the_middle_is_called_again_with_the_nodes_it_feeds_and_the_nodes_above_it_are_not():
    calls: list[str] = []

    @node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        calls.append("split")
        return text.split()

    @node("tag", title="Tag", description="For a test.")
    def tag(text: str, mark: str) -> str:
        calls.append(f"tag {text}")
        return text + mark

    @node("shout", title="Shout", description="For a test.")
    def shout(text: str) -> str:
        calls.append(f"shout {text}")
        return text.upper()

    registry = registry_of(split, tag, shout)

    def drawn(mark: str) -> Any:
        return Graph.compile(
            _record(
                {"w": split, "t": tag, "s": shout},
                [("w.result", "t.text"), ("t.result", "s.text")],
                constants={"t.mark": mark},
            ),
            registry,
        )

    first = drawn("!").run_sync({"text": "a b"})
    calls.clear()

    second = drawn("?").with_inputs({"text": "a b"}, previous=first).resume_sync()

    assert second.results["s"]["result"] == ["A?", "B?"] and calls == [
        "tag a",
        "tag b",
        "shout a?",
        "shout b?",
    ]


def test_a_waiting_run_moves_onto_an_edited_record_with_its_answers_and_its_questions_under_the_same_ids():
    """A run waiting on a person moves onto an edited record as a new run with ``previous=`` the old one.

    The saved run reads back only into its own record, so a host loads it there and starts the edited record from
    it. The edit is a constant no asking call reads, so no done call is made again, the answer carries, and the
    question still waiting keeps its waiting id.
    """
    calls: list[str] = []

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        calls.append(name)
        raise Ask(f"Pay {name}?")

    @node("tally", title="Tally", description="For a test.")
    def tally(approved: Series[bool], prefix: str) -> str:
        return f"{prefix}{sum(approved)} of {len(approved)}"

    registry = registry_of(_each, approve, tally)

    def drawn(prefix: str) -> Any:
        return Graph.compile(
            _record(
                {"each": _each, "a": approve, "t": tally},
                [("each.result", "a.name"), ("a.result", "t.approved")],
                constants={"t.prefix": prefix},
            ),
            registry,
        )

    old_graph, edited = drawn("v1: "), drawn("v2: ")
    run = old_graph.run_sync({"items": ["ida", "bo"]})
    run = run.with_answers(run.waiting[0].id, True).resume_sync()
    saved = run.to_json()
    with pytest.raises(InvalidCallError) as refused:
        Run.from_json(saved, edited)
    calls.clear()
    old = Run.from_json(saved, old_graph)

    moved = edited.with_inputs(old.inputs, max_items=old.max_items, previous=old).resume_sync()

    assert refused.value.problems[0].type == "saved_run_of_another_graph"
    assert calls == [] and [w.id for w in moved.waiting] == [w.id for w in old.waiting]
    assert [(a.loc, a.answer) for a in moved.asked] == [(("a", 0), {"result": True})]
    finished = moved.with_answers(moved.waiting[0].id, False).resume_sync()
    assert calls == [] and finished.results["t"]["result"] == "v2: 1 of 2"


def test_a_waiting_call_an_edit_moves_to_another_item_waits_there_and_its_old_id_names_the_new_one():
    """A question still waiting goes on waiting at its item's new place when an edit to the record moves the item.

    The edit puts a new item first, through a constant. The new item is asked, the answered item keeps its answer,
    and the waiting one waits one place on, so its old id is ``not_waiting`` with the new id in ``ctx.moved_to``.
    """
    calls: list[str] = []

    @node("names", title="Names", description="For a test.")
    def names(text: str, first: str) -> Series[str]:
        return [first, *text.split()] if first else text.split()

    @node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        calls.append(name)
        raise Ask(f"Pay {name}?")

    registry = registry_of(names, approve)

    def drawn(first: str) -> Any:
        return Graph.compile(
            _record(
                {"n": names, "a": approve}, [("n.result", "a.name")], constants={"n.first": first}
            ),
            registry,
        )

    old = drawn("").run_sync({"text": "ida bo"})
    old = old.with_answers(old.waiting[0].id, True).resume_sync()
    calls.clear()

    moved = drawn("al").with_inputs(old.inputs, previous=old).resume_sync()

    (bo,) = old.waiting
    assert calls == ["al"] and [place(w) for w in moved.waiting] == ["a@0", "a@2"]
    assert [(a.loc, a.answer) for a in moved.asked] == [(("a", 1), {"result": True})]
    with pytest.raises(InvalidCallError) as refused:
        moved.with_answers(bo.id, True)
    (problem,) = refused.value.problems
    assert (problem.type, problem.ctx["moved_to"]) == ("not_waiting", moved.waiting[1].id)
    assert moved.waiting[1].id.partition("~")[2] == bo.id.partition("~")[2]


def test_again_and_with_inputs_take_inputs_by_name_in_a_mapping_as_graph_run_does():
    @node("upper", title="Upper", description="For a test.")
    def upper(text: str) -> str:
        return text.upper()

    @node("join", title="Join", description="For a test.")
    def join(a: str, b: str) -> str:
        return a + b

    box = subgraph("box", make_graph(join), title="Box", description="For a test.")
    graph = Graph.compile(
        make_graph(
            ("u", upper),
            ("e", box),
            edges=[],
            inputs={"first-half": "e.a", "second-half": "e.b"},
            outputs={"upper": "u.result", "joined": "e.result"},
        ),
        registry_of(upper, join, box),
    )
    first = graph.run_sync({"text": "a", "first-half": "x", "second-half": "y"})

    assert first.again_sync({"text": "b"}).outputs == {"upper": "B", "joined": "xy"}
    assert first.again_sync({"first-half": "z"}).outputs == {"upper": "A", "joined": "zy"}
    assert first.with_inputs({"second-half": "w", "text": "c"}).resume_sync().outputs == {
        "upper": "C",
        "joined": "xw",
    }


def test_an_outcome_called_under_another_limit_or_other_choices_is_never_reused():
    """An outcome from a call made under another limit, or other choices, is never reused.

    Reuse compares input types too. An input whose limit or choices changed may refuse the same value. So the node is
    called again, and the value on the edge is checked against the limit of the graph that runs.
    """
    called: list[int] = []

    @node("give", title="Give", description="For a test.")
    def give(n: int) -> int:
        return n

    def graph_taking(hint: object):
        @node("take", title="Take", description="For a test.")
        def take(n: hint) -> int:  # type: ignore[valid-type]
            called.append(n)
            return n

        record = {
            "inputs": {"n": {}},
            "nodes": {
                "g": {"node": "give", "inputs": {"n": {"graph_input": "n"}}},
                "t": {
                    "node": "take",
                    "inputs": {"n": {"sources": [{"node": "g", "output": "result"}]}},
                },
            },
        }
        return Graph.compile(record, registry_of(give, take))

    loose = graph_taking(Annotated[int, Param(ge=0)])
    first = loose.run_sync({"n": 3})
    assert first.status == "complete" and called == [3]

    same = (
        graph_taking(Annotated[int, Param(ge=0, title="N")])
        .with_inputs({"n": 3}, previous=first)
        .resume_sync()
    )
    assert same.status == "complete" and called == [3]  # a title changes nothing that is read

    tight = (
        graph_taking(Annotated[int, Param(ge=5)])
        .with_inputs({"n": 3}, previous=first)
        .resume_sync()
    )
    assert tight.status == "failed" and tight.cause.type == "invalid_edge_value"

    chosen = (
        graph_taking(Annotated[int, Param(choices=[1, 2])])
        .with_inputs({"n": 3}, previous=first)
        .resume_sync()
    )
    assert chosen.status == "failed" and chosen.cause.type == "invalid_edge_value"


def test_again_with_the_same_inputs_keeps_each_call_its_own_outcome_when_equal_arguments_gave_different_outputs():
    counter = iter(range(1, 100))
    calls: list[str] = []

    @node("stamp", title="Stamp", description="For a test.")
    def stamp(line: str) -> str:
        calls.append(line)
        return f"{line}{next(counter)}"

    graph = Graph.compile(
        _record({"each": _each, "stamp": stamp}, [("each.result", "stamp.line")]),
        registry_of(_each, stamp),
    )
    first = graph.run_sync({"items": ["a", "a", "b"]})
    assert first.results["stamp"]["result"] == ["a1", "a2", "b3"]

    again = first.again_sync({"items": ["a", "a", "b"]})

    assert again.results["stamp"]["result"] == ["a1", "a2", "b3"] and calls == ["a", "a", "b"]


def test_outputs_redeclared_as_branches_are_called_again_never_reused():
    """Which outputs are branches is in the code fingerprint.

    A call that gave both ``a`` and ``b`` a value, reused once they are branches wired into one input, would give a
    call two branches with a value. So the node is called again, and fails as a fresh call does.
    """

    @dataclass(frozen=True)
    class Plain:
        a: int
        b: int

    @dataclass(frozen=True)
    class Branched:
        a: int = SKIPPED
        b: int = SKIPPED

    def both_of(returned: type) -> Any:
        """Declares one function, the same code each time, returning ``returned``."""

        def f(n: int) -> Any:
            return returned(a=n, b=n + 100)

        f.__annotations__["return"] = returned
        return node("f", title="F", description="For a test.")(f)

    @node("keep", title="Keep", description="For a test.")
    def keep(x: int) -> int:
        return x

    plain, branched = both_of(Plain), both_of(Branched)
    first = Graph.compile(
        make_graph(plain, keep, edges=[("f.a", "keep.x")]), registry_of(plain, keep)
    ).run_sync({"n": 1})
    graph = Graph.compile(
        make_graph(branched, keep, edges=[("f.a", "keep.x"), ("f.b", "keep.x")]),
        registry_of(branched, keep),
    )
    assert graph.run_sync({"n": 1}).cause.type == "invalid_output"
    reused = graph.with_inputs({"n": 1}, previous=first).resume_sync()
    assert (reused.status, reused.cause.type) == ("failed", "invalid_output")


# -- the inputs of a run, and moving it to an edited graph ------------------------------------------------------


@node("marked", title="Marked", description="For a test.")
def marked(line: str, mark: str = "!") -> str:
    return line + mark


def _marking(mark: str) -> Graph[None]:
    """Returns a graph of ``marked`` whose graph input ``mark`` has the default ``mark``."""
    return Graph.compile(make_graph(marked, defaults={"marked.mark": mark}), registry_of(marked))


def _stored(run: Run) -> Run:
    return Run.from_json(run.to_json(), run.graph)


@pytest.mark.parametrize("kept", [lambda run: run, _stored], ids=["in-memory", "stored"])
def test_a_run_moved_to_an_edited_graph_takes_its_defaults_and_keeps_what_the_caller_gave(kept):
    old = kept(_marking("!").run_sync({"line": "a"}))
    assert dict(old.inputs) == {"line": "a"} and old.outputs == {"result": "a!"}

    def moved(run: Run, **changed: object) -> dict[str, object]:
        inputs = {**run.inputs, **changed}
        return _marking("?").with_inputs(inputs, previous=run).resume_sync().outputs

    assert moved(old) == {"result": "a?"}
    assert moved(old, mark="!") == {"result": "a!"}
    given = kept(_marking("!").run_sync({"line": "a", "mark": "#"}))
    assert dict(given.inputs) == {"line": "a", "mark": "#"}
    assert moved(given) == {"result": "a#"}
    # the default's own value counts as left out, before a save as after one
    assert dict(kept(_marking("!").run_sync({"line": "a", "mark": "!"})).inputs) == {"line": "a"}


def test_a_run_moves_to_a_graph_that_no_longer_has_an_input_the_caller_left_out():
    old = _marking("!").run_sync({"line": "a"})
    constant = Graph.compile(
        make_graph(marked, constants={"marked.mark": "."}), registry_of(marked)
    )
    assert constant.with_inputs(old.inputs, previous=old).resume_sync().outputs == {"result": "a."}


def test_a_run_moved_to_a_graph_that_requires_an_input_the_caller_left_out_is_told_so():
    old = _marking("!").run_sync({"line": "a"})
    required = Graph.compile(
        make_graph(marked, inputs={"line": "marked.line", "mark": "marked.mark"}).model_copy(
            update={"inputs": {"line": GraphInputRecord(), "mark": GraphInputRecord()}}
        ),
        registry_of(marked),
    )
    with pytest.raises(InvalidCallError) as refused:
        required.with_inputs(old.inputs, previous=old)
    assert [(p.type, p.loc) for p in refused.value.problems] == [
        ("missing_input", ("inputs", "mark"))
    ]
    before = {**old.inputs, "mark": old.graph.inputs["mark"].default}
    assert required.with_inputs(before, previous=old).resume_sync(up_to=[]).outputs == old.outputs


@pytest.mark.parametrize("kept", [lambda run: run, _stored], ids=["in-memory", "stored"])
def test_a_run_made_from_a_run_keeps_its_own_value_where_only_its_json_is_the_defaults(kept):
    """``run.inputs`` leaves the value out, and a node can still tell the two apart."""

    @node("keys", title="Keys", description="For a test.")
    def keys(sizes: dict[str, int], mark: str) -> str:
        return ",".join(sizes) + mark

    graph = Graph.compile(
        make_graph(keys, defaults={"keys.sizes": {"b": 1, "a": 2}}), registry_of(keys)
    )
    run = kept(graph.run_sync({"sizes": {"a": 2, "b": 1}, "mark": "!"}))
    assert dict(run.inputs) == {"mark": "!"}
    assert run.outputs == {"result": "a,b!"}
    assert run.again_sync({"mark": "?"}).outputs == {"result": "a,b?"}
    assert run.again_sync(forget=["keys"]).outputs == {"result": "a,b!"}


def test_a_default_a_node_changed_into_what_json_cannot_write_shows_in_the_runs_inputs():
    """A node must not change a value it is given. One that does has its run read all the same."""

    @node("spoils", title="Spoils", description="For a test.")
    def spoils(values: Any) -> int:
        values.append(object())
        return len(values)

    graph = Graph.compile(make_graph(spoils, defaults={"spoils.values": [1]}), registry_of(spoils))
    ready = graph.with_inputs()
    assert dict(ready.inputs) == {}
    assert list(ready.resume_sync().inputs) == ["values"]


def test_a_run_made_from_a_run_keeps_what_was_given_and_calls_nothing_again():
    run = _marking("!").run_sync({"line": "a", "mark": "#"})
    changed = _stored(run).again_sync({"line": "b"})
    assert dict(changed.inputs) == {"line": "b", "mark": "#"} and changed.outputs == {
        "result": "b#"
    }
    again = _marking("!").run_sync({"line": "a"}).with_inputs()
    assert dict(again.inputs) == {"line": "a"}
    assert again.resume_sync(up_to=[]).outputs == {"result": "a!"}


@pytest.mark.parametrize(
    ("default", "given", "same"),
    [
        (1, 1, True),
        (1, 1.0, False),
        (1, True, False),
        (0, False, False),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}, True),
        ([1, 2], [2, 1], False),
        (None, None, True),
    ],
)
def test_an_input_is_the_default_when_its_json_is(default, given, same):
    """Python's ``==`` says ``1 == 1.0 == True``, and a saved run doesn't."""

    @node("anything", title="Anything", description="For a test.")
    def anything(value: Any) -> str:
        return repr(value)

    graph = Graph.compile(
        make_graph(anything, defaults={"anything.value": default}), registry_of(anything)
    )
    run = graph.run_sync({"value": given})
    assert dict(run.inputs) == ({} if same else {"value": given})
    assert dict(_stored(run).inputs) == dict(run.inputs)


def test_a_table_is_the_default_when_its_columns_types_and_cells_are():
    @node("rows", title="Rows", description="For a test.")
    def rows(table: Table) -> int:
        return table.height

    graph = Graph.compile(
        make_graph(rows, defaults={"rows.table": [{"a": 1, "b": "x"}]}), registry_of(rows)
    )
    same = pl.DataFrame({"a": [1], "b": ["x"]})
    assert list(graph.run_sync({"table": same}).inputs) == []
    for other in (same.select("b", "a"), same.with_columns(a=pl.lit(1.0)), same.clear()):
        run = graph.run_sync({"table": other})
        assert list(run.inputs) == list(_stored(run).inputs) == ["table"]
