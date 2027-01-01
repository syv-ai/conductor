"""Tests for ``run.progress`` and for ``run.estimate()``.

``run.progress`` says how far a run has come: for each node, how many calls are finished, how many wait for a person,
and how many are known so far. ``run.estimate()`` gives the same numbers once it has called only the nodes whose ``Policy``
says they cost nothing.

Most tests use the graph ``upload -> read -> approve``. ``upload`` costs nothing and returns the documents it is
given. ``read`` finds the invoices in a document, and stands in for a call that costs something. ``approve`` asks a
person about each invoice.
"""

import json
import time
from typing import Any

import pytest
from conductor import (
    Ask,
    CallCount,
    Context,
    Graph,
    InvalidCallError,
    NodeDeclarationError,
    NodeError,
    NodeRegistry,
    Policy,
    Run,
    RunProgress,
    Series,
    make_graph,
    node,
    subgraph,
)

from tests.test_core.nodes import registry_of

FREE = Policy(costs_nothing=True)
CALLS: list[str] = []


@node("upload", title="Upload", description="For a test.", policy=FREE)
def upload(files: list[str]) -> Series[str]:
    CALLS.append("upload")
    return files


@node("read", title="Read", description="For a test.")
def read(document: str) -> Series[str]:
    CALLS.append("read")
    return [f"{document}#{index}" for index in range(int(document[-1]))]


@node("approve", title="Approve", description="For a test.", asks=True)
def approve(invoice: str) -> bool:
    raise Ask(f"Approve {invoice}?")


def _graph(*definitions: Any, edges: list[tuple[str, str]]) -> Graph:
    graph = Graph.compile(make_graph(*definitions, edges=edges), registry_of(*definitions))
    assert not graph.problems
    return graph


def _invoices() -> Graph:
    return _graph(
        upload,
        read,
        approve,
        edges=[("upload.result", "read.document"), ("read.result", "approve.invoice")],
    )


def test_a_run_nothing_was_called_for_knows_only_its_first_node() -> None:
    progress = Run(_invoices(), {"files": ["d2", "d1"]}).progress

    assert progress.nodes == {
        "upload": CallCount(finished=0, waiting=0, skipped=0, left_out=0, known=1, total=1),
        "read": CallCount(finished=0, waiting=0, skipped=0, left_out=0, known=0, total=None),
        "approve": CallCount(finished=0, waiting=0, skipped=0, left_out=0, known=0, total=None),
    }
    assert (progress.finished, progress.known, progress.total) == (0, 1, None)


def test_an_estimate_calls_only_the_free_nodes_and_leaves_the_run_as_it_was() -> None:
    CALLS.clear()
    run = Run(_invoices(), {"files": ["d2", "d1"]})
    before = run.progress
    estimated = run.estimate_sync()

    assert CALLS == ["upload"]
    assert estimated.nodes["read"] == CallCount(
        finished=0, waiting=0, skipped=0, left_out=0, known=2, total=2
    )
    assert estimated.nodes["approve"].total is None
    assert run.progress == before and run.status == "ready"
    run.resume_sync()
    assert CALLS == ["upload", "upload", "read", "read"]


def test_the_total_is_a_floor_then_exact_with_the_waiting_calls_counted() -> None:
    run = Run(_invoices(), {"files": ["d2", "d1"]}).resume_sync()

    assert run.status == "waiting"
    assert run.progress.nodes["approve"] == CallCount(
        finished=0, waiting=3, skipped=0, left_out=0, known=3, total=3
    )
    assert (run.progress.finished, run.progress.waiting, run.progress.total) == (3, 3, 6)
    answered = run.answer(run.waiting[0], True).resume_sync()
    assert answered.progress.nodes["approve"] == CallCount(
        finished=1, waiting=2, skipped=0, left_out=0, known=3, total=3
    )


def test_known_grows_while_a_series_above_is_missing_somewhere() -> None:
    @node("read", title="Read", description="For a test.")
    def read_all_but_d1(document: str) -> Series[str]:
        if document == "d1":
            raise NodeError("d1 cannot be read")
        return [f"{document}#{index}" for index in range(int(document[-1]))]

    graph = _graph(
        upload,
        read_all_but_d1,
        approve,
        edges=[("upload.result", "read.document"), ("read.result", "approve.invoice")],
    )
    # one document is read, and the other fails
    run = Run(graph, {"files": ["d2", "d1"]}).resume_sync()

    assert run.cause is not None and run.cause.loc == ("read", 1)
    assert run.progress.nodes["approve"] == CallCount(
        finished=0, waiting=0, skipped=0, left_out=0, known=2, total=None
    )


def test_a_run_read_back_has_the_same_progress_and_saves_none() -> None:
    graph = _invoices()
    run = Run(graph, {"files": ["d2", "d1"]}).resume_sync()

    assert "progress" not in run.to_json()
    assert Run.from_json(run.to_json(), graph).progress == run.progress


def test_an_estimate_needs_no_context_though_a_node_it_never_calls_takes_one() -> None:
    """A node that takes the context can't cost nothing, so the calls left are counted before there is any context."""

    @node("mail", title="Mail", description="For a test.")
    def mail(ctx: Context[int], document: str) -> str:
        return document

    registry = NodeRegistry(context_type=int)
    registry.add(upload, mail)
    record = make_graph(upload, mail, edges=[("upload.result", "mail.document")])
    run = Run(Graph.compile(record, registry), {"files": ["d2", "d1"]})

    assert run.estimate_sync().nodes["mail"].total == 2
    with pytest.raises(InvalidCallError) as refused:
        run.resume_sync()
    assert refused.value.problems[0].type == "context_missing"


def test_an_estimate_starts_no_call_once_its_timeout_has_passed() -> None:
    @node("slow", title="Slow", description="For a test.", policy=FREE)
    def slow(files: list[str]) -> list[str]:
        time.sleep(0.05)
        return files

    graph = _graph(
        slow,
        upload,
        read,
        edges=[("slow.result", "upload.files"), ("upload.result", "read.document")],
    )
    run = Run(graph, {"files": ["d2"]})

    assert run.estimate_sync(timeout=0.01).nodes["read"].total is None
    assert run.estimate_sync(timeout=60).nodes["read"].total == 1
    with pytest.raises(InvalidCallError) as refused:
        run.estimate_sync(timeout=0)
    assert refused.value.problems[0].type == "invalid_limit"


@pytest.mark.parametrize(
    ("raised", "waiting"), [(Ask("Which files?"), 1), (NodeError("No files."), 0)]
)
def test_a_free_node_that_asks_or_fails_ends_an_estimate_with_what_is_known(
    raised: Exception, waiting: int
) -> None:
    @node("pick", title="Pick", description="For a test.", policy=FREE, asks=True)
    def pick(files: list[str]) -> Series[str]:
        raise raised

    run = Run(_graph(pick, read, edges=[("pick.result", "read.document")]), {"files": []})

    assert run.estimate_sync() == run.resume_sync().progress
    assert run.estimate_sync().nodes["pick"] == CallCount(
        finished=0, waiting=waiting, skipped=0, left_out=0, known=1, total=1
    )


def test_an_estimate_of_free_nodes_only_finishes_every_call() -> None:
    progress = Run(_graph(upload, edges=[]), {"files": ["a"]}).estimate_sync()

    assert (progress.finished, progress.total) == (1, 1)


def test_an_estimate_counts_the_items_of_a_series_over_the_item_limit() -> None:
    run = Run(_invoices(), {"files": ["d2", "d1", "d3"]}, max_items=2)

    assert run.estimate_sync().nodes["read"].total == 3


def test_a_subgraph_node_counts_the_calls_of_the_nodes_inside_it() -> None:
    @node("double", title="Double", description="For a test.")
    def double(value: int) -> int:
        return value * 2

    @node("numbers", title="Numbers", description="For a test.", policy=FREE)
    def numbers(count: int) -> Series[int]:
        return list(range(count))

    twice = subgraph("twice", make_graph(double, double), title="Twice", description="For a test.")
    graph = Graph.compile(
        make_graph(numbers, twice, edges=[("numbers.result", "twice.value")]),
        registry_of(numbers, twice, double),
    )
    progress = Run(graph, {"count": 3}).estimate_sync()

    assert list(progress.nodes) == ["numbers", "twice/double-1", "twice/double-2", "twice"]
    assert progress.nodes["twice"] == CallCount(
        finished=0, waiting=0, skipped=0, left_out=0, known=6, total=6
    )
    assert (progress.known, progress.total) == (7, 7)


def test_progress_is_json_a_host_reads_back() -> None:
    progress = Run(_invoices(), {"files": ["d1"]}).estimate_sync()

    assert RunProgress.model_validate_json(progress.model_dump_json()) == progress


def test_a_free_node_is_refused_the_run_context() -> None:
    class HostContext:
        pass

    with pytest.raises(NodeDeclarationError, match="costs_nothing") as raised:

        @node("sign", title="Sign", description="For a test.", policy=FREE)
        def sign(ctx: Context[HostContext], text: str) -> str:
            return text

    assert raised.value.problems[0].type == "costs_nothing_takes_context"


def test_a_count_reads_what_4_x_stored_and_writes_the_name_it_has_now() -> None:
    """A 4.x worker stored ``none_input`` in each row, and its runs go on under the worker of today."""
    stored = {"finished": 3, "waiting": 0, "skipped": 0, "none_input": 1, "known": 3, "total": 3}
    count = CallCount.model_validate_json(json.dumps(stored))
    assert count.left_out == 1
    assert list(json.loads(count.model_dump_json())) == [
        "finished",
        "waiting",
        "skipped",
        "left_out",
        "known",
        "total",
    ]
