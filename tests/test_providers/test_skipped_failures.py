"""Tests for a served run with calls that failed and that the run went on without (``Policy(on_failure="skip")``)."""

from __future__ import annotations

import asyncio
import json
from threading import Event as ThreadEvent
from typing import Any

from conductor import GraphRecord, NodeError, NodeRegistry, Policy, Series, make_graph
from conductor_providers import RunOutcome, RunView, Worker
from pytest import LogCaptureFixture

from tests.test_providers.in_memory import EVERY_RUN, MemoryStore


def _letters(gate: ThreadEvent, calls: list[str]) -> tuple[NodeRegistry[Any], GraphRecord]:
    """Returns ``split -> work``, where ``work`` fails for ``b`` and, for ``c``, waits for ``gate`` first."""
    registry = NodeRegistry()

    @registry.node("split", title="Split", description="For a test.")
    def split(letters: str) -> Series[str]:
        return list(letters)

    @registry.node(
        "work", title="Work", description="For a test.", policy=Policy(on_failure="skip")
    )
    def work(letter: str) -> str:
        calls.append(letter)
        if letter == "b":
            raise NodeError("No such letter.", type="no_letter")
        if letter == "c":
            gate.wait(5)
        return letter.upper()

    return registry, make_graph(split, work)


def _worker(store: MemoryStore, registry: NodeRegistry[Any]) -> Worker[Any, Any]:
    worker: Worker[Any, Any] = Worker(
        store, nodes_for=lambda metadata: registry, checkpoint_every=0
    )
    return worker


async def _started(worker: Worker[Any, Any], graph: GraphRecord, letters: str = "abc") -> str:
    return (await worker.create(graph, {"letters": letters}, {"user": "anna"}, allows=EVERY_RUN)).id


def _failures(view: RunView) -> list[tuple[str, tuple[str | int, ...]]]:
    return [(problem.type, problem.loc) for problem in view.failed_calls]


async def test_a_served_run_shows_its_failed_calls_while_it_runs_and_once_it_is_complete():
    gate, calls, store = ThreadEvent(), [], MemoryStore()
    registry, graph = _letters(gate, calls)
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph)
        row = await store.until(run_id, lambda row: "no_letter" in row.outcome)
        assert row.status == "running" and _failures(RunView.of_row(row)) == [
            ("no_letter", ("work", 1))
        ]
        gate.set()
        ended = await store.ended(run_id)

    assert (ended.status, ended.cause, ended.outputs) == (
        "complete",
        None,
        {"result": ["A", None, "C"]},
    )
    assert _failures(ended) == [("no_letter", ("work", 1))]
    events = [event["type"] for event in await store.stored_events(run_id)]
    assert events.count("node_failed") == 1 and events[-1] == "run_end"


async def test_a_cancel_of_a_run_no_worker_holds_keeps_its_failed_calls():
    gate, store = ThreadEvent(), MemoryStore()
    registry, graph = _letters(gate, [])
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, "abcd")
        await store.until(run_id, lambda row: "no_letter" in row.outcome)
        asyncio.get_running_loop().call_later(0.1, gate.set)
    # handed back at the shutdown with a call left to make, and free for any worker
    assert store.rows[run_id].status == "running"

    cancelled = await worker.cancel(run_id, allows=EVERY_RUN)

    assert (cancelled.status, _failures(cancelled)) == ("cancelled", [("no_letter", ("work", 1))])


async def test_a_skipped_failure_is_not_said_to_be_made_again_after_a_shutdown(
    caplog: LogCaptureFixture,
):
    gate, calls, store = ThreadEvent(), [], MemoryStore()
    registry, graph = _letters(gate, calls)
    first = _worker(store, registry)
    async with first.serving():
        run_id = await _started(first, graph, "abcd")
        await store.until(run_id, lambda row: "no_letter" in row.outcome)
        asyncio.get_running_loop().call_later(0.1, gate.set)
    assert not [r for r in caplog.records if "as the worker shut down" in r.getMessage()]

    async with _worker(store, registry).serving():
        ended = await store.ended(run_id)
    assert (_failures(ended), calls) == ([("no_letter", ("work", 1))], ["a", "b", "c", "d"])


def test_an_outcome_stored_without_failed_calls_reads_as_one_with_none():
    outcome = RunOutcome.model_validate_json(json.dumps({"waiting": [], "outputs": None}))
    assert outcome.failed_calls == []
