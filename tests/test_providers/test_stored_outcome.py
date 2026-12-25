"""Tests of what a run's row says between and after its writes: its ``outcome``, and the progress in its ``state``.

A checkpoint leaves ``outcome`` out while nothing new waits, so what a reader is shown comes from more than one write.
These tests hold the row to one rule: after every write, ``RunView.of_row`` shows what the row's own ``run`` says.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from threading import Event as ThreadEvent
from typing import Any

import pytest
from conductor import Ask, Graph, GraphRecord, NodeRegistry, Run, Series, make_graph
from conductor.events import RunCheckpoint
from conductor_providers.fastapi import RunChanges, RunView, RunWrite, StoredRun, Worker
from conductor_providers.fastapi.testing import resume_here

from tests.test_providers.in_memory import (
    EVERY_RUN,
    MemoryStore,
    asking,
    is_checkpoint,
    left_running,
)

ANNA = {"user": "anna"}


def _worker(store: MemoryStore, registry: NodeRegistry[Any]) -> Worker[Any, Any]:
    """A worker that writes a checkpoint after every outcome."""
    return Worker(store, nodes_for=lambda metadata: registry, checkpoint_every=0)


def _two_questions_around_a_loop() -> tuple[NodeRegistry[Any], GraphRecord, ThreadEvent]:
    """Builds a graph that asks ``a_first``, then calls ``c_each`` for six items, then asks ``d_second``.

    ``c_each`` waits for the gate from its fourth item on. ``f_note`` is called once ``d_second`` has asked, so a
    checkpoint comes after the second question.

    Returns:
        The registry, the graph, and the gate.
    """
    registry, gate = NodeRegistry(), ThreadEvent()

    @registry.node("a_first", title="First", description="For a test.", asks=True)
    def first(text: str) -> bool:
        raise Ask(f"Start on {text}?")

    @registry.node("b_many", title="Many", description="For a test.")
    def many(n: int) -> Series[int]:
        return list(range(n))

    @registry.node("c_each", title="Each", description="For a test.")
    def each(i: int) -> int:
        time.sleep(0.005)
        if i >= 3:
            gate.wait(5)
        return i

    @registry.node("c_sum", title="Sum", description="For a test.")
    def add(numbers: Series[int]) -> int:
        return sum(numbers)

    @registry.node("d_second", title="Second", description="For a test.", asks=True)
    def second(total: int) -> bool:
        raise Ask(f"Book {total}?")

    @registry.node("e_end", title="End", description="For a test.")
    def end(first: bool, second: bool) -> bool:
        return first and second

    @registry.node("f_note", title="Note", description="For a test.")
    def note(total: int) -> int:
        time.sleep(0.02)
        return total

    graph = make_graph(
        first,
        many,
        each,
        add,
        second,
        end,
        note,
        edges=[
            ("b_many.result", "c_each.i"),
            ("c_each.result", "c_sum.numbers"),
            ("c_sum.result", "d_second.total"),
            ("c_sum.result", "f_note.total"),
            ("a_first.result", "e_end.first"),
            ("d_second.result", "e_end.second"),
        ],
        outputs={"end": "e_end.result", "note": "f_note.result"},
    )
    return registry, graph, gate


class _ComparesEachWrite(MemoryStore):
    """Compares the row with its own ``run`` after every write, and keeps what differs.

    Attributes:
        differ: One entry per write after which ``RunView.of_row`` showed something the row's ``run`` doesn't say.
        checkpoints: Whether each checkpoint wrote the row's ``outcome``, in order.
    """

    def __init__(self, registry: NodeRegistry[Any]) -> None:
        super().__init__()
        self._registry = registry
        self.differ: list[tuple[str, object, object]] = []
        self.checkpoints: list[bool] = []

    async def create(self, run: StoredRun) -> None:
        await super().create(run)
        self._compare(run)

    def apply(self, run_id: str, write: RunWrite) -> bool:
        written = super().apply(run_id, write)
        if written:
            self._compare(self.rows[run_id])
            if is_checkpoint(write.changes):
                self.checkpoints.append("outcome" in write.changes)
        return written

    def _compare(self, row: StoredRun) -> None:
        view = RunView.of_row(row)
        run: Run[Any] = Run.from_json(row.run, Graph.compile(row.graph, self._registry))
        if view.status == "cancelled":
            run = run.with_cancel()  # a cancel leaves the row's run as it stopped
        outputs = json.loads(run.outputs_to_json()) if view.status == "complete" else None
        shown = (view.waiting, view.progress, view.outputs)
        said = (run.waiting, run.progress, outputs)
        if shown != said:
            self.differ.append((row.state, shown, said))


@pytest.mark.parametrize("last", ["answer", "decline", "cancel"])
async def test_after_every_write_a_reader_is_shown_what_the_rows_run_says(last: str) -> None:
    """A run asks, is handed back in the middle of a loop, and is taken over. It takes an answer queued while it
    runs, asks again, and ends by an answer, a decline or a cancel."""
    registry, graph, gate = _two_questions_around_a_loop()
    store = _ComparesEachWrite(registry)
    first, second = _worker(store, registry), _worker(store, registry)

    async with first.serving():
        created = await first.create(graph, {"text": "x", "n": 6}, ANNA, allows=EVERY_RUN)
        await first.resume(created.id, allows=EVERY_RUN)
        await store.until(created.id, lambda row: _finished(row, "c_each") >= 3)
        asyncio.get_running_loop().call_later(0.05, gate.set)
    (asked,) = (await store.view(created.id)).waiting
    assert asked.loc == ("a_first",)

    async with second.serving():
        await second.answer(created.id, {asked.id: True}, allows=EVERY_RUN)
        waiting = await store.ended(created.id)
        (asked,) = waiting.waiting
        assert (waiting.status, asked.loc) == ("waiting", ("d_second",))
        if last == "answer":
            await second.answer(created.id, {asked.id: True}, allows=EVERY_RUN)
        elif last == "decline":
            await second.decline(created.id, asked.id, allows=EVERY_RUN)
        else:
            await second.cancel(created.id, allows=EVERY_RUN)
        ended = await store.ended(created.id)

    assert (
        ended.status == {"answer": "complete", "decline": "declined", "cancel": "cancelled"}[last]
    )
    assert store.differ == []
    assert True in store.checkpoints and False in store.checkpoints


def _finished(row: StoredRun, node: str) -> int:
    """How many calls of ``node`` the row's view counts as finished."""
    progress = RunView.of_row(row).progress
    assert progress is not None
    return progress.nodes[node].finished


class _KeepsWhatCheckpointsList(MemoryStore):
    """Keeps, for each checkpoint in order, the ids its ``outcome`` lists as waiting; ``None`` for one without."""

    def __init__(self) -> None:
        super().__init__()
        self.listed: list[list[str] | None] = []

    def apply(self, run_id: str, write: RunWrite) -> bool:
        written = super().apply(run_id, write)
        if written and is_checkpoint(write.changes):
            outcome = write.changes.get("outcome")
            self.listed.append(None if outcome is None else _ids(outcome))
        return written


def _ids(outcome: str) -> list[str]:
    """The ids a row's ``outcome`` lists as waiting."""
    return [each["id"] for each in json.loads(outcome)["waiting"]]


async def test_a_checkpoint_writes_the_outcome_only_when_it_is_the_calls_first_or_a_call_asked_since() -> (
    None
):
    registry, graph, gate = _two_questions_around_a_loop()
    gate.set()
    store = _KeepsWhatCheckpointsList()
    worker = _worker(store, registry)

    created = await worker.create(graph, {"text": "x", "n": 6}, ANNA, allows=EVERY_RUN)
    ended = await resume_here(worker, created.id)

    first, second = (each.id for each in ended.waiting)
    assert store.listed[0] is not None and None in store.listed
    # each list written is longer than the one before, so no write repeats one
    written = [ids for ids in store.listed if ids is not None]
    assert written in ([[], [first], [first, second]], [[first], [first, second]])


async def _left_in_the_loop(
    registry: NodeRegistry[Any], graph: GraphRecord, gate: ThreadEvent
) -> StoredRun:
    """The row a worker leaves when it dies in the loop, with ``a_first`` waiting and its question in ``outcome``."""
    run = Graph.compile(graph, registry).with_inputs({"text": "x", "n": 6})
    async for event in run.stream(checkpoint_every=0):
        if isinstance(event, RunCheckpoint) and event.run.progress.nodes["c_each"].finished:
            run = event.run
            gate.set()
            break
    row = left_running("run", graph, run, owner="a-dead-worker")
    outcome = {"waiting": [each.model_dump(mode="json") for each in run.waiting], "outputs": None}
    return dataclasses.replace(row, outcome=json.dumps(outcome))


async def test_a_resume_calls_first_checkpoint_writes_a_question_as_the_code_asks_it_now() -> None:
    """A deploy changed the node's code, so the id the row lists is out of date, though as many calls wait as before."""
    registry, graph, gate = _two_questions_around_a_loop()
    row = await _left_in_the_loop(registry, graph, gate)
    (asked,) = _ids(row.outcome)
    store = _KeepsWhatCheckpointsList()
    await store.create(
        dataclasses.replace(row, outcome=row.outcome.replace(asked, "a_first~00000000"))
    )

    await resume_here(_worker(store, registry), "run")

    assert store.listed[0] == [asked]


async def test_replies_queued_while_a_run_goes_on_make_no_checkpoint_write_the_outcome() -> None:
    """Each reply makes the next checkpoint miss and read the row again. The store gives its JSON back written another
    way, as a ``jsonb`` column does, so the row's outcome is another text and still the same one."""
    registry, graph, gate = _two_questions_around_a_loop()
    row = await _left_in_the_loop(registry, graph, gate)
    (asked,) = _ids(row.outcome)

    class RepliesBetween(_KeepsWhatCheckpointsList):
        """Queues an answer to ``a_first`` just before the second checkpoint and the third."""

        async def get(self, run_id: str) -> StoredRun | None:
            found = self.rows[run_id]
            rewritten = json.dumps(json.loads(found.outcome), sort_keys=True, indent=1)
            return dataclasses.replace(found, outcome=rewritten)

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            queued = json.loads(self.rows[run_id].state)["queued"]
            if is_checkpoint(changes) and len(self.listed) == len(queued) + 1 < 4:
                write = worker.writes.answer(self.rows[run_id], {asked: True})
                assert write is not None and self.apply(run_id, write)
            return await super().update(run_id, rev, changes, event)

    store = RepliesBetween()
    worker = _worker(store, registry)
    await store.create(row)

    await resume_here(worker, "run")

    assert store.listed[:3] == [[asked], None, None]


async def test_a_run_cancelled_while_a_worker_holds_it_ends_with_no_question_shown_nor_counted() -> (
    None
):
    registry, graph, gate = _two_questions_around_a_loop()
    store = _ComparesEachWrite(registry)
    worker = _worker(store, registry)

    async with worker.serving():
        created = await worker.create(graph, {"text": "x", "n": 6}, ANNA, allows=EVERY_RUN)
        await worker.resume(created.id, allows=EVERY_RUN)
        await store.until(created.id, lambda row: _finished(row, "c_each") >= 3)
        asked = await worker.cancel(created.id, allows=EVERY_RUN)
        gate.set()
        ended = await store.ended(created.id)

    assert asked.progress is not None and ended.progress is not None
    assert (asked.status, asked.progress.waiting) == ("running", 1)
    assert (ended.status, ended.waiting, ended.progress.waiting) == ("cancelled", [], 0)
    assert store.differ == []


def _saved_by_2_x(row: StoredRun, run: Run[Any]) -> StoredRun:
    """``row`` as conductor 2.x saved it: with the progress in ``outcome``, and none in ``state``."""
    state = json.loads(row.state)
    del state["progress"]
    outcome = {
        "waiting": [each.model_dump(mode="json") for each in run.waiting],
        "outputs": None,
        "progress": run.progress.model_dump(mode="json"),
    }
    return dataclasses.replace(row, state=json.dumps(state), outcome=json.dumps(outcome))


@pytest.mark.parametrize("last", ["answer", "cancel"])
async def test_a_waiting_run_2_x_saved_shows_its_question_and_no_progress_until_its_run_is_loaded(
    last: str,
) -> None:
    """A cancel doesn't load the run, so its progress stays unknown."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    run = Graph.compile(graph, registry).run(inputs)
    row = _saved_by_2_x(left_running("run", graph, run, owner=None), run)
    state = {**json.loads(row.state), "status": "waiting"}
    store = MemoryStore()
    await store.create(
        dataclasses.replace(row, status="waiting", state=json.dumps(state), lease_until=None)
    )
    worker = _worker(store, registry)

    read = await worker.read("run", allows=EVERY_RUN)
    assert (read.status, [each.id for each in read.waiting]) == ("waiting", [waiting_id])
    assert read.waiting == run.waiting and read.progress is None

    if last == "cancel":
        cancelled = await worker.cancel("run", allows=EVERY_RUN)
        assert (cancelled.status, cancelled.waiting, cancelled.progress) == ("cancelled", [], None)
        return
    answered = await worker.answer("run", {waiting_id: True}, allows=EVERY_RUN, resume=False)
    assert answered.progress is not None and answered.progress.waiting == 0
    ended = await resume_here(worker, "run")
    assert (ended.status, ended.outputs) == ("complete", {"busy": "x", "after": True})
    assert "progress" not in json.loads(store.rows["run"].outcome)


async def test_a_running_run_2_x_saved_shows_its_progress_from_the_first_checkpoint_on() -> None:
    registry, graph, gate = _two_questions_around_a_loop()
    row = await _left_in_the_loop(registry, graph, gate)
    run: Run[Any] = Run.from_json(row.run, Graph.compile(graph, registry))
    store = _ComparesEachWrite(registry)
    store.rows["run"], store.written["run"] = _saved_by_2_x(row, run), []
    assert (await store.view("run")).progress is None

    ended = await resume_here(_worker(store, registry), "run")

    assert ended.progress is not None and ended.progress.waiting == 2
    # the take writes the lease alone, before the run is loaded
    assert [shown for _, shown, _ in store.differ] == [(run.waiting, None, None)]
