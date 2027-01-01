"""Tests of ``worker.writes``, the writes a host makes in its own transaction, of how the worker goes on with a run
it wrote, and of the start gate.

Each write is worked out with no I/O from the row the host read. A test applies it with ``MemoryStore.apply``, as a
host applies it in its own transaction, and compares the row with the one the worker's own method writes. Under
``hold_runs=True`` a run is stored held: no worker takes it until it is admitted.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import shutil
import sqlite3
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, closing
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from conductor import Ask, GraphRecord, InvalidCallError, NodeRegistry, make_graph
from conductor_providers import (
    RunChanges,
    RunOutcome,
    RunView,
    RunWrite,
    StoredRun,
    StoreFailedError,
    Worker,
)
from conductor_providers.fastapi import run_router
from conductor_providers.testing import check_run_store, check_run_writes, resume_here
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response
from pytest import LogCaptureFixture, MonkeyPatch

from tests.test_providers.in_memory import EVERY_RUN, MemoryStore, applied, asking, handed_back

#: The metadata of the runs the tests start.
ANNA = {"user": "anna"}

PAGE = Path(__file__).parents[2] / "docs" / "runs-in-your-database.md"
UPGRADE_GUIDE = PAGE.with_name("upgrading-to-4.0.md")


def _worker(store: MemoryStore, registry: NodeRegistry[Any], **settings: Any) -> Worker[Any, Any]:
    worker: Worker[Any, Any] = Worker(store, nodes_for=lambda metadata: registry, **settings)
    return worker


@asynccontextmanager
async def _client(worker: Worker[Any, Any]) -> AsyncIterator[AsyncClient]:
    """A client of an app that serves the run routes over ``worker``."""
    app = FastAPI()
    app.include_router(run_router(worker, metadata=lambda: ANNA, run_filter=lambda: EVERY_RUN))
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client,
    ):
        yield client


def _copy(store: MemoryStore) -> MemoryStore:
    """A store with the same rows and events as ``store``."""
    copy = MemoryStore()
    copy.rows = dict(store.rows)
    copy.written = {run_id: list(events) for run_id, events in store.written.items()}
    return copy


def _without_time(event: str | None) -> dict[str, Any] | None:
    """Reads a stored event, which must say when it was made, and leaves that out, since it is each write's own."""
    if event is None:
        return None
    body: dict[str, Any] = json.loads(event)
    assert body.pop("at") is not None
    return body


def _applied(store: MemoryStore, run_id: str, write: RunWrite | None) -> None:
    """Applies ``write`` as a host does, and checks that it landed."""
    assert write is not None and store.apply(run_id, write)


async def _waiting(
    store: MemoryStore, registry: NodeRegistry[Any], graph: GraphRecord, inputs: dict[str, Any]
) -> str:
    """Starts a run on a worker of its own, and returns its id once it waits."""
    worker = _worker(store, registry)
    async with worker.serving():
        created = await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)
        assert (await store.ended(created.id)).status == "waiting"
    return created.id


# -- the host's writes are the worker's ---------------------------------------------------------------


class _KeepsEachRow(MemoryStore):
    """A store that keeps every row it was given, so a test can read what a call wrote before it went on with the
    run."""

    def __init__(self) -> None:
        super().__init__()
        self.kept: dict[tuple[str, int], tuple[StoredRun, list[str]]] = {}

    def _keep(self, run_id: str) -> None:
        row = self.rows[run_id]
        self.kept[run_id, row.rev] = row, list(self.written[run_id])

    async def create(self, run: StoredRun) -> None:
        await super().create(run)
        self._keep(run.id)

    def apply(self, run_id: str, write: RunWrite) -> bool:
        written = super().apply(run_id, write)
        if written:
            self._keep(run_id)
        return written


@pytest.mark.parametrize("hold_runs", [False, True])
async def test_a_run_the_host_creates_is_the_row_the_worker_creates_under_the_hosts_id(
    hold_runs: bool,
) -> None:
    registry, graph, _, inputs, _ = asking()
    store = _KeepsEachRow()
    worker = _worker(store, registry, hold_runs=hold_runs)

    async with worker.serving():
        created = await worker.create(graph, inputs, ANNA, allows=EVERY_RUN, run_id="host-1")
    stored = worker.writes.create(graph, inputs, ANNA, run_id="host-1")

    assert created.id == "host-1" and store.kept["host-1", 0] == (stored, [])
    assert stored == worker.writes.create(graph, inputs, ANNA, run_id="host-1")
    assert (stored.status, stored.rev, stored.owner) == ("running", 0, None)
    assert (stored.lease_until, created.admitted) == ((None, False) if hold_runs else (0.0, True))


async def test_a_run_the_host_stores_again_or_from_a_previous_one_is_the_row_the_worker_stores() -> (
    None
):
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry, hold_runs=True)
    previous = store.rows[run_id]

    again = await worker.again(run_id, {"question": "z"}, ANNA, forget=["busy"], allows=EVERY_RUN)
    created = await worker.create(
        graph, inputs, ANNA, previous=run_id, allows=EVERY_RUN, run_id="from-previous"
    )

    write_again = partial(worker.writes.again, previous, {"question": "z"}, ANNA, run_id=again.id)
    stored_again = write_again(forget=["busy"])
    assert store.rows[again.id] == stored_again and not again.admitted
    assert stored_again == write_again(forget=["busy"]) != write_again()
    from_previous = worker.writes.create(
        graph, inputs, ANNA, run_id="from-previous", previous=previous
    )
    assert store.rows[created.id] == from_previous


@pytest.mark.parametrize("hold_runs", [False, True])
@pytest.mark.parametrize(
    ("act", "write"),
    [
        (
            lambda worker, run_id, waiting_id: worker.answer(
                run_id, {waiting_id: True}, allows=EVERY_RUN
            ),
            lambda worker, row, waiting_id: worker.writes.answer(row, {waiting_id: True}),
        ),
        (
            lambda worker, run_id, waiting_id: worker.decline(
                run_id, waiting_id, reason="Over budget", allows=EVERY_RUN
            ),
            lambda worker, row, waiting_id: worker.writes.decline(
                row, waiting_id, reason="Over budget"
            ),
        ),
        (
            lambda worker, run_id, waiting_id: worker.cancel(run_id, allows=EVERY_RUN),
            lambda worker, row, waiting_id: worker.writes.cancel(row),
        ),
    ],
    ids=["answer", "decline", "cancel"],
)
async def test_a_write_the_host_applies_to_a_waiting_run_is_the_row_and_the_event_the_worker_writes(
    act: Callable[[Worker[Any, Any], str, str], Awaitable[object]],
    write: Callable[[Worker[Any, Any], StoredRun, str], RunWrite | None],
    hold_runs: bool,
) -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = _KeepsEachRow()
    run_id = await _waiting(store, registry, graph, inputs)
    hosts = _copy(store)
    worker = _worker(store, registry, hold_runs=hold_runs)

    async with worker.serving():
        await act(worker, run_id, waiting_id)
    row = hosts.rows[run_id]
    written = write(worker, row, waiting_id)
    again = write(worker, row, waiting_id)
    assert written is not None and again is not None
    # worked out again from the same row, as a transaction that is tried again does, it is the same write, but for
    # when its event was made
    assert (written.rev, written.changes) == (again.rev, again.changes)
    assert _without_time(written.event) == _without_time(again.event)
    _applied(hosts, run_id, written)

    workers_row, workers_events = store.kept[run_id, row.rev + 1]
    assert hosts.rows[run_id] == workers_row
    assert [_without_time(event) for event in hosts.written[run_id]] == [
        _without_time(event) for event in workers_events
    ]


async def test_a_write_worked_out_from_a_row_another_writer_moved_on_misses_and_is_worked_out_again() -> (
    None
):
    registry, graph = _two_questions()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, {"a": "x", "b": "y"})
    worker = _worker(store, registry)
    read = store.rows[run_id]
    first, second = (waiting.id for waiting in RunOutcome.model_validate_json(read.outcome).waiting)

    _applied(store, run_id, worker.writes.answer(read, {first: True}))

    assert not store.apply(run_id, worker.writes.decline(read, second))
    # read again: the run is free for any worker, with nothing queued, so it takes the decline at once
    again = worker.writes.decline(store.rows[run_id], second)
    assert again != worker.writes.decline(read, second)
    _applied(store, run_id, again)
    assert (store.state(run_id)["status"], store.state(run_id)["queued"]) == ("declined", [])


async def test_a_write_that_changes_nothing_is_none() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry)
    row = store.rows[run_id]

    assert worker.writes.answer(row, {}) is None
    assert worker.writes.admit(row) is None  # a run that isn't held
    _applied(store, run_id, worker.writes.decline(row, waiting_id))
    assert worker.writes.cancel(store.rows[run_id]) is None  # declined, so nothing to cancel


async def test_a_runs_view_made_from_its_row_with_no_io_is_what_the_worker_reads_why_it_failed_included() -> (
    None
):
    """A host that reads a row from its own table makes the run's view from it, sync: the same view ``worker.read``
    gives, with the ``cause`` of a run that failed and ``admitted`` of a held one, which only the row's ``state`` and
    lease say."""
    registry, graph, _, inputs, _ = asking()
    breaks_registry: NodeRegistry[Any] = NodeRegistry()

    @breaks_registry.node("breaks", title="Breaks", description="For a test.")
    def breaks(text: str) -> str:
        raise RuntimeError("the model's service is down")

    store = MemoryStore()
    worker = _worker(store, registry, hold_runs=True)
    breaking = _worker(store, breaks_registry)
    held = await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)
    async with breaking.serving():
        failed = await breaking.create(make_graph(breaks), {"text": "x"}, ANNA, allows=EVERY_RUN)
        await store.ended(failed.id)

    held_view, failed_view = (RunView.of_row(store.rows[run.id]) for run in (held, failed))

    assert held_view == await worker.read(held.id, allows=EVERY_RUN)
    assert (held_view.status, held_view.admitted, held_view.cause) == ("running", False, None)
    assert failed_view == await breaking.read(failed.id, allows=EVERY_RUN)
    assert failed_view.status == "failed" and failed_view.admitted
    assert failed_view.cause is not None and failed_view.cause.loc == ("breaks",)


# -- a cancel -------------------------------------------------------------------------------------


@pytest.mark.parametrize("then", ["answer", "decline"])
async def test_a_waiting_run_a_cancel_ended_at_once_refuses_a_reply_and_a_resume_gives_it_as_it_is(
    then: str,
) -> None:
    """A host's own writes refuse a reply to a cancelled run as the worker does, and there is nothing to write. A
    ``resume`` after the commit starts nothing, so it needs no serving worker."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry)
    _applied(store, run_id, worker.writes.cancel(store.rows[run_id]))
    assert store.state(run_id)["status"] == "cancelled"

    row = store.rows[run_id]
    assert RunOutcome.model_validate_json(row.outcome).waiting == []
    with pytest.raises(InvalidCallError) as refused:
        if then == "answer":
            worker.writes.answer(row, {waiting_id: True})
        else:
            worker.writes.decline(row, waiting_id)
    assert [(problem.type, problem.ctx["status"]) for problem in refused.value.problems] == [
        ("not_waiting", "cancelled")
    ]
    assert worker.writes.cancel(row) is None
    assert (await worker.resume(run_id, allows=EVERY_RUN)).status == "cancelled"
    assert store.rows[run_id] == row


@pytest.mark.parametrize("queues", [True, False], ids=["a-run-that-queues", "a-waiting-run"])
@pytest.mark.parametrize("reason", ["No", 5], ids=["a-reason", "a-wrong-reason"])
async def test_a_decline_of_an_id_that_isnt_text_is_refused_at_the_id_whatever_the_run_does(
    queues: bool, reason: Any
) -> None:
    """The worker and its ``writes`` refuse it alike, before the reason, and quote nothing of what was given."""
    registry, graph, gate, inputs, _ = asking()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = (await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)).id
        await worker.resume(run_id, allows=EVERY_RUN)
        if not queues:
            gate.set()
            await store.ended(run_id)
        wrong: Any = 424242
        with pytest.raises(InvalidCallError) as by_the_worker:
            await worker.decline(run_id, wrong, reason=reason, allows=EVERY_RUN)
        with pytest.raises(InvalidCallError) as by_the_host:
            worker.writes.decline(store.rows[run_id], wrong, reason=reason)
        gate.set()
        await store.ended(run_id)

    (problem,) = by_the_worker.value.problems
    assert by_the_host.value.problems == [problem]
    assert (problem.type, problem.loc) == ("invalid_argument", ("waiting_id",))
    assert (problem.ctx["function"], problem.ctx["argument"]) == ("decline", "waiting_id")
    assert [fault["type"] for fault in problem.ctx["errors"]] == ["string_type"]
    assert "424242" not in problem.model_dump_json()


@pytest.mark.parametrize("first", ["cancel", "answer"])
async def test_a_cancel_and_an_answer_worked_out_from_one_waiting_row_land_one_after_the_other(
    first: str,
) -> None:
    """Of two writes worked out from one row, the one that lands second misses, and is worked out again from the row
    the first wrote. A cancel that lands first ended the run, so the answer is refused."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry)
    read = store.rows[run_id]
    writes = {
        "cancel": lambda row: worker.writes.cancel(row),
        "answer": lambda row: worker.writes.answer(row, {waiting_id: True}),
    }
    second = "answer" if first == "cancel" else "cancel"

    _applied(store, run_id, writes[first](read))
    assert not store.apply(run_id, writes[second](read))
    if first == "cancel":
        with pytest.raises(InvalidCallError) as refused:
            writes[second](store.rows[run_id])
        assert [problem.type for problem in refused.value.problems] == ["not_waiting"]
    else:
        # the answer leaves the run free for any worker, with nothing queued, so the cancel ends it at once
        again = writes[second](store.rows[run_id])
        _applied(store, run_id, again)
        assert again.event is not None and json.loads(again.event)["status"] == "cancelled"

    row = store.rows[run_id]
    assert (row.status, row.owner, row.lease_until) == ("cancelled", None, None)
    assert RunOutcome.model_validate_json(row.outcome).waiting == []


async def test_a_cancel_ends_a_free_run_with_nothing_queued_at_once_and_only_asks_any_other_running_run_to_stop() -> (
    None
):
    """A run that no worker holds, with nothing queued, has no resume call to stop, so a cancel ends it at once. A
    run a worker holds, its lease running or run out, is asked to stop, and so is a free run that holds a queue, which
    only a resume call gives it."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry)
    _applied(store, run_id, worker.writes.answer(store.rows[run_id], {waiting_id: True}))
    free = store.rows[run_id]
    asked = {
        "held by a worker": dataclasses.replace(
            free, owner="worker-a", lease_until=free.lease_until + 1e9
        ),
        "lease run out": dataclasses.replace(free, owner="worker-a", lease_until=free.lease_until),
        "free with a queue": handed_back(
            free, partial(worker.writes.answer, answers={waiting_id: True})
        ),
    }

    ended = worker.writes.cancel(free)
    assert ended is not None and ended.changes["status"] == "cancelled"
    assert (ended.changes["owner"], ended.changes["lease_until"]) == (None, None)
    assert ended.event is not None and json.loads(ended.event)["cause"]["type"] == "run_cancelled"
    for name, row in asked.items():
        write = worker.writes.cancel(row)
        # only the state changes: no run_end, and the lease is left to the worker that holds or takes the run
        assert write is not None and (set(write.changes), write.event) == (
            {"status", "state"},
            None,
        ), name
        assert (write.changes["status"], json.loads(write.changes["state"])["cancel_asked"]) == (
            "running",
            True,
        ), name


@pytest.mark.parametrize(
    "held_as", ["waiting", "held by a worker", "lease run out", "free with a queue"]
)
@pytest.mark.parametrize("first", ["cancel", "decline"])
async def test_of_a_cancel_and_a_decline_the_first_asked_ends_the_run_whoever_holds_it(
    held_as: str, first: str
) -> None:
    """Both end a run for good. A decline after a cancel is refused, while the cancel is still pending too, and a
    cancel after a decline changes no end."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry)
    if held_as != "waiting":
        # running again from where it waits, as a resume call that another question's answer started
        row = store.rows[run_id]
        state = json.dumps({**json.loads(row.state), "status": "running"})
        row = dataclasses.replace(row, status="running", state=state)
        no_such_call = partial(worker.writes.answer, answers={"busy": True})
        store.rows[run_id] = {
            "held by a worker": dataclasses.replace(
                row, owner="worker-a", lease_until=time.time() + 60
            ),
            "lease run out": dataclasses.replace(row, owner="worker-a", lease_until=0.0),
            "free with a queue": handed_back(row, no_such_call),
        }[held_as]

    async def cancel() -> None:
        write = worker.writes.cancel(store.rows[run_id])
        assert write is None or store.apply(run_id, write)

    async def decline() -> None:
        _applied(store, run_id, worker.writes.decline(store.rows[run_id], waiting_id))

    if first == "decline":
        await decline()
        await cancel()
    else:
        await cancel()
        row = store.rows[run_id]
        with pytest.raises(InvalidCallError) as refused:
            await decline()
        assert [(p.type, p.ctx["status"]) for p in refused.value.problems] == [
            ("not_waiting", "cancelled")
        ]
        assert store.rows[run_id] == row
    if held_as == "held by a worker":  # that worker is gone, and its lease runs out
        store.rows[run_id] = dataclasses.replace(store.rows[run_id], lease_until=0.0)
    async with worker.serving():
        ended = await store.ended(run_id)

    assert ended.status == ("declined" if first == "decline" else "cancelled")


async def test_a_reply_a_cancel_rules_out_is_refused_from_the_row_whatever_the_hosts_nodes_do() -> (
    None
):
    """The row says that nothing waits, so a graph that no longer compiles and a ``nodes_for`` that raises don't
    change the answer: ``not_waiting``, once the cancel is written."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, inputs)
    good = _worker(store, registry)
    waiting = store.rows[run_id]
    state = json.dumps({**json.loads(waiting.state), "status": "running"})
    held = dataclasses.replace(
        waiting, status="running", state=state, owner="worker-a", lease_until=time.time() + 60
    )
    pending, cancelled = applied(held, good.writes.cancel), applied(waiting, good.writes.cancel)

    def raising(metadata: object) -> NodeRegistry[Any]:
        raise RuntimeError("no database")

    for nodes_for in (lambda metadata: NodeRegistry(), raising):
        writes = Worker(store, nodes_for=nodes_for).writes
        for refuse, loc in (
            (partial(writes.decline, pending, waiting_id), ("waiting_id",)),
            (partial(writes.decline, cancelled, waiting_id, reason="No"), ("waiting_id",)),
            (partial(writes.answer, cancelled, {waiting_id: True}), ("answers", waiting_id)),
        ):
            with pytest.raises(InvalidCallError) as refused:
                refuse()
            assert [(p.type, p.loc, p.ctx["status"]) for p in refused.value.problems] == [
                ("not_waiting", loc, "cancelled")
            ]


# -- a run another worker takes first ----------------------------------------------------------------


class _AnotherWorkerTakesItAtOnce(MemoryStore):
    """A store where another worker's sweep takes each run as soon as a write leaves it free, and runs it until it
    stops, before the writer goes on."""

    def __init__(self, registry: NodeRegistry[Any]) -> None:
        super().__init__()
        self._other: Worker[Any, Any] = Worker(self, nodes_for=lambda metadata: registry)

    async def _swept(self, run_id: str) -> None:
        row = self.rows[run_id]
        if (row.status, row.owner, row.lease_until) == ("running", None, 0.0):
            await resume_here(self._other, run_id)

    async def create(self, run: StoredRun) -> None:
        await super().create(run)
        await self._swept(run.id)

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        written = await super().update(run_id, rev, changes, event)
        if written:
            await self._swept(run_id)
        return written


async def test_each_call_gives_the_run_as_another_worker_left_it_when_that_one_took_it_first() -> (
    None
):
    """Another worker takes and finishes the run between this worker's write and its going on with the run. The call
    did what it was asked to, so it gives the run as it is, and never refuses it."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = _AnotherWorkerTakesItAtOnce(registry)
    worker = _worker(store, registry)
    gating = Worker(store, nodes_for=lambda metadata: registry, hold_runs=True)

    async with worker.serving(), gating.serving():
        await store.swept.wait()  # so no sweep takes the run before its create does
        created = await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)
        answered = await worker.answer(created.id, {waiting_id: True}, allows=EVERY_RUN)
        again = await worker.again(created.id, {"text": "z"}, ANNA, allows=EVERY_RUN)
        held = await gating.create(graph, inputs, ANNA, allows=EVERY_RUN)
        admitted = await gating.admit(held.id, allows=EVERY_RUN)

    assert (created.status, [each.id for each in created.waiting]) == ("waiting", [waiting_id])
    assert (answered.status, answered.outputs) == ("complete", {"busy": "x", "after": True})
    assert (again.status, again.outputs) == ("complete", {"busy": "z", "after": True})
    assert (held.status, held.admitted, admitted.status) == ("running", False, "waiting")


async def test_the_routes_that_start_a_run_answer_with_it_when_another_worker_finished_it_first() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    async with _client(_worker(_AnotherWorkerTakesItAtOnce(registry), registry)) as client:
        started = await client.post(
            "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
        )
        path = f"/runs/{started.json()['id']}"
        answered = await client.post(f"{path}/answers", json={"answers": {waiting_id: True}})
        again = await client.post(f"{path}/again", json={"inputs": {"text": "z"}})

    assert [(each.status_code, each.json()["status"]) for each in (started, answered, again)] == [
        (202, "waiting"),
        (202, "complete"),
        (202, "complete"),
    ]


class _FailsATake(MemoryStore):
    """A store that raises on the first write that takes a run, once ``down`` is set, or on every write."""

    down = False
    every_write = False

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        if self.down and (self.every_write or changes.get("owner")):
            self.down = False
            raise ConnectionError("the database is down")
        return await super().update(run_id, rev, changes, event)


@pytest.mark.parametrize("over_http", [False, True])
async def test_a_call_whose_write_landed_gives_the_run_when_the_store_fails_as_it_is_taken(
    over_http: bool, caplog: LogCaptureFixture
) -> None:
    """The run is stored, or answered, and only this worker's take of it failed. An error would hide the run's id, and
    a client that tried again would start a second run. So the call gives the run, due for the next sweep."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = _FailsATake()
    worker = _worker(store, registry, lease=0.3)

    async with _client(worker) as client:
        await store.swept.wait()
        store.down = True
        if over_http:
            sent = {"graph": graph.model_dump(mode="json"), "inputs": inputs}
            response = await client.post("/runs", json=sent)
            assert response.status_code == 202
            created = RunView.model_validate(response.json())
        else:
            created = await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)
        assert (created.status, list(store.rows), store.down) == ("running", [created.id], False)
        assert (await store.ended(created.id)).status == "waiting"  # a sweep took it

        store.down = True
        if over_http:
            path = f"/runs/{created.id}/answers"
            response = await client.post(path, json={"answers": {waiting_id: True}})
            assert response.status_code == 202
            answered = RunView.model_validate(response.json())
        else:
            answered = await worker.answer(created.id, {waiting_id: True}, allows=EVERY_RUN)
        assert (answered.status, answered.waiting, store.down) == ("running", [], False)
        assert (await store.ended(created.id)).status == "complete"

    logged = [record for record in caplog.records if "was not taken here" in record.getMessage()]
    assert [getattr(record, "run_id") for record in logged] == [created.id] * 2


async def test_a_call_whose_own_write_the_store_fails_raises_and_so_does_a_resume() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = _FailsATake()
    run_id = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry)

    async with worker.serving():
        await store.swept.wait()
        store.down = store.every_write = True
        with pytest.raises(StoreFailedError):
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        assert store.rows[run_id].status == "waiting"
        await store.commit(run_id, partial(worker.writes.answer, answers={waiting_id: True}))
        store.down = True
        with pytest.raises(StoreFailedError):
            await worker.resume(run_id, allows=EVERY_RUN)


@pytest.mark.parametrize("over_http", [False, True])
@pytest.mark.parametrize("hold_runs", [False, True])
@pytest.mark.parametrize(("act", "status"), [("cancel", "cancelled"), ("decline", "declined")])
async def test_a_resume_after_a_queued_cancel_or_decline_its_holder_has_heard_gives_the_ended_run(
    act: str, status: str, hold_runs: bool, over_http: bool
) -> None:
    """A queued cancel or decline has no ``event``, so the host resumes the run to tell its holder at once. When the
    holder heard it before that and ended the run, the ``resume`` gives the run as it is. It calls nothing and writes
    nothing, and a worker that holds runs doesn't hold this one."""
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    holder = _worker(store, registry, lease=0.3)
    worker = _worker(store, registry, hold_runs=hold_runs)
    writes = {
        "cancel": worker.writes.cancel,
        "decline": partial(worker.writes.decline, waiting_id=waiting_id),
    }

    async with holder.serving(), _client(worker) as client:
        run_id = (await holder.create(graph, inputs, ANNA, allows=EVERY_RUN)).id
        write = writes[act](store.rows[run_id])
        assert write is not None and write.event is None
        await store.commit(run_id, writes[act])
        gate.set()
        ended = await store.ended(run_id)
        row, events = store.rows[run_id], await store.stored_events(run_id)
        if over_http:
            response = await client.post(f"/runs/{run_id}/resume")
            assert response.status_code == 202
            resumed = RunView.model_validate(response.json())
        else:
            resumed = await worker.resume(run_id, allows=EVERY_RUN)

    assert (resumed, resumed.status) == (ended, status)
    assert (store.rows[run_id], await store.stored_events(run_id)) == (row, events)


async def test_a_resume_after_the_hosts_commit_gives_the_run_a_sweep_brought_to_waiting_or_complete() -> (
    None
):
    """Another worker's sweep takes the run between the host's commit and its ``resume``, and is done with it by then.
    The ``resume`` gives the run as it is and writes nothing."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = _AnotherWorkerTakesItAtOnce(registry)
    worker = _worker(store, registry)

    async with worker.serving():
        await store.create(worker.writes.create(graph, inputs, ANNA, run_id="run"))
        row = store.rows["run"]
        assert (await worker.resume("run", allows=EVERY_RUN)).status == "waiting"
        assert store.rows["run"] == row
        await store.commit("run", partial(worker.writes.answer, answers={waiting_id: True}))
        row = store.rows["run"]
        complete = await worker.resume("run", allows=EVERY_RUN)
        assert store.rows["run"] == row

    assert (complete.status, complete.outputs) == ("complete", {"busy": "x", "after": True})


async def test_a_resume_after_the_hosts_commit_tries_a_run_again_that_failed_in_a_sweep_meanwhile() -> (
    None
):
    """A ``resume`` can't tell a run that failed since the commit from one that failed before, so it makes the call
    that failed once more. The call that finished isn't made again."""
    registry, calls = NodeRegistry(), []

    @registry.node("fetch", title="Fetch", description="For a test.")
    def fetch(url: str) -> str:
        calls.append("fetch")
        return url

    @registry.node("pay", title="Pay", description="For a test.")
    def pay(text: str) -> str:
        calls.append("pay")
        if calls.count("pay") == 1:
            raise RuntimeError("the bank is down")
        return text

    store = _AnotherWorkerTakesItAtOnce(registry)
    worker = _worker(store, registry)
    async with worker.serving():
        await store.create(
            worker.writes.create(make_graph(fetch, pay), {"url": "a"}, ANNA, run_id="run")
        )
        assert store.rows["run"].status == "failed"
        assert (await worker.resume("run", allows=EVERY_RUN)).status == "running"
        assert (await store.ended("run")).status == "complete"

    assert calls == ["fetch", "pay", "pay"]


async def test_a_decline_of_a_run_handed_back_with_a_queue_is_taken_here_and_ends_the_run() -> None:
    """Only a resume call gives a run its queue. So the worker that writes the decline goes on with the run, which
    ends in that resume call with no node called, and a worker that never served refuses the decline."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    run_id = await _waiting(store, registry, graph, inputs)
    row = store.rows[run_id]
    state = json.dumps({**json.loads(row.state), "status": "running"})
    running = dataclasses.replace(row, status="running", state=state)
    queue = partial(worker.writes.answer, answers={"busy": True})
    store.rows[run_id] = free = handed_back(running, queue)

    with pytest.raises(RuntimeError, match=r"serving\(\)"):
        await _worker(store, registry).decline(run_id, waiting_id, allows=EVERY_RUN)
    assert store.rows[run_id] == free
    del store.rows[run_id]
    async with worker.serving():
        await store.swept.wait()
        store.rows[run_id] = free  # stored after the sweep, so only the decline takes it
        assert (await worker.decline(run_id, waiting_id, allows=EVERY_RUN)).status == "running"
        assert store.rows[run_id].owner is not None
        ended = await store.ended(run_id)

    assert ended.status == "declined"


# -- the start gate -------------------------------------------------------------------------------


async def test_a_held_run_is_taken_by_no_sweep_nor_resume_until_it_is_admitted() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry, hold_runs=True)
    held = await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)

    async with worker.serving():
        await store.swept.wait()
        resumed = await worker.resume(held.id, allows=EVERY_RUN)
        assert (resumed.status, resumed.admitted) == ("running", False)
        row = store.rows[held.id]
        assert (row.owner, row.lease_until, row.rev) == (None, None, 0)
        assert await store.stored_events(held.id) == []

        admitted = await worker.admit(held.id, allows=EVERY_RUN)
        assert admitted.admitted
        assert (await store.ended(held.id)).status == "waiting"
        # admitting a run that isn't held changes nothing
        rev = store.rows[held.id].rev
        assert (await worker.admit(held.id, allows=EVERY_RUN)).status == "waiting"
        assert store.rows[held.id].rev == rev


async def test_an_admit_the_host_wrote_lets_the_run_go_for_the_next_sweep() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry, hold_runs=True)
    held = await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)

    _applied(store, held.id, worker.writes.admit(store.rows[held.id]))

    row, admitted = store.rows[held.id], await store.view(held.id)
    assert (admitted.status, admitted.admitted, row.owner, row.lease_until) == (
        "running",
        True,
        None,
        0.0,
    )
    async with worker.serving():
        assert (await store.ended(held.id)).status == "waiting"


async def test_an_admit_writes_the_same_to_every_held_run_its_lease_run_out_and_no_event() -> None:
    """What an admit writes is the store's contract, so a host may admit many held runs in one ``UPDATE``: a held
    run stored new, stored again, or written held by an answer is admitted by the same write, and a run that isn't
    held by none."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    waiting = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry, hold_runs=True)
    new = await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)
    again = await worker.again(waiting, {"text": "z"}, ANNA, allows=EVERY_RUN)
    answered = await worker.again(waiting, {"text": "y"}, ANNA, allows=EVERY_RUN)
    async with worker.serving():
        await worker.admit(answered.id, allows=EVERY_RUN)
        assert (await store.ended(answered.id)).status == "waiting"
    await worker.answer(answered.id, {waiting_id: True}, allows=EVERY_RUN)

    for run_id in (new.id, again.id, answered.id):
        row = store.rows[run_id]
        assert (row.status, row.lease_until) == ("running", None)
        assert worker.writes.admit(row) == RunWrite(
            row.rev, {"owner": None, "lease_until": 0.0}, None
        )
    assert worker.writes.admit(store.rows[waiting]) is None


async def test_an_answer_under_the_gate_holds_the_run_and_its_outcome_no_longer_lists_the_answered_call() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry, hold_runs=True)

    answered = await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)

    assert (answered.status, answered.admitted, answered.waiting) == ("running", False, [])
    assert RunOutcome.model_validate_json(store.rows[run_id].outcome).waiting == []


async def test_a_held_run_takes_an_answer_or_a_decline_at_once_and_stays_held() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry, hold_runs=True)
    await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
    held = store.rows[run_id]

    # no worker holds it, so nothing is queued: the run is asked at once, and nothing waits in it any more
    for late in (
        worker.answer(run_id, {waiting_id: False}, allows=EVERY_RUN),
        worker.decline(run_id, waiting_id, allows=EVERY_RUN),
    ):
        with pytest.raises(InvalidCallError) as refused:
            await late
        assert [problem.type for problem in refused.value.problems] == ["not_waiting"]
    assert store.rows[run_id] == held

    async with worker.serving():
        await store.swept.wait()
        assert not (await worker.resume(run_id, allows=EVERY_RUN)).admitted
        await worker.admit(run_id, allows=EVERY_RUN)
        ended = await store.ended(run_id)
    assert (ended.status, ended.outputs, ended.refused) == (
        "complete",
        {"busy": "x", "after": True},
        {},
    )


async def test_a_cancel_of_a_held_run_ends_it_cancelled_at_once_with_its_run_end() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    run_id = await _waiting(store, registry, graph, inputs)
    worker = _worker(store, registry, hold_runs=True)
    await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
    events = len(store.written[run_id])

    # a worker that never served: the cancel resumes nothing
    cancelled = await worker.cancel(run_id, allows=EVERY_RUN)

    row = store.rows[run_id]
    assert (cancelled.status, cancelled.cause and cancelled.cause.type, cancelled.admitted) == (
        "cancelled",
        "run_cancelled",
        True,
    )
    assert (row.owner, row.lease_until, cancelled.waiting) == (None, None, [])
    assert [
        (event["type"], event["status"]) for event in (await store.stored_events(run_id))[events:]
    ] == [("run_end", "cancelled")]

    # the row's run is left as it was, so a new run made from it keeps its answer
    async with worker.serving():
        again = await worker.again(run_id, {}, ANNA, allows=EVERY_RUN)
        await worker.admit(again.id, allows=EVERY_RUN)
        assert (await store.ended(again.id)).outputs == {"busy": "x", "after": True}


async def test_a_resume_of_a_held_run_on_a_worker_that_never_served_returns_it_as_it_is() -> None:
    registry, graph, _, inputs, _ = asking()
    store = MemoryStore()
    worker = _worker(store, registry, hold_runs=True)
    held = await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)

    assert await worker.resume(held.id, allows=EVERY_RUN) == held
    with pytest.raises(RuntimeError, match=r"serving\(\)"):
        await worker.admit(held.id, allows=EVERY_RUN)
    assert store.rows[held.id].lease_until is None  # refused before anything was written


async def test_a_resume_under_the_gate_holds_a_run_that_ended_early_and_takes_one_that_was_admitted() -> (
    None
):
    registry, graph, gate, inputs, _ = asking(items=True)
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry, max_items=1, hold_runs=True)
    async with worker.serving():
        run_id = (await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)).id
        await worker.admit(run_id, allows=EVERY_RUN)
        assert (await store.ended(run_id)).status == "stopped"

    held = await worker.resume(run_id, 5, allows=EVERY_RUN)

    row = store.rows[run_id]
    assert (held.status, held.admitted, row.owner, row.lease_until) == (
        "running",
        False,
        None,
        None,
    )
    # another resume leaves it held, and one after the host's admit takes it, with the limit it was given
    assert await worker.resume(run_id, allows=EVERY_RUN) == held
    async with worker.serving():
        await store.commit(run_id, worker.writes.admit)
        assert (await worker.resume(run_id, allows=EVERY_RUN)).admitted
        assert (await store.ended(run_id)).status == "waiting"


def _two_questions() -> tuple[NodeRegistry[Any], GraphRecord]:
    """A graph whose two nodes each ask a question in its first resume call, and a third that takes the first answer."""
    registry: NodeRegistry[Any] = NodeRegistry()

    @registry.node("first", title="First", description="For a test.", asks=True)
    def first(a: str) -> bool:
        raise Ask("First?")

    @registry.node("second", title="Second", description="For a test.", asks=True)
    def second(b: str) -> bool:
        raise Ask("Second?")

    @registry.node("after", title="After", description="For a test.")
    def after(ok: bool) -> bool:
        return ok

    return registry, make_graph(
        first,
        second,
        after,
        edges=[("first.result", "after.ok")],
        outputs={"second": "second.result", "after": "after.result"},
    )


async def test_an_answer_worked_out_before_an_admit_misses_and_is_taken_at_once_by_the_admitted_run() -> (
    None
):
    registry, graph = _two_questions()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        created = await worker.create(graph, {"a": "x", "b": "y"}, ANNA, allows=EVERY_RUN)
        first, second = (await store.ended(created.id)).waiting
    run_id = created.id
    worker = _worker(store, registry, hold_runs=True)
    _applied(store, run_id, worker.writes.answer(store.rows[run_id], {first.id: True}))
    read = store.rows[run_id]

    answered = worker.writes.answer(read, {second.id: False})
    _applied(store, run_id, worker.writes.admit(read))
    assert answered is not None and not store.apply(run_id, answered)

    # read again: the run is admitted and no worker holds it, so it takes the answer at once, and stays admitted
    _applied(store, run_id, worker.writes.answer(store.rows[run_id], {second.id: False}))
    row = store.rows[run_id]
    assert (row.status, row.owner, row.lease_until, store.state(run_id)["queued"]) == (
        "running",
        None,
        0.0,
        [],
    )
    assert RunOutcome.model_validate_json(row.outcome).waiting == []


async def test_a_worker_that_holds_runs_starts_none_through_a_route_nor_its_own_methods_nor_its_writes() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry, hold_runs=True)

    def held(view: Response) -> bool:
        row = store.rows[view.json()["id"]]
        return not view.json()["admitted"] and (row.owner, row.lease_until) == (None, None)

    async with _client(worker) as client:
        created = await client.post(
            "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
        )
        run_id = created.json()["id"]
        assert held(created)
        await store.swept.wait()
        assert held(await client.post(f"/runs/{run_id}/resume", json={}))

        await worker.admit(run_id, allows=EVERY_RUN)
        assert (await store.ended(run_id)).status == "waiting"
        waiting = store.rows[run_id]
        write = worker.writes.answer(waiting, {waiting_id: True})
        assert write is not None and write.changes["lease_until"] is None
        assert held(
            await client.post(f"/runs/{run_id}/answers", json={"answers": {waiting_id: True}})
        )
        store.rows[run_id] = waiting
        answered = await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        assert not answered.admitted

        # a held run's cancel ends it at once, for good
        cancelled = await client.post(f"/runs/{run_id}/cancel")
        assert cancelled.json()["status"] == "cancelled"
        ended = store.rows[run_id]
        resumed = await client.post(f"/runs/{run_id}/resume", json={})
        assert (resumed.status_code, resumed.json()) == (202, cancelled.json())
        assert store.rows[run_id] == ended

        again = await client.post(f"/runs/{run_id}/again", json={})
        assert again.status_code == 202 and held(again)
        await store.swept.wait()
        assert held(await client.get(f"/runs/{again.json()['id']}"))


async def test_resume_here_refuses_a_held_run_until_it_is_admitted() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry, hold_runs=True)
    held = await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)

    with pytest.raises(RuntimeError, match="is held: admit it first"):
        await resume_here(worker, held.id)
    assert store.rows[held.id].rev == 0

    _applied(store, held.id, worker.writes.admit(store.rows[held.id]))
    assert (await resume_here(worker, held.id)).status == "waiting"


# -- check_run_writes -------------------------------------------------------------------------------


async def test_the_in_memory_stores_sync_and_async_appliers_do_all_the_worker_relies_on() -> None:
    store = MemoryStore()

    async def applied(run_id: str, write: RunWrite) -> bool:
        return await store.update(run_id, write.rev, write.changes, write.event)

    assert await check_run_writes(store, store.apply) == []
    assert await check_run_writes(store, applied) == []


def _ignores_the_rev(store: MemoryStore) -> Callable[[str, RunWrite], bool]:
    def apply(run_id: str, write: RunWrite) -> bool:
        return store.apply(run_id, dataclasses.replace(write, rev=store.rows[run_id].rev))

    return apply


def _drops_the_event(store: MemoryStore) -> Callable[[str, RunWrite], bool]:
    return lambda run_id, write: store.apply(run_id, dataclasses.replace(write, event=None))


def _adds_the_event_on_a_miss(store: MemoryStore) -> Callable[[str, RunWrite], bool]:
    def apply(run_id: str, write: RunWrite) -> bool:
        written = store.apply(run_id, write)
        if not written and write.event is not None:
            store.written[run_id].append(write.event)
        return written

    return apply


def _skips_none(store: MemoryStore) -> Callable[[str, RunWrite], bool]:
    def apply(run_id: str, write: RunWrite) -> bool:
        kept = {name: value for name, value in write.changes.items() if value is not None}
        return store.apply(run_id, dataclasses.replace(write, changes=kept))  # type: ignore[arg-type]

    return apply


def _clears_an_outcome_not_given(store: MemoryStore) -> Callable[[str, RunWrite], bool]:
    def apply(run_id: str, write: RunWrite) -> bool:
        changes = {"outcome": None, **write.changes} if "run" in write.changes else write.changes
        return store.apply(run_id, dataclasses.replace(write, changes=changes))  # type: ignore[arg-type]

    return apply


def _raises(store: MemoryStore) -> Callable[[str, RunWrite], bool]:
    def apply(run_id: str, write: RunWrite) -> bool:
        raise ConnectionError("the database is down")

    return apply


@pytest.mark.parametrize(
    ("broken", "fault"),
    [
        (_ignores_the_rev, "apply: wrote at rev 1 while the run was at rev 2"),
        (
            _drops_the_event,
            "apply: a write with an event, at the run's rev, did not append the event",
        ),
        (_adds_the_event_on_a_miss, "apply: appended the event of a write that was not written"),
        (_skips_none, "apply: get gave a run whose owner, lease_until are not what was written"),
        (
            _clears_an_outcome_not_given,
            "apply: get gave a run whose outcome are not what was written",
        ),
        (_raises, "apply: raised ConnectionError: the database is down"),
    ],
    ids=[
        "ignores the rev",
        "drops the event",
        "adds the event on a miss",
        "skips None",
        "clears an outcome not given",
        "raises",
    ],
)
async def test_check_run_writes_names_each_fault_of_a_broken_applier(
    broken: Callable[[MemoryStore], Callable[[str, RunWrite], bool]], fault: str
) -> None:
    store = MemoryStore()

    found = await check_run_writes(store, broken(store))

    assert found and found[0].startswith(fault), found


async def test_a_sync_applier_is_called_off_the_event_loop() -> None:
    store, loops = MemoryStore(), []

    def apply(run_id: str, write: RunWrite) -> bool:
        try:
            loops.append(asyncio.get_running_loop())
        except RuntimeError:
            loops.append(None)
        return store.apply(run_id, write)

    assert await check_run_writes(store, apply) == []
    assert set(loops) == {None}


# -- the page's one table -------------------------------------------------------------------------


def _one_table_section(
    monkeypatch: MonkeyPatch, tmp_path: Path, worker: Worker[Any, Any] | None = None
) -> ModuleType:
    """The Python of the page, run as one module, with ``worker`` as the page's worker. The page's own worker makes
    its file in ``tmp_path``."""
    monkeypatch.chdir(tmp_path)
    page = ModuleType("runs_in_your_database")
    monkeypatch.setitem(sys.modules, page.__name__, page)
    source = "\n".join(re.findall(r"```python\n(.*?)```", PAGE.read_text(), re.S))
    exec(compile(source, "runs in your own database", "exec"), page.__dict__)  # noqa: S102
    page.__dict__["worker"] = worker
    return page


async def test_the_pages_one_table_store_and_its_applier_pass_both_checks(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    page = _one_table_section(monkeypatch, tmp_path)

    await page.test_run_writes(tmp_path)
    assert await check_run_store(page.TicketStore(str(tmp_path / "store.db"))) == []


async def test_the_page_starts_a_run_at_once_in_the_write_itself_under_hold_runs(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """Another worker finishes each run with no admit and no resume, as after a death right after the commit."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    page = _one_table_section(monkeypatch, tmp_path)
    store = page.TicketStore(str(tmp_path / "tickets.db"))
    page.worker = worker = _worker(store, registry, hold_runs=True)
    new = worker.writes.create(graph, inputs, {"user": "anna"}, run_id="r1")
    await store.create(page.let_go(new))
    assert (await resume_here(worker, "r1")).status == "waiting"

    write = page.answer_and_let_go(await store.get("r1"), {waiting_id: True})
    assert await store.update("r1", write.rev, write.changes, write.event)
    assert (await resume_here(worker, "r1")).status == "complete"


def _upgrade_guides_answer() -> Callable[..., Awaitable[RunView]]:
    """The function ``answer`` of the guide to upgrade to 4.0."""
    blocks = re.findall(r"```python\n(.*?)```", UPGRADE_GUIDE.read_text(), re.S)
    (block,) = (block for block in blocks if "async def answer(" in block)
    names: dict[str, Any] = {}
    exec(compile(block, "upgrading to 4.0: answer", "exec"), names)  # noqa: S102
    return names["answer"]


@pytest.mark.parametrize("taught_by", ["serving runs", "the upgrade guide"])
async def test_the_answer_loop_a_page_teaches_goes_on_after_a_write_and_never_when_there_was_none(
    taught_by: str, monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """An answer goes on with the run, whose next node then fails. No answers at all write nothing, so the loop gives
    the failed run as it is: a ``resume`` would make the failed call again."""
    registry, calls = NodeRegistry(), []

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(text: str) -> str:
        raise Ask("Pay?")

    @registry.node("pay", title="Pay", description="For a test.")
    def pay(text: str) -> str:
        calls.append(text)
        raise RuntimeError("the bank is down")

    page = _one_table_section(monkeypatch, tmp_path)
    path = str(tmp_path / "tickets.db")
    store = page.TicketStore(path)
    page.worker = worker = _worker(store, registry)
    if taught_by == "serving runs":
        answer = partial(page.answer_and_go_on, path)
    else:
        answer = partial(_upgrade_guides_answer(), worker, store)

    async def stopped() -> RunView:
        async with asyncio.timeout(5):
            while (view := await worker.read("r1", allows=EVERY_RUN)).status == "running":
                await asyncio.sleep(0.01)
        return view

    graph = make_graph(approve, pay, edges=[("approve.result", "pay.text")])
    async with worker.serving():
        await worker.create(graph, {"text": "x"}, ANNA, run_id="r1", allows=EVERY_RUN)
        (waiting,) = (await stopped()).waiting
        assert (await answer("r1", {waiting.id: "yes"}, EVERY_RUN)).status == "running"
        failed = await stopped()
        assert (failed.status, calls) == ("failed", ["yes"])
        row = await store.get("r1")

        assert await answer("r1", {}, EVERY_RUN) == failed
        assert await stopped() == failed

    assert (await store.get("r1"), calls) == (row, ["yes"])


async def test_the_page_leaves_a_run_held_that_was_held_before_its_answer(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """Of two questions, the first answer holds the run. The second must not let it pass the host's own limit."""
    registry = NodeRegistry()

    @registry.node("left", title="Left", description="For a test.", asks=True)
    def left(text: str) -> bool:
        raise Ask("Left?")

    @registry.node("right", title="Right", description="For a test.", asks=True)
    def right(text: str) -> bool:
        raise Ask("Right?")

    graph = make_graph(
        left,
        right,
        edges=[],
        inputs={"text": ["left.text", "right.text"]},
        outputs={"left": "left.result", "right": "right.result"},
    )
    page = _one_table_section(monkeypatch, tmp_path)
    store = page.TicketStore(str(tmp_path / "tickets.db"))
    page.worker = worker = _worker(store, registry, hold_runs=True)
    new = worker.writes.create(graph, {"text": "a"}, {"user": "anna"}, run_id="r1")
    await store.create(page.let_go(new))
    assert len((await resume_here(worker, "r1")).waiting) == 2

    for answer, name in ((worker.writes.answer, "left"), (page.answer_and_let_go, "right")):
        write = answer(await store.get("r1"), {name: True})
        assert await store.update("r1", write.rev, write.changes, write.event)
        assert not (await worker.read("r1", allows=EVERY_RUN)).admitted


async def test_the_pages_tickets_are_held_admitted_under_the_cap_and_answered_in_a_transaction(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    path = str(tmp_path / "tickets.db")
    page = _one_table_section(monkeypatch, tmp_path)
    store = page.TicketStore(path)
    worker = _worker(store, registry, hold_runs=True)
    page.worker = worker

    first, second = (page.open_ticket(path, graph, inputs, "anna", priority) for priority in (1, 2))
    other = page.open_ticket(path, graph, inputs, "ben", 1)
    views = [await worker.read(run_id, allows=EVERY_RUN) for run_id in (first, second, other)]
    assert [view.admitted for view in views] == [False, False, False]

    assert page.admit_tickets(path, per_user=1) == [second, other]  # anna's urgent one, and ben's
    assert page.admit_tickets(path, per_user=1) == []
    async with worker.serving():  # its first sweep takes the admitted runs
        for run_id in (second, other):
            async with asyncio.timeout(10):
                while (await worker.read(run_id, allows=EVERY_RUN)).status != "waiting":
                    await asyncio.sleep(0.01)
        assert not (await worker.read(first, allows=EVERY_RUN)).admitted

        with pytest.raises(LookupError):  # ben may not see anna's run
            page.answer_ticket(path, second, {waiting_id: True}, lambda who: who["user"] == "ben")
        page.answer_ticket(path, second, {waiting_id: True}, lambda who: who["user"] == "anna")
        assert not (await worker.read(second, allows=EVERY_RUN)).admitted  # held again
        assert page.admit_tickets(path, per_user=1) == [second]
        await worker.resume(second, allows=EVERY_RUN)  # after the commit
        async with asyncio.timeout(10):
            while (ended := await worker.read(second, allows=EVERY_RUN)).status == "running":
                await asyncio.sleep(0.01)
    assert ended.outputs == {"busy": "x", "after": True}
    assert await store.sql("SELECT requested_by FROM runs WHERE id = ?", second) == [("anna",)]
    # the page's stored_run reads the ten columns back from an object of the host's with its own beside them
    row = await store.get(second)
    assert row is not None
    ticket = SimpleNamespace(**dataclasses.asdict(row), requested_by="anna")
    assert page.stored_run(ticket) == row


async def test_the_pages_one_update_admits_only_the_held_runs_as_writes_admit_does_and_its_test_sees_a_drift(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """The page's set-based admit, tested as the page says on a held, a waiting and an admitted running run, writes
    what ``writes.admit`` writes to the held run and leaves the others. An ``UPDATE`` whose ``WHERE`` drifts, here to
    every running run, fails that test."""
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    path = str(tmp_path / "tickets.db")
    page = _one_table_section(monkeypatch, tmp_path)
    store = page.TicketStore(path)
    worker = _worker(store, registry, hold_runs=True)
    page.worker = worker
    waiting = page.open_ticket(path, graph, inputs, "anna", 1)
    assert page.admit_tickets(path, per_user=1) == [waiting]
    async with worker.serving():
        async with asyncio.timeout(10):
            while (await worker.read(waiting, allows=EVERY_RUN)).status != "waiting":
                await asyncio.sleep(0.01)
    held, admitted = (page.open_ticket(path, graph, inputs, "ben", 1) for _ in range(2))
    write = worker.writes.admit(await store.get(admitted))
    assert await store.update(admitted, write.rev, write.changes, write.event)
    assert not page.read_ticket(path, held).admitted

    copy = str(tmp_path / "copy.db")
    shutil.copy(path, copy)
    drifted = _one_table_section(monkeypatch, tmp_path, worker)
    drifted.admit_every_held = _admit_every_running
    with pytest.raises(AssertionError):
        drifted.test_admit_every_held(copy, [held, waiting, admitted])

    page.test_admit_every_held(path, [held, waiting, admitted])

    assert page.read_ticket(path, held) == await worker.read(held, allows=EVERY_RUN)
    assert page.read_ticket(path, held).admitted
    assert sorted(page.open_tickets(path, "ben")) == sorted([held, admitted])
    assert page.open_tickets(path, "anna") == [waiting]
    listed = {view.id: view for view in page.list_tickets(path, "ben")}
    assert listed == {
        run_id: await worker.read(run_id, allows=EVERY_RUN) for run_id in (held, admitted)
    }


async def test_a_view_is_made_from_five_columns_so_a_list_of_runs_loads_no_run() -> None:
    """``graph`` and ``run`` can be megabytes, and a host that lists many runs leaves them out of its query."""
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    waiting = await _waiting(store, registry, graph, inputs)
    for hold_runs in (False, True):  # free for any worker, and held
        writes = _worker(store, registry, hold_runs=hold_runs).writes
        await store.create(writes.create(graph, inputs, ANNA, run_id=f"held {hold_runs}"))
    await store.create(writes.create(graph, inputs, ANNA, run_id="cancelled"))
    await store.commit("cancelled", writes.cancel)

    assert RunView.of_row(store.rows[waiting]).waiting
    for row in store.rows.values():
        columns = dataclasses.replace(row, graph="", run="", status="running", rev=0, owner=None)
        assert RunView.of_row(columns) == RunView.of_row(row)


def _admit_every_running(path: str) -> int:
    """The page's set-based admit with its ``WHERE`` drifted to every running run, admitted ones included."""
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        return connection.execute(
            "UPDATE runs SET owner = NULL, lease_until = 0.0, rev = rev + 1 WHERE status = 'running'"
        ).rowcount


async def test_inputs_to_run_again_with_that_are_no_mapping_are_refused() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    wrong: Any = ["a"]
    async with worker.serving():
        run_id = (await worker.create(graph, inputs, ANNA, allows=EVERY_RUN)).id
        await store.ended(run_id)
        with pytest.raises(InvalidCallError) as by_the_worker:
            await worker.again(run_id, wrong, ANNA, allows=EVERY_RUN)
        with pytest.raises(InvalidCallError) as by_the_host:
            worker.writes.again(store.rows[run_id], wrong, ANNA, run_id="new")

    (problem,) = by_the_worker.value.problems
    assert by_the_host.value.problems == [problem]
    assert (problem.type, problem.loc) == ("invalid_argument", ("inputs",))
