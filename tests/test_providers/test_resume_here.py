"""Tests of ``resume_here``, which runs a stored run to rest in the test's own task, on the worker's store.

A host's test applies the writes ``worker.writes`` works out, as its own transactions do, then calls ``resume_here``
where a serving worker's sweep would take the run.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from typing import Any

import pytest
from conductor import InvalidCallError, NodeRegistry
from conductor_providers.fastapi import (
    RunChanges,
    StoredRun,
    StoreFailedError,
    Worker,
    current_run_id,
)
from conductor_providers.fastapi.testing import check_run_store, resume_here

from tests.test_providers.in_memory import EVERY_RUN, MemoryStore, asking


def _worker(store: MemoryStore, registry: NodeRegistry[Any], **settings: Any) -> Worker[Any, Any]:
    worker: Worker[Any, Any] = Worker(store, nodes_for=lambda metadata: registry, **settings)
    return worker


async def test_a_run_goes_to_waiting_and_on_to_complete_with_no_task_but_the_tests_own() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    await store.create(worker.writes.create(graph, inputs, {"user": "anna"}, run_id="run"))

    waiting = await resume_here(worker, "run")
    assert asyncio.all_tasks() == {asyncio.current_task()}
    await store.commit("run", partial(worker.writes.answer, answers={waiting_id: True}))
    complete = await resume_here(worker, "run")

    assert [view.status for view in (waiting, complete)] == ["waiting", "complete"]
    assert [view.id for view in waiting.waiting] == [waiting_id]
    assert complete.outputs == {"busy": "x", "after": True}
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_the_row_and_its_events_end_as_a_serving_worker_leaves_them() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    rows, events = [], []
    for served in (True, False):
        store = MemoryStore()
        worker = _worker(store, registry)
        await store.create(worker.writes.create(graph, inputs, {"user": "anna"}, run_id="run"))
        if served:
            async with worker.serving():
                await worker.resume("run", allows=EVERY_RUN)
                await store.ended("run")
        else:
            await resume_here(worker, "run")
        row = store.rows["run"]
        rows.append(
            (row.status, json.loads(row.state), json.loads(row.outcome), row.owner, row.lease_until)
        )
        events.append([event["type"] for event in await store.stored_events("run")])

    assert rows[0] == rows[1]
    assert rows[1][3:] == (None, None)
    assert events[0] == events[1]
    assert events[1][-1] == "run_end"


class _OneConnectionThatNeverCommits(MemoryStore):
    """A store on one database connection, inside a transaction the test rolls back, as in a savepoint.

    Its writes are seen only through this connection, so no serving worker on another one could take its runs. Like
    a real connection, it refuses a call made while another is still going on.
    """

    _busy = False

    @asynccontextmanager
    async def _alone(self) -> AsyncIterator[None]:
        if self._busy:
            raise RuntimeError("another operation is in progress on this connection")
        self._busy = True
        try:
            await asyncio.sleep(0)
            yield
        finally:
            self._busy = False

    async def create(self, run: StoredRun) -> None:
        async with self._alone():
            await super().create(run)

    async def get(self, run_id: str) -> StoredRun | None:
        async with self._alone():
            return await super().get(run_id)

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        async with self._alone():
            return await super().update(run_id, rev, changes, event)

    async def expired(self, now: float) -> list[StoredRun]:
        async with self._alone():
            return await super().expired(now)

    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        async with self._alone():
            return await super().add_event(run_id, owner, body)

    async def events(self, run_id: str, after: int) -> list[tuple[int, str]]:
        async with self._alone():
            return await super().events(run_id, after)


async def test_a_run_goes_end_to_end_on_one_connection_whose_writes_are_never_committed() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = _OneConnectionThatNeverCommits()
    worker = _worker(store, registry, checkpoint_every=1e-6)
    await store.create(worker.writes.create(graph, inputs, {"user": "anna"}, run_id="run"))

    await resume_here(worker, "run")
    await store.commit("run", partial(worker.writes.answer, answers={waiting_id: True}))

    assert (await resume_here(worker, "run")).status == "complete"


async def test_the_runs_id_is_set_in_its_calls_and_not_left_in_the_tests_task() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    seen: list[str | None] = []
    store = MemoryStore()
    worker: Worker[Any, Any] = Worker(
        store,
        nodes_for=lambda metadata: registry,
        context=lambda run_id, metadata, stop: seen.append(current_run_id()),
    )
    await store.create(worker.writes.create(graph, inputs, {"user": "anna"}, run_id="run"))

    await resume_here(worker, "run")

    assert seen == ["run"]
    assert current_run_id() is None


async def test_a_run_that_isnt_running_is_given_back_as_it_is() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    await store.create(worker.writes.create(graph, inputs, {"user": "anna"}, run_id="run"))
    waiting = await resume_here(worker, "run")
    rev = store.rows["run"].rev

    assert await resume_here(worker, "run") == waiting
    assert store.rows["run"].rev == rev


async def test_a_run_a_worker_holds_is_refused_and_left_alone() -> None:
    registry, graph, gate, inputs, _ = asking()
    store = MemoryStore()
    worker = _worker(store, registry)
    await store.create(worker.writes.create(graph, inputs, {"user": "anna"}, run_id="run"))
    row = store.rows["run"]
    await store.update("run", row.rev, {"owner": "another-worker", "lease_until": time.time() + 60})

    with pytest.raises(RuntimeError, match="run run is still running"):
        await resume_here(worker, "run")
    assert store.rows["run"].owner == "another-worker"


async def test_an_unknown_run_is_refused_as_the_worker_refuses_it() -> None:
    with pytest.raises(InvalidCallError) as refused:
        await resume_here(_worker(MemoryStore(), NodeRegistry()), "nobody")

    assert [problem.type for problem in refused.value.problems] == ["no_such_run"]


class _AddEventFails(MemoryStore):
    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        raise ConnectionError("the database is down")


async def test_a_store_that_fails_is_raised_to_the_test_not_logged() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = _AddEventFails()
    worker = _worker(store, registry)
    await store.create(worker.writes.create(graph, inputs, {"user": "anna"}, run_id="run"))

    with pytest.raises(StoreFailedError) as failed:
        await resume_here(worker, "run")

    assert failed.value.method == "add_event"


async def test_check_run_store_tells_a_store_on_one_connection_to_take_calls_at_once() -> None:
    """A serving worker calls its store from several tasks at once; a store in a savepoint suits resume_here."""
    found = await check_run_store(_OneConnectionThatNeverCommits())

    assert any(
        fault.startswith(
            "update: raised RuntimeError: another operation is in progress on this connection when 8 updates at one "
            "rev were sent at once; take calls at once, as a serving worker makes them, through a pool of "
            "connections or one connection behind a lock"
        )
        for fault in found
    ), found
